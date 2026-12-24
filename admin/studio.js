import {GitHub,OWNER,ROOT,SITE,LABELS,allowed,documentLanguage,meta,splitSource,setScalar,utcToday,releaseDay,publicationDate,bodyWithLineEndings,createPost,parseImport,retirement,drafts,bytes,to64,from64,blobSha,MAX_BYTES,bookChapterPath,createBookChapter,isArticlePath} from './studio-core.js?v=15';
import {VisualEditor} from './visual-editor.js?v=1';
const $=id=>document.getElementById(id);
let recoveryDrafts=[];
let api=null,items=[],local=new Map(),d=null,timer=null,saving=Promise.resolve(),version=0,stored=0,busy=false,worker=null,previewId=0,releaseTab=null,mediaTimer=null,mediaRenderId=0;
const previewImageCache=new Map(),IMAGE_LIMIT=2*1024*1024;
const previewImagePath=/^\/assets\/(?:uploads\/[a-f0-9-]+|img\/articles\/[A-Za-z0-9._-]+|img\/books\/[a-z0-9-]+\/(?:[a-z0-9-]+\/)?[A-Za-z0-9._-]+)\.(png|jpe?g|webp|gif|svg)$/i;
async function acquireTab(){if(!navigator.locks)return;await new Promise((resolve,reject)=>{navigator.locks.request('publication-studio-owner',{ifAvailable:true},async lock=>{if(!lock){reject(Error('Studio is already open in another tab. Close it before editing.'));return;}resolve();await new Promise(done=>{releaseTab=done;});}).catch(reject);});}
let importMode='new',imported=null;
const editor=$('source');let editorMode='source';
const visual=new VisualEditor($('visual-editor'),source=>{editor.value=source;editor.dispatchEvent(new Event('input'));});
function setEditorMode(next){
 const available=d&&!d.path.endsWith('.html')&&visual.enabled;
 editorMode=next==='visual'&&available?'visual':'source';
 $('editor-pane').dataset.mode=editorMode;
 $('mode-visual').setAttribute('aria-pressed',String(editorMode==='visual'));
 $('mode-source').setAttribute('aria-pressed',String(editorMode==='source'));
 $('mode-visual').disabled=!available;
 if(editorMode==='visual'&&visual.lines.join('\n')!==editor.value)visual.load(editor.value,locale,false);
 setEditorView($('editor-pane').dataset.view||'write');
}
$('mode-visual').onclick=()=>setEditorMode('visual');
$('mode-source').onclick=()=>setEditorMode('source');
for(const button of document.querySelectorAll('[data-format]'))button.addEventListener('mousedown',event=>{if(editorMode==='visual')event.preventDefault();});
const status=(s,error=false)=>{for(const id of ['status','dashboard-status']){const el=$(id);el.dataset.message=s;el.textContent=tr(s);el.classList.toggle('error',error);} $('dashboard-status').hidden=!s;};
function setEditorView(view){if(!['write','split','preview'].includes(view))view='write';$('editor-pane').dataset.view=view;$('source').hidden=view==='preview'||editorMode==='visual';$('visual-editor').hidden=view==='preview'||editorMode!=='visual';$('preview').hidden=view==='write';for(const button of document.querySelectorAll('[data-editor-view]'))button.setAttribute('aria-pressed',String(button.dataset.editorView===view));$('preview-refresh').hidden=view==='write';if(view==='write'){previewId++;$('preview').srcdoc='';}else renderPreview();}
function setFocusMode(on){document.body.classList.toggle('focus-mode',on);$('focus-toggle').setAttribute('aria-pressed',String(on));$('focus-label').textContent=tr(on?'Exit focus mode':'Focus mode');}
$('focus-toggle').onclick=()=>setFocusMode(!$('focus-toggle').matches('[aria-pressed="true"]'));
const theme=()=>document.documentElement.dataset.theme=localStorage.getItem('studio-theme')||'light';theme();$('theme').onclick=()=>{localStorage.setItem('studio-theme',document.documentElement.dataset.theme==='dark'?'light':'dark');theme();};

let locale=localStorage.getItem('studio-locale')==='fa'?'fa':'en';
const faCopy={
 'Posts':'نوشته‌ها','Pages':'صفحه‌ها','Deletion pending':'در انتظار حذف','PR submitted':'PR ثبت شده','Local draft':'پیش‌نویس محلی','Published post':'منتشر شده','Page':'صفحه','Submit PR':'ثبت PR','Submit deletion PR':'ثبت PR حذف','Delete post':'حذف نوشته','Cancel deletion':'لغو حذف','Import article':'وارد کردن نوشته','New article':'نوشتهٔ جدید','Saved locally':'ذخیره شد','No local changes':'بدون تغییر محلی','Saving locally…':'در حال ذخیرهٔ محلی…','Local save FAILED — download now':'ذخیره ناموفق بود؛ فایل را دانلود کنید','Refresh preview':'به‌روزرسانی پیش‌نمایش','Refresh preview •':'به‌روزرسانی پیش‌نمایش •','Local draft created.':'پیش‌نویس محلی ساخته شد.','Loaded from GitHub. No changes.':'نوشته از GitHub بارگیری شد؛ بدون تغییر.','Recovered local draft.':'پیش‌نویس محلی بازیابی شد.','Draft saved on this device.':'پیش‌نویس روی این دستگاه ذخیره شد.','Local draft. Nothing published.':'پیش‌نویس محلی؛ هنوز منتشر نشده است.','Checking version and preparing pull request…':'در حال بررسی نسخه و آماده‌سازی PR…','File imported into the existing article. Original URL preserved.':'فایل در نوشتهٔ موجود وارد شد و آدرس اصلی حفظ شد.','Deletion staged locally. Submit deletion PR to request removal.':'حذف به صورت محلی آماده شد. برای درخواست حذف، PR ثبت کنید.','Deletion cancelled. Article remains unchanged.':'حذف لغو شد؛ نوشته بدون تغییر است.','Image staged locally. Review the alt text before publishing.':'تصویر محلی آماده شد؛ متن جایگزین را پیش از انتشار بررسی کنید.','Merged. Ready for your next edit.':'PR ادغام شد؛ آمادهٔ ویرایش بعدی.','PR is open. Review it on GitHub.':'PR باز است؛ آن را در GitHub بررسی کنید.'};
Object.assign(faCopy,{'Publish':'انتشار','Retry publish':'بررسی و انتشار مجدد','Retry deletion':'بررسی و حذف مجدد','Publishing to GitHub…':'در حال انتشار در GitHub…','Deleting from GitHub…':'در حال حذف از GitHub…','Committed to GitHub. Site deployment is pending.':'در GitHub ثبت شد؛ انتشار سایت در انتظار است.','Deleted from GitHub. Site deployment is pending.':'از GitHub حذف شد؛ انتشار سایت در انتظار است.','No changes to publish.':'تغییری برای انتشار وجود ندارد.'});
Object.assign(faCopy,{'Choose a valid publication date no later than today (UTC).':'تاریخ انتشار معتبر و حداکثر امروز (UTC) را انتخاب کنید.','Article title':'عنوان نوشته','Write':'نوشتن','Split':'دو نما','Images in this draft':'تصاویر این پیش‌نویس','Staged in this browser':'ذخیره‌شده در این مرورگر','Download image':'دریافت تصویر','Alternative text':'متن جایگزین','Review the alt text before publishing.':'متن جایگزین را پیش از انتشار بررسی کنید.','Staged images are saved in this browser. They are not in the repository until the article publish succeeds. Use the download buttons to keep local copies.':'تصاویر آمادهٔ انتشار در همین مرورگر ذخیره شده‌اند و تا موفق‌شدن انتشار، در مخزن نیستند. برای نگه‌داشتن نسخهٔ پشتیبان، از دکمه‌های دریافت استفاده کنید.','Markdown source · auto-saved on this device':'متن Markdown · ذخیرهٔ خودکار روی این دستگاه'});
Object.assign(faCopy,{'Persian edition':'نسخهٔ فارسی','English edition':'نسخهٔ انگلیسی','Edit date':'تغییر تاریخ','Open article':'باز کردن نوشته','Unpublished changes':'تغییرات منتشرنشده','Pending operation':'عملیات در انتظار','New draft':'پیش‌نویس جدید','Date saved locally. Publish to update the blog.':'تاریخ به‌صورت محلی ذخیره شد؛ برای اعمال در سایت، انتشار را بزنید.','Saving publication date…':'در حال ذخیرهٔ تاریخ انتشار…','Publication date could not be saved locally. Download the draft.':'ذخیرهٔ محلی تاریخ ناموفق بود. پیش‌نویس را دانلود کنید.'});
Object.assign(faCopy,{'Focus mode':'حالت تمرکز','Exit focus mode':'خروج از حالت تمرکز','staged':'آمادهٔ انتشار','referenced':'ارجاع‌شده','In repository':'در مخزن','Missing from repository':'در مخزن پیدا نشد','Checking repository':'در حال بررسی مخزن','Could not check repository':'بررسی مخزن ممکن نشد','Image file is too large to preview':'فایل برای پیش‌نمایش بزرگ است','Image format cannot be previewed':'قالب تصویر قابل پیش‌نمایش نیست','Not used in article':'در متن استفاده نشده','Restore image file':'بازیابی فایل تصویر','Remove unused image':'حذف تصویر استفاده‌نشده','Unused staged image removed.':'تصویر آمادهٔ انتشار و استفاده‌نشده حذف شد.','Retry check':'بررسی دوباره','Images referenced by this article could not be loaded. Check the connection and retry.':'تصاویر این نوشته بارگیری نشدند. اتصال را بررسی و دوباره تلاش کنید.','Some image paths point to files missing from GitHub. Choose the original file below to restore it while keeping its existing article URL.':'بعضی از مسیرهای تصویر به فایل‌هایی اشاره می‌کنند که در GitHub پیدا نشدند. فایل اصلی را در ادامه انتخاب کنید تا با حفظ آدرس فعلی بازیابی شود.','All referenced images are available.':'همهٔ تصاویر ارجاع‌شده در دسترس‌اند.','Choose an image with the same file type as the missing upload.':'فایلی با قالب یکسان با تصویر گمشده انتخاب کنید.','Image file restored locally. Publish the article to add it to the repository.':'فایل تصویر در پیش‌نویس محلی بازیابی شد. برای افزودن آن به مخزن، نوشته را منتشر کنید.','Image is staged in this browser and will be committed with the article.':'تصویر در همین مرورگر آماده شده و همراه نوشته ثبت می‌شود.','Image is saved in the repository.':'تصویر در مخزن ذخیره شده است.','Image is referenced but is not used in the article body.':'تصویر در نوشته ارجاع دارد اما دیگر در متن استفاده نشده است.','Images in this draft':'تصاویر این پیش‌نویس','Alternative text':'متن جایگزین','characters':'نویسه','missing':'گمشده'});
Object.assign(faCopy,{'Main changed. Download and reconcile before submission.':'نسخهٔ منتشرشده تغییر کرده است. پیش از انتشار، تغییرات را بررسی کنید.'});
const tr=s=>locale==='fa'?(faCopy[s]||s):s;
function applyLocale(next){
 locale=next==='fa'?'fa':'en';localStorage.setItem('studio-locale',locale);
 document.documentElement.lang=locale;document.documentElement.dir=locale==='fa'?'rtl':'ltr';
 for(const el of document.querySelectorAll('[data-en][data-fa]'))el.textContent=el.dataset[locale];
 for(const el of document.querySelectorAll('[data-locale]')){if(el.dataset.locale===locale)el.setAttribute('aria-current','true');else el.removeAttribute('aria-current');}
 $('live-site').href=locale==='fa'?'/fa/':'/';
 $('search').placeholder=locale==='fa'?'جست‌وجوی نوشته…':'Find an article…';
 $('search').setAttribute('aria-label',locale==='fa'?'جست‌وجوی نوشته':'Find an article');
 $('editing-area').dataset.dropLabel=locale==='fa'?'تصاویر را برای افزودن به نوشته اینجا رها کنید':'Drop image files to add them to the article';
 $('cover-image').placeholder=locale==='fa'?'/assets/img/social-card.png':'/assets/img/social-card.png';
 $('title').placeholder=locale==='fa'?'عنوان':'Title';
 $('title').setAttribute('aria-label',locale==='fa'?'عنوان نوشته':'Article title');
 $('new-lang').value=locale;
 $('focus-label').textContent=document.body.classList.contains('focus-mode')?tr('Exit focus mode'):tr('Focus mode');
 $('preview').title=locale==='fa'?'پیش‌نمایش نوشته':'Article preview';
}
function matchesLocale(path,record){
 if(documentLanguage(path)!==locale)return false;
 if(record?.source){try{return meta(record.source).lang===locale;}catch{return false;}}
 return true;
}
async function switchLocale(next){
 if(busy||next===locale)return;
 lock(true);
 try{
  if(d&&version!==stored)await saveSnapshot();
  d=null;version=stored=0;$('editor-pane').hidden=true;$('empty').hidden=false;setEditorView('write');renderMediaShelf();
  editor.value='';$('search').value='';applyLocale(next);dashboardFilter='all';showDashboard();
 }catch(e){status(e.message,true);}
 finally{lock(false);}
}
for(const button of document.querySelectorAll('[data-locale]'))button.onclick=()=>switchLocale(button.dataset.locale);
applyLocale(locale);


const LEGACY_SESSION_KEY='studio-remember-v1', TITLE_KEY='studio-post-titles-v1';
try{localStorage.removeItem(LEGACY_SESSION_KEY);}catch{}
const storageGet=key=>{try{return JSON.parse(localStorage.getItem(key)||'null');}catch{return null;}};
const storageSet=(key,value)=>{try{localStorage.setItem(key,JSON.stringify(value));return true;}catch{return false;}};
let titles=Object.create(null), titleEpoch=0;
const cachedTitles=storageGet(TITLE_KEY);
if(cachedTitles&&typeof cachedTitles==='object'&&!Array.isArray(cachedTitles))for(const [path,x] of Object.entries(cachedTitles))if(allowed(path)&&x&&typeof x.sha==='string'&&typeof x.title==='string')titles[path]=x;
function recordTitle(path,sha,source){
 if(!sha)return;
 const {title,date}=meta(source);
 if(title)titles[path]={sha,title,date:releaseDay(date)};
}
function persistTitles(){
 const live=new Set(items.map(x=>x.path));for(const path of Object.keys(titles))if(!live.has(path))delete titles[path];
 storageSet(TITLE_KEY,titles);
}
async function hydrateTitles(){
 const epoch=++titleEpoch, client=api;
 const todo=items.filter(x=>x.isArticlePath(path)&&x.sha&&(titles[x.path]?.sha!==x.sha||typeof titles[x.path]?.date!=='string'));
 let cursor=0;
 async function load(){while(epoch===titleEpoch&&client===api&&cursor<todo.length){
  const item=todo[cursor++];
  try{
   const remote=await client.read(item.path);
   if(epoch!==titleEpoch||client!==api)return;
   if(remote&&items.some(x=>x.path===item.path&&x.sha===remote.sha)){recordTitle(item.path,remote.sha,remote.source);renderList();}
  }catch{/* Leave the slug visible; do not restore a stale title. */}
 }}
 await Promise.all(Array.from({length:Math.min(3,todo.length)},load));
 if(epoch===titleEpoch&&client===api)persistTitles();
}

function saveSnapshot(){clearTimeout(timer);timer=null;if(!d)return saving;const snapshot=structuredClone(d),n=version;const promise=saving.catch(()=>{}).then(()=>drafts.put(snapshot));saving=promise;promise.then(()=>{local.set(snapshot.path,snapshot);if(d?.path===snapshot.path&&n===version){stored=n;$('local-status').textContent=tr('Saved locally');}renderList();},()=>{$('local-status').textContent=tr('Local save FAILED — download now');});return promise;}
function changed(refreshMedia=true){version++;$('local-status').textContent=tr('Saving locally…');clearTimeout(timer);timer=setTimeout(()=>saveSnapshot().catch(()=>{}),250);$('metrics').textContent=numberForLocale(editor.value.length)+' '+tr('characters');if(!$('preview').hidden)$('preview-refresh').textContent=tr('Refresh preview •');if(refreshMedia){clearTimeout(mediaTimer);mediaTimer=setTimeout(()=>renderMediaShelf(),180);}}
function numberForLocale(value){return Number(value).toLocaleString(locale==='fa'?'fa-IR':'en-US');}
function formatBytes(size){if(size<1024)return size+' B';if(size<1024*1024)return (size/1024).toFixed(0)+' KB';return (size/(1024*1024)).toFixed(1)+' MB';}
function escapeHtmlAttribute(value){return String(value).replace(/&/g,'&amp;').replace(/"/g,'&quot;').replace(/</g,'&lt;').replace(/>/g,'&gt;');}
function escapeRegExp(value){return value.replace(/[.*+?^${}()|[\]\\]/g,'\\$&');}
function imageAltForPath(source,path){const target='/'+path;const html=[...source.matchAll(/<img\b[^>]*>/gi)].find(([tag])=>tag.includes('src="'+target+'"')||tag.includes("src='"+target+"'"));if(html){const match=/\balt=(['"])(.*?)\1/i.exec(html[0]);if(match)return match[2];}const targetEscaped=escapeRegExp(target),markdown=new RegExp('!\\[([^\\]]*)\\]\\('+targetEscaped+'(?:\\s+"[^"]*")?\\)').exec(source);return markdown?.[1]||'';}
function replaceImageAlt(source,path,value){const target='/'+path,targetEscaped=escapeRegExp(target),alt=escapeHtmlAttribute(value);let next=source.replace(/<img\b[^>]*>/gi,tag=>{if(!tag.includes('src="'+target+'"')&&!tag.includes("src='"+target+"'"))return tag;return /\balt=(['"])[\s\S]*?\1/i.test(tag)?tag.replace(/\balt=(['"])[\s\S]*?\1/i,'alt="'+alt+'"'):tag.replace(/>$/,' alt="'+alt+'">');});const markdown=new RegExp('!\\[[^\\]]*\\]\\(('+targetEscaped+')(\\s+"[^"]*")?\\)','g');return next.replace(markdown,(all,url,title='')=>'!['+String(value).replace(/\]/g,'')+']('+url+title+')');}
function downloadStagedImage(asset){const ext=asset.path.split('.').pop().toLowerCase(),mime={png:'image/png',jpg:'image/jpeg',webp:'image/webp',gif:'image/gif',svg:'image/svg+xml'}[ext];if(!mime)return;const url=URL.createObjectURL(new Blob([from64(asset.base64)],{type:mime})),a=document.createElement('a');a.href=url;a.download=asset.path.split('/').pop();a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);}
function lock(on){busy=on;const editing=on||!!d?.pr||!!d?.deleting||!!d?.directAttempt;for(const id of ['source','title','description','excerpt','cover-image'])$(id).readOnly=editing;visual.setDisabled(editing);$('post-date').disabled=editing||!isArticlePath(d?.path);for(const el of document.querySelectorAll('[data-format],#media,#submit,#discard'))el.disabled=editing;$('new').disabled=on;for(const id of ['dashboard-home','dashboard-new','dashboard-import'])$(id).disabled=on;$('post-date-locked').hidden=!isArticlePath(d?.path)||!(d?.pr||d?.attempt||d?.directAttempt||d?.deleting);$('import-new').disabled=on;$('import-replace').disabled=editing||!d;$('delete-post').disabled=on||!!d?.pr||!d||!isArticlePath(d.path);$('delete-post').hidden=!isArticlePath(d?.path)||!d?.baseSha;$('submit').disabled=on||!!d?.pr;$('discard').disabled=on||!!d?.pr||!!d?.deleting&&!d?.directAttempt;$('delete-post').disabled=on||!!d?.pr||!!d?.directAttempt||!d?.baseSha||!isArticlePath(d?.path);$('logout').disabled=on;$('local-save').disabled=on;$('unlock').disabled=on;for(const el of document.querySelectorAll('[data-locale]'))el.disabled=on;for(const el of document.querySelectorAll('.media-alt,.media-repair,.media-remove,[data-editor-view],#focus-toggle'))el.disabled=editing;}
function renderMediaCard(path,result,referenced){
 const asset=result.asset,filename=path.split('/').pop(),card=document.createElement('article');
 card.className='media-card '+(result.state==='missing'?'is-missing':asset?'is-staged':'');
 const thumb=document.createElement('div');thumb.className='media-thumb';
 if(result.data){const img=document.createElement('img');img.src=result.data;img.alt='';img.loading='lazy';thumb.append(img);}
 else{const placeholder=document.createElement('span');placeholder.className='media-placeholder';placeholder.textContent=tr(result.state==='missing'?'Missing from repository':result.state==='error'?'Could not check repository':result.state==='too-large'?'Image file is too large to preview':'Image format cannot be previewed');thumb.append(placeholder);}
 const info=document.createElement('div');info.className='media-card-info';
 const name=document.createElement('strong');name.textContent=filename;name.title=filename;
 const size=document.createElement('small');if(asset)size.textContent=tr('Staged in this browser')+' · '+formatBytes(Math.floor(asset.base64.replace(/\s|=+$/g,'').length*3/4));const state=document.createElement('small');state.className='media-state';
 state.textContent=asset?tr('Image is staged in this browser and will be committed with the article.')+(referenced?'':' · '+tr('Not used in article')):result.state==='remote'?tr('Image is saved in the repository.'):tr(result.state==='missing'?'Missing from repository':result.state==='error'?'Could not check repository':result.state==='too-large'?'Image file is too large to preview':'Image format cannot be previewed');
 const altLabel=document.createElement('label');altLabel.className='media-alt-field';
 const altText=document.createElement('span');altText.textContent=tr('Alternative text');
 const altInput=document.createElement('input');altInput.type='text';altInput.className='media-alt';altInput.dir='auto';altInput.value=imageAltForPath(editor.value,path.slice(1));altInput.placeholder=locale==='fa'?'توضیح تصویر':'Describe the image';
 altInput.disabled=!!(busy||d?.directAttempt||d?.pr||d?.deleting);
 altInput.addEventListener('change',()=>{if(!d||busy||d.directAttempt||d.pr||d.deleting)return;const updated=replaceImageAlt(editor.value,path.slice(1),altInput.value);if(updated!==editor.value){const p=splitSource(d.source);d.source=p.header+bodyWithLineEndings(updated,editor.value);editor.value=updated;changed(false);status('Alt text updated.');}});
 altLabel.append(altText,altInput);const actions=document.createElement('div');actions.className='media-card-actions';
 if(asset){const download=document.createElement('button');download.type='button';download.className='media-download';download.textContent=tr('Download image');download.setAttribute('aria-label',tr('Download image')+' '+filename);download.onclick=()=>downloadStagedImage(asset);actions.append(download);}
 if(asset&&!referenced){const remove=document.createElement('button');remove.type='button';remove.className='media-remove';remove.textContent=tr('Remove unused image');remove.disabled=!!(busy||d?.directAttempt||d?.pr||d?.deleting);remove.onclick=async()=>{if(!d||busy||d.directAttempt||d.pr||d.deleting)return;d.assets=(d.assets||[]).filter(item=>item.path!==asset.path);await saveSnapshot();await renderMediaShelf();status('Unused staged image removed.');};actions.append(remove);}
 if(result.state==='missing'&&/^assets\/uploads\/[a-f0-9-]+\.(?:png|jpe?g|webp|gif)$/i.test(path.slice(1))){const restore=document.createElement('button');restore.type='button';restore.className='media-repair';restore.textContent=tr('Restore image file');restore.setAttribute('aria-label',tr('Restore image file')+' '+filename);restore.disabled=!!(busy||d?.directAttempt||d?.pr||d?.deleting);const picker=document.createElement('input');picker.type='file';picker.accept='image/png,image/jpeg,image/webp,image/gif';picker.hidden=true;picker.addEventListener('change',()=>{const file=picker.files?.[0];picker.value='';if(file)void stageImage(file,path.slice(1)).catch(error=>status(error.message,true));});restore.onclick=()=>picker.click();actions.append(restore,picker);}
 if(result.state==='error'){const retry=document.createElement('button');retry.type='button';retry.textContent=tr('Retry check');retry.onclick=()=>void renderMediaShelf();actions.append(retry);}
 info.append(name);if(asset)info.append(size);info.append(state,altLabel,actions);card.append(thumb,info);return card;
}
async function renderMediaShelf(openIfStaged=false){
 const panel=$('media-library'),list=$('media-assets');
 if(!d){mediaRenderId++;panel.hidden=true;list.replaceChildren();return;}
 const owner=d,id=++mediaRenderId,staged=[...(d.assets||[])],refs=referencedPreviewImages(editor.value),used=new Set(refs),paths=[...new Set([...staged.map(asset=>'/'+asset.path),...refs])];
 panel.hidden=!paths.length;
 $('media-summary-count').textContent=[staged.length?numberForLocale(staged.length)+' '+tr('staged'):'',refs.length?numberForLocale(refs.length)+' '+tr('referenced'):''].filter(Boolean).join(' · ');
 $('media-note').textContent=staged.length?tr('Staged images are saved in this browser. They are not in the repository until the article publish succeeds. Use the download buttons to keep local copies.'):tr('Checking repository');
 if(openIfStaged)panel.open=staged.length>0;
 list.replaceChildren();
 const results=await Promise.all(paths.map(async path=>{const asset=staged.find(x=>'/'+x.path===path);if(asset)return {path,asset,state:'staged',data:assetDataUrl(path,asset.base64)};return {path,...await loadPreviewImage(path)};}));
 if(id!==mediaRenderId||d!==owner)return;
 const missing=results.filter(x=>x.state==='missing'&&used.has(x.path)).length,failed=results.some(x=>x.state==='error');
 if(missing)panel.open=true;
 $('media-summary-count').textContent=[staged.length?numberForLocale(staged.length)+' '+tr('staged'):'',refs.length?numberForLocale(refs.length)+' '+tr('referenced'):'',missing?numberForLocale(missing)+' '+tr('missing'):''].filter(Boolean).join(' · ');
 $('media-note').textContent=missing?tr('Some image paths point to files missing from GitHub. Choose the original file below to restore it while keeping its existing article URL.'):failed?tr('Images referenced by this article could not be loaded. Check the connection and retry.'):staged.length?tr('Staged images are saved in this browser. They are not in the repository until the article publish succeeds. Use the download buttons to keep local copies.'):tr('All referenced images are available.');
 list.replaceChildren(...results.map(result=>renderMediaCard(result.path,result,used.has(result.path))));
}
function sidebarDay(path,record){
 if(!isArticlePath(path))return '';
 const source=d?.path===path?d.source:record.source;
 if(source){try{return releaseDay(meta(source).date);}catch{}}
 return (titles[path]?.sha===record.sha?titles[path].date:null)||path.slice(7,17);
}

let dashboardFilter='all';
function documentRows(){
 const live=new Map(items.map(x=>[x.path,x])),map=new Map(live);
 for(const [path,l] of local)if(allowed(path))map.set(path,{...map.get(path),...l});
 if(d&&allowed(d.path))map.set(d.path,{...map.get(d.path),...d});
 const rows=[];
 for(const [path,x] of map){
  if(!matchesLocale(path,x))continue;
  const published=live.get(path),post=isArticlePath(path),pending=!!(x.pr||x.attempt||x.directAttempt||x.deleting),draft=local.has(path)||d?.path===path&&version!==stored;
  let title=(published?.sha&&titles[path]?.sha===published.sha?titles[path].title:null)||(!post?LABELS[path]:null)||path.split('/').pop().replace(/^\d{4}-\d{2}-\d{2}-(?:(en|fa)-)?/,'').replace(/\.[^.]+$/,'').replace(/-/g,' ');
  const source=d?.path===path?d.source:x.source;
  let actualDate='';
  if(source){try{const m=meta(source);title=m.title||title;actualDate=releaseDay(m.date);}catch{}}
  else if(published?.sha&&titles[path]?.sha===published.sha)actualDate=titles[path].date||'';
  const day=post?actualDate||path.slice(7,17):'';
  rows.push({path,title,day,actualDate,post,published:!!published,draft,pending,deleting:!!x.deleting,pr:!!x.pr});
 }
 return rows.sort((a,b)=>b.day.localeCompare(a.day)||b.path.localeCompare(a.path));
}
function rowStatus(row){
 return row.deleting?'Deletion pending':row.pr?'PR submitted':row.pending?'Pending operation':row.draft?(row.published?'Unpublished changes':'New draft'):row.post?'Published post':'Page';
}
function renderDashboard(rows=documentRows()){
 if($('empty').hidden)return;
 const posts=rows.filter(x=>x.post);
 $('dashboard-edition').textContent=tr(locale==='fa'?'Persian edition':'English edition');
 $('dash-published').textContent=posts.filter(x=>x.published).length;
 $('dash-drafts').textContent=posts.filter(x=>x.draft).length;
 $('dash-pending').textContent=posts.filter(x=>x.pending).length;
 for(const el of document.querySelectorAll('[data-dashboard-filter]'))el.setAttribute('aria-pressed',String(el.dataset.dashboardFilter===dashboardFilter));
 const shown=posts.filter(x=>dashboardFilter==='all'||dashboardFilter==='published'&&x.published||dashboardFilter==='drafts'&&x.draft);
 const container=$('dashboard-posts');container.replaceChildren();$('dashboard-no-posts').hidden=shown.length>0;
 for(const row of shown){
  const item=document.createElement('div');item.className='dashboard-row';item.dataset.path=row.path;
  const title=document.createElement('button');title.type='button';title.className='dash-title';title.dir='auto';title.textContent=row.title;title.onclick=()=>open(row.path);
  const date=document.createElement('time');date.dir='ltr';date.textContent=row.actualDate||'—';if(row.actualDate)date.dateTime=row.actualDate;
  const state=document.createElement('span');state.className='dash-state';state.dataset.state=row.pending?'pending':row.draft?'draft':'published';state.textContent=tr(rowStatus(row));
  const edit=document.createElement('button');edit.type='button';edit.className='dash-edit';edit.textContent=tr('Edit date');edit.onclick=async()=>{if(busy)return;await open(row.path);if(d?.path===row.path&&!$('post-date').disabled)$('post-date').focus();};
  item.append(title,date,state,edit);container.append(item);
 }
}
function renderList(){
 const q=$('search').value.toLowerCase(),rows=documentRows(),node=$('documents');node.replaceChildren();
 for(const group of ['Posts','Pages']){
  const label=document.createElement('span');label.className='nav-label';label.textContent=tr(group);node.append(label);
  for(const row of rows){
   const {path,title,actualDate}=row;if((row.post?'Posts':'Pages')!==group||!(path+' '+title).toLowerCase().includes(q))continue;
   const button=document.createElement('button');button.className='doc'+(d?.path===path?' active':'');button.dataset.path=path;
   const name=document.createElement('span');name.dir='auto';name.textContent=title;
   const sub=document.createElement('small');sub.textContent=tr(rowStatus(row));
   if(actualDate){const time=document.createElement('time');time.dateTime=actualDate;time.textContent=actualDate;time.dir='ltr';sub.append(' · ',time);}
   button.append(name,sub);button.onclick=()=>open(path);node.append(button);
  }
 }
 if(!d)$('dashboard-home').setAttribute('aria-current','page');else $('dashboard-home').removeAttribute('aria-current');
 renderDashboard(rows);
}
function showDashboard(message=''){
 d=null;version=stored=0;editor.value='';visual.load('','en',true);setFocusMode(false);setEditorView('write');renderMediaShelf();
 $('editor-pane').hidden=true;$('empty').hidden=false;status(message);renderList();
}
$('dashboard-home').onclick=async()=>{if(busy)return;lock(true);try{if(d&&version!==stored)await saveSnapshot();showDashboard();}catch(e){status(e.message,true);}finally{lock(false);}};
$('dashboard-new').onclick=()=>{if(!busy)$('new').click();};
$('dashboard-import').onclick=()=>{if(!busy)$('import-new').click();};
for(const el of document.querySelectorAll('[data-dashboard-filter]'))el.onclick=()=>{dashboardFilter=el.dataset.dashboardFilter;renderDashboard();};
function showDraft(){$('draft-conflict').hidden=true;const m=meta(d.source),parts=splitSource(d.source);$('empty').hidden=true;$('editor-pane').hidden=false;$('title').value=m.title;$('description').value=m.description;$('excerpt').value=m.excerpt;$('cover-image').value=m.image||'';$('post-date-bar').hidden=$('post-date-field').hidden=!isArticlePath(d.path);$('post-date').max=utcToday();$('post-date').value=releaseDay(m.date)|| (isArticlePath(d.path)?releaseDay(m.date):'');$('title').dir='auto';$('kind').textContent=(m.lang==='fa'?'FA · Persian':'EN · English')+' / '+(d.path.endsWith('.html')?'HTML':'MARKDOWN');$('route').textContent=m.permalink;$('live').href=SITE+m.permalink;$('live').hidden=!d.baseSha;editor.value=parts.body;editor.dir=m.lang==='fa'?'rtl':'ltr';visual.load(editor.value,m.lang,d.path.endsWith('.html'));$('metrics').textContent=numberForLocale(editor.value.length)+' '+tr('characters');$('local-status').textContent=tr(local.has(d.path)?'Saved locally':'No local changes');$('pending').hidden=!d.pr;$('submit').textContent=tr(d.directAttempt||d.deleting?(d.deleting?'Retry deletion':'Retry publish'):'Publish');$('delete-post').textContent=tr(d.deleting&&!d.directAttempt?'Cancel deletion':'Delete post');$('commit-result').hidden=true;if(d.pr)$('pr').href='https://github.com/'+OWNER+'/mshojaei77.github.io/pull/'+d.pr.number;renderMediaShelf(true);setEditorMode(bookChapterPath(d.path)?'source':'visual');setEditorView('write');version=stored=0;lock(false);renderList();}
async function unchangedDraft(draft){
 if(!draft.baseSha||!globalThis.crypto?.subtle)return false;
 try{const body=new TextEncoder().encode(draft.source),header=new TextEncoder().encode('blob '+body.length+'\0'),blob=new Uint8Array(header.length+body.length);blob.set(header);blob.set(body,header.length);const hash=await crypto.subtle.digest('SHA-1',blob);return Array.from(new Uint8Array(hash),b=>b.toString(16).padStart(2,'0')).join('')===draft.baseSha;}catch{return false;}
}
function showConflict(remote){
 const panel=$('draft-conflict');panel.hidden=false;
 $('conflict-latest').onclick=()=>{$('discard').click();};
 $('conflict-download').onclick=()=>{const url=URL.createObjectURL(new Blob([remote.source],{type:'text/plain;charset=utf-8'}));const a=document.createElement('a');a.href=url;a.download='published-'+d.path.split('/').pop();a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
 $('conflict-keep').onclick=()=>{panel.hidden=true;};
}
async function open(path){if(busy||!allowed(path)||!matchesLocale(path,local.get(path)))return;lock(true);try{if(d&&version!==stored)await saveSnapshot();const cached=local.get(path);let remote=null,offline=false;if(cached&&cached.baseSha===null&&!cached.attempt&&!cached.pr&&!cached.directAttempt){d=structuredClone(cached);showDraft();status('Local draft. Nothing published.');return;}try{remote=await api.read(path);if(remote&&meta(remote.source).lang!==locale)throw Error('Document language does not match the selected edition.');if(remote){const item=items.find(x=>x.path===path);if(item)item.sha=remote.sha;recordTitle(path,remote.sha,remote.source);persistTitles();}}catch(e){if(!cached)throw e;offline=true;}if(cached&&remote&&!cached.pr&&!cached.deleting&&!cached.attempt&&!cached.directAttempt&&!cached.assets?.length&&(remote.source===cached.source||await unchangedDraft(cached))){await drafts.remove(path);local.delete(path);}const retained=local.get(path);if(retained&&!matchesLocale(path,retained))throw Error('Local draft language does not match the selected edition.');if(retained?.pr&&!retained.deleting&&remote?.source===retained.source){await drafts.remove(path);local.delete(path);}else if(retained&&(retained.pr||retained.attempt)){try{const result=await api.resolveLegacy(retained);if(result==='deleted'){await drafts.remove(path);local.delete(path);items=await api.list();renderList();return;}await drafts.put(retained);local.set(path,retained);}catch(e){if(!retained.pr)throw e;}}if(local.has(path)){d=structuredClone(local.get(path));showDraft();status(offline?'Offline: recovered local draft.':remote&&remote.sha!==d.baseSha?'Main changed. Download and reconcile before submission.':'Recovered local draft.',!!(remote&&remote.sha!==d.baseSha));if(remote&&remote.sha!==d.baseSha&&!d.pr&&!d.attempt&&!d.directAttempt&&!d.deleting)showConflict(remote);}else{if(!remote)throw Error('Article no longer exists on main.');d={path,source:remote.source,baseSha:remote.sha,assets:[],attempt:null,pr:null};showDraft();status('Loaded from GitHub. No changes.');}}catch(e){status(e.message,true);if(!d)alert(e.message);}finally{lock(false);}}
$('search').oninput=renderList;

let signingIn=false;
const loginButton=$('login-form').querySelector('button[type=submit]');
function loginMessage(message,error=false){$('login-error').textContent=message;$('login-error').classList.toggle('is-error',error);}
async function restoreMovedDrafts(records){
 const occupied=new Set(records.map(x=>x.path)), active=[];
 recoveryDrafts=[];
 for(const record of records){
  if(allowed(record.path)){active.push(record);continue;}
  let target=null,source=record.source;
  try{
   const m=meta(source),article=/^\/(fa\/)?writing\/([a-z0-9]+(?:-[a-z0-9]+)*)\/$/.exec(m.permalink);
   if(record.path.startsWith('_posts/')&&article)target=(article[1]||'')+'writing/'+article[2]+'.md';
   const chapter=/^(fa\/)?book\/chapters\/\d+-([a-z0-9-]+)\.md$/.exec(record.path);
   if(chapter)target=(chapter[1]||'')+'book/'+chapter[2]+'.md';
   const pages={'pages/about.md':'about.md','pages/roadmap.md':'roadmap.md','pages/privacy.md':'privacy.md','fa/about/index.md':'fa/about.md','fa/roadmap/index.md':'fa/roadmap.md','fa/privacy/index.md':'fa/privacy.md','fa/book/index.html':'fa/book/index.md'};
   target=target||pages[record.path];
   if(target&&bookChapterPath(target)&&m.permalink.endsWith('.html'))source=setScalar(source,'permalink',m.permalink.slice(0,-5)+'/');
   if(target&&isArticlePath(target)&&record.baseSha===null){
    const day=releaseDay(m.date);if(day)source=setScalar(source,'date',publicationDate(day));
   }
   if(target&&isArticlePath(target)&&!/^published_article: true\s*$/m.test(source)){
    source=source.replace(/\r?\n---(?:\r?\n|$)/,match=>'\npublished_article: true'+match);
   }
   if(!target||!allowed(target)||occupied.has(target)||record.pr||record.attempt||record.directAttempt||record.deleting)throw Error('Recovery required');
   const moved={...record,path:target,source};
   await drafts.put(moved);
   await drafts.remove(record.path);
   occupied.add(target);active.push(moved);
  }catch{recoveryDrafts.push(record);}
 }
 $('recover-old-drafts').hidden=!recoveryDrafts.length;
 return active;
}
$('recover-old-drafts').onclick=()=>{
 const blob=new Blob([JSON.stringify(recoveryDrafts,null,2)],{type:'application/json'});
 const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='studio-local-drafts.json';a.click();URL.revokeObjectURL(url);
};
async function signIn(token){
 if(signingIn||api)return;
 signingIn=true;loginButton.disabled=true;$('token').disabled=true;
 loginMessage(locale==='fa'?'در حال بررسی حساب مالک…':'Checking owner identity…');
 const candidate=new GitHub(token);
 try{
  await candidate.authenticate();await acquireTab();
  const result=await Promise.all([candidate.list(),drafts.all()]);
  api=candidate;items=result[0];local=new Map((await restoreMovedDrafts(result[1])).map(x=>[x.path,x]));
  $('token').value='';$('login').hidden=true;$('workspace').hidden=false;$('logout').hidden=false;$('identity').textContent=OWNER;
  showDashboard();void hydrateTitles();
 }catch(e){
  candidate.clear();releaseTab?.();releaseTab=null;
  if(e.status===401||/Access denied:|does not have confirmed write access/.test(e.message))$('token').value='';
  loginMessage(e.message,true);
 }finally{signingIn=false;loginButton.disabled=false;$('token').disabled=false;}
}
$('login-form').onsubmit=e=>{e.preventDefault();void signIn($('token').value.trim());};
$('logout').onclick=async()=>{if(busy)return;try{if(d&&version!==stored)await saveSnapshot();}catch{if(!confirm('Local save failed. Sign out anyway? Download first if needed.'))return;}titleEpoch++;api?.clear();releaseTab?.();location.reload();};
editor.addEventListener('input',()=>{if(!d||busy||d.pr||d.deleting||d.directAttempt)return;const p=splitSource(d.source);d.source=p.header+bodyWithLineEndings(editor.value,p.body);changed();});
for(const k of ['title','description','excerpt'])$(k).addEventListener('input',()=>{if(!d||busy||d.pr||d.deleting||d.directAttempt)return;const p=splitSource(d.source);d.source=setScalar(p.header,k,$(k).value)+p.body;if(k==='title')renderList();changed();});
$('cover-image').addEventListener('input',()=>{if(!d||busy||d.pr||d.deleting||d.directAttempt)return;const p=splitSource(d.source);d.source=setScalar(p.header,'image',$('cover-image').value)+p.body;changed();});
$('local-save').onclick=()=>saveSnapshot().then(()=>status('Draft saved on this device.')).catch(()=>status('Local storage failed. Download the source before closing.',true));
window.addEventListener('beforeunload',e=>{if(d&&version!==stored){e.preventDefault();e.returnValue='';}});

const showStandardDraft=showDraft;
showDraft=function(){
 showStandardDraft();
 const chapter=bookChapterPath(d.path), m=meta(d.source);
 $('book-tools').hidden=!chapter;if(chapter)refreshBookHeadings();
 $('book-settings').hidden=!chapter;
 $('delete-post').hidden=chapter||d.path==='book/index.md'||d.path==='fa/book/index.md';
 if(chapter){
  $('book-order').value=m.book_order||m.chapter_number;$('book-order').disabled=true;$('book-notes').value=d.editorialNotes||'';
  $('book-status').value=m.book_status||(d.baseSha?'published':'draft');
  $('book-status').disabled=!!d.baseSha;
 }
};
$('title').addEventListener('input',()=>{
 if(!d||!bookChapterPath(d.path)||busy||d.pr||d.directAttempt)return;
 const p=splitSource(d.source), n=meta(d.source).chapter_number;
 const heading=n==='0'?'# '+$('title').value:'# Chapter '+n+': '+$('title').value;
 const body=editor.value.replace(/^# [^\r\n]+/,heading);
 if(body!==editor.value){
  d.source=p.header+bodyWithLineEndings(body,p.body);
  editor.value=body;visual.load(body,'en',false);changed(false);
 }
});
for(const [id,key] of [['book-order','book_order'],['book-status','book_status']]){
 $(id).addEventListener('change',()=>{
  if(!d||!bookChapterPath(d.path)||busy||d.pr||d.directAttempt)return;
  const p=splitSource(d.source), value=$(id).value;
  if(key==='book_order'&&(!/^\d+$/.test(value)||!Number.isSafeInteger(Number(value))))return;
  d.source=setScalar(p.header,key,value)+p.body;
  changed(false);
 });
}
let plannedBookChoices=[];
$('new-book-chapter').onclick=async()=>{
 if(busy||!api)return;
 lock(true);
 try{
  const raw=await api.read('_data/books.json');
  if(!raw)throw Error('Book manifest is unavailable.');
  const books=JSON.parse(raw.source), select=$('new-book-number');
  plannedBookChoices=[];select.replaceChildren();
  for(const [id,book] of Object.entries(books)){
   for(const chapter of book.chapters.filter(c=>c.status==='planned')){
    if(local.has('book/'+chapter.canonical_slug+'.md'))continue;
    plannedBookChoices.push({id,book,chapter});
    const option=document.createElement('option');
    option.value=String(plannedBookChoices.length-1);
    option.textContent=book.title+' · '+chapter.number+' · '+chapter.title;
    select.append(option);
   }
  }
  if(!plannedBookChoices.length)throw Error('No planned chapters are available.');
  $('book-error').textContent='';
  $('new-book-title').value=plannedBookChoices[0].chapter.title;
  $('new-book-description').value='';
  $('new-book-dialog').showModal();
 }catch(error){status(error.message,true);}
 finally{lock(false);}
};
$('new-book-number').onchange=()=>{
 const choice=plannedBookChoices[Number($('new-book-number').value)];
 if(choice)$('new-book-title').value=choice.chapter.title;
};
$('cancel-book').onclick=()=>$('new-book-dialog').close();
$('new-book-form').onsubmit=async event=>{
 event.preventDefault();
 try{
  const choice=plannedBookChoices[Number($('new-book-number').value)];
  if(!choice)throw Error('Choose a planned chapter.');
  const n=createBookChapter(choice.id,choice.book,choice.chapter,$('new-book-title').value,$('new-book-description').value);
  if(items.some(x=>x.path===n.path)||local.has(n.path))throw Error('This chapter already has a draft or published source.');
  if(d&&version!==stored)await saveSnapshot();
  await drafts.put(n);local.set(n.path,n);d=n;
  $('new-book-dialog').close();applyLocale('en');$('search').value='';showDraft();
  status('Local book draft created. Select Published in book settings when ready.');
 }catch(error){$('book-error').textContent=error.message;}
};
document.addEventListener('visibilitychange',()=>{if(document.hidden&&d&&version!==stored)saveSnapshot().catch(()=>{});});
$('direction').onclick=()=>{editor.dir=editor.dir==='rtl'?'ltr':'rtl';$('visual-editor').dir=editor.dir;};
function insert(s){if(!d||busy||d.pr||d.deleting||d.directAttempt)return;if(editorMode==='visual'&&visual.insert(s))return;const a=editor.selectionStart,b=editor.selectionEnd;editor.setRangeText(s,a,b,'end');editor.dispatchEvent(new Event('input'));editor.focus();}
function insertBlock(s){const a=editor.selectionStart,b=editor.selectionEnd,before=editor.value.slice(0,a),after=editor.value.slice(b),prefix=!before?'':before.endsWith('\n\n')?'':before.endsWith('\n')?'\n':'\n\n',suffix=!after?'':after.startsWith('\n\n')?'':after.startsWith('\n')?'\n':'\n\n';insert(prefix+s+suffix);}
async function imageDimensions(file){try{const bitmap=await createImageBitmap(file);const size={width:bitmap.width,height:bitmap.height};bitmap.close();return size;}catch{return null;}}
for(const b of document.querySelectorAll('[data-format]'))b.onclick=()=>{if(editorMode==='visual'){visual.format(b.dataset.format);return;}const s=editor.value.slice(editor.selectionStart,editor.selectionEnd);const html=d?.path.endsWith('.html');const f=b.dataset.format;const md={heading:'## '+(s||'Heading'),bold:'**'+(s||'text')+'**',italic:'*'+(s||'text')+'*',link:'['+(s||'link')+'](https://example.com)',code:'\n'+String.fromCharCode(96).repeat(3)+'\n'+(s||'code')+'\n'+String.fromCharCode(96).repeat(3)+'\n',list:'- '+(s||'Item'),table:'\n| Column 1 | Column 2 |\n| --- | --- |\n| Value | Value |\n'};const esc=x=>x.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');const h={heading:'<h2>'+esc(s||'Heading')+'</h2>',bold:'<strong>'+esc(s||'text')+'</strong>',italic:'<em>'+esc(s||'text')+'</em>',link:'<a href="https://example.com">'+esc(s||'link')+'</a>',code:'<pre><code>'+esc(s||'code')+'</code></pre>',list:'<ul><li>'+esc(s||'Item')+'</li></ul>',table:'<table><tr><th>Column</th></tr><tr><td>Value</td></tr></table>'};insert((html?h:md)[f]);};
async function stageImage(file,targetPath=null){
 if(!file||!d||busy||d.pr||d.deleting||d.directAttempt)return;
 if(file.size>IMAGE_LIMIT||!['image/png','image/jpeg','image/webp','image/gif',...(bookChapterPath(d.path)?['image/svg+xml']:[])].includes(file.type))throw Error('Choose PNG, JPEG, WebP or GIF under 2 MB.');
 const ext={'image/png':'png','image/jpeg':'jpg','image/webp':'webp','image/gif':'gif','image/svg+xml':'svg'}[file.type];
 const slug=d.path.match(/book\/([a-z0-9-]+)\.md$/)?.[1]||'introduction';
 const path=targetPath||(bookChapterPath(d.path)?'assets/img/books/llm-engineering/'+slug+'/':'assets/uploads/')+crypto.randomUUID()+'.'+ext;
 if(targetPath){if(!/^assets\/uploads\/[a-f0-9-]+\.(?:png|jpe?g|webp|gif)$/i.test(targetPath))throw Error('This image path cannot be restored from the Studio.');const pathExt=targetPath.split('.').pop().toLowerCase();if(!(pathExt===ext||(file.type==='image/jpeg'&&pathExt==='jpeg')))throw Error('Choose an image with the same file type as the missing upload.');}
 const current=d,data=new Uint8Array(await file.arrayBuffer());if(d!==current||busy)return;
 if(file.type==='image/svg+xml'){
  const svg=new TextDecoder().decode(data),doc=new DOMParser().parseFromString(svg,'image/svg+xml');
  const permitted=new Set(['svg','g','path','rect','circle','ellipse','line','polyline','polygon','text','tspan','title','desc','defs','linearGradient','radialGradient','stop','clipPath','marker','use']);
  if(/<!DOCTYPE|<!ENTITY/i.test(svg)||doc.querySelector('parsererror')||doc.documentElement.localName!=='svg'||
    [...doc.querySelectorAll('*')].some(el=>!permitted.has(el.localName)||[...el.attributes].some(a=>
      /^on/i.test(a.localName)||(/^(href|src)$/i.test(a.localName)&&!a.value.startsWith('#'))||
      /(?:javascript:|data:|https?:|url\s*\(\s*[^#])/i.test(a.value)&&a.name!=='xmlns'&&a.name!=='xmlns:xlink')))
    throw Error('SVG contains unsupported or active content. Export a plain SVG.');

 }
 const dimensions=file.type==='image/svg+xml'?null:await imageDimensions(file),sha=await blobSha(data);if(d!==current||busy)return;
 const asset={path,sha,base64:to64(data)};d.assets=d.assets||[];const existing=d.assets.findIndex(item=>item.path===path);if(existing<0)d.assets.push(asset);else d.assets[existing]=asset;
 if(!targetPath&&bookChapterPath(d.path)){
  insertBlock('!['+(locale==='fa'?'توضیح تصویر':'Image description')+'](/'+path+')');
 }else if(!targetPath){const size=dimensions?' width="'+dimensions.width+'" height="'+dimensions.height+'"':'',alt=meta(current.source).lang==='fa'?'توضیح تصویر':'Image description';insertBlock('<figure class="article-image">\n<img src="/'+path+'" alt="'+alt+'"'+size+' loading="lazy" decoding="async">\n</figure>');}
 await renderMediaShelf(true);await saveSnapshot();status(targetPath?'Image file restored locally. Publish the article to add it to the repository.':'Image staged locally. Review the alt text before publishing.');
}
$('media').onchange=async e=>{const files=[...(e.target.files||[])];e.target.value='';await stageImageBatch(files);};
async function stageImageBatch(files){let lastError=null;for(const file of files){try{await stageImage(file);}catch(error){lastError=error;}}if(lastError)status(lastError.message,true);}
const editingArea=$('editing-area');
editingArea.addEventListener('dragenter',event=>{if(event.dataTransfer?.types.includes('Files')){event.preventDefault();editingArea.classList.add('is-drop-target');}});
editingArea.addEventListener('dragover',event=>{if(event.dataTransfer?.types.includes('Files')){event.preventDefault();event.dataTransfer.dropEffect='copy';editingArea.classList.add('is-drop-target');}});
editingArea.addEventListener('dragleave',event=>{if(!editingArea.contains(event.relatedTarget))editingArea.classList.remove('is-drop-target');});
editingArea.addEventListener('drop',event=>{if(!event.dataTransfer?.files.length)return;event.preventDefault();editingArea.classList.remove('is-drop-target');void stageImageBatch([...event.dataTransfer.files].filter(file=>file.type.startsWith('image/')));});
editor.addEventListener('paste',event=>{const files=[...(event.clipboardData?.files||[])].filter(file=>file.type.startsWith('image/'));if(!files.length)return;event.preventDefault();void stageImageBatch(files);});
editor.addEventListener('keydown',event=>{if(!(event.ctrlKey||event.metaKey)||event.altKey)return;const format={b:'bold',i:'italic',k:'link'}[event.key.toLowerCase()];if(!format)return;event.preventDefault();document.querySelector('[data-format="'+format+'"]')?.click();});
function referencedPreviewImages(source){const paths=new Set();for(const match of source.matchAll(/\/assets\/(?:uploads\/[a-f0-9-]+|img\/articles\/[A-Za-z0-9._-]+|img\/books\/[a-z0-9-]+\/(?:[a-z0-9-]+\/)?[A-Za-z0-9._-]+)\.(?:png|jpe?g|webp|gif|svg)/gi)){const path=match[0];if(previewImagePath.test(path))paths.add(path);}return [...paths].slice(0,12);}
function assetDataUrl(path,content){const ext=/\.([^.]+)$/.exec(path)?.[1]?.toLowerCase(),mime={png:'image/png',jpg:'image/jpeg',jpeg:'image/jpeg',webp:'image/webp',gif:'image/gif',svg:'image/svg+xml'}[ext];return mime&&typeof content==='string'?'data:'+mime+';base64,'+content.replace(/\s/g,''):null;}
function rememberPreviewImage(path,data){if(!data)return;if(previewImageCache.has(path))previewImageCache.delete(path);while(previewImageCache.size>=8)previewImageCache.delete(previewImageCache.keys().next().value);previewImageCache.set(path,data);}
async function loadPreviewImage(path){
 const staged=d?.assets?.find(asset=>'/'+asset.path===path);if(staged)return {state:'staged',data:assetDataUrl(path,staged.base64)};
 if(previewImageCache.has(path))return {state:'remote',data:previewImageCache.get(path)};
 if(!api)return {state:'error',data:null};
 try{
  const file=await api.call(ROOT+'/contents/'+path.slice(1).split('/').map(encodeURIComponent).join('/')+'?ref=main',{missing:true});
  if(!file)return {state:'missing',data:null};
  if(file.type!=='file'||!file.sha)return {state:'unavailable',data:null};
  const limit=path.startsWith('/assets/uploads/')?IMAGE_LIMIT:950000;if(file.size>limit)return {state:'too-large',data:null};
  let content=file.encoding==='base64'?file.content:null;
  if(!content){const blob=await api.call(ROOT+'/git/blobs/'+file.sha);if(blob.size>limit)return {state:'too-large',data:null};if(blob.encoding!=='base64')return {state:'unavailable',data:null};content=blob.content;}
  const data=assetDataUrl(path,content);if(!data)return {state:'unavailable',data:null};
  rememberPreviewImage(path,data);return {state:'remote',data};
 }catch{return {state:'error',data:null};}
}
async function previewImage(path){return (await loadPreviewImage(path)).data;}
async function previewImagesFor(source){
 const paths=referencedPreviewImages(source), aliases=[];
 if(d&&bookChapterPath(d.path)){
  const base=new URL(meta(d.source).permalink,SITE);
  for(const match of source.matchAll(/!\[[^\]]*\]\(([^)\s]+)/g)){
   const raw=match[1];let url;try{url=new URL(raw,base);}catch{continue;}
   if(url.origin!==SITE||!previewImagePath.test(url.pathname))continue;
   paths.push(url.pathname);if(raw!==url.pathname)aliases.push([raw,url.pathname]);
  }
 }
 const results=await Promise.all([...new Set(paths)].slice(0,40).map(async path=>({path,data:await previewImage(path)})));
 for(const [raw,path] of aliases){const item=results.find(x=>x.path===path);if(item?.data)results.push({path:raw,data:item.data});}
 return results.filter(x=>x.data);
}
let previewKatexCss;
async function previewDocument(html,dir,theme){
 if(!previewKatexCss)previewKatexCss=fetch('/assets/vendor/katex/katex.min.css').then(r=>r.text()).catch(()=>'');
 const katexCss=await previewKatexCss;
 return '<!doctype html><html dir="'+dir+'" data-theme="'+theme+'"><head><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src \'none\'; style-src \'unsafe-inline\'; img-src data:; form-action \'none\'; base-uri \'none\'"><style>'+
  ':root{color-scheme:light;--paper:#fff;--ink:#17212e;--muted:#65717f;--line:#dce1e7;--accent:#17694f}'+
  ':root[data-theme=dark]{color-scheme:dark;--paper:#19212a;--ink:#e6edf3;--muted:#a1adba;--line:#303a45;--accent:#76d5ae}'+
  katexCss+'body{max-width:780px;min-height:100%;margin:0 auto;padding:clamp(20px,4vw,44px);background:var(--paper);color:var(--ink);font:16px/1.9 system-ui,sans-serif;overflow-wrap:anywhere}p{margin:0 0 1.1em}h1,h2,h3,h4{line-height:1.35;margin:1.45em 0 .55em}svg,img{max-width:100%;height:auto}figure{margin:22px 0}figure.article-image img{display:block;width:auto;max-height:78vh;margin-inline:auto;border:1px solid var(--line);border-radius:8px;background:var(--paper)}figcaption{margin-top:8px;text-align:center;color:var(--muted);font-size:.88em}.image-unavailable{display:grid;place-items:center;min-height:110px;margin:16px 0;padding:20px;border:1px dashed var(--line);border-radius:8px;background:color-mix(in srgb,var(--paper) 88%,var(--line));color:var(--muted);font-size:13px;text-align:center}pre{direction:ltr;overflow:auto;background:var(--paper);padding:12px;border:1px solid var(--line);border-radius:6px}code{font-family:monospace}table{border-collapse:collapse;width:100%}td,th{border:1px solid var(--line);padding:7px}.table{overflow:auto}blockquote{border-inline-start:3px solid var(--accent);padding-inline-start:10px}.placeholder,.link{color:var(--accent)}a{pointer-events:none;color:var(--accent)}</style></head><body>'+html+'</body></html>';
}
function renderPreview(){
 if(!d)return;
 if(!worker){
  worker=new Worker('/admin/preview-worker.js?v=4');
  worker.onmessage=async e=>{
   if(e.data.id!==previewId||$('preview').hidden)return;
   if(e.data.error){status(e.data.error,true);return;}
   const dir=editor.dir==='rtl'?'rtl':'ltr',theme=document.documentElement.dataset.theme==='dark'?'dark':'light';
   let html=e.data.html;
   if(d&&bookChapterPath(d.path)){
    const template=document.createElement('template');template.innerHTML='<div>'+html+'</div>';const root=template.content.firstElementChild;
    await window.BookVisuals.render(root);
    if(window.renderMathInElement)window.renderMathInElement(root,{throwOnError:false,trust:false,output:'mathml',delimiters:[{left:'$$',right:'$$',display:true},{left:'\\(',right:'\\)',display:false},{left:'$',right:'$',display:false}]});
    if(e.data.id!==previewId||$('preview').hidden)return;
    html=root.innerHTML;
   }
   const doc=await previewDocument(html,dir,theme);if(e.data.id!==previewId||$('preview').hidden)return;$('preview').srcdoc=doc;$('preview-refresh').textContent=tr('Refresh preview');
  };
  worker.onerror=()=>status('Local preview failed. Source is unchanged.',true);
 }
 const id=++previewId,source=editor.value;
 void previewImagesFor(source).then(images=>{
  if(id!==previewId||!d||$('preview').hidden)return;
  worker.postMessage({id,source,html:d.path.endsWith('.html'),images});
 }).catch(()=>status('Local preview failed. Source is unchanged.',true));
}
for(const button of document.querySelectorAll('[data-editor-view]'))button.onclick=()=>setEditorView(button.dataset.editorView);
$('preview-refresh').onclick=renderPreview;
$('download').onclick=()=>{if(!d)return;const u=URL.createObjectURL(new Blob([d.source],{type:'text/plain;charset=utf-8'}));const a=document.createElement('a');a.href=u;a.download=d.path.split('/').pop();a.click();setTimeout(()=>URL.revokeObjectURL(u),1000);};
$('discard').onclick=async()=>{if(!d||busy||d.pr||d.deleting&&!d.directAttempt)return;if(d.attempt){status('A submission may exist on GitHub. Retry it or inspect branch '+d.attempt.branch+' before discarding.',true);return;}if(d.directAttempt&&!confirm('An earlier operation may have reached GitHub. Discard only the local copy and reload the current repository state? Download your draft first if you need it.'))return;if(!confirm('Discard this local draft? The live site will not change.'))return;clearTimeout(timer);const path=d.path;try{await saving.catch(()=>{});await drafts.remove(path);local.delete(path);d=null;version=stored=0;$('editor-pane').hidden=true;$('empty').hidden=false;items=await api.list();showDashboard();if(items.some(x=>x.path===path))await open(path);}catch(e){status(e.message,true);}};
$('post-date').addEventListener('change',()=>{
 if(!d||busy||d.pr||d.deleting||d.directAttempt||!isArticlePath(d.path))return;
 const field=$('post-date'),old=meta(d.source).date;
 try{
  const next=publicationDate(field.value);if(field.value===releaseDay(old))return;
  const p=splitSource(d.source);d.source=setScalar(p.header,'date',next)+p.body;
  changed();renderList();status('Saving publication date…');
  const current=d,revision=version;
  void saveSnapshot().then(()=>{if(d===current&&version===revision&&!busy)status('Date saved locally. Publish to update the blog.');},()=>{if(d===current&&!busy)status('Publication date could not be saved locally. Download the draft.',true);});
 }catch(e){field.value=releaseDay(old)||releaseDay(m.date);status(e.message,true);}
});
function newDialog(data=null){imported=data;$('new-form').reset();$('new-date').max=utcToday();$('new-date').value=utcToday();$('new-lang').value=locale;$('new-error').textContent='';$('new-heading').textContent=tr(data?'Import article':'New article');$('import-info').hidden=!data;$('import-info').textContent=data?'Imported '+data.name+' · '+data.extension.toUpperCase()+' · review title, language and URL.':'';if(data){$('new-title').value=data.title;$('new-description').value=data.description;$('new-slug').value=data.slug;$('new-lang').value=data.lang;}$('new-dialog').showModal();}
$('new').onclick=()=>newDialog();$('cancel-new').onclick=()=>$('new-dialog').close();
$('new-form').onsubmit=async e=>{e.preventDefault();try{const n=createPost({title:$('new-title').value,description:$('new-description').value,slug:$('new-slug').value,lang:$('new-lang').value,date:$('new-date').value,extension:imported?.extension||'md',body:imported?.body??null});if(bytes(n.source).length>MAX_BYTES)throw Error('Imported article plus metadata exceeds the source limit.');if(items.some(x=>x.path===n.path)||local.has(n.path))throw Error('This post already exists. Open it instead.');if(d&&version!==stored)await saveSnapshot();await drafts.put(n);local.set(n.path,n);d=n;$('new-dialog').close();e.target.reset();imported=null;applyLocale(meta(n.source).lang);$('search').value='';showDraft();status('Local draft created.');}catch(e){$('new-error').textContent=e.message;}};

function showCommit(result){$('commit-link').href='https://github.com/'+OWNER+'/mshojaei77.github.io/commit/'+result.oid;$('commit-result').hidden=false;}
async function publishNow(){
 if(!d||busy||d.pr)return;
 if(bytes(d.source).length>MAX_BYTES){status('Source exceeds the supported size. Download it instead.',true);return;}
 lock(true);
 try{
  if(d.attempt){const legacy=await api.resolveLegacy(d);if(legacy==='deleted')throw Error('This article was already removed. Reload Studio.');await saveSnapshot();if(d.pr){showDraft();status('PR is open. Review it on GitHub.');return;}}
  await saveSnapshot();status(d.deleting?'Deleting from GitHub…':'Publishing to GitHub…');
   const deleting=!!d.deleting,path=d.path,result=await api.publish(d,saveSnapshot);
   if(!deleting){const referenced=new Set(referencedPreviewImages(editor.value));for(const asset of d.assets||[]){const imagePath='/'+asset.path;if(referenced.has(imagePath))rememberPreviewImage(imagePath,assetDataUrl(imagePath,asset.base64));}}
  // A confirmed commit is durable even if local cleanup subsequently fails.
  const next=deleting?null:{path,source:d.source,baseSha:result.sourceSha,assets:[],attempt:null,pr:null};
  try{await drafts.remove(path);local.delete(path);}catch{if(next){await drafts.put(next);local.set(path,next);}else throw Error('Deletion committed; local draft cleanup failed. Reload and retry to reconcile.');}
  items=items.filter(x=>x.path!==path);if(next){items.push({path,sha:result.sourceSha});recordTitle(path,result.sourceSha,next.source);}else delete titles[path];persistTitles();
  d=next;version=stored=0;
  if(deleting){showDashboard('Deleted from GitHub. Site deployment is pending.');}
  else{showDraft();status('Committed to GitHub. Site deployment is pending.');showCommit(result);}
 }catch(e){status(e.message,true);if(d){$('submit').textContent=tr(d.deleting?'Retry deletion':d.directAttempt?'Retry publish':'Publish');$('delete-post').textContent=tr(d.deleting&&!d.directAttempt?'Cancel deletion':'Delete post');}}
 finally{lock(false);}
}
$('submit').onclick=async()=>{if(!d||busy||d.pr)return;if(!d.directAttempt&&!d.deleting&&!confirm(locale==='fa'?'تغییرات مستقیماً در مخزن عمومی منتشر شوند؟':'Publish changes directly to the public repository?'))return;await publishNow();};
$('unlock').onclick=async()=>{if(!d||busy)return;lock(true);try{const resolved=await api.resolveLegacy(d);if(resolved==='deleted'){await drafts.remove(d.path);local.delete(d.path);items=await api.list();showDashboard('Deleted from GitHub. Site deployment is pending.');return;}await saveSnapshot();showDraft();status(d.pr?'PR is open. Review it on GitHub.':'Previous PR resolved. Ready to edit or publish.');}catch(e){status(e.message,true);}finally{lock(false);}};
$('import-new').onclick=()=>{importMode='new';$('import-file').click();};
$('import-replace').onclick=()=>{if(!d||busy||d.pr||d.deleting||d.directAttempt)return;importMode='replace';$('import-file').click();};
$('import-file').onchange=async e=>{const file=e.target.files[0];e.target.value='';if(!file||busy)return;const mode=importMode,current=d;try{if(file.size>MAX_BYTES)throw Error('File exceeds the 950 KB source limit.');const data=parseImport(file.name,await file.arrayBuffer());if(busy||d!==current)return;if(mode==='new'){newDialog(data);return;}if(!d||d.pr||d.deleting||d.directAttempt)return;const format=d.path.endsWith('.html')?'html':'md';if(data.extension!==format)throw Error('Replacement must match the existing source format. Import as a new article or convert the file first.');if(!confirm('Replace the article body with '+file.name+'? Its title, date, permalink and other metadata will be preserved.'))return;const p=splitSource(d.source),next=p.header+data.body;if(bytes(next).length>MAX_BYTES)throw Error('Imported source exceeds the size limit.');d.source=next;editor.value=data.body;visual.load(editor.value,locale,false);setEditorMode(bookChapterPath(d.path)?'source':'visual');changed();await saveSnapshot();status('File imported into the existing article. Original URL preserved.');}catch(e){if(d)status(e.message,true);else alert(e.message);}};
$('delete-post').onclick=async()=>{
 if(!d||busy||d.pr||d.directAttempt||!d.baseSha||!isArticlePath(d.path))return;
 if(d.deleting){d.deleting=false;await saveSnapshot();showDraft();status('Deletion cancelled. Article remains unchanged.');return;}
 if(!confirm(locale==='fa'?'این نوشته از سایت حذف شود؟ نسخهٔ زبان دیگر و تاریخچهٔ Git باقی می‌مانند.':'Delete this post from the site? The other language edition and Git history will remain.'))return;
 try{retirement(d.path,d.source);d.deleting=true;await publishNow();}catch(e){status(e.message,true);}
};

// Book workspace uses the same local drafts and Git-backed publication flow.
let workspaceBooks=null, headingTimer;
function refreshBookHeadings(){
 const select=$('book-heading');select.replaceChildren(new Option('Go to heading',''));
 for(const match of editor.value.matchAll(/^#{1,6}\s+(.+)$/gm)){
  select.add(new Option(match[1],String(match.index)));
 }
}
editor.addEventListener('input',()=>{if(d&&bookChapterPath(d.path)){clearTimeout(headingTimer);headingTimer=setTimeout(refreshBookHeadings,300);}});
$('book-heading').onchange=()=>{if($('book-heading').value==='')return;setEditorMode('source');setEditorView('write');const pos=Number($('book-heading').value);editor.focus();editor.setSelectionRange(pos,pos);};
$('book-fullscreen').onclick=()=>{const el=$('editor-pane');if(document.fullscreenElement)void document.exitFullscreen();else if(el.requestFullscreen)void el.requestFullscreen().catch(e=>status(e.message,true));};
$('insert-mermaid').onclick=()=>{if(!d||!bookChapterPath(d.path))return;setEditorMode('source');const fence=String.fromCharCode(96).repeat(3);insertBlock(fence+'mermaid\nflowchart LR\n  A[Input] --> B[Output]\n'+fence);};
function bookDialog(title){
 $('ba-title').textContent=title;$('ba-content').replaceChildren();$('book-action-dialog').showModal();return $('ba-content');
}
$('ba-close').onclick=()=>$('book-action-dialog').close();
$('book-replace').onclick=()=>{
 const box=bookDialog('Find and replace'),find=document.createElement('input'),replace=document.createElement('input');
 find.placeholder='Find exact text';replace.placeholder='Replacement';box.append(find,replace);
 const button=document.createElement('button');button.textContent='Replace all in this chapter';box.append(button);
 button.onclick=()=>{if(!d||!find.value||busy||d.pr||d.directAttempt)return;const count=editor.value.split(find.value).length-1;
  if(count&&confirm('Replace '+count+' occurrence(s) in this manuscript?')){setEditorMode('source');editor.value=editor.value.split(find.value).join(replace.value);editor.dispatchEvent(new Event('input'));$('book-action-dialog').close();}};
};
$('book-diff').onclick=async()=>{
 if(!d)return;const current=d,box=bookDialog('Review manuscript changes');box.textContent='Loading…';
 try{const remote=await api.read(current.path);if(d!==current)return;
  const before=remote?splitSource(remote.source).body:'',after=splitSource(current.source).body;
  const a=before.split('\n'),b=after.split('\n');let first=0,last=0;
  while(first<a.length&&first<b.length&&a[first]===b[first])first++;
  while(last<a.length-first&&last<b.length-first&&a[a.length-1-last]===b[b.length-1-last])last++;
  box.replaceChildren();const pre=document.createElement('pre');
  pre.textContent=first===a.length&&first===b.length?'No body changes.':
   ['From line '+(first+1),...a.slice(first,a.length-last).map(x=>'- '+x),...b.slice(first,b.length-last).map(x=>'+ '+x)].join('\n');
  box.append(pre);
 }catch(e){box.textContent=e.message;}
};
$('book-history').onclick=async()=>{
 if(!d)return;const current=d,box=bookDialog('Revision history');box.textContent='Loading…';
 try{const commits=await api.call('/repos/'+OWNER+'/mshojaei77.github.io/commits?path='+encodeURIComponent(current.path)+'&per_page=20');
  box.replaceChildren();
  for(const commit of commits){const row=document.createElement('p'),link=document.createElement('a'),restore=document.createElement('button');
   link.href=commit.html_url;link.target='_blank';link.rel='noopener';link.textContent=commit.sha.slice(0,8)+' · '+commit.commit.message.split('\n')[0];
   restore.textContent='Restore body as draft';restore.onclick=async()=>{if(d!==current||!confirm('Replace the local body with this revision?'))return;
    try{const old=await api.read(current.path,commit.sha);if(!old||d!==current)return;
     const now=splitSource(current.source);current.source=now.header+splitSource(old.source).body;editor.value=splitSource(current.source).body;setEditorMode('source');changed();await saveSnapshot();$('book-action-dialog').close();
    }catch(e){status(e.message,true);}};
   row.append(link,' ',restore);box.append(row);
  }
  if(!commits.length)box.textContent='No revisions found.';
 }catch(e){box.textContent=e.message;}
};
function bookPath(c,lang){return (lang==='fa'?c.source_fa:c.source)||((lang==='fa'?'fa/':'')+'book/'+(c.number?c.canonical_slug:'intro')+'.md');}
async function openBookChapter(c,book,lang){
 const path=bookPath(c,lang),published=(lang==='fa'?c.status_fa:c.status)==='published';
 if(d&&version!==stored)await saveSnapshot();
 if(!published&&!local.has(path)){
  const draft=createBookChapter('llm-engineering',book,c,lang==='fa'?c.title_fa:c.title,lang==='fa'?(c.description_fa||c.title_fa):c.description||c.title,lang);
  await drafts.put(draft);local.set(path,draft);
 }
 applyLocale(lang);$('search').value='';$('book-workspace').close();
 await open(path);
}
function renderBookWorkspace(){
 const lang=$('bw-lang').value,filter=$('bw-status').value,q=$('bw-search').value.toLowerCase(),list=$('bw-list');list.replaceChildren();
 if(!workspaceBooks)return;
 for(const book of Object.values(workspaceBooks)){
  for(const part of book.parts){
   const rows=book.chapters.filter(c=>c.number>=part.first&&c.number<=part.last);
   const group=document.createElement('details');group.open=!!q||part.first===0;
   const summary=document.createElement('summary');summary.textContent=lang==='fa'?part.title_fa:part.title;group.append(summary);
   for(const c of rows){
    const path=bookPath(c,lang),published=(lang==='fa'?c.status_fa:c.status)==='published';
    const state=local.has(path)?'draft':published?'published':'planned';
    const title=lang==='fa'?c.title_fa:c.title;
    if(filter!=='all'&&filter!==state||!(c.number+' '+title+' '+c.id).toLowerCase().includes(q))continue;
    const row=document.createElement('div');row.className='bw-row';
    const openButton=document.createElement('button');openButton.textContent=(c.number?c.number+' · ':'')+title+' · '+state;
    openButton.onclick=()=>void openBookChapter(c,book,lang).catch(e=>{$('bw-message').textContent=e.message;});
    row.append(openButton);
    if(published){const live=document.createElement('a');live.href=lang==='fa'?c.url_fa:c.url;live.textContent='Live';live.target='_blank';live.rel='noopener';row.append(live);}
    const spec=document.createElement('a');spec.href='https://github.com/'+OWNER+'/mshojaei77.github.io/blob/main/_data/book_specs.json';spec.textContent='Specification';spec.target='_blank';spec.rel='noopener';row.append(spec);
    if(c.number&&!published&&![22,23].includes(c.number)){
      const hand=document.createElement('a');hand.href='https://github.com/'+OWNER+'/mshojaei77.github.io/blob/main/docs/book/writer-handoffs/chapter-'+String(c.number).padStart(2,'0')+'.md';hand.textContent='Handoff';hand.target='_blank';hand.rel='noopener';row.append(hand);
    }
    group.append(row);
   }
   if(group.children.length>1)list.append(group);
  }
 }
}
async function showBookWorkspace(){
 if(!api||busy)return;
 $('bw-lang').value=locale;$('bw-message').textContent='Loading curriculum…';$('bw-list').replaceChildren();$('book-workspace').showModal();
 try{const raw=await api.read('_data/books.json');workspaceBooks=JSON.parse(raw.source);$('bw-message').textContent='';renderBookWorkspace();}
 catch(e){$('bw-message').textContent=e.message;}
}
$('book-workspace-open').onclick=showBookWorkspace;$('book-nav').onclick=showBookWorkspace;
$('bw-close').onclick=()=>$('book-workspace').close();
for(const id of ['bw-lang','bw-status','bw-search'])$(id).addEventListener('input',renderBookWorkspace);

$('book-notes').oninput=()=>{if(d&&bookChapterPath(d.path)){d.editorialNotes=$('book-notes').value;changed(false);}};
$('asset-select').onclick=async()=>{
 if(!d||!bookChapterPath(d.path))return;
 const current=d,box=bookDialog('Select a book asset');
 const path=document.createElement('input'),alt=document.createElement('input'),caption=document.createElement('input'),preview=document.createElement('div'),select=document.createElement('button');
 path.placeholder='/assets/img/books/llm-engineering/…';alt.placeholder='Alt text (required)';caption.placeholder='Caption (optional)';
 select.textContent='Insert figure';box.append(path,alt,caption,preview,select);
 const slug=current.path.match(/book\/chapters\/\d{2}-([a-z0-9-]+)\.md$/)?.[1]||'introduction';
 const folder='assets/img/books/llm-engineering/'+slug;
 const list=document.createElement('button');list.textContent='Browse chapter assets';box.prepend(list);
 list.onclick=async()=>{try{const entries=await api.call('/repos/'+OWNER+'/mshojaei77.github.io/contents/'+folder);
  const choices=document.createElement('select');choices.add(new Option('Choose an asset',''));
  for(const item of entries||[])if(item.type==='file'&&previewImagePath.test('/'+item.path))choices.add(new Option(item.name,'/'+item.path));
  choices.onchange=()=>{path.value=choices.value;path.dispatchEvent(new Event('input'));};box.append(choices);
 }catch(e){preview.textContent='No chapter assets available: '+e.message;}};
 path.oninput=async()=>{preview.replaceChildren();if(!previewImagePath.test(path.value))return;
  const result=await loadPreviewImage(path.value);if(result.data){const img=document.createElement('img');img.src=result.data;img.alt='Asset preview';img.style.maxWidth='100%';img.style.maxHeight='180px';preview.append(img);}else preview.textContent='Asset unavailable';};
 select.onclick=()=>{if(d!==current||!previewImagePath.test(path.value)||!alt.value.trim())return;
  const safe=x=>x.replace(/[\[\]"\n\r]/g,'');setEditorMode('source');
  insertBlock('!['+safe(alt.value)+']('+path.value+(caption.value?' "'+safe(caption.value)+'"':'')+')');$('book-action-dialog').close();};
};
$('figure-details').onclick=()=>{
 if(!d||!bookChapterPath(d.path))return;
 const re=/!\[([^\]]*)\]\(([^)\s]+)(?:\s+"([^"]*)")?\)/g;
 const matches=[...editor.value.matchAll(re)],pos=editor.selectionStart;
 const match=matches.find(m=>m.index<=pos&&pos<=m.index+m[0].length)||matches[0];
 if(!match){status('Place the cursor on a Markdown image first.',true);return;}
 const box=bookDialog('Figure details'),alt=document.createElement('input'),caption=document.createElement('input'),save=document.createElement('button');
 alt.value=match[1];caption.value=match[3]||'';alt.placeholder='Alt text';caption.placeholder='Caption';save.textContent='Update figure';box.append(alt,caption,save);
 save.onclick=()=>{if(!alt.value.trim()||busy)return;const replacement='!['+alt.value.replace(/[\[\]]/g,'')+']('+match[2]+(caption.value?' "'+caption.value.replace(/["\r\n]/g,'')+'"':'')+')';
  setEditorMode('source');editor.setRangeText(replacement,match.index,match.index+match[0].length,'end');editor.dispatchEvent(new Event('input'));$('book-action-dialog').close();};
};
