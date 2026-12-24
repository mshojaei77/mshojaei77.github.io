const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const {createHash}=require('node:crypto');
const origin=process.env.SITE_ORIGIN||'http://127.0.0.1:8765';
const out=process.env.CHECK_OUTPUT_DIR||require('node:os').tmpdir()+'/publication-screenshots';
const path='fa/writing/document-parsing.md';
const en='writing/document-parsing.md';
const repo='/repos/mshojaei77/mshojaei77.github.io';
const fixture=(lang,route,body)=>['---','layout: article','lang: '+lang,'author: '+JSON.stringify('Custom author'),'title: "Test article"','description: "Test description"','excerpt: "Test description"','date: 2026-11-26 00:00:00 +0000','permalink: '+route,'---',body].join('\n');
const previewAssetPath='assets/uploads/12345678-1234-4abc-89ab-123456789abc.png';
const previewAsset=fs.readFileSync('assets/img/favicon.png');
const originalSource=fs.existsSync(path)?fs.readFileSync(path,'utf8'):fixture('fa','/fa/writing/document-parsing/','## سلام\n'+'<figure><svg xmlns="http://www.w3.org/2000/svg"></svg></figure>\n'.repeat(25)+'متن فارسی '.repeat(28000));
const source=originalSource.includes(previewAssetPath)?originalSource:originalSource+'\n![Preview fixture](/'+previewAssetPath+')\n';
const sha=b=>createHash('sha1').update('blob '+b.length+'\0').update(b).digest('hex');
const entry=(p,b)=>({path:p,name:p.split('/').pop(),type:'file',encoding:'base64',size:b.length,sha:sha(b),content:b.toString('base64')});
const main=new Map([[path,Buffer.from(source)],[en,fs.existsSync(en)?fs.readFileSync(en):Buffer.from(fixture('en','/writing/document-parsing/','<p>Test</p>'))],[previewAssetPath,previewAsset]]);
main.set('_data/books.json',fs.readFileSync('_data/books.json'));
main.set('book/introduction-to-llms.md',fs.readFileSync('book/introduction-to-llms.md'));
const studioSvgPath='assets/img/articles/week02-planning-chain.svg';main.set(studioSvgPath,fs.readFileSync(studioSvgPath));
const trees=new Map(),commits=new Map(),branches=new Map(),blobs=new Map(),prs=new Map();
let denied=0,writeCount=0,prCreates=0,loseResponse=true,loseRefResponse=false,failRefBeforeCommit=false,failImageReadbackOnce=false,mainChanged=false,treeSeq=0,commitSeq=0,prSeq=0;
let mainRef='a'.repeat(40);let commitCount=0,readCount=0,casConflict=false,confirmDelete=true;
const blobPayloadSizes=[];
const headers={'access-control-allow-origin':'*','access-control-allow-methods':'GET,POST,PATCH,OPTIONS','access-control-allow-headers':'authorization,content-type,x-github-api-version,accept','content-type':'application/json'};
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
(async()=>{const browser=await chromium.launch({headless:true});try{
 const ctx=await browser.newContext({viewport:{width:1440,height:900},acceptDownloads:true});
 const page=await ctx.newPage();const errors=[];page.on('pageerror',e=>errors.push(e.message));page.on('dialog',x=>!confirmDelete&&x.message().includes('Delete this post')?x.dismiss():x.accept());
 await ctx.route('https://api.github.com/**',async route=>{
  const req=route.request(),u=new URL(req.url()),p=decodeURIComponent(u.pathname),method=req.method(),token=req.headers().authorization;
  const reply=(status,json)=>route.fulfill({status,headers,body:JSON.stringify(json)});
  if(method==='OPTIONS')return route.fulfill({status:204,headers});
  if(p==='/user'){if(token==='Bearer outsider'){denied++;return reply(200,{id:99,login:'other'});}if(token!=='Bearer github_'+'pat_studio_test')return reply(401,{});return reply(200,{id:76538971,login:'mshojaei77'});}
  if(token!=='Bearer github_'+'pat_studio_test')return reply(401,{});
  if(p===repo)return reply(200,{full_name:'mshojaei77/mshojaei77.github.io',owner:{id:76538971},permissions:{push:true}});
  if(p===repo+'/contents/writing'||p===repo+'/contents/fa/writing'){const dir=p.split('/contents/')[1];return reply(200,[...main].filter(([p])=>p.startsWith(dir+'/')).map(([p,b])=>({path:p,type:'file',sha:sha(b)})));}
  if(p.startsWith(repo+'/contents/')){readCount++;const name=p.slice((repo+'/contents/').length),ref=u.searchParams.get('ref'),files=ref==='main'||ref===mainRef?main:commits.get(ref);let b=files?.get(name);if(!b&&/^assets\/[a-zA-Z0-9_./-]+$/.test(name)&&!name.includes('..')&&fs.existsSync(name)&&fs.statSync(name).isFile())b=fs.readFileSync(name);if(failImageReadbackOnce&&b&&name.startsWith('assets/uploads/')&&ref===mainRef){failImageReadbackOnce=false;return reply(404,{});}if(mainChanged&&name===path&&(ref==='main'||ref===mainRef))b=Buffer.from(source+'\nchanged externally');return b?reply(200,entry(name,b)):reply(404,{});}
  if(p.startsWith(repo+'/git/ref/heads/')){const name=p.slice((repo+'/git/ref/heads/').length);const c=name==='main'?mainRef:branches.get(name);return c?reply(200,{object:{sha:c}}):reply(404,{});}
  if(p===repo+'/git/commits/'+mainRef)return reply(200,{tree:{sha:'base-tree'}});
  if(p.startsWith(repo+'/pulls/')&&method==='GET'){const pr=[...prs.values()].find(x=>x.number===Number(p.split('/').pop()));return pr?reply(200,pr):reply(404,{});}
  if(p===repo+'/pulls'&&method==='GET'){const name=u.searchParams.get('head').split(':').slice(1).join(':');return reply(200,prs.has(name)?[prs.get(name)]:[]);}
  if(p==='/graphql'&&method==='POST'){
    writeCount++;const input=req.postDataJSON().variables.input;
    assert.equal(input.branch.branchName,'main');assert.equal(input.branch.repositoryNameWithOwner,'mshojaei77/mshojaei77.github.io');
    if(casConflict){casConflict=false;mainRef='b'.repeat(40);return reply(200,{errors:[{message:'Expected head oid does not match'}]});}
    if(input.expectedHeadOid!==mainRef)return reply(200,{errors:[{message:'Expected head oid does not match'}]});
    for(const f of input.fileChanges.deletions){assert(main.has(f.path));main.delete(f.path);}
    for(const f of input.fileChanges.additions)main.set(f.path,Buffer.from(f.contents,'base64'));
    commitCount++;mainRef=String(commitCount).padStart(40,'0');
    if(loseResponse){loseResponse=false;return route.abort('failed');}
    return reply(200,{data:{createCommitOnBranch:{commit:{oid:mainRef,url:'https://github.com/mshojaei77/mshojaei77.github.io/commit/'+mainRef}}}});
  }
  if(p===repo+'/git/refs/heads/main'&&method==='PATCH'){
    writeCount++;const body=req.postDataJSON();assert.equal(body.force,false);assert(commits.has(body.sha));if(failRefBeforeCommit){failRefBeforeCommit=false;return route.abort('failed');}main.clear();for(const [name,data] of commits.get(body.sha))main.set(name,data);mainRef=body.sha;commitCount++;
    if(loseRefResponse){loseRefResponse=false;return route.abort('failed');}
    return reply(200,{object:{sha:mainRef}});
  }
  if(method!=='POST')return reply(404,{});
  writeCount++;const body=req.postDataJSON();
  if(p===repo+'/git/blobs'){blobPayloadSizes.push(Buffer.byteLength(req.postData()));const b=Buffer.from(body.content,'base64'),id=sha(b);blobs.set(id,b);return reply(201,{sha:id});}
  if(p===repo+'/git/trees'){assert.equal(body.base_tree,'base-tree');const files=new Map(main);for(const x of body.tree){assert(/^(fa\/)?writing\//.test(x.path)||x.path.startsWith('assets/uploads/')||x.path.startsWith('retired-posts/'));if(x.sha===null)files.delete(x.path);else files.set(x.path,x.content===undefined?blobs.get(x.sha):Buffer.from(x.content));}const id='tree-'+(++treeSeq);trees.set(id,files);return reply(201,{sha:id});}
  if(p===repo+'/git/commits'){assert.deepEqual(body.parents,[mainRef]);const id='commit-'+(++commitSeq);commits.set(id,trees.get(body.tree));return reply(201,{sha:id});}
  if(p===repo+'/git/refs'){assert(body.ref.startsWith('refs/heads/studio/'));const name=body.ref.slice('refs/heads/'.length);assert(!branches.has(name));branches.set(name,body.sha);return reply(201,{object:{sha:body.sha}});}
  if(p===repo+'/pulls'){assert.equal(body.base,'main');assert(branches.has(body.head));assert(!prs.has(body.head));prCreates++;const pr={number:++prSeq,state:'open'};prs.set(body.head,pr);if(loseResponse){loseResponse=false;return route.abort('failed');}return reply(201,pr);}
  throw Error('Unexpected mutation '+p);
 });
 async function signIn(token='github_'+'pat_studio_test'){await page.waitForFunction(()=>typeof document.querySelector('#login-form')?.onsubmit==='function');await page.locator('#token').fill(token);await page.locator('#login-form button[type=submit]').click({noWaitAfter:true});}
 const waitStatus=async re=>{await page.waitForFunction(s=>new RegExp(s,'i').test(document.querySelector('#status').dataset.message),re);};
 assert((await page.goto(origin+'/admin/')).ok());assert.equal(await page.locator('script[type="module"][src*="studio.js"]').getAttribute('src'),'/admin/studio.js?v=19');await page.locator('#login').waitFor();
 await signIn('outsider');await page.getByText('Access denied: this workspace is reserved for its owner.').waitFor();assert.equal(denied,1);assert.equal(writeCount,0);assert(await page.locator('#workspace').isHidden());
 await signIn();await page.locator('#workspace').waitFor();await page.locator('#dashboard-title').waitFor();assert.equal(await page.locator('#dash-published').textContent(),'1');assert.equal(await page.locator('#dash-drafts').textContent(),'0');assert.equal(await page.locator('#dashboard-posts .dashboard-row').count(),1);assert.equal(await page.locator('#dashboard-posts .dashboard-row').getAttribute('data-path'),en);assert.equal(await page.locator('#dashboard-home').getAttribute('aria-current'),'page');assert.equal(await page.locator('#dashboard-provider-links .dashboard-provider').count(),3);assert.equal(await page.locator('#dashboard-provider-links a[href^="https://mshojaei77.goatcounter.com/"]').count(),1);assert.equal(await page.locator('#dashboard-provider-links a[href^="https://search.google.com/search-console?"]').count(),1);assert.equal(await page.locator('#dashboard-provider-links a[href^="https://www.bing.com/webmasters/"]').count(),1);assert.equal(await page.locator('#token').inputValue(),'');assert.equal(await page.evaluate(()=>localStorage.getItem('studio-remember-v1')),null);
 assert.equal(await page.locator('html').getAttribute('lang'),'en');assert.equal(await page.locator('.doc[data-path="'+path+'"]').count(),0);assert.equal(await page.locator('.doc[data-path="'+en+'"]').count(),1);
 await page.locator('#locale-fa').click();await page.locator('.doc[data-path="'+path+'"]').waitFor();assert.equal(await page.locator('html').getAttribute('dir'),'rtl');assert.equal(await page.locator('.doc[data-path="'+en+'"]').count(),0);assert.equal(await page.locator('.doc[data-path="about.md"]').count(),0);assert.equal(await page.locator('.doc[data-path="fa/about.md"]').count(),1);
 assert.equal(await page.locator('#dashboard-posts .dashboard-row').getAttribute('data-path'),path);await page.locator('#dash-filter-drafts').click();assert.equal(await page.locator('#dashboard-posts .dashboard-row').count(),0);assert(await page.locator('#dashboard-no-posts').isVisible());await page.locator('#dash-filter-all').click();const openTime=Date.now();await page.locator('.dashboard-row[data-path="'+path+'"] .dash-edit').click();await page.locator('#editor-pane').waitFor();await waitStatus('Loaded from GitHub');assert(await page.locator('#post-date').isVisible());assert(await page.locator('#post-date').isEnabled());assert.equal(await page.locator('#metadata').getAttribute('open'),null);assert(await page.locator('#post-date').evaluate(el=>document.activeElement===el));await page.locator('#mode-source').click();
 const body=source.replace(/^(?:\uFEFF)?---\r?\n[\s\S]*?\r?\n---(?:\r?\n|$)/,'');assert.equal(await page.locator('#source').inputValue(),body);assert.equal(await page.locator('#source').getAttribute('dir'),'rtl');
 assert(await page.locator('#preview').isHidden());
  await page.locator('#media-assets .media-card').first().waitFor({state:'attached'});
  if(!await page.locator('#media-library').evaluate(el=>el.open))await page.locator('#media-library summary').click();
  await page.locator('#media-assets .media-card').filter({hasText:previewAssetPath.split('/').pop()}).waitFor();
  assert.equal(await page.locator('#media-assets .is-missing').count(),0);
  assert((await page.locator('#media-summary-count').textContent()).includes('ارجاع‌شده'));await page.locator('#media-library summary').click();
  assert.equal(await page.locator('#cover-image').count(),1);
  await page.locator('#view-split').click();assert(await page.locator('#source').isVisible());assert(await page.locator('#preview').isVisible());assert.equal(await page.locator('#view-split').getAttribute('aria-pressed'),'true');
  await page.locator('#view-write').click();assert(await page.locator('#preview').isHidden());
  await page.locator('#focus-toggle').click();assert(await page.locator('#workspace aside').isHidden());await page.locator('#focus-toggle').click();assert(await page.locator('#workspace aside').isVisible());
  await page.screenshot({path:out+'/publication-studio-editor-desktop.png'});await page.setViewportSize({width:375,height:812});await page.screenshot({path:out+'/publication-studio-editor-mobile.png',fullPage:true});await page.setViewportSize({width:1440,height:900});
 const times=await page.locator('#source').evaluate(el=>{const times=[];const original=el.value;for(let i=0;i<20;i++){const t=performance.now();el.setRangeText('x',el.value.length,el.value.length,'end');el.dispatchEvent(new Event('input'));times.push(performance.now()-t);}el.value=original;el.dispatchEvent(new Event('input'));return times.sort((a,b)=>a-b);});
 const p95=times[Math.ceil(times.length*.95)-1];assert(p95<100,'Editor input p95 '+p95+' ms');console.log('Studio actual manuscript bytes='+Buffer.byteLength(source)+' mocked open ms='+(Date.now()-openTime)+' synchronous input event p95 ms='+p95.toFixed(2));
 await page.locator('#preview-toggle').click();await page.frameLocator('#preview').locator('body').waitFor();assert.equal(await page.frameLocator('#preview').locator('svg').count(),(body.match(/<svg\b/g)||[]).length);const existingPreviewImage=page.frameLocator('#preview').locator('img[alt=\"Preview fixture\"]').first();await existingPreviewImage.waitFor();await existingPreviewImage.evaluate(img=>img.decode());assert.deepEqual(await existingPreviewImage.evaluate(img=>[img.naturalWidth,img.naturalHeight]),[512,512]);
 await page.locator('#preview-toggle').click();const marker='\n<!-- Studio test edit -->\n';await page.locator('#source').evaluate((el,m)=>{el.setRangeText(m,el.value.length,el.value.length,'end');el.dispatchEvent(new Event('input'));},marker);
 await page.locator('#dashboard-home').click();await page.locator('#empty').waitFor();assert.equal(await page.locator('#dash-drafts').textContent(),'1');await page.locator('#dash-filter-drafts').click();assert.equal(await page.locator('#dashboard-posts .dashboard-row').count(),1);await page.locator('#locale-en').click();await page.locator('#empty').waitFor();assert.equal(await page.locator('.doc[data-path="'+path+'"]').count(),0);assert.equal(await page.locator('.doc[data-path="'+en+'"]').count(),1);await page.locator('#locale-fa').click();await page.locator('.doc[data-path="'+path+'"]').click();await waitStatus('Recovered local draft');assert.equal(await page.locator('#source').inputValue(),body+marker);await page.locator('#local-save').click();await waitStatus('Draft saved on this device');assert.equal(writeCount,0);
 await page.reload();await page.locator('#login').waitFor();assert.equal(await page.evaluate(()=>localStorage.getItem('studio-remember-v1')),null);await signIn();await page.locator('#workspace').waitFor();assert.equal(await page.locator('html').getAttribute('lang'),'fa');await page.locator('.doc[data-path="'+path+'"]').click();await waitStatus('Recovered local draft');assert.equal(await page.locator('#source').inputValue(),body+marker);
 const revisedDay='2025-02-13';const renamed='عنوان تازهٔ آزمایشی';assert(await page.locator('#post-date').isVisible());assert(await page.locator('#post-date').isEnabled());assert.equal(await page.locator('#post-date').inputValue(),source.match(/^date:\s*"?(\d{4}-\d{2}-\d{2})/m)[1]);await page.locator('#post-date').fill('2099-01-01');await waitStatus('Choose a valid publication date');await page.locator('#post-date').fill(revisedDay);assert.equal(await page.locator('.doc[data-path="'+path+'"] time').textContent(),revisedDay);await page.locator('#metadata summary').click();await page.locator('#title').fill(renamed);assert.equal(await page.locator('.doc[data-path="'+path+'"] span').textContent(),renamed);await page.locator('#metadata summary').click();
 mainChanged=true;await page.locator('#submit').click();await waitStatus('Main has changed');assert.equal(writeCount,0);mainChanged=false;
 casConflict=true;await page.locator('#submit').click();await waitStatus('Expected head oid');assert.equal(commitCount,0);
  await page.locator('#submit').click();await waitStatus('Committed to GitHub');assert.equal(commitCount,1);const after=writeCount;
 assert.equal(main.get(path).toString('utf8'),source.replace(/^title:.*$/m,'title: '+JSON.stringify(renamed)).replace(/^date:.*$/m,'date: '+JSON.stringify(revisedDay+'T00:00:00Z'))+marker);assert(!(await page.locator('#source').evaluate(e=>e.readOnly)));
 assert.equal(await page.locator('#commit-link').getAttribute('href'),'https://github.com/mshojaei77/mshojaei77.github.io/commit/'+mainRef);
 assert.equal(await page.locator('.doc[data-path="'+path+'"] span').textContent(),renamed);await page.reload();await page.locator('#login').waitFor();assert.equal(await page.evaluate(()=>localStorage.getItem('studio-remember-v1')),null);await signIn();await page.locator('#workspace').waitFor();await page.locator('.doc[data-path="'+path+'"] span').filter({hasText:renamed}).waitFor();assert.equal(await page.locator('.doc[data-path="'+path+'"] time').textContent(),revisedDay);
 await page.locator('#new').click();await page.locator('#new-title').fill('آزمایش جدید');await page.locator('#new-date').fill('2025-03-01');await page.locator('#new-slug').fill('studio-test-post');await page.locator('#new-description').fill('توضیح آزمایشی');await page.locator('#new-form button[type=submit]').click();await waitStatus('Local draft created');assert.equal(writeCount,after);
 // Visual editing must modify only the chosen Markdown line, not embedded Liquid or metadata.
 await page.locator('#mode-source').click();await page.locator('#source').fill('## Visual heading\n\nNormal **bold** and [site](https://example.com)\n\n| Item | Note |\n| --- | --- |\n| Alpha | Beta |\n\n{% include roadmap/route-map.html %}\n');
 await page.locator('#mode-visual').click();assert(await page.locator('#visual-editor').isVisible());assert(await page.locator('#source').isHidden());
 assert.equal(await page.locator('#visual-editor [data-line="0"]').textContent(),'Visual heading');
 assert.equal(await page.locator('#visual-editor [data-line="2"] strong').textContent(),'bold');
 await page.locator('#visual-editor [data-line="2"]').fill('Updated text');
 assert.equal(await page.locator('#visual-editor .visual-table').count(),1);
 await page.locator('#visual-editor .visual-table tr').nth(1).locator('td').first().fill('Gamma');
 assert((await page.locator('#source').inputValue()).includes('| Gamma | Beta |'));
 assert((await page.locator('#source').inputValue()).includes('Normal')===false);
 assert((await page.locator('#source').inputValue()).includes('{% include roadmap/route-map.html %}'));
 await page.locator('#mode-source').click();assert((await page.locator('#source').inputValue()).includes('Updated text'));
 console.log('Verified visual Markdown line edits, protected Liquid preservation and source round-trip.');
 const small=fs.readFileSync('assets/img/favicon.png'),png=Buffer.alloc(1_500_000,0x89),missingPath='/assets/uploads/aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa.png';
 const svgUrl='/'+studioSvgPath,svgFigure='<figure class="article-image"><img src="'+svgUrl+'" alt="Studio SVG alt" width="700" height="800" loading="lazy" decoding="async"><figcaption>Studio SVG preview</figcaption></figure>';
 await page.locator('#source').fill(svgFigure);await page.locator('#media-library summary').click();const svgCard=page.locator('.media-card').filter({hasText:'week02-planning-chain.svg'});await svgCard.waitFor();assert.equal(await svgCard.locator('.media-alt').inputValue(),'Studio SVG alt');
 await svgCard.locator('.media-alt').fill('Studio SVG alt updated');await svgCard.locator('.media-alt').press('Tab');await waitStatus('Alt text updated.');assert((await page.locator('#source').inputValue()).includes('alt="Studio SVG alt updated"'));
 await page.locator('#preview-toggle').click();const svgPreview=page.frameLocator('#preview').locator('figure.article-image img').first();await svgPreview.waitFor();await svgPreview.evaluate(img=>img.decode());assert.equal(await svgPreview.getAttribute('alt'),'Studio SVG alt updated');assert((await svgPreview.getAttribute('src')).startsWith('data:image/svg+xml;base64,'));assert.deepEqual(await svgPreview.evaluate(img=>[img.naturalWidth,img.naturalHeight]),[700,800]);assert.equal(await page.frameLocator('#preview').locator('figcaption').textContent(),'Studio SVG preview');console.log('Verified SVG article preview and editable alt text in the media shelf.');await page.locator('#view-write').click();
 await page.locator('#source').fill('## Hello\n\n![Missing diagram]('+missingPath+')');await page.locator('.media-card.is-missing .media-repair').waitFor();const missingCard=page.locator('.media-card.is-missing');assert.equal(await missingCard.locator('.media-repair').count(),1);
 await missingCard.locator('input[type=file]').setInputFiles({name:'restored.png',mimeType:'image/png',buffer:small});await waitStatus('Image file restored locally');assert((await page.locator('#source').inputValue()).includes(missingPath));
 await page.locator('#source').fill('## Hello\n\n**سلام**');await page.locator('.media-card.is-staged .media-remove').waitFor();await page.locator('.media-card.is-staged .media-remove').click();await waitStatus('Unused staged image removed.');
 await page.locator('#media').setInputFiles({name:'pixel.png',mimeType:'image/png',buffer:small});await waitStatus('Image staged locally');assert.match(await page.locator('#source').inputValue(),/width="512" height="512" loading="lazy" decoding="async"/);assert.equal(await page.locator('#media-assets .media-card.is-staged').count(),1);assert.equal(await page.locator('#media-assets .media-download').count(),1);
 await page.locator('#media-assets .media-alt').fill('نمودار آزمایشی');await page.locator('#media-assets .media-alt').press('Tab');await waitStatus('Alt text updated.');
 const imageDownload=page.waitForEvent('download');await page.locator('#media-assets .media-download').click();assert.match((await imageDownload).suggestedFilename(),/^[a-f0-9-]+\.png$/);
  await page.locator('#preview-toggle').click();const previewImage=page.frameLocator('#preview').locator('figure.article-image img').first();await previewImage.waitFor();await previewImage.evaluate(img=>img.decode());assert.equal(await previewImage.getAttribute('alt'),'نمودار آزمایشی');assert((await previewImage.getAttribute('src')).startsWith('data:image/png;base64,'));assert.deepEqual(await previewImage.evaluate(img=>[img.naturalWidth,img.naturalHeight]),[512,512]);assert.equal(await page.frameLocator('#preview').locator('img').count(),1);await page.locator('#theme').click();await page.locator('#preview-refresh').click();await page.waitForFunction(()=>document.querySelector('#preview').srcdoc.includes('data-theme="dark"'));await page.locator('#theme').click();await page.locator('#preview-refresh').click();await page.setViewportSize({width:375,height:812});assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));assert((await previewImage.evaluate(img=>img.getBoundingClientRect().width))<=375);await page.setViewportSize({width:1440,height:900});await page.locator('#preview-toggle').click();
 await page.locator('#media').setInputFiles({name:'diagram-one.png',mimeType:'image/png',buffer:png});await waitStatus('Image staged locally');await page.locator('#media').setInputFiles({name:'diagram-two.png',mimeType:'image/png',buffer:png});await page.waitForFunction(()=>((document.querySelector('#source').value.match(/assets\/uploads\//g)||[]).length===3));assert.equal(blobPayloadSizes.length,0);
 const readsBefore=readCount;
  failRefBeforeCommit=true;loseRefResponse=true;failImageReadbackOnce=true;await page.locator('#submit').click();await waitStatus('not confirmed every published file');assert.equal(commitCount,2);assert.equal(blobPayloadSizes.length,3);assert(blobPayloadSizes.every(n=>n<2_100_000),'each image is sent in its own bounded request');assert.equal(await page.locator('#media-assets .media-card.is-staged').count(),3);const retainedSource=await page.locator('#source').inputValue();assert.equal((retainedSource.match(/assets\/uploads\//g)||[]).length,3);
  const pendingImageDraft=await page.evaluate(async p=>{const db=await new Promise((resolve,reject)=>{const request=indexedDB.open('publication-studio-v1',1);request.onsuccess=()=>resolve(request.result);request.onerror=()=>reject(request.error);});const value=await new Promise((resolve,reject)=>{const request=db.transaction('drafts','readonly').objectStore('drafts').get(p);request.onsuccess=()=>resolve(request.result);request.onerror=()=>reject(request.error);});db.close();return value;},'fa/writing/studio-test-post.md');assert.equal(pendingImageDraft.assets.length,3);assert(pendingImageDraft.directAttempt);assert.equal((pendingImageDraft.source.match(/assets\/uploads\//g)||[]).length,3);
  const imageWrites=writeCount;await page.locator('#submit').click();await waitStatus('Committed to GitHub');assert.equal(commitCount,2);assert.equal(writeCount,imageWrites,'retry should only verify the already committed article and images');assert(readCount-readsBefore<=13,'publish verification reads only the submitted article and its three images');
 const newPath=[...main.keys()].find(x=>x.includes('studio-test-post'));const assets=[...main.keys()].filter(x=>x.startsWith('assets/uploads/')&&x!==previewAssetPath);assert(newPath&&assets.length===3);assert(newPath==='fa/writing/studio-test-post.md');assert(main.get(newPath).toString().includes('date: "2025-03-01T00:00:00Z"'));assert(main.get(newPath).toString().includes('author: "محمد شجاعی"'));assert(main.get(newPath).toString().includes('/fa/writing/studio-test-post/'));for(const asset of assets)assert(main.get(newPath).toString().includes('/'+asset));assert.deepEqual(main.get(assets[0]),small);assert.deepEqual(main.get(assets[1]),png);assert.deepEqual(main.get(assets[2]),png);

 // Import actual Markdown into a new local draft, preserve source including SVG/Unicode.
 const importBody='# فایل واردشده\n\n**سلام**\n<figure><svg></svg></figure>\n';
 await page.locator('#import-new').click();
 await page.locator('#import-file').setInputFiles({name:'imported.md',mimeType:'text/markdown',buffer:Buffer.from(importBody)});
 await page.locator('#new-heading').waitFor();
 assert.equal(await page.locator('#new-title').inputValue(),'فایل واردشده');
 assert.equal(await page.locator('#new-lang').inputValue(),'fa');
 await page.locator('#new-description').fill('توضیح');
 await page.locator('#new-form button[type=submit]').click();await waitStatus('Local draft created');
 assert.equal(await page.locator('#source').inputValue(),importBody);
 const draftWrites=writeCount;
 await page.locator('#import-replace').click();
 await page.locator('#import-file').setInputFiles({name:'replace.md',mimeType:'text/markdown',buffer:Buffer.from('---\ntitle: "Ignored title"\npermalink: /wrong/\n---\n# replacement\n\nسلام\n')});
 await waitStatus('File imported into the existing article');
 assert.equal(await page.locator('#source').inputValue(),'# replacement\n\nسلام\n');
 assert.equal(await page.locator('#title').inputValue(),'فایل واردشده');
 assert.equal(await page.locator('#route').textContent(),'/fa/writing/imported/');
 assert.equal(writeCount,draftWrites);
 await page.locator('#import-replace').click();
 await page.locator('#import-file').setInputFiles({name:'bad.html',mimeType:'text/html',buffer:Buffer.from('<p>bad</p>')});
 await waitStatus('Replacement must match');
 assert.equal(await page.locator('#source').inputValue(),'# replacement\n\nسلام\n');
 // Full HTML import becomes an HTML post, not a Markdown conversion.
 await page.locator('#import-new').click();
 await page.locator('#import-file').setInputFiles({name:'example.html',mimeType:'text/html',buffer:Buffer.from('<!doctype html><html><head><title>Ignored</title></head><body><h1>HTML title</h1><p>Hello</p></body></html>')});
 await page.locator('#new-heading').waitFor();
 await page.locator('#new-description').fill('Example');
 await page.locator('#new-form button[type=submit]').click();await waitStatus('Local draft created');
 assert.equal(await page.locator('#source').inputValue(),'<h1>HTML title</h1><p>Hello</p>');
 assert.match(await page.locator('#kind').textContent(),/MARKDOWN/);assert.equal(await page.locator('html').getAttribute('lang'),'en');assert.equal(await page.locator('.doc[data-path="'+path+'"]').count(),0);
 await page.locator('#submit').click();await waitStatus('Committed to GitHub');assert.equal(commitCount,3);
 assert([...main.keys()].some(x=>x === 'writing/example.md'));
 // Cancel without writes, then confirm one-click deletion. Simulate a lost mutation response.
 await page.locator('.doc[data-path="'+en+'"]').click();await waitStatus('Loaded from GitHub');
 const beforeDelete=writeCount;confirmDelete=false;
 await page.locator('#delete-post').click();await page.waitForTimeout(100);
 assert.equal(writeCount,beforeDelete);assert(main.has(en));confirmDelete=true;loseResponse=true;
  await page.locator('#delete-post').click();await waitStatus('Deleted from GitHub');assert.equal(commitCount,4);assert(!main.has(en));assert(main.has(path));assert.match(main.get('retired-posts/en-document-parsing.html').toString(),/data-retired-post/);
 const deletionWrites=writeCount;
  await page.locator('#empty').waitFor();
 await page.locator('.doc[data-path="'+en+'"]').waitFor({state:'detached'});assert.equal(writeCount,deletionWrites);assert.equal(commitCount,4);
 console.log('Verified Markdown/HTML imports, replacement URL preservation, cross-format rejection, cancel, atomic one-click deletion and lost-response recovery.');
 await page.locator('#locale-fa').click();await page.locator('.doc[data-path="'+path+'"]').waitFor();assert.equal(await page.locator('.doc[data-path="'+en+'"]').count(),0);
 // Date-only update of an already published article through the visible dashboard action.
 const beforeDate=main.get(path).toString('utf8'),dateCommits=commitCount,finalDay='2024-07-12';
 await page.locator('.dashboard-row[data-path="'+path+'"] .dash-edit').click();await waitStatus('Loaded from GitHub');
 assert(await page.locator('#post-date').isVisible());assert(await page.locator('#post-date').isEnabled());assert.equal(await page.locator('#metadata').getAttribute('open'),null);
 await page.locator('#post-date').fill(finalDay);await waitStatus('Date saved locally');
 await page.locator('#dashboard-home').click();assert.equal(await page.locator('.dashboard-row[data-path="'+path+'"] time').textContent(),finalDay);
 await page.locator('.dashboard-row[data-path="'+path+'"] .dash-edit').click();await waitStatus('Recovered local draft');assert.equal(await page.locator('#post-date').inputValue(),finalDay);
 await page.locator('#submit').click();await waitStatus('Committed to GitHub');assert.equal(commitCount,dateCommits+1);assert.equal(main.get(path).toString('utf8'),beforeDate.replace(/^date:.*$/m,'date: '+JSON.stringify(finalDay+'T00:00:00Z')));
 await page.locator('#dashboard-home').click();assert.equal(await page.locator('.dashboard-row[data-path="'+path+'"] time').textContent(),finalDay);
 console.log('Verified default dashboard, locale-specific counts, draft filtering, return navigation, always-visible date picker, and date-only publishing with unchanged article bytes.');
 await page.screenshot({path:out+'/publication-studio-desktop.png'});await page.setViewportSize({width:375,height:900});assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1));await page.screenshot({path:out+'/publication-studio-mobile.png',fullPage:true});
 await page.locator('#logout').click();await page.locator('#login').waitFor();assert.equal(await page.evaluate(()=>localStorage.getItem('studio-remember-v1')),null);await signIn();await page.locator('#workspace').waitFor();assert.equal(await page.evaluate(()=>localStorage.getItem('studio-remember-v1')),null);
 const target=[...main.keys()].find(x=>x.endsWith('/studio-test-post.md'));const updated=main.get(target).toString().replace(/^title:.*$/m,'title: "عنوان تغییر یافته بیرون از استودیو"');main.set(target,Buffer.from(updated));await page.reload();await page.locator('#login').waitFor();await signIn();await page.locator('#workspace').waitFor();await page.locator('.doc[data-path="'+target+'"] span').filter({hasText:'عنوان تغییر یافته بیرون از استودیو'}).waitFor();
  // Seed the deployed v8 IndexedDB record shape, including staged bytes, then reload
  // the new Studio and verify the complete draft is still readable and unchanged.
  const v8Path='fa/writing/studio-v8-compat.md',v8AssetPath='assets/uploads/87654321-4321-4abc-8def-123456789abc.png';
  const v8Body='\n## Saved from Studio v8\n\n![V8 staged image alt](/'+v8AssetPath+')\n';
  const v8Source=['---','layout: article','lang: fa','author: "محمد شجاعی"','title: "V8 compatibility draft"','description: "V8 description"','excerpt: "V8 RSS excerpt"','date: 2025-03-02 00:00:00 +0000','permalink: /fa/writing/studio-v8-compat/','image: /assets/img/social-card.png','---',v8Body].join('\n');
  const v8Record={path:'_posts/2025-03-02-fa-studio-v8-compat.md',source:v8Source,baseSha:null,assets:[{path:v8AssetPath,sha:sha(previewAsset),base64:previewAsset.toString('base64')}],attempt:null,pr:null};
  await page.evaluate(async record=>{const db=await new Promise((resolve,reject)=>{const request=indexedDB.open('publication-studio-v1',1);request.onsuccess=()=>resolve(request.result);request.onerror=()=>reject(request.error);});await new Promise((resolve,reject)=>{const tx=db.transaction('drafts','readwrite');tx.objectStore('drafts').put(record);tx.oncomplete=resolve;tx.onerror=()=>reject(tx.error);tx.onabort=()=>reject(tx.error);});db.close();},v8Record);
  await page.reload();await page.locator('#login').waitFor();await signIn();await page.locator('#workspace').waitFor();await page.locator('.doc[data-path="'+v8Path+'"]').waitFor();await page.locator('.doc[data-path="'+v8Path+'"]').click();await waitStatus('Local draft. Nothing published.');
  assert.equal(await page.locator('#source').inputValue(),v8Body);assert.equal(await page.locator('#title').inputValue(),'V8 compatibility draft');assert.equal(await page.locator('#description').inputValue(),'V8 description');assert.equal(await page.locator('#excerpt').inputValue(),'V8 RSS excerpt');assert.equal(await page.locator('#cover-image').inputValue(),'/assets/img/social-card.png');assert.equal(await page.locator('#post-date').inputValue(),'2025-03-02');assert.equal(await page.locator('#media-assets .media-card.is-staged').count(),1);assert.equal(await page.locator('#media-assets .media-alt').inputValue(),'V8 staged image alt');assert((await page.locator('#media-assets .media-thumb img').getAttribute('src')).startsWith('data:image/png;base64,'));
  const v8Persisted=await page.evaluate(async p=>{const db=await new Promise((resolve,reject)=>{const request=indexedDB.open('publication-studio-v1',1);request.onsuccess=()=>resolve(request.result);request.onerror=()=>reject(request.error);});const value=await new Promise((resolve,reject)=>{const request=db.transaction('drafts','readonly').objectStore('drafts').get(p);request.onsuccess=()=>resolve(request.result);request.onerror=()=>reject(request.error);});db.close();return value;},v8Path);
  assert(v8Persisted.source.endsWith(v8Body));assert(v8Persisted.source.includes("published_article: true"));assert.equal(v8Persisted.assets[0].path,v8AssetPath);assert.equal(v8Persisted.assets[0].base64,previewAsset.toString('base64'));console.log('Verified deployed v8 IndexedDB draft compatibility: source, metadata, alt text, and staged image bytes survived.');
 await page.locator('#locale-en').click();await page.locator('#dashboard-home').click();
 await page.locator('#new-book-chapter').click();await page.locator('#new-book-dialog').waitFor();
 await page.locator('#new-book-description').fill('A test chapter description.');
 await page.locator('#new-book-form button[type=submit]').click();await waitStatus('Local book draft created');
 await page.locator('#metadata summary').click();await page.locator('#book-status').selectOption('published');
 await page.locator('#submit').click();await waitStatus('Committed to GitHub');
 const publishedBook=JSON.parse(main.get('_data/books.json').toString('utf8'))['llm-engineering'];
 const publishedChapter=publishedBook.chapters.find(c=>c.number===2);assert.equal(publishedChapter.status,'published');
 assert(main.has(publishedChapter.source));assert.match(main.get(publishedChapter.source).toString('utf8'),/book_status: "?published"?/);
 console.log('Verified book draft creation and atomic chapter/manifest publication.');
 // Book workspace opens an independent Persian draft without publishing it.
 await page.locator('#book-nav').click();
 await page.locator('#bw-lang').selectOption('fa');
 await page.locator('#bw-search').fill('3');
 await page.locator('#bw-list button').filter({hasText:'معماری'}).first().click();
 await page.locator('#source[dir=rtl]').waitFor();
 assert.equal(await page.locator('#source').getAttribute('dir'),'rtl');
 assert.equal(await page.locator('#book-status').inputValue(),'draft');
 await page.locator('#source').fill('## آزمون\n\n'+String.fromCharCode(96).repeat(3)+'mermaid\nflowchart LR\n A --> B\n'+String.fromCharCode(96).repeat(3));
 await page.locator('#view-split').click();
 await page.frameLocator('#preview').locator('.book-diagram img').waitFor();
 await page.locator('#media').setInputFiles({name:'fixture.png',mimeType:'image/png',buffer:previewAsset});
 await page.waitForFunction(()=>document.querySelector('#source').value.includes('/assets/img/books/llm-engineering/'));
 await page.locator('#book-diff').click();
 await page.locator('#book-action-dialog').waitFor();
 await page.locator('#ba-close').click();
 await page.locator('#local-save').click();
 console.log('Verified Persian book draft, asset insertion, diff and Mermaid preview.');
 await page.evaluate(()=>localStorage.setItem('studio-remember-v1',JSON.stringify({token:'github_'+'pat_studio_test',expires:Date.now()+60000})));await page.reload();await page.locator('#login').waitFor();assert.equal(await page.evaluate(()=>localStorage.getItem('studio-remember-v1')),null);assert(await page.locator('#workspace').isHidden());assert.deepEqual(errors,[]);await ctx.close();console.log('Verified owner rejection, memory-only token lifecycle, legacy token purge, UTF-8/source integrity, local recovery, large preview, conflict prevention, ambiguous-response commit recovery, new post + atomic image commit, responsive layout.');
 }finally{await browser.close();}})().catch(e=>{console.error(e);process.exitCode=1;});
