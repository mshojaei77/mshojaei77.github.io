/* Progressive enhancement: links, the diagram and language switching work without JS. */
(() => {
  const links = [...document.querySelectorAll('.roadmap-toc a[href^="#"]')];
  const sections = [...new Map(links.map(a => [a.hash, document.getElementById(a.hash.slice(1))])).entries()]
    .filter(([,target]) => target).map(([hash,target]) => ({hash,target}));
  const languageLink = document.querySelector('.language-switch a[href]');
  const originalLanguageHref = languageLink ? languageLink.getAttribute('href').split('#')[0] : '';
  let scheduled = false;
  function refresh() {
    scheduled = false;
    let active = sections[0];
    for (const section of sections) {
      if (section.target.getBoundingClientRect().top <= 160) active = section;
      else break;
    }
    for (const link of links) {
      if (active && link.hash === active.hash) link.setAttribute('aria-current', 'location');
      else link.removeAttribute('aria-current');
    }
    if (languageLink) {
      let currentId = '';
      try { currentId = decodeURIComponent(location.hash.slice(1)); } catch (_) { /* Ignore malformed fragments. */ }
      languageLink.setAttribute('href', originalLanguageHref + (currentId && document.getElementById(currentId) ? '#' + encodeURIComponent(currentId) : ''));
    }
  }
  const schedule = () => {
    if (!scheduled) {
      scheduled = true;
      requestAnimationFrame(refresh);
    }
  };
  addEventListener('scroll', schedule, {passive: true});
  addEventListener('hashchange', schedule);
  addEventListener('resize', schedule);
  refresh();
})();

/* Small, optional enhancements. The curriculum, anchors and tables work without JavaScript. */
(() => {
  const page = document.querySelector('.roadmap-page');
  if (!page) return;
  const fa = (page.lang || document.documentElement.lang).startsWith('fa');
  const t = fa ? {
    heading:'پیشرفت شما', count:'معیار آمادگی', met:'معیار این مرحله را انجام داده‌ام',
    export:'خروجی', import:'ورود فایل', reset:'بازنشانی', confirm:'پیشرفت ذخیره‌شده در این دستگاه پاک شود؟',
    local:'فقط روی همین دستگاه ذخیره می‌شود؛ برای جلوگیری از حذف خودکار، خروجی بگیرید.',
    unavailable:'ذخیرهٔ محلی در این مرورگر در دسترس نیست؛ برای حفظ پیشرفت خروجی بگیرید.',
    invalid:'فایل پیشرفت معتبر نیست.', loaded:'پیشرفت از فایل بارگذاری شد.',
    copy:'کپی پیوند بخش', copied:'پیوند کپی شد', failed:'کپی ممکن نشد؛ از پیوند مستقیم استفاده کنید.'
  } : {
    heading:'Your learning progress', count:'checkpoints', met:'I can demonstrate this checkpoint',
    export:'Export', import:'Import', reset:'Reset', confirm:'Reset progress stored on this device?',
    local:'Saved on this device only; export a backup in case browser storage is cleared.',
    unavailable:'Local storage is unavailable; export your progress to keep a backup.',
    invalid:'This progress file is invalid.', loaded:'Progress imported.',
    copy:'Copy link to section', copied:'Link copied', failed:'Could not copy; use the section link instead.'
  };
  const controls = [...page.querySelectorAll('.roadmap-checkpoint[data-checkpoint]')];
  const ids = controls.map(el => el.dataset.checkpoint);
  const valid = new Set(ids);
  const KEY = 'ai-engineer-roadmap-progress-v1';
  const blank = () => ({v:1,done:{}});
  function sanitize(value) {
    if (!value || value.v !== 1 || !value.done || Array.isArray(value.done) || typeof value.done !== 'object') throw Error('Invalid progress');
    if (Object.keys(value.done).some(id => !valid.has(id) || value.done[id] !== true)) throw Error('Invalid checkpoints');
    return {v:1,done:Object.fromEntries(Object.keys(value.done).map(id=>[id,true]))};
  }
  let state = blank(), storageOK = true;
  try {
    const saved = localStorage.getItem(KEY);
    if (saved) state = sanitize(JSON.parse(saved));
  } catch (_) { storageOK = false; }
  function save() {
    try { localStorage.setItem(KEY, JSON.stringify(state)); storageOK = true; }
    catch (_) { storageOK = false; }
  }
  const panel = document.getElementById('roadmap-progress');
  if (panel && ids.length === 9 && new Set(ids).size === 9) {
    panel.replaceChildren();
    const heading = document.createElement('strong'); heading.textContent=t.heading;
    const count=document.createElement('span'); count.className='roadmap-progress__count'; count.setAttribute('aria-live','polite');
    const bar=document.createElement('div'); bar.className='roadmap-progress__bar';bar.setAttribute('role','progressbar');
    bar.setAttribute('aria-label',t.heading);bar.setAttribute('aria-valuemin','0');bar.setAttribute('aria-valuemax',String(ids.length));
    const fill=document.createElement('span');bar.append(fill);
    const actions=document.createElement('div');actions.className='roadmap-progress__actions';
    const status=document.createElement('small');status.className='roadmap-progress__status';status.setAttribute('role','status');status.setAttribute('aria-live','polite');
    const file=document.createElement('input');file.type='file';file.accept='.json,application/json';file.hidden=true;
    const button=(label,act)=>{const b=document.createElement('button');b.type='button';b.textContent=label;b.dataset.act=act;actions.append(b);return b;};
    button(t.export,'export');button(t.import,'import');button(t.reset,'reset');
    actions.append(file);panel.append(heading,count,bar,actions,status);
    const inputs=controls.map(el=>{
      const label=document.createElement('label');label.className='roadmap-check';
      const input=document.createElement('input');input.type='checkbox';input.dataset.id=el.dataset.checkpoint;
      const span=document.createElement('span');span.textContent=t.met;
      label.append(input,span);el.append(label);
      input.addEventListener('change',()=>{if(input.checked)state.done[input.dataset.id]=true;else delete state.done[input.dataset.id];save();render();});
      return input;
    });
    function render() {
      const n=ids.filter(id=>state.done[id]).length;
      inputs.forEach(input=>{input.checked=!!state.done[input.dataset.id];});
      count.textContent=n+'/'+ids.length+' '+t.count+' · '+Math.round(n/ids.length*100)+'%';
      bar.setAttribute('aria-valuenow',String(n));fill.style.inlineSize=(n/ids.length*100)+'%';
      status.textContent=storageOK?t.local:t.unavailable;
      page.querySelectorAll('.roadmap-pager a').forEach(a=>a.classList.toggle('is-done',false));
      document.querySelectorAll('.roadmap-toc__list a[href^="#"]').forEach(a=>{
        const sec=document.getElementById(a.hash.slice(1));
        let cp=sec?.querySelector('[data-checkpoint]');
        if(!cp && sec?.tagName==='H2'){
          let sibling=sec.nextElementSibling;
          while(sibling && sibling.tagName!=='H2'){if(sibling.matches?.('[data-checkpoint]')){cp=sibling;break;}sibling=sibling.nextElementSibling;}
        }
        a.classList.toggle('is-done',!!(cp && state.done[cp.dataset.checkpoint]));
      });
    }
    panel.addEventListener('click',event=>{
      const act=event.target.closest('button[data-act]')?.dataset.act;
      if(act==='export'){
        const url=URL.createObjectURL(new Blob([JSON.stringify(state,null,2)],{type:'application/json'}));
        const a=document.createElement('a');a.href=url;a.download='ai-engineer-roadmap-progress.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
      }else if(act==='import')file.click();
      else if(act==='reset' && window.confirm(t.confirm)){state=blank();save();render();}
    });
    file.addEventListener('change',async()=>{
      const f=file.files?.[0]; if(!f)return;
      try {
        if(f.size>32768)throw Error('File too large');
        state=sanitize(JSON.parse(await f.text()));save();render();status.textContent=t.loaded+(storageOK?'':' '+t.unavailable);
      } catch (_) {status.textContent=t.invalid;} finally {file.value='';}
    });
    window.addEventListener('storage',e=>{
      if(e.key!==KEY)return;
      try{state=e.newValue?sanitize(JSON.parse(e.newValue)):blank();render();}catch(_){/* Ignore invalid external updates. */}
    });
    render();panel.hidden=false;
  }
  const copiedNotice=document.createElement('span');copiedNotice.className='roadmap-sr-only';copiedNotice.setAttribute('role','status');
  page.append(copiedNotice);
  page.querySelectorAll('h2[id],h3[id]').forEach(h=>{
    const a=document.createElement('a');a.className='anchor-link';a.href='#'+encodeURIComponent(h.id);
    a.textContent='🔗';a.setAttribute('aria-label',t.copy);a.title=t.copy;
    a.addEventListener('click',event=>{
      if(!navigator.clipboard?.writeText)return;
      event.preventDefault();
      navigator.clipboard.writeText(location.origin+location.pathname+'#'+encodeURIComponent(h.id))
        .then(()=>{copiedNotice.textContent=t.copied;})
        .catch(()=>{copiedNotice.textContent=t.failed;location.hash=h.id;});
    });
    h.append(a);
  });
  page.querySelectorAll('a[href^="http"]').forEach(a=>{
    if(a.hostname!==location.hostname)a.classList.add('ext-link');
  });
  let previous=[];
  addEventListener('beforeprint',()=>{previous=[...page.querySelectorAll('details:not([open])')];previous.forEach(d=>d.open=true);});
  addEventListener('afterprint',()=>{previous.forEach(d=>d.open=false);previous=[];});
})();
