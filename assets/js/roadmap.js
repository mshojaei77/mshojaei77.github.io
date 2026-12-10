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
  const t = fa ? {copy:'کپی پیوند بخش', copied:'پیوند کپی شد', failed:'کپی ممکن نشد؛ از پیوند مستقیم استفاده کنید.'} : {copy:'Copy link to section', copied:'Link copied', failed:'Could not copy; use the section link instead.'};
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
