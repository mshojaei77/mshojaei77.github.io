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
