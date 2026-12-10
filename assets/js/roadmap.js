/* Progressive enhancement: links, the diagram and language switching work without JS. */
(() => {
  const links = [...document.querySelectorAll('.roadmap-toc a[href^="#"]')];
  const sections = links.map(a => ({a, target: document.getElementById(a.hash.slice(1))})).filter(x => x.target);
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
    for (const section of sections) {
      if (section === active) section.a.setAttribute('aria-current', 'location');
      else section.a.removeAttribute('aria-current');
    }
    if (languageLink) {
      const currentId = decodeURIComponent(location.hash.slice(1));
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
