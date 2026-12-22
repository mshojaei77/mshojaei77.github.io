(() => {
  const menu = document.querySelector('.journal-menu');
  const nav = document.getElementById('journal-navigation');
  if (!menu || !nav) return;
  const close = () => { menu.setAttribute('aria-expanded', 'false'); nav.classList.remove('is-open'); };
  menu.addEventListener('click', () => {
    const open = menu.getAttribute('aria-expanded') !== 'true';
    menu.setAttribute('aria-expanded', String(open));
    nav.classList.toggle('is-open', open);
  });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && menu.getAttribute('aria-expanded') === 'true') { close(); menu.focus(); }
  });
  matchMedia('(min-width: 701px)').addEventListener('change', close);
})();
