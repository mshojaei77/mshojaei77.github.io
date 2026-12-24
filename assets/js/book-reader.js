(() => {
  const reader = document.querySelector('.book-reader');
  if (!reader) return;
  const key = 'book-reading:' + reader.dataset.book;
  const read = () => { try { return JSON.parse(localStorage.getItem(key) || '{}'); } catch { return {}; } };
  const save = value => { try { localStorage.setItem(key, JSON.stringify(value)); } catch {} };
  for (const part of reader.querySelectorAll('.book-part')) {
    const storageKey = key + ':part:' + part.querySelector('summary').textContent.trim();
    try {
      const saved = localStorage.getItem(storageKey);
      if (saved !== null && !part.querySelector('[aria-current="page"]')) part.open = saved === 'true';
    } catch {}
    part.addEventListener('toggle', () => { try { localStorage.setItem(storageKey, String(part.open)); } catch {} });
  }
  const start = reader.querySelector('[data-start-reading]');
  const last = read().last;
  if (start && typeof last === 'string' && /^\/book\/(?:intro|ch[1-9]\d*)\.html$/.test(last)) {
    start.href = last;
    start.textContent = document.documentElement.lang === 'fa' ? 'ادامه مطالعه' : 'Continue reading';
  }
  const prose = reader.querySelector('[data-book-prose]');
  if (!prose) return;
  const persist = (name, value) => { try { localStorage.setItem(key + ':' + name, value); } catch {} };
  const preference = name => { try { return localStorage.getItem(key + ':' + name); } catch { return null; } };
  const focus = reader.querySelector('[data-focus-mode]');
  function setFocus(on) {
    reader.classList.toggle('book-focus', on);
    focus.setAttribute('aria-pressed', String(on));
    persist('focus', String(on));
  }
  setFocus(preference('focus') === 'true');
  focus.onclick = () => setFocus(!reader.classList.contains('book-focus'));
  const size = reader.querySelector('[data-text-size]');
  let scale = Number(preference('size')) || 0;
  function setSize() {
    reader.dataset.textSize = String(scale);
    size.textContent = 'Text size ' + ['standard', 'large', 'largest'][scale];
    persist('size', String(scale));
  }
  scale = Math.max(0, Math.min(2, scale));
  setSize();
  size.onclick = () => { scale = (scale + 1) % 3; setSize(); };
  let drawer = null, trigger = null;
  function closeDrawer() {
    if (!drawer) return;
    drawer.classList.remove('book-drawer-open');
    drawer.removeAttribute('role');
    drawer.removeAttribute('aria-modal');
    drawer.removeAttribute('aria-label');
    trigger.setAttribute('aria-expanded', 'false');
    drawer = null;
    trigger.focus();
  }
  for (const [button, panel] of [['[data-open-navigation]', '.book-sidebar'], ['[data-open-sections]', '.book-sections']]) {
    const control = reader.querySelector(button), target = reader.querySelector(panel);
    control.onclick = () => {
      const same = drawer === target;
      closeDrawer();
      if (same) return;
      drawer = target; trigger = control;
      target.classList.add('book-drawer-open');
      target.setAttribute('role', 'dialog');
      target.setAttribute('aria-modal', 'true');
      target.setAttribute('aria-label', panel === '.book-sidebar' ? 'Book chapters' : 'On this page');
      control.setAttribute('aria-expanded', 'true');
      target.querySelector('input, a, summary')?.focus();
    };
  }
  addEventListener('keydown', event => {
    if (event.key === 'Escape') closeDrawer();
    if (event.key !== 'Tab' || !drawer) return;
    const items = [...drawer.querySelectorAll('a[href], button, input, summary')].filter(el => el.getClientRects().length);
    if (!items.length) return;
    if (event.shiftKey && document.activeElement === items[0]) { event.preventDefault(); items.at(-1).focus(); }
    else if (!event.shiftKey && document.activeElement === items.at(-1)) { event.preventDefault(); items[0].focus(); }
  });
  reader.querySelectorAll('[data-close-drawer]').forEach(button => button.onclick = closeDrawer);
  matchMedia('(min-width: 1200px)').addEventListener('change', closeDrawer);
  const toc = reader.querySelector('[data-book-toc]');
  const list = document.createElement('ul');
  for (const heading of prose.querySelectorAll('h2, h3')) {
    if (!heading.id) continue;
    const item = document.createElement('li');
    const link = document.createElement('a');
    link.href = '#' + heading.id;
    link.textContent = heading.textContent;
    item.append(link);
    list.append(item);
  }
  if (list.children.length) toc.append(list);
  const headings = [...prose.querySelectorAll('h2[id], h3[id]')];
  const links = [...list.querySelectorAll('a')];
  function updateSection() {
    let active = 0;
    headings.forEach((heading, i) => { if (heading.getBoundingClientRect().top <= 130) active = i; });
    links.forEach((link, i) => {
      if (i === active) link.setAttribute('aria-current', 'location');
      else link.removeAttribute('aria-current');
    });
  }
  updateSection();
  addEventListener('scroll', updateSection, {passive: true});
  list.addEventListener('click', event => { if (event.target.closest('a')) closeDrawer(); });
  reader.querySelector('.book-sidebar').addEventListener('click', event => { if (event.target.closest('a')) closeDrawer(); });
  for (const pre of prose.querySelectorAll('pre')) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'code-copy';
    button.textContent = 'Copy';
    button.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(pre.querySelector('code')?.textContent || '');
        button.textContent = 'Copied';
      } catch { button.textContent = 'Copy unavailable'; }
      setTimeout(() => { button.textContent = 'Copy'; }, 1800);
    });
    pre.append(button);
  }
  if (typeof katex !== 'undefined') {
    for (const script of prose.querySelectorAll('script[type^="math/tex"]')) {
      const output = document.createElement('span');
      try {
        katex.render(script.textContent, output, {displayMode: script.type.includes('mode=display'), throwOnError: false, trust: false});
        script.replaceWith(output);
      } catch { output.textContent = script.textContent; script.replaceWith(output); }
    }
  }
  if (typeof renderMathInElement === 'function') {
    renderMathInElement(prose, {
      delimiters: [{left: '$$', right: '$$', display: true}, {left: '\\(', right: '\\)', display: false}, {left: '\\[', right: '\\]', display: true}],
      throwOnError: false, trust: false, ignoredTags: ['script', 'noscript', 'style', 'textarea', 'pre', 'code']
    });
  }
  const resume = reader.querySelector('[data-resume]');
  const old = read()[location.pathname];
  if (old > 100 && !location.hash) {
    resume.hidden = false;
    resume.onclick = () => { scrollTo(0, old); resume.hidden = true; };
  }
  let pending = false;
  addEventListener('scroll', () => {
    if (pending) return;
    pending = true;
    requestAnimationFrame(() => {
      const progress = read();
      progress[location.pathname] = Math.round(scrollY);
      if (scrollY > 100) progress.last = location.pathname;
      save(progress);
      pending = false;
    });
  }, {passive: true});
  const input = reader.querySelector('#book-search');
  const results = reader.querySelector('[data-book-results]');
  let index;
  input.addEventListener('input', async () => {
    const query = input.value.trim().toLowerCase();
    results.replaceChildren();
    if (query.length < 2) return;
    try {
      index ||= fetch(reader.dataset.bookHome + 'search.json').then(response => {
        if (!response.ok) throw Error('Search unavailable');
        return response.json();
      });
      const chapters = await index;
      if (query !== input.value.trim().toLowerCase()) return;
      const matches = chapters.filter(chapter => (chapter.title + ' ' + chapter.text).toLowerCase().includes(query));
      const ul = document.createElement('ul');
      for (const chapter of matches) {
        const li = document.createElement('li');
        const a = document.createElement('a');
        a.href = chapter.url;
        a.textContent = chapter.title + (chapter.legacy ? " (legacy)" : "");
        li.append(a);
        const text = chapter.text;
        const at = text.toLowerCase().indexOf(query);
        if (at >= 0) {
          const small = document.createElement('small');
          small.textContent = text.slice(Math.max(0, at - 55), at + query.length + 95);
          li.append(small);
        }
        ul.append(li);
      }
      results.replaceChildren(matches.length ? ul : document.createTextNode('No matching chapters.'));
    } catch { index = undefined; results.textContent = 'Search could not be loaded. Try again.'; }
  });
})();
