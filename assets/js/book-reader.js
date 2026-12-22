(() => {
  const reader = document.querySelector('.book-reader');
  if (!reader) return;
  const key = 'book-reading:' + reader.dataset.book;
  const read = () => { try { return JSON.parse(localStorage.getItem(key) || '{}'); } catch { return {}; } };
  const save = value => { try { localStorage.setItem(key, JSON.stringify(value)); } catch {} };
  const sidebar = reader.querySelector('[data-book-sidebar]');
  if (sidebar && reader.querySelector('.book-sidebar')) {
    let open;
    try { open = localStorage.getItem(key + ':sidebar'); } catch {}
    sidebar.open = open === null || open === undefined ? matchMedia('(min-width: 801px)').matches : open === 'true';
    sidebar.addEventListener('toggle', () => { try { localStorage.setItem(key + ':sidebar', String(sidebar.open)); } catch {} });
  }
  const prose = reader.querySelector('[data-book-prose]');
  if (!prose) return;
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
        a.textContent = chapter.title;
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
