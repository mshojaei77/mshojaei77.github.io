/* Shared book/Studio visual rendering. SVG diagrams are displayed as images. */
(function () {
  let loading, sequence = 0, queue = Promise.resolve();
  const sources = new WeakMap();
  function mermaid() {
    if (window.mermaid) return Promise.resolve(window.mermaid);
    return loading ||= new Promise((resolve, reject) => {
      const script = document.createElement('script');
      script.src = '/assets/vendor/mermaid/mermaid.min.js';
      script.onload = () => resolve(window.mermaid);
      script.onerror = () => { loading = null; reject(Error('Could not load Mermaid')); };
      document.head.append(script);
    });
  }
  function draw(figure, source) {
    // Mermaid has shared rendering state. Serialize renders, including theme changes.
    const job = queue.then(async () => {
      const engine = await mermaid();
      const root = document.documentElement;
      const language = /[\u0600-\u06ff]/.test(source) ? 'fa' : root.lang;
      engine.initialize(window.BookMermaidTheme.config(root.dataset.theme, language));
      const result = await engine.render('book-diagram-' + (++sequence), source);
      const image = document.createElement('img');
      image.src = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(window.BookMermaidTheme.decorate(result.svg));
      const viewBox = result.svg.match(/viewBox="([^"]+)"/);
      if (viewBox) {
        const width = Number(viewBox[1].trim().split(/\s+/)[2]);
        if (Number.isFinite(width) && width > 0) {
          image.width = Math.ceil(width);
          image.style.maxWidth = 'min(100%, ' + image.width + 'px)';
        }
      }
      image.alt = root.lang === 'fa' ? 'نمودار Mermaid' : 'Mermaid diagram';
      figure.replaceChildren(image);
      return image;
    });
    queue = job.catch(() => {});
    return job;
  }
  async function render(root) {
    const blocks = [...root.querySelectorAll('pre code.language-mermaid, pre.language-mermaid code, .language-mermaid pre code')];
    for (const code of blocks) {
      const pre = code.closest('pre'), source = code.textContent;
      const figure = document.createElement('figure');
      figure.className = 'book-diagram';
      try {
        if (source.length > 25000 || /%%\s*\{|^\s*---|<\s*\/?[a-z]/im.test(source))
          throw Error('Diagram configuration directives and HTML labels are disabled.');
        sources.set(figure, source);
        pre.replaceWith(figure);
        await draw(figure, source);
      } catch (error) {
        sources.delete(figure);
        const warning = document.createElement('p');
        warning.className = 'diagram-error';
        warning.textContent = 'Mermaid: ' + (error.message || 'Invalid diagram');
        figure.replaceChildren(warning, pre.cloneNode(true));
      }
      if (pre.parentNode) pre.replaceWith(figure);
    }
    for (const image of root.querySelectorAll('p > img:only-child')) {
      const p = image.parentElement;
      if (p.textContent.trim()) continue;
      const figure = document.createElement('figure');
      figure.className = 'book-figure';
      image.replaceWith(figure);
      figure.append(image);
      if (image.title) {
        const caption = document.createElement('figcaption');
        caption.textContent = image.title;
        figure.append(caption);
      }
    }
  }
  window.BookVisuals = {render};
  new MutationObserver(() => {
    for (const figure of document.querySelectorAll('figure.book-diagram')) {
      const source = sources.get(figure);
      if (source) void draw(figure, source).then(image => {
        if (image.closest('[data-book-prose]')) {
          image.tabIndex = 0;
          image.setAttribute('role', 'button');
          image.setAttribute('aria-label', image.alt + (document.documentElement.lang === 'fa' ? ' · نمایش بزرگ' : ' · View full size'));
        }
      }).catch(() => { /* Keep the last successfully rendered diagram. */ });
    }
  }).observe(document.documentElement, {attributes:true, attributeFilter:['data-theme']});
  document.addEventListener('DOMContentLoaded', () => {
    const prose = document.querySelector('[data-book-prose]');
    if (!prose) return;
    const enable = () => { for (const image of prose.querySelectorAll('img:not(a img)')) {
      image.tabIndex=0;image.setAttribute('role','button');image.setAttribute('aria-label',(image.alt||'Image')+' · '+(document.documentElement.lang==='fa'?'نمایش بزرگ':'View full size'));
    }};
    void render(prose).then(enable);
    prose.addEventListener('keydown', event => {
      if ((event.key==='Enter'||event.key===' ') && event.target.matches('img[role=button]')) {event.preventDefault();event.target.click();}
    });
    prose.addEventListener('click', event => {
      const image = event.target.closest('img');
      if (!image || image.closest('a')) return;
      const dialog = document.createElement('dialog');
      dialog.className = 'book-image-dialog';
      const close = document.createElement('button');
      close.textContent = document.documentElement.lang === 'fa' ? 'بستن' : 'Close';
      const full = image.cloneNode();
      full.removeAttribute('style');
      const fullWidth = Number(image.getAttribute('width')) || image.naturalWidth;
      if (fullWidth) full.style.width = fullWidth + 'px';
      dialog.append(close, full);
      close.onclick = () => dialog.close();
      dialog.onclose = () => dialog.remove();
      document.body.append(dialog);
      dialog.showModal();
    });
  });
})();
