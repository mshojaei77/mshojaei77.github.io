/* Shared book/Studio visual rendering. SVG diagrams are displayed as images. */
(function () {
  let loading, sequence = 0;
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
  async function render(root) {
    const blocks = [...root.querySelectorAll('pre code.language-mermaid, pre.language-mermaid code, .language-mermaid pre code')];
    for (const code of blocks) {
      const pre = code.closest('pre'), source = code.textContent;
      const figure = document.createElement('figure');
      figure.className = 'book-diagram';
      try {
        if (source.length > 25000 || /%%\s*\{|^\s*---|<\s*\/?[a-z]/im.test(source))
          throw Error('Diagram configuration directives and HTML labels are disabled.');
        const engine = await mermaid();
        engine.initialize({startOnLoad:false, securityLevel:'strict', htmlLabels:false,
          flowchart:{htmlLabels:false}, maxTextSize:25000, suppressErrorRendering:true});
        const result = await engine.render('book-diagram-' + (++sequence), source);
        const image = document.createElement('img');
        image.src = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(result.svg);
        image.alt = 'Mermaid diagram';
        figure.append(image);
      } catch (error) {
        const warning = document.createElement('p');
        warning.className = 'diagram-error';
        warning.textContent = 'Mermaid: ' + (error.message || 'Invalid diagram');
        figure.append(warning, pre.cloneNode(true));
      }
      pre.replaceWith(figure);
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
      dialog.append(close, full);
      close.onclick = () => dialog.close();
      dialog.onclose = () => dialog.remove();
      document.body.append(dialog);
      dialog.showModal();
    });
  });
})();
