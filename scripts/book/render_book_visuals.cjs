// Static export renderer. Playwright is installed only for books using visuals.
const fs = require('node:fs');
const path = require('node:path');
const { chromium } = require('playwright');
const root = path.resolve(__dirname, '../..');
(async () => {
  const jobs = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
  const browser = await chromium.launch({headless:true});
  try {
    const page = await browser.newPage({viewport:{width:1600,height:1000}});
    await page.route('**/*', route => route.abort());
    for (const [name, job] of Object.entries(jobs)) {
      if (!/^book-diagrams\/[a-f0-9]{64}\.png$/.test(name)) throw Error('Invalid visual output');
      const output = path.join(process.argv[3], name);
      fs.mkdirSync(path.dirname(output), {recursive:true});
      await page.goto('about:blank');
      if (job.kind === 'mermaid') {
        if (job.source.length > 25000 || /%%\s*\{|^\s*---|<\s*\/?[a-z]/im.test(job.source))
          throw Error('Unsafe Mermaid source');
        await page.setContent('<html><body style="margin:0;background:#f4efe4"><div id="diagram"></div></body></html>');
        await page.addScriptTag({path:path.join(root,'assets/vendor/mermaid/mermaid.min.js')});
        await page.addScriptTag({path:path.join(root,'assets/js/book-mermaid-theme.js')});
        await page.evaluate(async source => {
          mermaid.initialize(BookMermaidTheme.config('light', /[\u0600-\u06ff]/.test(source) ? 'fa' : 'en'));
          const {svg} = await mermaid.render('export-diagram', source);
          // The renderer runs in an isolated browser page with no network access.
          document.getElementById('diagram').innerHTML = BookMermaidTheme.decorate(svg);
        }, job.source);
        await page.locator('#diagram svg').screenshot({path:output, animations:'disabled'});
      } else if (job.kind === 'gif') {
        const data = 'data:image/gif;base64,' + fs.readFileSync(job.source).toString('base64');
        const png = await page.evaluate(async data => {
          const image = new Image(); image.src=data; await image.decode();
          const canvas=document.createElement('canvas');canvas.width=image.naturalWidth;canvas.height=image.naturalHeight;
          canvas.getContext('2d').drawImage(image,0,0);
          return canvas.toDataURL('image/png').split(',')[1];
        }, data);
        fs.writeFileSync(output, Buffer.from(png,'base64'));
      } else throw Error('Unknown visual kind');
    }
  } finally { await browser.close(); }
})().catch(error => { console.error(error.message); process.exitCode=1; });
