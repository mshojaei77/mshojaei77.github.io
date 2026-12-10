// Focused browser acceptance for changed, ordinary Markdown articles.
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const routes = JSON.parse(fs.readFileSync('/tmp/publication-article-routes.json','utf8'));
const origin = process.env.SITE_ORIGIN || 'http://127.0.0.1:8765';
const host = 'https://mshojaei77.github.io';
const output = '/tmp/publication-screenshots';
const pairs = fs.readFileSync('_data/languages.yml','utf8');
fs.mkdirSync(output,{recursive:true});
assert(routes.length > 0, 'No changed articles selected');
(async () => {
  const browser = await chromium.launch({headless:true});
  try {
    for (const {route,lang} of routes) {
      for (const width of [375,1440]) {
        const page = await browser.newPage({viewport:{width,height:900},colorScheme:'light'});
        const errors = [];
        page.on('pageerror', e => errors.push(e.message));
        // External services are not a deterministic browser-test dependency.
        await page.route('**/*', req => new URL(req.request().url()).origin === origin ? req.continue() : req.abort());
        assert((await page.goto(origin+route,{waitUntil:'domcontentloaded'})).ok(),route);
        await page.evaluate(()=>document.fonts.ready);
        assert.equal(await page.locator('html').getAttribute('lang'),lang);
        assert.equal(await page.locator('html').getAttribute('dir'),lang==='fa'?'rtl':'ltr');
        assert.equal(await page.locator('main h1').count(),1);
        assert.equal(await page.locator('link[rel=canonical]').getAttribute('href'),host+route);
        assert((await page.title()).trim());
        const pair = [...pairs.matchAll(/^- en: "([^"]+)"\n  fa: "([^"]+)"/gm)].find(m=>m[1]===route||m[2]===route);
        if(pair) {
          const other=lang==='en'?pair[2]:pair[1];
          assert.equal(await page.locator('link[hreflang="'+(lang==='en'?'fa':'en')+'"]').getAttribute('href'),host+other);
          assert.equal(await page.locator('.language-switch a[href="'+other+'"]').count(),1);
        }
        const checkOverflow=async()=>assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),route+' overflow at '+width);
        await checkOverflow();
        const refs=await page.locator('main a[href], main img[src]').evaluateAll(nodes=>nodes.map(e=>({url:e.href||e.src,tag:e.tagName,alt:e.getAttribute('alt')})));
        for(const ref of refs){
          const url=new URL(ref.url);
          if(ref.tag==='IMG') assert(ref.alt!==null,route+' image missing alt attribute');
          if(url.origin!==origin&&url.origin!==host)continue;
          const relative=decodeURIComponent(url.pathname).replace(/^\/+/,'');
          let target=path.resolve('_site',relative);
          if(fs.existsSync(target)&&fs.statSync(target).isDirectory())target=path.join(target,'index.html');
          assert(fs.existsSync(target),route+' broken local reference '+url.pathname);
          if(url.pathname===route&&url.hash)assert(await page.evaluate(id=>!!document.getElementById(id),decodeURIComponent(url.hash.slice(1))),route+' missing anchor '+url.hash);
        }
        const label=output+'/'+route.replace(/^\/|\/$/g,'').replaceAll('/','-')+'-'+width;
        await page.screenshot({path:label+'.png',fullPage:true});
        await page.locator('#site-theme').click();
        assert.equal(await page.locator('html').getAttribute('data-theme'),'dark');
        await checkOverflow();
        assert.deepEqual(errors,[],route+' browser errors');
        await page.close();
      }
    }
    console.log('Focused article browser checks passed for '+routes.length+' route(s).');
  } finally { await browser.close(); }
})().catch(error=>{console.error(error);process.exitCode=1;});
