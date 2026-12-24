const {chromium} = require('playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const origin = process.env.SITE_ORIGIN || 'http://127.0.0.1:8765';
(async () => {
  const browser = await chromium.launch();
  try {
    for (const width of [390, 1440]) for (const theme of ['light', 'dark']) {
      const context = await browser.newContext({viewport:{width,height:900},colorScheme:theme});
      const page = await context.newPage();
      const errors = [];
      page.on('pageerror', e => errors.push(e.message));
      for (const route of ['/', '/writing/', '/book/', '/book/embeddings-search/', '/roadmap/', '/about/', '/fa/', '/fa/writing/', '/fa/book/', '/fa/roadmap/', '/fa/about/']) {
        const response = await page.goto(origin + route);
        assert(response.ok(), route);
        if (await page.locator('html').getAttribute('data-theme') !== theme) await page.locator('#site-theme').click();
        await page.evaluate(() => document.fonts.ready);
        const art = page.locator('img.journal-art');
        if (await art.count()) {
          for (const image of await art.all()) {
            assert((await image.getAttribute('src')).startsWith('/assets/img/atlas/'), route + ' artwork source');
          }
          await art.first().evaluate(async image => { image.loading = 'eager'; await image.decode(); });
        }
        assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1), route + ' overflow');
        if (route === '/' || route === '/fa/') {
          assert.equal(await page.locator('.home-focus').count(), 0, 'redundant hero topics');
          assert.equal(await page.locator('.featured-work .project-icon').count(), 4, 'project icons');
        }
        if (route === '/writing/' || route === '/fa/writing/') {
          assert.equal(await page.locator('.journal-topics, .writing-list .journal-art, .writing-list .post-topic-icon').count(), 0, 'duplicate writing artwork');
        }
        if (route === '/fa/book/') {
          assert.equal(await page.locator('.book-contents img').count(), 0, 'duplicate contents artwork');
          assert.match(await page.locator('.book-contents').innerText(), /مقدمه: مهندسی مدرن/);
        }
        if (route === '/roadmap/') assert.equal(await page.locator('.roadmap-map__node .uicon').count(), 0, 'redundant roadmap icons');
        await page.evaluate(() => document.fonts.ready);
        assert(await page.evaluate(() => document.fonts.check('16px "Journal Uicons"')), 'Uicons font');

        if (width < 700) {
          await page.locator('.journal-menu').click();
          assert.equal(await page.locator('.journal-menu').getAttribute('aria-expanded'), 'true');
          await page.keyboard.press('Escape');
        }
        if (process.env.JOURNAL_SCREENSHOTS && ['/', '/book/', '/book/embeddings-search/', '/fa/'].includes(route)) {
          fs.mkdirSync(process.env.JOURNAL_SCREENSHOTS, {recursive:true});
          await page.screenshot({path:path.join(process.env.JOURNAL_SCREENSHOTS, (route.replaceAll('/','_') || 'home') + '-' + width + '-' + theme + '.png')});
        }
      }
      assert.deepEqual(errors, []);
      await context.close();
    }
    console.log('Journal routes, themes, mobile navigation and overflow passed.');
  } finally { await browser.close(); }
})().catch(e => {console.error(e);process.exitCode=1;});
