const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const origin = process.env.SITE_ORIGIN || 'http://127.0.0.1:8765';

(async () => {
  const browser = await chromium.launch({ headless: true });
  try {
    for (const width of [390, 768, 1024, 1440, 1920]) {
      for (const theme of ['light', 'dark']) {
        const context = await browser.newContext({ viewport: { width, height: 900 }, colorScheme: theme, permissions: ['clipboard-read', 'clipboard-write'] });
        const page = await context.newPage();
        const errors = [];
        page.on('pageerror', error => errors.push(error.message));
        page.on('response', response => { if (response.status() >= 400) errors.push(response.url()); });
        await page.goto(origin + '/book/');
        if (theme === 'dark' && await page.locator('html').getAttribute('data-theme') !== 'dark') await page.locator('#site-theme').click();
        if (process.env.BOOK_SCREENSHOTS) {
          fs.mkdirSync(process.env.BOOK_SCREENSHOTS, {recursive:true});
          await page.screenshot({path:path.join(process.env.BOOK_SCREENSHOTS, 'home-' + width + '-' + theme + '.png')});
        }
        assert(await page.locator('[data-start-reading]').isVisible());
        assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1));
        const response = await page.goto(origin + '/book/embeddings-search.html');
        assert(response.ok());
        if (theme === 'dark' && await page.locator('html').getAttribute('data-theme') !== 'dark') {
          await page.locator('#site-theme').click();
        }
        assert.equal(await page.locator('html').getAttribute('data-theme'), theme);
        assert.equal(await page.locator('h1').count(), 1);
        if (process.env.BOOK_SCREENSHOTS) await page.screenshot({path:path.join(process.env.BOOK_SCREENSHOTS, 'chapter-' + width + '-' + theme + '.png')});
        if (width < 1200) {
          await page.locator('[data-open-navigation]').focus();
          await page.keyboard.press('Enter');
          assert.equal(await page.locator('[role="dialog"]').count(), 1);
        }
        await page.locator('#book-search').fill('retrieval-augmented');
        await page.locator('[data-book-results] a').filter({hasText:'Retrieval-Augmented'}).first().waitFor();
        assert((await page.locator('[data-book-results] a').allTextContents()).some(t => t.includes('Retrieval-Augmented')));
        if (width < 1200) {
          await page.keyboard.press('Escape');
          assert(await page.locator('[data-open-navigation]').evaluate(el => el === document.activeElement));
          await page.locator('[data-open-sections]').click();
        }
        assert(await page.locator('[data-book-toc] a').count() > 5);
        if (width < 1200) await page.keyboard.press('Escape');
        await page.locator('[data-focus-mode]').click();
        assert.equal(await page.locator('[data-focus-mode]').getAttribute('aria-pressed'), 'true');
        await page.locator('[data-focus-mode]').click();
        await page.locator('button[data-text-size]').click();
        assert.equal(await page.locator('.book-reader').getAttribute('data-text-size'), '1');
        for (const image of await page.locator('.book-prose img').all()) {
          await image.scrollIntoViewIfNeeded();
          await image.evaluate(img => img.decode());
        }
        const images = await page.locator('.book-prose img').evaluateAll(imgs => imgs.map(i => ({
          alt: i.alt, loaded: i.complete && i.naturalWidth > 0
        })));
        assert(images.length && images.every(i => i.alt && i.loaded));
        await page.locator('.code-copy').first().click();
        await page.locator('.code-copy').filter({hasText: 'Copied'}).first().waitFor();
        assert((await page.evaluate(() => navigator.clipboard.readText())).length > 0);
        assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth + 1));
        assert.deepEqual(errors, []);
        await context.close();
      }
    }
    const page = await browser.newPage();
    await page.goto(origin + '/fa/book/');
    assert.equal(await page.locator('html').getAttribute('dir'), 'rtl');
    assert(await page.locator('header .language-switch a[href="/book/"]').isVisible());
    await page.close();
    console.log('Book reader browser checks passed.');
  } finally { await browser.close(); }
})().catch(error => { console.error(error); process.exitCode = 1; });
