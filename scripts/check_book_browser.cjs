const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const origin = process.env.SITE_ORIGIN || 'http://127.0.0.1:8765';

(async () => {
  const browser = await chromium.launch({ headless: true });
  try {
    for (const width of [375, 768, 1280]) {
      for (const theme of ['light', 'dark']) {
        const context = await browser.newContext({ viewport: { width, height: 900 }, colorScheme: theme });
        const page = await context.newPage();
        const errors = [];
        page.on('pageerror', error => errors.push(error.message));
        page.on('response', response => { if (response.status() >= 400) errors.push(response.url()); });
        const response = await page.goto(origin + '/book/ch5.html');
        assert(response.ok());
        if (theme === 'dark' && await page.locator('html').getAttribute('data-theme') !== 'dark') {
          await page.locator('#site-theme').click();
        }
        assert.equal(await page.locator('html').getAttribute('data-theme'), theme);
        assert.equal(await page.locator('h1').count(), 1);
        await page.locator('#book-search').fill('reciprocal rank');
        await page.locator('[data-book-results] a').first().waitFor();
        assert((await page.locator('[data-book-results] a').allTextContents()).some(t => t.includes('Retrieval-Augmented')));
        await page.locator('.book-toc summary').click();
        assert(await page.locator('[data-book-toc] a').count() > 5);
        const images = await page.locator('.book-prose img').evaluateAll(imgs => imgs.map(i => ({
          alt: i.alt, loaded: i.complete && i.naturalWidth > 0
        })));
        assert(images.length && images.every(i => i.alt && i.loaded));
        await page.locator('.code-copy').first().click();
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
