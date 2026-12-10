const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const out = '/tmp/publication-screenshots';
const origin = process.env.SITE_ORIGIN || 'http://127.0.0.1:8765';
const postCounts={en:0,fa:0};for(const name of fs.readdirSync('_posts')){const text=fs.readFileSync('_posts/'+name,'utf8');const lang=text.split(/\r?\n---/)[0].match(/^lang:\s*(en|fa)\s*$/m)?.[1];if(lang)postCounts[lang]++;}
fs.mkdirSync(out, { recursive: true });
(async () => {
  const browser = await chromium.launch({ headless: true });
  let count = 0;
  try {
    for (const width of [360, 375, 390, 768, 1024, 1440, 1920]) for (const colorScheme of ['light', 'dark']) {
      const context = await browser.newContext({ viewport: { width, height: 900 }, colorScheme, deviceScaleFactor: 1 });
      const page = await context.newPage();
      const results = [];
      for (const lang of ['en', 'fa']) {
        const route = lang === 'fa' ? '/fa/' : '/';
        const response = await page.goto(origin + route, { waitUntil: 'networkidle' });
        assert(response.ok(), route);
        await page.evaluate(() => document.fonts.ready);
        // Assert both theme changes synchronously, before any animation could settle.
        const immediate=await page.evaluate(()=>{
          const root=document.documentElement,button=document.querySelector('#site-theme'),cards=[...document.querySelectorAll('.featured-work,.home-connect .entry-card')];
          const states=[];
          for(let i=0;i<2;i++){button.click();const dark=root.dataset.theme==='dark';states.push({mode:root.dataset.theme,correct:cards.every(c=>getComputedStyle(c).backgroundColor===(dark?'rgb(28, 28, 28)':'rgb(255, 253, 248)')&&getComputedStyle(c.querySelector('.meta')).color===(dark?'rgb(184, 178, 168)':'rgb(98, 96, 90)')),transitions:cards.map(c=>getComputedStyle(c).transitionProperty)});}
          return states;
        });
        assert(immediate.every(s=>s.correct&&s.transitions.every(t=>!t.includes('background-color')&&t!=='all')),JSON.stringify(immediate));
        assert.equal(await page.locator('html').getAttribute('data-theme'), 'light');
        await page.locator('#site-theme').click();
        assert.equal(await page.locator('html').getAttribute('data-theme'), 'dark');
        await page.reload();
        assert.equal(await page.locator('html').getAttribute('data-theme'), 'dark');
        await page.locator('#site-theme').click();
        assert.equal(await page.locator('html').getAttribute('data-theme'), 'light');
        const facts = await page.evaluate(() => {
          const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
          const computed = s => getComputedStyle($(s));
          const switcher = $('.language-switch');
          const boxes = [...switcher.children].map(x => x.getBoundingClientRect());
          const nav = $('header nav').getBoundingClientRect();
          const toggle = switcher.getBoundingClientRect();
          const intersects = nav.left < toggle.right && nav.right > toggle.left && nav.top < toggle.bottom && nav.bottom > toggle.top;
          const sections = $$('[data-home-section]').map(s => [s.dataset.homeSection, s.querySelectorAll('.entry-card').length]);
          const grid = $$('[data-home-section="latest"] .entry-card').map(x => Math.round(x.getBoundingClientRect().top));
          return {
            lang: document.documentElement.lang, dir: document.documentElement.dir,
            version: document.body.dataset.layoutVersion, title: document.title,
            overflow: document.documentElement.scrollWidth > innerWidth + 1,
            navLinks: $$('header nav a').length, projectsRoute: $$('header nav a').find(a => ['Projects','پروژه‌ها'].includes(a.textContent.trim()))?.getAttribute('href') || null, ctas: $$('.quick-links .action').length,
            switchGap: boxes[1].left - boxes[0].right, intersects,
            switchUnderline: getComputedStyle($('.language-switch a')).textDecorationLine,
            buttonUnderline: computed('.action').textDecorationLine,
            cardUnderline: computed('.entry-card h3 a').textDecorationLine,
            fonts: ['body','h1','.eyebrow','.lede','header nav','.action','.entry-card h3','.entry-card p'].map(s=>computed(s).fontFamily),
            fontLoaded: [...document.fonts].some(f=>f.family === 'Vazirmatn' && f.status === 'loaded'),
            sections, grid, startPresent: !!$('.home-start, [data-home-section="start"]'), work: $$('.featured-work h3 a').map(a=>a.getAttribute('href')), email: !!$('.home-connect a[href^="mailto:"]'), labels: [...switcher.children].map(x=>x.textContent.trim()), topBorder: getComputedStyle($('.site-header')).borderTopWidth,
            latest: $$('.home-latest .entry-card h3 a').map(a=>a.getAttribute('href')),
            hero: $('.home-hero .hero-tagline').textContent.trim(), intro: $('.home-hero .lede').textContent.trim(),
            featuredBorder: getComputedStyle($('.home-latest .latest-featured')).borderInlineStartWidth,
            projectArrows: $$('.featured-work .project-arrow').map(e=>({parent:e.parentElement.tagName,position:getComputedStyle(e).position,rect:e.getBoundingClientRect().toJSON(),title:e.parentElement.getBoundingClientRect().toJSON()})),
            projectStack: (()=>{const e=$('.project-stack'),r=e.getBoundingClientRect(),first=e.firstElementChild.getBoundingClientRect();return {direction:getComputedStyle(e).direction,justify:getComputedStyle(e).justifyContent,left:r.left,right:r.right,firstLeft:first.left,firstRight:first.right};})(),
            community: (()=>{const e=$('.home-connect-grid .contact-panel:last-child .contact-actions'),a=e.querySelector('a'),r=e.getBoundingClientRect(),first=a.getBoundingClientRect();return {direction:getComputedStyle(e).direction,justify:getComputedStyle(e).justifyContent,left:r.left,right:r.right,firstLeft:first.left,firstRight:first.right,external:e.querySelectorAll('a[href^="https://"] span[aria-hidden="true"]').length,rssArrow:e.querySelector('a[href="/feed.xml"] span')!==null};})(),
            snapshot: (()=>{const e=$('.project-snapshot time');return {text:e.textContent.trim(),datetime:e.dateTime,dir:e.dir};})(),
            heroLinks: $$('.home-hero .quick-links a').map(a=>a.getAttribute('href')),
            rss: !!$('footer a[href="/feed.xml"]'),
            internal: $$('main .entry-card a').map(a=>a.getAttribute('href')).filter(x=>x.startsWith('/')),
            og: $('meta[property="og:image"]').content,
            json: JSON.parse($('script[type="application/ld+json"]').textContent)
          };
        });
        assert.equal(facts.lang, lang); assert.equal(facts.dir, lang === 'fa' ? 'rtl' : 'ltr');
        assert.equal(facts.version, 'publication-4');
        assert(!facts.overflow, width + ' ' + lang + ' overflow');
        assert(!facts.intersects, width + ' ' + lang + ' nav overlap');
        assert(facts.switchGap > 0, 'language toggle spacing');
        for (const line of [facts.switchUnderline, facts.buttonUnderline, facts.cardUnderline]) assert.equal(line, 'none');
        assert.equal(facts.navLinks, 5); assert.equal(facts.projectsRoute, lang === 'fa' ? '/fa/work/' : '/work/'); assert.equal(facts.ctas, 2); assert(facts.rss);
        const latestCount=Math.min(3,postCounts[lang]);
        assert.deepEqual(facts.sections.map(x=>x[0]),latestCount?['latest','work','elsewhere']:['work','elsewhere']);
        assert(!facts.startPresent,'Start here must be absent');
        assert.equal(facts.latest.length,latestCount);
        if(latestCount>1)assert.equal(new Set(facts.grid).size,latestCount,'Latest writing rows must stack');
        assert.equal(facts.sections.at(-1)[1],2);assert.deepEqual(facts.work,['ReActMCP','ParsiEval','SubTrans-Ollama','invoice-to-pay-agent'].map(n=>'https://github.com/mshojaei77/'+n));assert.equal(facts.sections.find(x=>x[0]==='work')[1],4);assert(facts.email);assert.deepEqual(facts.labels,['English','فارسی']);assert.equal(facts.topBorder,'0px');
        assert.equal(facts.latest.length,new Set(facts.latest).size);
        assert.equal(facts.latest.length?await page.locator('.latest-featured').count():0,facts.latest.length?1:0);
        assert.equal(facts.featuredBorder,'1px');
        assert(facts.projectArrows.every(a=>a.parent==='A'&&a.position!=='absolute'&&Math.abs(a.rect.top+a.rect.height/2-(a.title.top+a.title.height/2))<12),'project arrow must sit in its title row');
        assert.equal(facts.projectStack.direction,lang==='fa'?'rtl':'ltr');
        assert.equal(facts.projectStack.justify,'flex-start');
        assert(lang==='fa'?facts.projectStack.firstRight>=facts.projectStack.right-2:facts.projectStack.firstLeft<=facts.projectStack.left+2,'technology tags align to inline-start');
        assert.equal(facts.community.direction,lang==='fa'?'rtl':'ltr');
        assert.equal(facts.community.justify,'flex-start');
        assert(lang==='fa'?facts.community.firstRight>=facts.community.right-2:facts.community.firstLeft<=facts.community.left+2,'community links align to inline-start');
        assert.equal(facts.community.external,2);assert.equal(facts.community.rssArrow,false);
        assert.deepEqual(facts.snapshot,{text:lang==='fa'?'۲۰۲۶-۱۱-۲۷':'2026-11-27',datetime:'2026-11-27',dir:'ltr'});
        if(lang==='fa'){assert.equal(facts.hero,'ساخت سیستم‌های هوش مصنوعی؛ روایتِ پشت صحنه');assert.equal(facts.intro,'دربارهٔ معماری ایجنت‌ها، خطاهای پنهان RAG، بنچمارک مدل‌ها و چالش‌های اجرای هوش مصنوعی روی داده‌های فارسی می‌نویسم.');}
        else assert.equal(facts.hero,'Building AI systems that survive production.');
        assert.deepEqual(facts.heroLinks,lang==='fa'?['/fa/writing/','/fa/about/']:['/writing/','/about/']);
        assert(facts.latest.every(x=>x.startsWith(lang==='fa'?'/fa/writing/':'/writing/')));assert.equal(await page.locator('.latest-featured').count(),latestCount?1:0);assert.equal(await page.locator('.home-latest .read-time').count(),latestCount);assert.equal(await page.locator('.home-focus .topic-pill').count(),3);assert.equal(await page.locator('.project-stack').count(),4);assert.equal(await page.locator('.work-link').count(),0);assert(await page.evaluate(()=>{const a=document.querySelector('header .wrap').getBoundingClientRect(),b=document.querySelector('main.wrap').getBoundingClientRect();return Math.abs(a.left-b.left)<1&&Math.abs(a.width-b.width)<1;}));
        if (lang === 'fa') {
          assert(facts.fontLoaded, 'self-hosted Persian font did not load');
          assert(facts.fonts.every(x=>x.startsWith('Vazirmatn')), JSON.stringify(facts.fonts));
          assert(facts.internal.every(x=>x.startsWith('/fa/')||x==='/feed.xml'), JSON.stringify(facts.internal));
          assert(facts.title.includes('محمد شجاعی | مهندس هوش مصنوعی'));
        }
        assert.equal(facts.json['@graph'][0].inLanguage, lang);
        assert(facts.og.endsWith('/assets/img/social-card.png'));
        const img = await page.evaluate(async () => { const i = new Image(); i.src='/assets/img/social-card.png'; await i.decode(); return [i.naturalWidth,i.naturalHeight]; });
        assert.deepEqual(img, [1200,630]);
        if(colorScheme==='dark'){await page.locator('#site-theme').click();assert.equal(await page.locator('html').getAttribute('data-theme'),'dark');}
        assert(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'theme overflow');
        const visual=await page.evaluate(()=>{
          const rgb=c=>c.match(/[\d.]+/g).slice(0,3).map(Number);
          const lum=c=>rgb(c).map(n=>n/255).map(n=>n<=.04045?n/12.92:((n+.055)/1.055)**2.4).reduce((a,n,i)=>a+n*[.2126,.7152,.0722][i],0);
          const bg=el=>{for(let p=el;p;p=p.parentElement){const c=getComputedStyle(p).backgroundColor;if(c!=='rgba(0, 0, 0, 0)'&&c!=='transparent')return c;}return getComputedStyle(document.documentElement).backgroundColor;};
          const meta=[...document.querySelectorAll('.home-hero .eyebrow,.home-focus,.entry-card .meta,.project-stars,.project-snapshot,footer,footer a')].map(e=>{const s=getComputedStyle(e),back=bg(e),a=lum(s.color),b=lum(back);return {text:e.textContent.trim().slice(0,80),size:parseFloat(s.fontSize),contrast:(Math.max(a,b)+.05)/(Math.min(a,b)+.05),fg:s.color,bg:back};});
          const contacts=[...document.querySelectorAll('.home-connect-grid .entry-card,.home-work-grid .entry-card')].map(e=>{const r=e.getBoundingClientRect();return [Math.round(r.top),Math.round(r.height),e.parentElement.className];});
          return {meta,contacts,footerTargets:[...document.querySelectorAll('footer a')].map(a=>a.getBoundingClientRect().height),dates:[...document.querySelectorAll('.home-latest time')].map(t=>[t.textContent.trim(),t.dateTime]),themeLabel:document.querySelector('#site-theme').getAttribute('aria-label'),background:getComputedStyle(document.documentElement).backgroundColor,bodyBg:getComputedStyle(document.body).backgroundColor,footerText:document.querySelector('footer .foot>div').textContent};
        });
        assert(visual.meta.every(({size,contrast})=>size>=13&&contrast>=4.5),JSON.stringify(visual.meta.filter(({size,contrast})=>size<13||contrast<4.5)));
        assert(visual.footerTargets.every(h=>h>=44),'footer target too small');
        assert.equal(visual.background,visual.bodyBg);assert(visual.themeLabel.includes(lang==='fa'?(colorScheme==='dark'?'روشن':'تاریک'):(colorScheme==='dark'?'light':'dark')));
        if(lang==='fa'){assert(visual.dates.every(([s,d])=>/^[۰-۹]{4}-[۰-۹]{2}-[۰-۹]{2}$/.test(s)&&/^\d{4}-\d{2}-\d{2}/.test(d)));assert(/[۰-۹]{4}/.test(visual.footerText));}
        for(const grid of ['home-connect-grid','home-work-grid']){const cards=visual.contacts.filter(r=>r[2]===grid);for(const y of new Set(cards.map(r=>r[0])))assert.equal(new Set(cards.filter(r=>r[0]===y).map(r=>r[1])).size,1,'cards must stretch equally: '+grid);}
        await page.screenshot({path:out+'/'+lang+'-'+width+'-'+colorScheme+'.png',fullPage:true});
        await page.locator('.language-switch a').click();
        await page.waitForURL(origin+(lang==='en'?'/fa/':'/'));
        if(colorScheme==='dark')await page.locator('#site-theme').click();
        results.push(facts.sections); count++;
      }
      assert(results.every(r=>!r.some(x=>x[0]==='start')));
      await context.close();
    }
    for (const lang of ['en','fa']) for (const width of [375,1440]) {
      const aboutContext=await browser.newContext({viewport:{width,height:900},colorScheme:'light'});
      const aboutPage=await aboutContext.newPage();
      const route=lang==='fa'?'/fa/about/':'/about/';
      const response=await aboutPage.goto(origin+route,{waitUntil:'networkidle'});
      assert(response.ok(),route+' should load');
      await aboutPage.evaluate(()=>document.fonts.ready);
      const facts=await aboutPage.evaluate(()=>({
        lang:document.documentElement.lang,
        dir:document.documentElement.dir,
        title:document.title,
        canonical:document.querySelector('link[rel=canonical]')?.href,
        robots:document.querySelector('meta[name=robots]')?.content||'',
        overflow:document.documentElement.scrollWidth>innerWidth+1,
        h1Count:document.querySelectorAll('main > article.article-content h1').length,
        projectsRoute:[...document.querySelectorAll('header nav a')].find(a=>['Projects','پروژه‌ها'].includes(a.textContent.trim()))?.getAttribute('href')||null,
        faFontLoaded:[...document.fonts].some(f=>f.family==='Vazirmatn'&&f.status==='loaded')
      }));
      assert.equal(facts.lang,lang);assert.equal(facts.dir,lang==='fa'?'rtl':'ltr');
      assert(facts.title.includes(lang==='fa'?'دربارهٔ محمد شجاعی':'About Mohammad Shojaei'));
      assert.equal(facts.canonical,'https://mshojaei77.github.io'+route);
      assert(!facts.robots.toLowerCase().includes('noindex'));
      assert(!facts.overflow,width+' '+lang+' About overflow');assert.equal(facts.h1Count,1);
      assert.equal(facts.projectsRoute,lang==='fa'?'/fa/work/':'/work/');
      if(lang==='fa')assert(facts.faFontLoaded,'self-hosted Persian font did not load on About');
      const aboutText=await aboutPage.locator('main > article.article-content').innerText();
      for(const oldClaim of ['Building Production AI','LLM Engineering in Action','785','105-case','sub-250'])assert(!aboutText.includes(oldClaim),'stale or private claim remains: '+oldClaim);
      for(const theme of ['dark','light']){
        await aboutPage.locator('#site-theme').click();
        assert.equal(await aboutPage.locator('html').getAttribute('data-theme'),theme);
        assert(await aboutPage.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),width+' '+lang+' '+theme+' About overflow');
      }
      await aboutPage.screenshot({path:out+'/about-'+lang+'-'+width+'.png',fullPage:true});
      await aboutContext.close();
    }
    const p = await browser.newPage();
    const aboutLegacyResponse=await p.goto(origin+'/about.html',{waitUntil:'networkidle'});
    assert(aboutLegacyResponse.ok(),'legacy About URL should serve the profile before its browser redirect');
    await p.waitForURL(origin+'/about/');
    assert.equal(await p.locator('html').getAttribute('lang'),'en');
    assert.equal(await p.locator('link[rel=canonical]').getAttribute('href'),'https://mshojaei77.github.io/about/');
    assert.equal(await p.locator('meta[name=robots]').count(),0);
    assert((await p.locator('main > article.article-content').innerText()).includes('Applied AI Engineer'));
    for(const lang of ['en','fa']){
      const root=lang==='fa'?'/fa/':'/',archive=root+'writing/';
      await p.goto(origin+root);await p.locator('#site-search').click();await p.waitForURL(origin+archive+'?search=1');await p.locator('#writing-search').waitFor();
      assert.equal(await p.locator('#writing-search').evaluate(el=>document.activeElement===el),true);
      const all=p.locator('.writing-list .entry-card'),visible=p.locator('.writing-list .entry-card:visible');
      assert.equal(await all.count(),postCounts[lang]);assert.equal(await visible.count(),postCounts[lang]);
      await p.locator('#writing-search').fill('zz_no_article_123');assert.equal(await visible.count(),0);
      await p.locator('#writing-search').fill('');assert.equal(await visible.count(),postCounts[lang]);
      await p.locator('[data-topic="rag"]').click();const expected=await all.evaluateAll(rows=>rows.filter(r=>r.dataset.postTopics.split(' ').includes('rag')).length);assert.equal(await visible.count(),expected);
      await p.reload();assert.equal(await visible.count(),expected);assert.equal(await p.locator('[data-topic="rag"]').getAttribute('aria-pressed'),'true');
      await p.locator('#writing-kind').selectOption('tutorial');const tutorialCount=await all.evaluateAll(rows=>rows.filter(r=>r.dataset.articleKind==='tutorial'&&r.dataset.postTopics.split(' ').includes('rag')).length);assert.equal(await visible.count(),tutorialCount);assert.equal(new URL(p.url()).searchParams.get('kind'),'tutorial');
      await p.reload();assert.equal(await p.locator('#writing-kind').inputValue(),'tutorial');assert.equal(await visible.count(),tutorialCount);
      await p.locator('#writing-kind').selectOption('');assert.equal(await visible.count(),expected);
      await p.goto(origin+root);await p.locator('.home-focus a[href*="topic=systems"]').click();await p.locator('[data-topic="systems"][aria-pressed="true"]').waitFor();assert(await visible.evaluateAll(rows=>rows.every(r=>r.dataset.postTopics.split(' ').includes('systems'))));
      await p.goto(origin+root);await p.keyboard.press('Control+k');await p.waitForURL(origin+archive+'?search=1');assert.equal(await p.locator('#writing-search').evaluate(el=>document.activeElement===el),true);
    }
    for (const [route, seo, heading] of [['/roadmap.html','AI Engineer Roadmap 2026: From Python to Production AI','AI Engineer Roadmap 2026'],['/fa/roadmap/','نقشه راه مهندسی هوش مصنوعی ۲۰۲۶','نقشهٔ راه مهندسی هوش مصنوعی ۲۰۲۶']]) {
      assert((await p.goto(origin+route)).ok());
      assert((await p.title()).includes(seo));
      assert.equal(await p.locator('main h1').first().textContent(), heading);
      assert.equal(await p.locator('.roadmap-map__node').count(),10);
      assert.equal(await p.locator('a.roadmap-start').count(),1);
    }
    // Before: public baseline is independent of this PR. A network failure should
    // not block the site's own build; all screenshots are labelled by origin.
    const baselinePage=await browser.newPage({viewport:{width:375,height:900}});
    for(const route of ['/roadmap.html','/fa/roadmap/']) {
      const language=route.startsWith('/fa/')?'fa':'en';
      for(const width of [375,1440]) {
        try {
          await baselinePage.setViewportSize({width,height:900});
          const response=await baselinePage.goto('https://mshojaei77.github.io'+route,{waitUntil:'domcontentloaded',timeout:20000});
          if(!response?.ok()) throw Error('HTTP '+response?.status());
          await baselinePage.screenshot({path:out+'/roadmap-before-'+language+'-'+width+'.png',fullPage:true});
        } catch(error) {
          console.warn('Baseline screenshot unavailable for '+language+' '+width+': '+error.message);
        }
      }
    }
    await baselinePage.close();
    const roadmapPage=await browser.newPage({viewport:{width:375,height:900}});
    for(const route of ['/roadmap.html','/fa/roadmap/']) {
      const isFa=route.startsWith('/fa/');
      for(const width of [320,375,390,768,1024,1440]) {
        await roadmapPage.setViewportSize({width,height:900});
        assert((await roadmapPage.goto(origin+route)).ok());
        assert(await roadmapPage.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),route+' overflow at '+width);
        assert.equal(await roadmapPage.locator('.roadmap-map__node').count(),10);
        if(width<=620) {
          assert.equal(await roadmapPage.locator('.roadmap-specializations td').first().evaluate(e=>getComputedStyle(e).display),'block');
          assert.equal(await roadmapPage.locator('.roadmap-map__connector--fork svg').evaluate(e=>getComputedStyle(e).display),'none');
        }
        if(width===375||width===1440) {
          await roadmapPage.screenshot({path:out+'/roadmap-'+(isFa?'fa':'en')+'-'+width+'.png',fullPage:true});
        }
      }
      await roadmapPage.setViewportSize({width:1440,height:900});
      await roadmapPage.goto(origin+route+'#8-agents--harness-engineering');
      await roadmapPage.waitForFunction(() => document.querySelector('.roadmap-toc a[href="#8-agents--harness-engineering"]')?.getAttribute('aria-current')==='location');
      assert.equal(await roadmapPage.locator('.language-switch a').getAttribute('href'),(isFa?'/roadmap.html':'/fa/roadmap/')+'#8-agents--harness-engineering');
      assert(await roadmapPage.locator('.roadmap-toc').evaluate(e=>{const r=e.getBoundingClientRect();return r.top>=-1&&r.top<100;}),'roadmap TOC should remain sticky');
      await roadmapPage.locator('#site-theme').click();
      assert(await roadmapPage.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'roadmap theme overflow');
    }
    await roadmapPage.close();
    const isRetired = route => fs.existsSync('retired-posts/'+(route.startsWith('/fa/')?'fa':'en')+'-'+route.split('/').filter(Boolean).at(-1)+'.html');
    const checkSwitch = async (page,route,other,lang) => {
      const fallback=lang==='fa'?'/':'/fa/';
      assert.equal(await page.locator('.language-switch a').getAttribute('href'),isRetired(route)||isRetired(other)?fallback:other);
      if(isRetired(route)||isRetired(other))assert.equal(await page.locator('link[hreflang]').count(),0);
      if(isRetired(route))assert.equal(await page.locator('[data-retired-post]').count(),1);
    };
    for (const [old,route,other,lang] of [["/open_source_ai.html","/writing/open-source-ai/","/fa/writing/open-source-ai/","en"],["/fa/open-source-ai/","/fa/writing/open-source-ai/","/writing/open-source-ai/","fa"],["/resources.html","/writing/resources/","/fa/writing/resources/","en"],["/fa/resources/","/fa/writing/resources/","/writing/resources/","fa"],["/interview.html","/writing/interview/","/fa/writing/interview/","en"],["/fa/interview/","/fa/writing/interview/","/writing/interview/","fa"],["/mini_roadmap.html","/writing/mini-roadmap/","/fa/writing/mini-roadmap/","en"],["/fa/mini-roadmap/","/fa/writing/mini-roadmap/","/writing/mini-roadmap/","fa"],["/materials/Data_Preparation/","/writing/data-preparation/","/fa/writing/data-preparation/","en"],["/fa/materials/Data_Preparation/","/fa/writing/data-preparation/","/writing/data-preparation/","fa"],["/materials/Embeddings/","/writing/embeddings/","/fa/writing/embeddings/","en"],["/fa/materials/Embeddings/","/fa/writing/embeddings/","/writing/embeddings/","fa"],["/materials/Intro/","/writing/intro-to-llms/","/fa/writing/intro-to-llms/","en"],["/fa/materials/Intro/","/fa/writing/intro-to-llms/","/writing/intro-to-llms/","fa"],["/materials/Neural_Networks/","/writing/neural-networks/","/fa/writing/neural-networks/","en"],["/fa/materials/Neural_Networks/","/fa/writing/neural-networks/","/writing/neural-networks/","fa"],["/materials/Tokenization/","/writing/tokenization/","/fa/writing/tokenization/","en"],["/fa/materials/Tokenization/","/fa/writing/tokenization/","/writing/tokenization/","fa"],["/materials/Traditional_LMs/","/writing/traditional-language-models/","/fa/writing/traditional-language-models/","en"],["/fa/materials/Traditional_LMs/","/fa/writing/traditional-language-models/","/writing/traditional-language-models/","fa"],["/materials/Transformers/","/writing/transformers/","/fa/writing/transformers/","en"],["/fa/materials/Transformers/","/fa/writing/transformers/","/writing/transformers/","fa"]]) {
      assert((await p.goto(origin+old)).ok());
      await p.waitForURL(origin+route);
      assert.equal(await p.locator('html').getAttribute('dir'),lang==='fa'?'rtl':'ltr');
      await checkSwitch(p,route,other,lang);
      assert.equal(await p.locator('body').getAttribute('data-layout-version'),'publication-4');
    }
    for(const [old,route,other,lang] of [["/fa/market-analysis/","/fa/writing/market-analysis/","/writing/market-analysis/","fa"],["/market_analysis.html","/writing/market-analysis/","/fa/writing/market-analysis/","en"],["/fa/vector-databases/","/fa/writing/vector-databases/","/writing/vector-databases/","fa"],["/vector_dbs.html","/writing/vector-databases/","/fa/writing/vector-databases/","en"]]){
      assert((await p.goto(origin+old)).ok());
      await p.waitForURL(origin+route);
      assert.equal(await p.locator('html').getAttribute('lang'),lang);
      await checkSwitch(p,route,other,lang);
      assert.equal(await p.locator('header nav a[href="/research/"],header nav a[href="/fa/research/"]').count(),0);
    }
    const articleRoute = '/fa/writing/document-parsing/';
    const englishRoute = '/writing/document-parsing/';
    const faRetired = fs.existsSync('retired-posts/fa-document-parsing.html');
    const enRetired = fs.existsSync('retired-posts/en-document-parsing.html');
    for (const route of ['/', '/fa/', '/writing/', '/fa/writing/']) {
      assert((await p.goto(origin+route)).ok());
      const faCount = await p.locator('a[href="'+articleRoute+'"]').count();
      const enCount = await p.locator('a[href="'+englishRoute+'"]').count();
      if (faRetired) assert.equal(faCount, 0);
      else if (route === '/fa/writing/') assert.equal(faCount, 1);
      else if (route === '/fa/') assert(faCount <= 1);
      else assert.equal(faCount, 0);
      if (enRetired) assert.equal(enCount, 0);
      else if (route === '/writing/') assert.equal(enCount, 1);
      else if (route === '/') assert(enCount <= 1);
      else assert.equal(enCount, 0);
      assert.equal(await p.locator('a[href="/fa/writing/document-parsing-engineering/"]').count(),0);
    }
    for (const lang of enRetired ? [] : ['en']) for (const width of [375, 1440]) {
      const ctx = await browser.newContext({viewport:{width,height:900},colorScheme:'dark',acceptDownloads:true});
      const a = await ctx.newPage();
      const failures = [];
      a.on('pageerror', err => failures.push(err.message));
      assert((await a.goto(origin+(lang==='fa'?articleRoute:englishRoute))).ok());
      await a.evaluate(()=>document.fonts.ready);
      assert.equal(await a.locator('html').getAttribute('lang'),lang);
      assert.equal(await a.locator('html').getAttribute('dir'),lang==='fa'?'rtl':'ltr');
      const expectedSteps = ['contract','setup','native','ocr','tables','layout','structure','rtl','pipeline','evaluation','production','reading'];
      const steps = await a.locator('main h2[data-tutorial-step]').evaluateAll(nodes=>nodes.map(n=>n.dataset.tutorialStep));
      assert.deepEqual(steps, expectedSteps);
      assert.equal(await a.locator('main .article-toc a').count(), expectedSteps.length);
      const ids = await a.locator('main [id]').evaluateAll(nodes=>nodes.map(n=>n.id));
      assert.equal(ids.length, new Set(ids).size);
      for (let i=1;i<=57;i++) assert(ids.includes('section-'+i), 'legacy section anchor '+i);
      assert.equal(await a.locator('main .issue-table, main .notebook, main .sliders').count(),0);
      assert.equal(await a.locator('main pre code').count(),14);
      for(const file of ['requirements.txt','make_demo.py','parse_pdf.py']) {
        const path='/assets/examples/document-parsing/'+file;
        assert.equal(await a.locator('main a[href="'+path+'"][download]').count(),1);
        assert((await ctx.request.get(origin+path)).ok(), path);
      }
      assert(await a.evaluate(()=>document.documentElement.scrollWidth <= innerWidth+1), 'article horizontal overflow '+width);
      if (lang==='fa') assert(await a.evaluate(()=>[...document.fonts].some(f=>f.family==='Vazirmatn'&&f.status==='loaded')));
      assert.equal(await a.locator('html').getAttribute('data-theme'),'light');
      await a.locator('#site-theme').click();
      assert.equal(await a.locator('html').getAttribute('data-theme'),'dark');
      await a.reload();
      assert.equal(await a.locator('html').getAttribute('data-theme'),'dark');
      assert.deepEqual(failures,[]);
      await a.screenshot({path:out+'/document-parsing-'+lang+'-'+width+'.png',fullPage:false});
      await a.locator('.language-switch a').click();
      await a.waitForURL(origin+(faRetired?'/fa/':articleRoute));
      await ctx.close();
    }
    for (const width of [375, 1440]) {
      const ctx = await browser.newContext({viewport:{width,height:900}});
      const guide = await ctx.newPage();
      const failures = [];
      guide.on('pageerror', err => failures.push(err.message));
      assert((await guide.goto(origin+articleRoute)).ok());
      await guide.evaluate(()=>document.fonts.ready);
      assert.equal(await guide.locator('html').getAttribute('lang'),'fa');
      assert.equal(await guide.locator('html').getAttribute('dir'),'rtl');
      assert.equal(await guide.locator('main article h1').count(),1);
      await checkSwitch(guide,articleRoute,englishRoute,'fa');
      assert.equal(await guide.locator('link[rel=canonical]').getAttribute('href'),'https://mshojaei77.github.io'+articleRoute);
      assert(await guide.evaluate(()=>document.documentElement.scrollWidth <= innerWidth+1), 'Persian article horizontal overflow '+width);
      assert(await guide.evaluate(()=>[...document.fonts].some(f=>f.family==='Vazirmatn'&&f.status==='loaded')));
      assert((await guide.locator('main > article.article-content').innerText()).length>1000);
      assert.deepEqual(failures,[]);
      await guide.screenshot({path:out+'/document-parsing-fa-'+width+'.png'});
      await ctx.close();
    }
    assert((await p.goto(origin+'/fa/writing/document-parsing-engineering/')).ok());
    await p.waitForURL(origin+articleRoute);
    assert((await p.goto(origin+'/fa/writing/document-parsing-fa-review-v7/')).ok());
    await p.waitForURL(origin+articleRoute);
    assert((await p.goto(origin+articleRoute)).ok());
    assert.equal(await p.locator('main h1').count(),1);
    assert((await p.locator('main > article.article-content').innerText()).length>1000,'canonical Persian article content');
    for(const [route,removed] of [[englishRoute,enRetired]]) if(removed){assert((await p.goto(origin+route)).ok());assert.equal(await p.locator('[data-retired-post]').count(),1);assert.equal(await p.locator('meta[name=robots]').getAttribute('content'),'noindex,nofollow');}
    for (const [lang, route] of [['en','/knowledge/'],['fa','/fa/knowledge/']]) {
      assert((await p.goto(origin+route)).ok());
      assert.equal(await p.locator('html').getAttribute('lang'),lang);
      assert.equal(await p.locator('html').getAttribute('dir'),lang==='fa'?'rtl':'ltr');
      assert.equal(await p.locator('main h1').count(),1);
      assert.equal(await p.locator('main .knowledge-domain').count(),8);
      assert(await p.locator('main .knowledge-article-list a').count()>=15);
      assert.equal(await p.locator('link[hreflang="'+(lang==='fa'?'en':'fa')+'"]').count(),1);
      assert(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),route+' should not overflow horizontally');
    }
    const platformContext = await browser.newContext({viewport:{width:375,height:900}});
    const platform = await platformContext.newPage();
    assert((await platform.goto(origin+'/learn/foundations/')).ok());
    assert.equal(await platform.locator('main .learning-module').count(),4);
    const firstModule = platform.locator('[data-module-id="model-basics"]');
    await firstModule.check();
    assert.equal(await platform.locator('[data-progress-summary]').getAttribute('role'),'status');
    assert((await platform.locator('[data-progress-summary]').innerText()).includes('1 of 4'));
    assert.equal(await platform.evaluate(()=>Object.keys(localStorage).filter(k=>k.startsWith('ai-engineering-learning:v1:')).length),1);
    await platform.reload();
    assert.equal(await platform.locator('[data-module-id="model-basics"]').isChecked(),true);
    await platform.locator('[data-progress-reset]').click();
    assert.equal(await platform.locator('[data-module-id="model-basics"]').isChecked(),false);
    assert.equal(await platform.evaluate(()=>Object.keys(localStorage).filter(k=>k.startsWith('ai-engineering-learning:v1:')).length),0);
    assert((await platform.goto(origin+'/fa/playground/persian-text-inspector/')).ok());
    const outboundBodies = [];
    platform.on('request', request=>outboundBodies.push(request.url()+' '+(request.postData()||'')));
    await platform.locator('#inspector-input').fill('ك ي ١٢ 12 نیم‌فاصله LOCAL_ONLY_SENTINEL');
    await platform.locator('[data-transform="letters"]').check();
    await platform.locator('[data-transform="digits"]').check();
    await platform.locator('[data-analyze]').click();
    assert.equal(await platform.locator('#inspector-output').inputValue(),'ک ی ۱۲ ۱۲ نیم‌فاصله LOCAL_ONLY_SENTINEL');
    assert((await platform.locator('[data-characters]').innerText()).includes('NON-JOINER'));
    assert(!outboundBodies.some(body=>body.includes('LOCAL_ONLY_SENTINEL')),'Entered text must never be sent in a request');
    assert((await platform.goto(origin+'/playground/bm25/')).ok());
    await platform.locator('[data-sample]').selectOption('fa');
    await platform.locator('#bm25-query').fill('بازیابی اسناد');
    await platform.locator('[data-rank]').click();
    assert((await platform.locator('[data-rankings]').innerText()).includes('F1'));
    assert((await platform.locator('[data-rankings]').innerText()).includes('contribution'));
    assert((await platform.goto(origin+'/fa/playground/llm-memory-estimator/')).ok());
    await platform.locator('[data-estimate]').click();
    assert((await platform.locator('[data-output]').innerText()).includes('GiB'));
    assert((await platform.locator('[data-output]').innerText()).includes('KV cache'));
    assert((await platform.goto(origin+'/playground/retrieval-evaluation/')).ok());
    await platform.locator('[data-eval-k]').fill('2');
    await platform.locator('[data-eval-run]').click();
    assert((await platform.locator('[data-eval-output]').innerText()).includes('Precision@2'));
    assert((await platform.locator('[data-eval-output]').innerText()).includes('0.2500'));
    assert((await platform.locator('[data-eval-output]').innerText()).includes('MRR'));
    await platform.locator('[data-eval-input]').fill('{bad json');
    await platform.locator('[data-eval-run]').click();
    assert.equal(await platform.locator('[data-eval-output]').getAttribute('data-error'),'true');
    assert((await platform.goto(origin+'/fa/playground/retrieval-evaluation/')).ok());
    assert.equal(await platform.locator('html').getAttribute('dir'),'rtl');
    await platform.locator('[data-eval-run]').click();
    assert((await platform.locator('[data-eval-output]').innerText()).includes('Precision@5'));
    assert((await platform.goto(origin+'/playground/rag-chunking/')).ok());
    const chunkRequests=[];platform.on('request',request=>chunkRequests.push(request.url()+' '+(request.postData()||'')));
    await platform.locator('[data-chunk-input]').fill('alpha beta gamma LOCAL_ONLY_CHUNK_SENTINEL');
    await platform.locator('[data-chunk-size]').fill('2');await platform.locator('[data-chunk-overlap]').fill('1');
    await platform.locator('[data-chunk-run]').click();
    assert.equal(await platform.locator('[data-chunk-output] li').count(),3);
    assert((await platform.locator('[data-chunk-output]').innerText()).includes('UTF-16 offsets'));
    assert.equal(await platform.locator('[data-chunk-output] pre[tabindex="0"]').count(),3);
    assert(!chunkRequests.some(request=>request.includes('LOCAL_ONLY_CHUNK_SENTINEL')),'Chunk input must remain local');
    assert((await platform.goto(origin+'/fa/playground/rag-chunking/')).ok());
    assert.equal(await platform.locator('html').getAttribute('dir'),'rtl');
    assert(await platform.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'Chunking playground should not overflow horizontally');
    for (const route of ['/playground/','/fa/playground/','/learn/','/fa/learn/']) {
      assert((await platform.goto(origin+route)).ok(),route);
      assert.equal(await platform.locator('main h1').count(),1,route+' has one primary heading');
      assert(await platform.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),route+' should not overflow horizontally');
    }
    await platformContext.close();
    console.log('Verified canonical Persian article, RTL rendering, theme and legacy redirects.');
    console.log('Verified bilingual knowledge pages, local learning progress, and three browser-only engineering tools.');
    console.log('Verified '+count+' locale / viewport / theme browser combinations and 26 migrated article redirects.');
  } finally { await browser.close(); }
})().catch(err => { console.error(err); process.exitCode = 1; });
