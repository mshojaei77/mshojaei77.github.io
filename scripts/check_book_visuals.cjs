const {chromium}=require('playwright');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const os=require('node:os');
const path=require('node:path');
const origin=process.env.SITE_ORIGIN||'http://127.0.0.1:8765';
(async()=>{
 const browser=await chromium.launch();
 const temp=fs.mkdtempSync(path.join(os.tmpdir(),'book-visual-check-'));
 try{
  const page=await browser.newPage({viewport:{width:390,height:900},colorScheme:'dark'});
  await page.goto(origin+'/book/intro.html');
  await page.evaluate(()=>{
   document.documentElement.lang='fa';document.documentElement.dir='rtl';
   const root=document.createElement('article');root.id='visual-fixture';document.body.append(root);
   for(const source of [
    'flowchart LR\n A[Input] --> B[Output]',
    'sequenceDiagram\n Alice->>Bob: Request',
    'stateDiagram-v2\n [*] --> Ready',
    'architecture-beta\n service api(server)[API]\n service db(database)[DB]\n api:R -- L:db',
    'classDiagram\n Animal <|-- Duck',
    'timeline\n title Lifecycle\n 2024 : Start'
   ]){
    const pre=document.createElement('pre'),code=document.createElement('code');
    code.className='language-mermaid';code.textContent=source;pre.append(code);root.append(pre);
   }
   window.fixtureRender=()=>window.BookVisuals.render(root);
  });
  await page.evaluate(()=>window.fixtureRender());
  assert.equal(await page.locator('#visual-fixture img').count(),6);
  assert.equal(await page.locator('#visual-fixture .diagram-error').count(),0);
  assert(await page.locator('#visual-fixture img').evaluateAll(imgs=>imgs.every(i=>i.complete&&i.naturalWidth>0)));
  await page.evaluate(()=>{const pre=document.createElement('pre'),code=document.createElement('code');code.className='language-mermaid';code.textContent='%%{init: {"securityLevel":"loose"}}%%';pre.append(code);document.querySelector('#visual-fixture').append(pre);});
  await page.evaluate(()=>window.fixtureRender());
  assert.equal(await page.locator('#visual-fixture .diagram-error').count(),1);
  console.log('Book diagrams: six types, RTL/mobile and unsafe directive rejection passed.');
 }finally{await browser.close();fs.rmSync(temp,{recursive:true,force:true});}
})().catch(e=>{console.error(e);process.exitCode=1;});
