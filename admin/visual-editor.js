// Conservative visual Markdown editor: untouched lines retain their exact bytes.
// HTML, Liquid, fenced code, Kramdown directives and other custom constructs are protected.
const safeHref=url=>/^(?:https?:\/\/|\/(?!\/)|#)[^\s<>"']+$/i.test(url);
const simpleImage=line=>/^!\[([^\]]*)\]\((\/assets\/[A-Za-z0-9_./-]+\.(?:png|jpe?g|webp|gif|svg))\)$/.exec(line.trim());
const escapeMd=s=>s.replace(/([*_[\]\x60])/g,'\\$1').replace(/</g,'&lt;');
function appendInline(parent,source){
 let i=0,buffer='';
 const flush=()=>{if(buffer){parent.append(document.createTextNode(buffer));buffer='';}};
 while(i<source.length){
  const tail=source.slice(i);
  if(tail.startsWith('**')){const end=source.indexOf('**',i+2);if(end>i+2){flush();const strong=document.createElement('strong');appendInline(strong,source.slice(i+2,end));parent.append(strong);i=end+2;continue;}}
  if(tail[0]==='*'&&tail[1]!=='*'){const end=source.indexOf('*',i+1);if(end>i+1){flush();const em=document.createElement('em');appendInline(em,source.slice(i+1,end));parent.append(em);i=end+1;continue;}}
  if(tail[0]==='\x60'){const end=source.indexOf('\x60',i+1);if(end>i+1){flush();const code=document.createElement('code');code.textContent=source.slice(i+1,end);parent.append(code);i=end+1;continue;}}
  if(tail[0]==='['){const m=/^\[([^\]\n]+)\]\(([^)\s]+)(?:\s+("[^"]*"))?\)/.exec(tail);if(m&&safeHref(m[2])){flush();const a=document.createElement('a');a.href=m[2];a.dataset.href=m[2];if(m[3])a.dataset.title=m[3];a.tabIndex=-1;appendInline(a,m[1]);parent.append(a);i+=m[0].length;continue;}}
  if(tail.startsWith('\\')&&i+1<source.length){buffer+=source[i+1];i+=2;continue;}
  buffer+=source[i];i++;
 }
 flush();
}
function serializeInline(parent){
 let out='';
 for(const node of parent.childNodes){
  if(node.nodeType===Node.TEXT_NODE){out+=escapeMd(node.nodeValue||'');continue;}
  if(node.nodeType!==Node.ELEMENT_NODE)continue;
  const tag=node.tagName.toLowerCase(),inner=serializeInline(node);
  if(tag==='strong'||tag==='b')out+='**'+inner+'**';
  else if(tag==='em'||tag==='i')out+='*'+inner+'*';
  else if(tag==='code')out+='\x60'+node.textContent.replace(/\x60/g,'')+'\x60';
  else if(tag==='a'){const href=node.dataset.href||node.getAttribute('href')||'';out+=safeHref(href)?'['+inner+']('+href+(node.dataset.title?' '+node.dataset.title:'')+')':inner;}
  else if(tag==='br')out+=' ';
  else out+=inner;
 }
 return out;
}
function editableLine(line){
 if((!line.trim()&&line!==' '&&line!=='')||/^\s*(?:<|{%|{#|{{|{:|\x60\x60\x60|~~~|<!--)/.test(line)||/<(?=[A-Za-z!/])/.test(line)||/\{[%{]/.test(line))return null;
 if(/^\s*(?:\||!\[| {4}|\t)/.test(line)||/^\s*(?:---+|===+)\s*$/.test(line))return null;
 let m=/^(#{1,6})\s+(.+)$/.exec(line);
 if(m)return {kind:'heading',prefix:m[1]+' ',text:m[2],level:m[1].length};
 m=/^(\s*(?:[-*+]|\d+\.))\s+(.+)$/.exec(line);
 if(m)return {kind:'list',prefix:m[1]+' ',text:m[2],marker:m[1].trim()};
 m=/^(>\s?)(.+)$/.exec(line);
 if(m)return {kind:'quote',prefix:m[1],text:m[2]};
 if(/^\s*(?:\[[^\]]+\]:|#\s*$)/.test(line))return null;
 return {kind:'paragraph',prefix:'',text:line===' '?'':line};
}

function parseTableRow(line){
 if(!/^\s*\|.*\|\s*$/.test(line)||/\\\|/.test(line))return null;
 return line.trim().slice(1,-1).split('|').map(cell=>cell.trim());
}
function isTableDivider(line){return /^\s*\|(?:\s*:?-+:?\s*\|){2,}\s*$/.test(line);}
export class VisualEditor{
 constructor(root,onChange){
  this.root=root;this.onChange=onChange;this.lines=[];this.enabled=false;this.disabled=false;this.lastLine=-1;
  root.addEventListener('input',event=>this.changed(event));
  root.addEventListener('focusin',event=>{const el=event.target.closest('[data-line]');if(el)this.lastLine=Number(el.dataset.line);});
  root.addEventListener('click',event=>{if(event.target.closest('a'))event.preventDefault();});
  root.addEventListener('paste',event=>{
   const el=event.target.closest('[contenteditable=true]');if(!el)return;
   event.preventDefault();const text=(event.clipboardData?.getData('text/plain')||'').replace(/[\r\n]+/g,' ');
   document.execCommand('insertText',false,text);
  });
  root.addEventListener('drop',event=>{if(event.target.closest('[contenteditable=true]'))event.preventDefault();});
  root.addEventListener('keydown',event=>{
   const el=event.target.closest('[contenteditable=true]');if(!el)return;
   if(event.key==='Enter'){event.preventDefault();if(!event.shiftKey&&el.dataset.cell===undefined)this.newParagraph(Number(el.dataset.line));}
  });
 }
 load(source,lang='en',isHtml=false){
  this.lines=source.split('\n');this.enabled=!isHtml&&source.length<=120000&&this.lines.length<=1500;this.lastLine=-1;
  this.root.dir=lang==='fa'?'rtl':'ltr';this.root.replaceChildren();
  if(!this.enabled){const p=document.createElement('p');p.className='visual-protected-note';p.textContent=isHtml?'HTML publications use Source mode to protect custom components.':'Large documents use Source mode to avoid a slow or destructive conversion.';this.root.append(p);return false;}
  let fence=null;
  for(let index=0;index<this.lines.length;index++){
   const line=this.lines[index];
   const marker=/^\s*(`{3,}|~{3,})(.*)$/.exec(line);
   if(fence){if(marker&&marker[1][0]===fence[0]&&marker[1].length>=fence.length&&!marker[2].trim())fence=null;continue;}
   if(marker){fence=marker[1];this.addProtected('Code block · preserved');continue;}
   if(parseTableRow(line)&&isTableDivider(this.lines[index+1]||'')){
    const table=document.createElement('table');table.className='visual-table';
    const end=(()=>{let n=index+2;while(parseTableRow(this.lines[n]||''))n++;return n;})();
    for(let n=index;n<end;n++){
     if(n===index+1)continue;
     const row=document.createElement('tr');
     parseTableRow(this.lines[n]).forEach((value,column)=>{
      const cell=document.createElement(n===index?'th':'td');cell.className='visual-cell';cell.dataset.line=String(n);cell.dataset.cell=String(column);cell.contentEditable=String(!this.disabled);cell.spellcheck=true;
      cell.setAttribute('role','textbox');cell.setAttribute('aria-label','Table row '+n+' column '+(column+1));appendInline(cell,value);row.append(cell);
     });table.append(row);
    }
    this.root.append(table);index=end-1;continue;
   }
   const img=simpleImage(line);
   if(img){const figure=document.createElement('figure');figure.className='visual-image';const picture=document.createElement('img');picture.src=img[2];picture.alt=img[1];picture.loading='lazy';const caption=document.createElement('figcaption');caption.textContent=img[1]||'Image · preserved';figure.append(picture,caption);this.root.append(figure);continue;}
   if(!line.trim()&&line!==' '&&!(this.lines.length===1&&line==='')){const spacer=document.createElement('div');spacer.className='visual-blank';this.root.append(spacer);continue;}
   const info=editableLine(line);
   if(!info){this.addProtected(/^\s*\{:\s*/.test(line)?'':/^\s*\{%\s*include/.test(line)?'Embedded diagram · preserved':'Embedded component · preserved');continue;}
   const wrapper=document.createElement('div');wrapper.className='visual-block visual-'+info.kind;
   const content=document.createElement(info.kind==='heading'?'h'+info.level:info.kind==='quote'?'blockquote':'div');
   content.className='visual-content';content.dataset.line=String(index);content.contentEditable=String(!this.disabled);content.spellcheck=true;
   content.setAttribute('role','textbox');content.setAttribute('aria-multiline','false');
   content.setAttribute('aria-label',(info.kind==='heading'?'Heading':info.kind==='list'?'List item':'Paragraph')+' '+(index+1));
   if(info.kind==='list'){const marker=document.createElement('span');marker.className='visual-marker';marker.textContent=/^\d/.test(info.marker)?info.marker:'•';wrapper.append(marker);}
   appendInline(content,info.text);wrapper.append(content);this.root.append(wrapper);
  }
  return true;
 }
 addProtected(label){
  if(!label)return;const last=this.root.lastElementChild;if(last?.classList.contains('visual-protected')&&last.dataset.group==='embedded')return;
  const block=document.createElement('div');block.className='visual-protected';block.dataset.group='embedded';block.textContent=label;block.title='Switch to Source mode to edit this protected component.';this.root.append(block);
 }
 changed(event){
  if(!this.enabled||this.disabled)return;const el=event.target.closest('[data-line]');if(!el)return;
  const index=Number(el.dataset.line),old=this.lines[index];
  if(el.dataset.cell!==undefined){const cells=parseTableRow(old);if(!cells)return;cells[Number(el.dataset.cell)]=serializeInline(el).replace(/\|/g,'&#124;');const next='| '+cells.join(' | ')+' |';if(next!==old){this.lines[index]=next;this.onChange(this.lines.join('\n'));}return;}
  const info=editableLine(old);if(!info)return;
  const next=info.prefix+serializeInline(el);if(next!==old){this.lines[index]=next;this.onChange(this.lines.join('\n'));}
 }
 setDisabled(disabled){this.disabled=disabled;for(const el of this.root.querySelectorAll('[data-line]'))el.contentEditable=String(!disabled);}
 active(){const active=this.root.ownerDocument.activeElement?.closest('[data-line]');if(active&&this.root.contains(active))this.lastLine=Number(active.dataset.line);return this.root.querySelector('[data-line="'+this.lastLine+'"]');}
 changeBlock(kind){
  const el=this.active();if(!el||this.disabled)return false;const index=Number(el.dataset.line),info=editableLine(this.lines[index]);if(!info)return false;
  this.lines[index]=(kind==='heading'?'## ':kind==='list'?'- ':'')+serializeInline(el);this.onChange(this.lines.join('\n'));
  this.load(this.lines.join('\n'),this.root.dir==='rtl'?'fa':'en');this.root.querySelector('[data-line="'+index+'"]')?.focus();return true;
 }
 format(kind){
  if(!this.enabled||this.disabled)return false;
  if(kind==='heading'||kind==='list')return this.changeBlock(kind)||this.insert(kind==='heading'?'\n## Heading\n':'\n- List item\n');
  if(kind==='table')return this.insert('\n| Column 1 | Column 2 |\n| --- | --- |\n| Value | Value |\n');
  const el=this.active();if(!el)return false;const selection=window.getSelection();
  if(kind==='bold'||kind==='italic'){document.execCommand(kind==='bold'?'bold':'italic',false);this.changed({target:el});return true;}
  if(kind==='link'){
   const selected=selection?.toString()||'',url=prompt('Link URL (https:// or /path):','https://');
   if(!url)return true;if(!safeHref(url)){alert('Only HTTPS, HTTP, internal paths and anchors are supported.');return true;}
   if(!selected){alert('Select the text to link first.');return true;}
   document.execCommand('createLink',false,url);for(const a of el.querySelectorAll('a')){const u=a.getAttribute('href');if(safeHref(u))a.dataset.href=u;}
   this.changed({target:el});return true;
  }
  if(kind==='code'){
   if(!selection||selection.isCollapsed){alert('Select text to format as code.');return true;}
   const range=selection.getRangeAt(0);if(!el.contains(range.commonAncestorContainer))return false;
   const code=document.createElement('code');code.append(range.extractContents());range.insertNode(code);selection.removeAllRanges();this.changed({target:el});return true;
  }
  return false;
 }
 newParagraph(index){
  if(!this.enabled||this.disabled)return false;
  this.lines.splice(index+1,0,' ');this.onChange(this.lines.join('\n'));this.load(this.lines.join('\n'),this.root.dir==='rtl'?'fa':'en');
  this.root.querySelector('[data-line="'+(index+1)+'"]')?.focus();return true;
 }
 insert(text){
  if(!this.enabled||this.disabled)return false;
  const current=this.active(),index=current?Number(current.dataset.line):Math.max(0,this.lines.length-1);
  const added=String(text).replace(/^\n+/,'').replace(/\n+$/,'').split('\n');
  this.lines.splice(index+1,0,'',...added,'');this.onChange(this.lines.join('\n'));
  this.load(this.lines.join('\n'),this.root.dir==='rtl'?'fa':'en');this.root.querySelector('[data-line="'+(index+2)+'"]')?.focus();return true;
 }
}
