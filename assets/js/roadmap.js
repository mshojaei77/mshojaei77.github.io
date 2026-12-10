/* Roadmap enhancement only. Markdown remains readable without JavaScript. */
(() => {
  const page = document.querySelector('.roadmap-page');
  if (!page) return;
  const fa = page.lang === 'fa';
  const t = (en, persian) => fa ? persian : en;
  const make = (tag, cls, text) => {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text) node.textContent = text;
    return node;
  };
  const nav = [...document.querySelectorAll('.roadmap-toc__list a[href^="#"]')];
  const map = [...page.querySelectorAll('.roadmap-map__node')];
  const sections = [...new Set(nav.map(a => a.hash.slice(1)))].map(id => ({
    id, target: document.getElementById(id), label: nav.find(a => a.hash === '#' + id).textContent.trim()
  })).filter(s => s.target);
  const core = sections.filter(s => /^[1-9]-/.test(s.id));
  const mobile = document.querySelector('.roadmap-toc-mobile');
  const current = mobile?.querySelector('.roadmap-mobile-current');
  const language = document.querySelector('.language-switch a[href]');
  const other = language?.getAttribute('href').split('#')[0];
  const disclosure = (nodes, label, cls) => {
    if (!nodes.length) return;
    const d = make('details', 'roadmap-disclosure ' + cls);
    d.append(make('summary', '', label));
    nodes[0].before(d);
    d.append(...nodes);
    return d;
  };
  const figure = page.querySelector('.roadmap-map');
  if (figure) {
    const notes = [];
    for (let n = figure.nextElementSibling; n && !n.matches('hr,h2'); n = n.nextElementSibling) notes.push(n);
    disclosure(notes, t('Study guide · tools, AI assistance & projects','راهنمای مطالعه؛ ابزارها، همکاری با AI و پروژه‌ها'), 'roadmap-study-guide');
  }
  for (const heading of page.querySelectorAll('h3')) {
    if (!['Learn in this order','به‌ترتیب چه چیزهایی یاد بگیریم؟'].includes(heading.textContent.trim())) continue;
    const list = heading.nextElementSibling;
    if (list?.tagName !== 'OL') continue;
    const label = heading.textContent.trim();
    const d = disclosure([list], label, 'roadmap-topics');
    // Keep the original heading and fragment inside the native disclosure summary.
    if (d) {
      heading.classList.add('roadmap-topic-heading');
      d.querySelector('summary').replaceChildren(heading);
      if (heading.id) d.dataset.heading = heading.id;
    }
  }
  for (const label of page.querySelectorAll('.roadmap-resources')) {
    const list = label.nextElementSibling;
    if (!list?.matches('.roadmap-resource-list')) continue;
    disclosure([list], label.textContent.trim().replace(/[:：]$/, ''), 'roadmap-resource-disclosure');
    label.classList.add('roadmap-resource-heading');
    for (const a of list.querySelectorAll('a[href^="http"]')) {
      const lang = make('span','roadmap-resource-lang','EN');
      lang.lang = 'en';
      lang.setAttribute('aria-label',t('English resource','منبع انگلیسی'));
      a.after(lang);
    }
  }
  // Shared keys across locales; change the version if checkpoint meanings change.
  const key = 'ai-engineer-roadmap-progress-v1';
  const checks = new Map();
  let state = {}, persistent = true;
  function read() {
    try {
      const parsed = JSON.parse(localStorage.getItem(key) || '{}');
      return parsed && typeof parsed === 'object' && !Array.isArray(parsed) ? parsed : {};
    } catch (_) { persistent = false; return {}; }
  }
  state = read();
  for (const section of core) {
    let list;
    for (let n = section.target.nextElementSibling; n && n.tagName !== 'H2'; n = n.nextElementSibling) {
      if (n.matches('.roadmap-checklist')) { list = n; break; }
    }
    if (!list) continue;
    const inputs = [];
    [...list.children].forEach((li, index) => {
      const id = section.id + ':' + (index + 1);
      const label = make('label', 'roadmap-check-label');
      const input = make('input');
      input.type = 'checkbox';
      input.dataset.checkpoint = id;
      const text = make('span');
      text.append(...li.childNodes);
      label.append(input, text);
      li.append(label);
      inputs.push(input);
      input.addEventListener('change', () => {
        if (persistent) state = read();
        if (input.checked) state[id] = true; else delete state[id];
        save();
        render();
      });
    });
    checks.set(section.id, inputs);
  }
  const panel = make('div','roadmap-progress');
  const count = make('p','roadmap-progress-count');
  count.setAttribute('role','status');
  const bar = make('progress','roadmap-progress-bar');
  bar.max = core.length;
  bar.setAttribute('aria-label',t('Core checkpoints completed','بخش‌های اصلی تکمیل‌شده'));
  const actions = make('div','roadmap-progress-actions');
  const resume = make('a','roadmap-resume',t('Continue learning','ادامهٔ یادگیری'));
  const reset = make('button','roadmap-reset',t('Reset progress','پاک‌کردن پیشرفت'));
  reset.type = 'button';
  const privacy = make('p','roadmap-progress-note');
  actions.append(resume,reset);
  panel.append(count,bar,actions,privacy);
  figure?.before(panel);
  const statusLabels = {
    done:t('Completed','تکمیل‌شده'), partial:t('In progress','در حال یادگیری'),
    todo:t('Not started','شروع‌نشده')
  };
  const statusNodes = new Map();
  for (const a of [...nav,...map]) {
    if (!checks.has(a.hash.slice(1))) continue;
    const status = make('span','roadmap-link-status');
    a.append(status);
    statusNodes.set(a,status);
  }
  function save() {
    try { localStorage.setItem(key,JSON.stringify(state)); persistent = true; }
    catch (_) { persistent = false; }
  }
  function render() {
    let done = 0, next;
    for (const s of core) {
      const inputs = checks.get(s.id) || [];
      inputs.forEach(input => { input.checked = state[input.dataset.checkpoint] === true; });
      const n = inputs.filter(input => input.checked).length;
      const status = inputs.length && n === inputs.length ? 'done' : n ? 'partial' : 'todo';
      if (status === 'done') done++; else if (!next) next = s;
      for (const [a,node] of statusNodes) if (a.hash === '#' + s.id) {
        a.dataset.progress = status;
        node.textContent = statusLabels[status];
      }
    }
    count.textContent = t(done + ' of ' + core.length + ' core sections completed', done.toLocaleString('fa') + ' از ' + core.length.toLocaleString('fa') + ' بخش اصلی تکمیل شده');
    bar.value = done;
    resume.href = '#' + (next?.id || 'portfolio-projects');
    resume.textContent = next ? t('Continue: ','ادامه: ') + next.label : t('Review your portfolio','مرور نمونه‌کارها');
    reset.disabled = ![...checks.values()].flat().some(input => input.checked);
    privacy.textContent = persistent
      ? t('Self-assessed checkpoints · saved in this browser, shared across languages.','ارزیابی شخصی مهارت‌ها؛ پیشرفت در همین مرورگر و بین دو زبان مشترک است.')
      : t('Storage unavailable · progress lasts only on this page.','ذخیره‌سازی در دسترس نیست؛ پیشرفت فقط در همین صفحه می‌ماند.');
  }
  reset.addEventListener('click', () => {
    if (!confirm(t('Clear all roadmap progress in this browser?','پیشرفت هر دو نسخه در این مرورگر پاک شود؟'))) return;
    state = {}; save(); render(); resume.focus();
  });
  addEventListener('storage', e => { if (e.key === key || e.key === null) { state = read(); render(); } });
  render();
  // A return link at each section boundary avoids a floating overlay.
  for (const s of core) {
    let n = s.target.nextElementSibling;
    while (n && !n.matches('hr,h2')) n = n.nextElementSibling;
    const back = make('a','roadmap-section-return',t('Back to overview','بازگشت به نمای کلی'));
    back.href = '#start-here';
    if (n) n.before(back);
  }
  let scheduled = false;
  function refresh() {
    scheduled = false;
    const offset = mobile && getComputedStyle(mobile).display !== 'none' ? mobile.querySelector('summary').getBoundingClientRect().height + 45 : 160;
    let active = sections[0];
    for (const s of sections) {
      if (s.target.getBoundingClientRect().top <= offset) active = s;
      else break;
    }
    for (const a of [...nav,...map]) {
      if (active && a.hash === '#' + active.id) a.setAttribute('aria-current','location');
      else a.removeAttribute('aria-current');
    }
    if (current && active) current.textContent = active.label;
    if (language && active) language.setAttribute('href',other + '#' + active.id);
  }
  function revealFragment() {
    let id;
    try { id = decodeURIComponent(location.hash.slice(1)); } catch (_) { return; }
    const target = document.getElementById(id);
    if (!target) return;
    const d = [...page.querySelectorAll('details')].find(x => x.dataset.heading === id);
    if (d) d.open = true;
    for (let p = target.parentElement; p; p = p.parentElement) if (p.tagName === 'DETAILS') p.open = true;
    if (d || target.closest('details')) (d || target).scrollIntoView();
  }
  mobile?.addEventListener('click', e => {
    if (e.target.closest('a[href^="#"]')) mobile.open = false;
  });
  mobile?.addEventListener('keydown', e => {
    if (e.key === 'Escape' && mobile.open) { mobile.open = false; mobile.querySelector('summary').focus(); }
  });
  const schedule = () => {
    if (!scheduled) { scheduled = true; requestAnimationFrame(refresh); }
  };
  addEventListener('scroll',schedule,{passive:true});
  addEventListener('resize',schedule);
  addEventListener('hashchange',() => { revealFragment(); schedule(); });
  page.addEventListener('toggle',schedule,true);
  let printOpen = [];
  addEventListener('beforeprint', () => {
    printOpen = [...page.querySelectorAll('details:not([open])')];
    printOpen.forEach(d => d.open = true);
  });
  addEventListener('afterprint', () => { printOpen.forEach(d => d.open = false); printOpen = []; });
  revealFragment();
  // Re-align an initial deep link after collapsing earlier content.
  if (location.hash) {
    try { document.getElementById(decodeURIComponent(location.hash.slice(1)))?.scrollIntoView(); } catch (_) {}
  }
  refresh();
})();
