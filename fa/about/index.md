---
layout: article
lang: fa
title: "دربارهٔ محمد شجاعی"
description: "مهندس هوش مصنوعی کاربردی با بیش از دو سال‌ونیم تجربه در سامانه‌های LLM، بازیابی و عامل‌های هوشمند."
permalink: /fa/about/
nav_exclude: true
hide_author_byline: true
seo:
  type: WebPage
---

# محمد شجاعی

**مهندس هوش مصنوعی کاربردی · سامانه‌های LLM · مهندسی هوش مصنوعی در تعامل نزدیک با مشتری**

سلام، من محمد شجاعی‌ام؛ مهندس هوش مصنوعی کاربردی با بیش از دو سال‌ونیم تجربه در ساخت سامانه‌های LLM، جریان‌های بازیابی و ایجنت‌ها. از جایی لذت می‌برم که یک نمونهٔ اولیه باید با دادهٔ واقعی، دسترسی‌های مشخص و نرم‌افزارهای موجود کار کند. برایم مهم است مسیر پاسخ تا مدرک آن روشن باشد و اگر ابزار یا فرایند خطا داد، سامانه بتواند بدون پنهان‌کردن خطا از همان‌جا ادامه دهد.

[ایمیل]({{ site.data.profile.links.email }}) · [LinkedIn]({{ site.data.profile.links.linkedin }}) · [GitHub]({{ site.data.profile.links.github }}) · [Hugging Face]({{ site.data.profile.links.huggingface }})

## حوزهٔ کاری من

- **بازیابی و فهم سند:** جست‌وجوی ترکیبی، پاسخ‌گویی مستند، استخراج دادهٔ ساخت‌یافته و ارزیابی برای محتوای فارسی و چندزبانه.
- **ایجنت و اتصال به محصول:** فراخوانی ابزار، نگه‌داری وضعیت گفت‌وگو، دسترسی کنترل‌شده به داده و تأیید انسانی برای کارهای حساس.
- **ارزیابی و اجرای مدل:** سنجش رفتار مدل در کارهای مشخص، عیب‌یابی بازیابی و سرویس‌دهی، و اجرای مدل با vLLM و LiteLLM.
- **هوش مصنوعی چندزبانه:** کار روی زبان و سند فارسی، در کنار ایجنت‌های صوتی و گفت‌وگویی چندزبانه.

## پروژه‌های عمومی منتخب

- **[Invoice-to-Pay Agent](/fa/work/invoice-to-pay-agent/):** نمونه‌ای متن‌باز برای فرایند پرداخت فاکتور با استخراج OCR/VLM، تطبیق سه‌طرفه، بررسی نشانه‌های تقلب و ارجاع مغایرت‌ها برای بازبینی. ثبت آزمایشی در ERP با تأیید انسانی انجام می‌شود و در سابقهٔ ممیزی می‌ماند. [مخزن GitHub](https://github.com/mshojaei77/invoice-to-pay-agent).
- **[ReActMCP](/fa/work/reactmcp/):** سروری با Python و MCP که جست‌وجوی Exa را به دستیارها وصل می‌کند. فیلتر دامنه، تاریخ و متن الزامی دارد و عنوان، نشانی، تاریخ و خلاصهٔ نتیجه را ساخت‌یافته برمی‌گرداند. [مخزن GitHub](https://github.com/mshojaei77/ReActMCP).
- **[ParsiEval](/fa/work/parsieval/):** منابع ارزیابی مدل‌های زبانی فارسی در دانش، پرسش‌های چندوجهی آزمون و روانی نوشتار رسمی و محاوره‌ای. مخزن عمومی شامل یک بنچمارک ۳۶۴ پرسشی دانش فارسی و مجموعهٔ کنکور ۱۴۰۴ با ۲٬۱۳۷ پرسش در ده نوبت آزمون است. [مخزن GitHub](https://github.com/mshojaei77/ParsiEval).
- **[مدل‌ها و مجموعه‌داده‌های فارسی](https://huggingface.co/mshojaei77):** مدل‌ها، آداپترها، توکنایزرها، داده‌های آموزشی و منابع ارزیابی منتشرشده در Hugging Face؛ از جمله [مدل فارسی Gemma](https://huggingface.co/mshojaei77/gemma-3n-E4B-persian).

[دیدن همهٔ پروژه‌ها](/fa/work/)

## سوابق کاری

دو نقش Nova Ventures و Alborz R&D هم‌زمان ادامه دارند.

{% assign nova = site.data.profile.experience | where: "organization", "Nova Ventures" | first %}
### {{ nova.organization | escape }} · {{ nova.title.fa | escape }}
**{{ nova.period.fa | escape }}**

زیرساخت برنامه‌های هوش مصنوعی را می‌سازم و ایجنت‌ها را به نرم‌افزارهای موجود وصل می‌کنم. بخشی از این کار ساخت فضای کاری احراز هویت‌شده با جداسازی دادهٔ سازمان‌ها، اجرای پایدار کارهای پس‌زمینه با نقطهٔ بازیابی، و درگاه‌هایی است که دسترسی ایجنت را به مجوزهای موجود محدود می‌کنند. روی کنترل هزینه، قالب‌های قابل‌استفادهٔ مجدد، عملیات نیازمند تأیید انسانی و آزمون یکپارچه‌سازی هم کار می‌کنم. ابزارهای اصلی‌ام TypeScript، NestJS، Next.js، PostgreSQL و MongoDB هستند.

{% assign alborz = site.data.profile.experience | where: "organization", "Alborz R&D" | first %}
### {{ alborz.organization | escape }} · {{ alborz.title.fa | escape }}
**{{ alborz.period.fa | escape }}**

در همکاری‌های قراردادی، از شناخت مسئله تا یکپارچه‌سازی، ارزیابی و استقرار پیش می‌روم. حوزه‌ها شامل فهم سند فارسی و RAG سازمانی، ایجنت‌های صوتی فارسی و روسی، و تحلیل گفتار و رسانه‌اند. جریان‌های بازیابی و ایجنت‌ها را به سرویس‌های موجود وصل می‌کنم و رفتارشان را هنگام استفاده بررسی می‌کنم. ابزارهایم در این کار شامل Python، LangGraph، Qdrant، BM25، LlamaIndex، vLLM، LiteLLM و Docker هستند.

{% assign no_limits = site.data.profile.experience | where: "organization", "No Limits Market Ltd" | first %}
### {{ no_limits.organization | escape }} · {{ no_limits.title.fa | escape }}
**{{ no_limits.period.fa | escape }}**

یک جریان هشت‌مرحله‌ای برای گردآوری خبرهای مالی، پژوهش وب، تحلیل ساخت‌یافته و تولید و ترجمهٔ گزارش ساختم. ایجنت‌های جست‌وجو و گزارش‌سازی هم توسعه دادم و برای بازیابی پس از خطا، پایش، حذف داده‌های تکراری، تلاش مجدد و نقطهٔ بازیابی را به کار بردم. ابزارها شامل Python، Flask، استخراج وب و APIهای LLM بودند.

{% assign alpha = site.data.profile.experience | where: "organization", "Alpha Neuroscience" | first %}
### {{ alpha.organization | escape }} · {{ alpha.title.fa | escape }}
**{{ alpha.period.fa | escape }}**

نرم‌افزارهایی برای ثبت، نمایش و تحلیل هم‌زمان چندکانالهٔ EEG ساختم؛ از پایش کیفیت سیگنال و مدیریت آرتیفکت‌ها تا استخراج ویژگی‌های حوزهٔ فرکانس. در جریان‌های مدیریت دادهٔ بیمار، گزارش‌گیری خودکار و نمونه‌های آموزشی و گفت‌وگویی برای علوم اعصاب و سلامت روان هم کار کردم. ابزارها شامل Python، MNE-Python، NumPy، SciPy، PyQt5، PyQtGraph و SQLite بودند.

**تحصیلات:** {{ site.data.profile.education.degree.fa | escape }}، {{ site.data.profile.education.institution.fa | escape }}، {{ site.data.profile.education.year.fa | escape }}.

## ابزارها

در کارهایم از Python و TypeScript، چارچوب‌های LangGraph و LangChain، پروتکل MCP، ابزارهای LlamaIndex و Qdrant، پایگاه‌های PostgreSQL و MongoDB، و ابزارهای اجرای مدل مانند vLLM و LiteLLM استفاده می‌کنم. PyTorch، Hugging Face و Docker هم بخشی از ابزارهای روزمره‌ام هستند.

## نوشتن، یادگیری و پژوهش

در مقاله‌هایم دربارهٔ مهندسی عملی LLM، بازیابی و ارزیابی، اجرای مدل و عیب‌یابی می‌نویسم. [مقاله‌های فنی](/fa/writing/)، [یادداشت‌های کتاب و مقاله](/fa/reading/)، [مسیرهای یادگیری](/fa/learn/) و [آزمایشگاه پژوهش](/fa/lab/) را ببینید.

## تماس و همکاری

برای نقش‌های مرتبط با هوش مصنوعی کاربردی و همکاری نزدیک با مشتری در اروپا آماده‌ام. برای جابه‌جایی، به پشتیبانی کارفرما جهت دریافت مجوز کار نیاز دارم. از همکاری‌های متن‌باز هم استقبال می‌کنم. برای فرصت شغلی یا گفت‌وگوی فنی، [به من ایمیل بزنید]({{ site.data.profile.links.email }}).
