---
layout: article
lang: fa
title: "معماری LLM چطور کار می‌کند؟ از Attention تا MoE"
description: "مسیر توکن در یک decoder-only Transformer را دنبال می‌کنیم و تفاوت Attention، KV cache، معماری‌های خطی و Mixture-of-Experts را با اثرشان بر اجرا توضیح می‌دهیم."
date: "2025-07-19T20:56:54Z"
permalink: /fa/writing/llm-architecture/
nav_exclude: true
article_kind: guide
last_modified_at: 2026-11-27 00:00:00 +0000
author: "محمد شجاعی"
show_article_header: false
image: /assets/img/social-card.png
feed:
  excerpt_only: true
published_article: true
seo:
  type: BlogPosting
---

# معماری LLM چطور کار می‌کند؟ از Attention تا MoE

با انتشار مدل‌های تازه، توجه معمولاً به تعداد پارامتر و leaderboard می‌رود؛ اما برای فهم هزینه و رفتار مدل باید محاسبه‌های درون هر بلوک را بررسی کرد. بسیاری از مدل‌های زبانی مدرن هنوز از بلوک‌های Transformer استفاده می‌کنند، ولی تفاوت در Attention، MLP، نرمال‌سازی و روش انتخاب مسیر می‌تواند رفتار و هزینه را تغییر دهد.

در این مقاله، یک مدل متنی decoder-only را در نظر می‌گیریم. این تصویر برای فهم بسیاری از LLMهای مولد مناسب است، اما معماری همهٔ مدل‌های multimodal یا مدل‌های دارای encoder-decoder را توصیف نمی‌کند.

## از رشتهٔ متن تا بردارها

مدل ابتدا متن را با tokenizer به شناسه‌های عددی تبدیل می‌کند. سپس embedding هر شناسه را از جدول وزن‌ها برمی‌دارد و در یک دنبالهٔ برداری قرار می‌دهد. اگر ورودی `n` توکن داشته باشد و بعد بردارها `d` باشد، نمایش لایهٔ اول معمولاً شکلی نزدیک به `[batch, n, d]` دارد.

ترتیب توکن‌ها مهم است؛ بنابراین مدل باید راهی برای نمایش موقعیت داشته باشد. در معماری‌های رایج از روش‌هایی مانند RoPE استفاده می‌شود، اما نوع و جایگاه positional encoding به مدل وابسته است. این بخش بر اندازهٔ ورودی و رفتار تعمیم به طول‌های متفاوت اثر می‌گذارد.

## در هر لایه چه می‌گذرد؟

یک بلوک Transformer معمولاً دو زیرسامانهٔ اصلی دارد: self-attention که اطلاعات را میان موقعیت‌ها ترکیب می‌کند و MLP که در هر موقعیت تبدیل غیرخطی انجام می‌دهد. اتصال‌های residual مسیر انتقال نمایش را حفظ می‌کنند و normalization به پایداری آموزش کمک می‌کند. ترتیب دقیق normalization، activation، bias و residual از مدلی به مدل دیگر فرق دارد.

### سازوکار Attention با Query، Key و Value

برای هر توکن، لایه سه نمایش می‌سازد: Query نشان می‌دهد این موقعیت دنبال چه اطلاعاتی است؛ Key نشان می‌دهد هر موقعیت چه سیگنالی در اختیار می‌گذارد؛ و Value محتوایی است که در ترکیب نهایی استفاده می‌شود. به شکل ساده، امتیاز توجه از ضرب Query در Key و مقیاس‌دهی به دست می‌آید؛ causal mask اجازه نمی‌دهد توکن موقعیت‌های آینده را ببیند. پس از softmax، وزن‌ها روی Valueها اعمال و خروجی به لایهٔ بعد فرستاده می‌شود.

در Multi-Head Attention چند زیر‌فضای توجه به‌طور موازی وجود دارد. در **Grouped-Query Attention** تعداد headهای Query از headهای Key/Value بیشتر است؛ چند Query head یک مجموعهٔ کوچک‌تر از Key/Value را به اشتراک می‌گذارند. این کار می‌تواند حجم KV cache را کم کند، در حالی که کیفیت و هزینهٔ اجرا به پیاده‌سازی و مدل وابسته می‌ماند. مقالهٔ [GQA](https://arxiv.org/abs/2305.13245) این trade-off را به‌صورت مشخص بررسی می‌کند.

مدل‌هایی مانند DeepSeek V2 از **Multi-head Latent Attention** استفاده می‌کنند تا نمایش‌های Key/Value را به فضای فشرده‌تری نگاشت کنند. هدف این طراحی کاهش فشار حافظهٔ cache است؛ اما برای فهم هزینه باید هم معماری و هم kernel، طول context، batch و serving engine را سنجید. جزئیات را در گزارش [DeepSeek V2](https://arxiv.org/abs/2405.04434) ببینید.

### کش KV و دو مرحلهٔ inference

در تولید token به token، مدل برای هر گام prefix قبلی را دوباره از ابتدا محاسبه نمی‌کند. Key و Value موقعیت‌های قبلی را در KV cache نگه می‌دارد و برای token جدید ادامه می‌دهد. این موضوع محاسبهٔ تکراری را کم می‌کند، اما cache حافظه مصرف می‌کند؛ مصرف آن با طول context، تعداد لایه‌ها، اندازهٔ batch، تعداد headهای KV و نوع داده تغییر می‌کند.

مرحلهٔ **prefill** کل prompt موجود را پردازش می‌کند و cache را می‌سازد. مرحلهٔ **decode** خروجی را گام‌به‌گام تولید می‌کند. ممکن است یک تغییر معماری در prefill و decode اثرهای متفاوتی داشته باشد؛ پس عدد «توکن در ثانیه» بدون ذکر ورودی، خروجی و batch، توصیف کاملی از تجربهٔ کاربر نیست.

### از Attention کامل تا ترکیب روش‌ها

در Attention کامل، اطلاعات میان همهٔ موقعیت‌های مجاز وصل می‌شود، اما محاسبه و حافظهٔ آن با طول توالی رشد می‌کند. روش‌های sliding-window فقط بخشی از گذشتهٔ نزدیک را در هر لایه می‌بینند. معماری‌های linear یا recurrent-like تلاش می‌کنند state را به‌شکلی متفاوت نگه دارند تا هزینهٔ وابسته به طول کاهش یابد. مدل‌های ترکیبی می‌توانند چند لایهٔ Attention کامل را با لایه‌های دیگری مانند Gated DeltaNet ترکیب کنند.

این روش‌ها جایگزین رایگان نیستند. تغییر نحوهٔ انتقال اطلاعات می‌تواند روی recall دوربرد، batching، kernelهای در دسترس و کیفیت روی وظایف مختلف اثر بگذارد. مقالهٔ [مقایسهٔ معماری‌های LLM از Sebastian Raschka](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison) مدل‌های متعددی را با تمرکز بر همین تفاوت‌های ساختاری کنار هم می‌گذارد و تأکید می‌کند که مقایسهٔ اثر معماری از اثر داده و recipe آموزش جدا نیست.

## ساختار MoE: پارامترهای کل و پارامترهای فعال

در یک MLP معمولی، هر token از همان وزن‌های شبکهٔ feed-forward استفاده می‌کند. در **Mixture-of-Experts** چند MLP تخصصی وجود دارد و یک router بخشی از expertها را برای token انتخاب می‌کند. بنابراین «تعداد پارامتر کل» و «تعداد پارامتر فعال در هر token» یکسان نیستند.

فعال‌سازی زیرمجموعه‌ای از expertها می‌تواند محاسبهٔ هر token را نسبت به مدل dense هم‌اندازه تغییر دهد، ولی به‌تنهایی تضمین نمی‌کند مدل روی یک دستگاه کوچک جا شود. وزن‌های expertها هنوز باید ذخیره یا بارگذاری شوند؛ ارتباط میان GPUها، load balancing، ظرفیت router و سرعت حافظه هم هزینه دارند. برای سنجش MoE باید latency، throughput، مصرف حافظه، کیفیت و هزینهٔ serving را در یک workload مشخص گزارش کرد. [Switch Transformer](https://arxiv.org/abs/2101.03961) یک مرجع کلاسیک برای sparse expertهاست.

## از معماری چه چیزی را می‌توان پیش‌بینی کرد؟

معماری می‌تواند پرسش‌های درستی برای benchmark بسازد، نه پاسخ نهایی را از پیش تعیین کند. GQA یا latent attention ممکن است cache را تغییر دهد؛ MoE تعداد وزن‌های فعال هر token را تغییر می‌دهد؛ quantization حجم وزن را پایین می‌آورد؛ و طول context سقف نظری را مشخص می‌کند. اما کیفیت خروجی و سرعت واقعی همچنان به checkpoint، runtime، hardware، batch و نوع درخواست بستگی دارد.

برای مقایسهٔ دو مدل، این موارد را کنار هم ثبت کنید:

- **حافظه:** وزن‌ها، KV cache، activation و runtime overhead.
- **زمان:** prefill، زمان اولین token و سرعت decode جداگانه.
- **بار کاری:** طول prompt و پاسخ، batch و concurrency.
- **کیفیت:** معیار و مجموعه‌دادهٔ متناسب با مسئلهٔ خودتان.
- **شرایط:** نسخهٔ مدل، quantization، backend و سخت‌افزار.

## جمع‌بندی

یک LLM مولد را می‌توان به‌عنوان زنجیره‌ای از tokenizer، embedding، بلوک‌های attention و MLP، مسیرهای residual و head خروجی فهمید. تغییرات مهمی مثل GQA، MLA، attentionهای محدود یا خطی و MoE عموماً بخشی از هزینه را جابه‌جا می‌کنند؛ هیچ‌کدام به‌تنهایی برتری کلی را ثابت نمی‌کند. وقتی معماری را به سؤال قابل‌اندازه‌گیری تبدیل کنیم، انتخاب مدل از مقایسهٔ تعداد پارامترها فراتر می‌رود.

## منابع
- **منبع:** [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- **منبع:** [GQA: Training Generalized Multi-Query Transformer Models](https://arxiv.org/abs/2305.13245)
- **منبع:** [DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model](https://arxiv.org/abs/2405.04434)
- **منبع:** [Switch Transformers](https://arxiv.org/abs/2101.03961)
- **منبع:** [The Big LLM Architecture Comparison, Sebastian Raschka](https://magazine.sebastianraschka.com/p/the-big-llm-architecture-comparison)
