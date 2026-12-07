---
layout: article
lang: en
title: "About Mohammad Shojaei"
description: "Applied AI engineer working on LLM systems, forward-deployed AI, and multilingual applications."
permalink: /about/
nav_order: 6
hide_author_byline: true
seo:
  type: WebPage
---

# Mohammad Shojaei

**Applied AI Engineer · Forward-Deployed AI · LLM Systems**

Hi, I’m Mohammad. I build AI systems around language models, especially the parts that connect them to documents, tools, and real workflows. I like figuring out where a system got its answer, where it lost track, and what it needs to recover.

[Email]({{ site.data.profile.links.email }}) · [LinkedIn]({{ site.data.profile.links.linkedin }}) · [GitHub]({{ site.data.profile.links.github }}) · [Hugging Face]({{ site.data.profile.links.huggingface }})

## What I’m working on

My work covers agents, retrieval, evaluation, and model inference, with a focus on Persian and other multilingual uses. I also care about the infrastructure around them: secure integrations, recoverable workflows, and a clear picture of failure.

## Selected public work

- **[Invoice-to-Pay Agent](/work/invoice-to-pay-agent/):** A public prototype for invoice review with rule-based checks, human approval, and mock ERP posting.
- **[ReActMCP](/work/reactmcp/):** An MCP server that gives assistants access to Exa web search and structured results.
- **[ParsiEval](/work/parsieval/):** Persian LLM evaluation across knowledge, exam questions, and language fluency.
- **[Persian models and datasets](https://huggingface.co/mshojaei77):** Public model and dataset work, including a [Persian Gemma model](https://huggingface.co/mshojaei77/gemma-3n-E4B-persian).

[Browse all projects](/work/)

## Experience

{% for role in site.data.profile.experience %}
- **{{ role.organization | escape }}** · {{ role.title.en | escape }} · {{ role.period.en | escape }}
{% endfor %}

**Education:** {{ site.data.profile.education.degree.en | escape }}, {{ site.data.profile.education.institution.en | escape }}, {{ site.data.profile.education.year.en | escape }}.

## Writing, learning, and research

I write about the engineering problems I run into. Read my [articles](/writing/), follow the weekly [Building Production AI newsletter]({{ site.data.profile.links.newsletter }}), browse [book and paper notes](/reading/), explore [learning paths](/learn/), or visit the [research lab](/lab/). I’m also writing *LLM Engineering in Action*.

## Get in touch

I’m open to Applied AI and Forward-Deployed AI roles in Europe, technical conversations, and open-source collaboration. For a role or project, [email me]({{ site.data.profile.links.email }}).
