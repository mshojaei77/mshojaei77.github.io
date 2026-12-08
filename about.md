---
layout: article
lang: en
title: "About Mohammad Shojaei"
description: "Applied AI engineer with 2.5+ years building LLM applications, retrieval systems, and AI platform workflows."
permalink: /about/
nav_order: 6
hide_author_byline: true
seo:
  type: WebPage
---

# Mohammad Shojaei

**Applied AI Engineer · LLM Systems · Forward-Deployed AI**

Hi, I’m Mohammad. I have 2.5+ years of professional experience building LLM applications and the software around them. I enjoy moving prototypes into real workflows, where messy data and access rules matter. My work has ranged from document intelligence and voice agents to financial research pipelines and EEG software. I care about tracing an answer back to its evidence and finding a clear way to resume when a tool call or inference request fails.

[Email]({{ site.data.profile.links.email }}) · [LinkedIn]({{ site.data.profile.links.linkedin }}) · [GitHub]({{ site.data.profile.links.github }}) · [Hugging Face]({{ site.data.profile.links.huggingface }})

## What I work on

- **Retrieval and document intelligence:** Hybrid search, source-backed question answering, structured document data, and evaluation for Persian and multilingual content.
- **Agents and product integration:** Tool use, conversation state, access-controlled data, human approval, and workflows that can resume after failure.
- **Evaluation and inference:** Testing model behavior on defined tasks, diagnosing retrieval and serving problems, and running models with vLLM and LiteLLM.
- **Multilingual AI:** Persian language and document systems, plus multilingual voice and conversational applications.

## Selected public work

- **[Invoice-to-Pay Agent](/work/invoice-to-pay-agent/):** An open-source accounts-payable prototype with OCR/VLM extraction, three-way matching, fraud checks, exception review, human approval, mock ERP posting, evaluations, and audit logs. It makes the review and approval path visible instead of treating invoice extraction as the whole workflow. [GitHub repository](https://github.com/mshojaei77/invoice-to-pay-agent).
- **[ReActMCP](/work/reactmcp/):** A Python MCP server that connects assistants to Exa search. Domain, date, and required-text filters help narrow results; the server returns titles, URLs, dates, and summaries in a structured format. [GitHub repository](https://github.com/mshojaei77/ReActMCP).
- **[ParsiEval](/work/parsieval/):** Persian evaluation resources for knowledge, multimodal exam questions, and formal or conversational fluency. The public repository includes a 364-question knowledge benchmark and a 2,137-question Konkur 1404 suite across ten exam sessions. [GitHub repository](https://github.com/mshojaei77/ParsiEval).
- **[Persian models and datasets](https://huggingface.co/mshojaei77):** Models, adapters, tokenizers, training datasets, and evaluation resources published on Hugging Face, including a [Persian Gemma model](https://huggingface.co/mshojaei77/gemma-3n-E4B-persian).

[Browse all projects](/work/)

## Experience

Nova Ventures and Alborz R&D are concurrent roles.

{% assign nova = site.data.profile.experience | where: "organization", "Nova Ventures" | first %}
### {{ nova.organization | escape }} · {{ nova.title.en | escape }}
**{{ nova.period.en | escape }}**

I build application infrastructure and connect agents to existing software. That has included authenticated workspaces with isolated tenant data, durable background jobs with checkpoints and recovery, and authorization-aware data gateways that keep agents within existing business permissions. I also work on cost controls, reusable templates, human-approved actions, and automated integration tests. My main tools here are TypeScript, NestJS, Next.js, PostgreSQL, and MongoDB.

{% assign alborz = site.data.profile.experience | where: "organization", "Alborz R&D" | first %}
### {{ alborz.organization | escape }} · {{ alborz.title.en | escape }}
**{{ alborz.period.en | escape }}**

Across client engagements, I work from domain requirements through integration, evaluation, and rollout. The work spans banking, real estate, and media intelligence, with Persian document systems, enterprise RAG, and voice agents for Persian and Russian. I build retrieval and agent workflows, connect them to existing services, and investigate how they behave in use. My tools include Python, LangGraph, Qdrant, BM25, LlamaIndex, vLLM, LiteLLM, and Docker.

{% assign no_limits = site.data.profile.experience | where: "organization", "No Limits Market Ltd" | first %}
### {{ no_limits.organization | escape }} · {{ no_limits.title.en | escape }}
**{{ no_limits.period.en | escape }}**

I built an eight-stage financial intelligence pipeline for collecting news, researching topics, structuring analysis, and producing and translating reports. I also developed retrieval and reporting agents, with monitoring, deduplication, retries, and checkpoints for recovery. The work used Python, Flask, web scraping, and LLM APIs.

{% assign alpha = site.data.profile.experience | where: "organization", "Alpha Neuroscience" | first %}
### {{ alpha.organization | escape }} · {{ alpha.title.en | escape }}
**{{ alpha.period.en | escape }}**

I developed software for real-time, multichannel EEG recording, visualization, and analysis, including signal-quality checks, artifact handling, and frequency-domain features. I also worked on patient-data workflows, automated reports, and educational and conversational prototypes for neuroscience and mental health. The stack included Python, MNE-Python, NumPy, SciPy, PyQt5, PyQtGraph, and SQLite.

**Education:** {{ site.data.profile.education.degree.en | escape }}, {{ site.data.profile.education.institution.en | escape }}, {{ site.data.profile.education.year.en | escape }}.

## Tools

My day-to-day stack includes Python and TypeScript; LangGraph, LangChain, MCP, and LlamaIndex; Qdrant, BM25, PostgreSQL, and MongoDB; and vLLM, LiteLLM, PyTorch, Hugging Face, and Docker.

## Writing, learning, and research

I write about practical LLM engineering, retrieval and evaluation, model inference, and debugging. Browse my [technical articles](/writing/), [book and paper notes](/reading/), [learning paths](/learn/), and [research lab](/lab/).

## Get in touch

I’m open to Applied AI and Forward-Deployed AI roles across Europe, including relocation with employer-supported work authorization. I’m also glad to collaborate on open-source projects. For a role, project, or technical conversation, [email me]({{ site.data.profile.links.email }}).
