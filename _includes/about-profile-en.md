# Mohammad Shojaei

**Applied AI Engineer · Forward-Deployed AI Engineer**

LLM systems, agents and RAG.

Hi, I’m Mohammad. I have 2.5+ years of professional experience building LLM applications and the software around them. I enjoy taking a prototype into a real workflow, where messy data and access rules matter. I’ve worked on document intelligence, multilingual voice assistants, financial research pipelines and EEG software. I care about answers you can trace to evidence and systems that recover clearly when a tool call or inference request fails.

[Email]({{ site.data.profile.links.email }}) · [LinkedIn]({{ site.data.profile.links.linkedin }}) · [GitHub]({{ site.data.profile.links.github }}) · [Hugging Face]({{ site.data.profile.links.huggingface }})

## What I work on

I tend to focus on what makes an AI workflow usable: access, state, evidence and recovery. Invoice-to-Pay Agent is a public example, following an invoice through matching, exception review, human approval and an audit trail.

- **Retrieval and document intelligence:** Hybrid search, source-backed question answering, structured document data, and evaluation for Persian and multilingual content.
- **Agents and product integration:** Tool use, conversation state, access-controlled data, human approval, and workflows that can resume after failure.
- **Evaluation and inference:** Testing model behavior on defined tasks, diagnosing retrieval and serving problems, and running models with vLLM and LiteLLM.
- **Multilingual AI:** Persian language and document systems, plus multilingual voice and conversational applications.

## Selected public work

- **[Invoice-to-Pay Agent](/work/invoice-to-pay-agent/):** An open-source accounts-payable prototype with OCR/VLM extraction, three-way matching, fraud checks, exception review, human approval, mock ERP posting, evaluations, and audit logs. It makes the review and approval path visible instead of treating invoice extraction as the whole workflow. [GitHub repository](https://github.com/mshojaei77/invoice-to-pay-agent).
- **[ReActMCP](/work/reactmcp/):** A Python MCP server that connects assistants to Exa search. Domain, date, and required-text filters narrow results; the server returns titles, URLs, dates, and summaries in a structured format. It had 145 GitHub stars and 29 forks on December 8, 2026. [GitHub repository](https://github.com/mshojaei77/ReActMCP).
- **[ParsiEval](/work/parsieval/):** Persian evaluation resources for knowledge, multimodal exam questions, and formal or conversational fluency. The public repository includes a 364-question knowledge benchmark, a 2,137-question Konkur 1404 suite across ten exam sessions, and 30 judge-scored fluency cases across ten everyday domains. [GitHub repository](https://github.com/mshojaei77/ParsiEval).
- **[Persian models and datasets](https://huggingface.co/mshojaei77):** Models, adapters, tokenizers, and evaluation resources on Hugging Face, including a [Persian Gemma model](https://huggingface.co/mshojaei77/gemma-3n-E4B-persian) and a [merged Persian corpus with 14.7 million rows](https://huggingface.co/datasets/mshojaei77/PersianCorpus_merged).

[Browse all projects](/work/)

Other public work: [Persian OCR benchmark](https://huggingface.co/datasets/mshojaei77/persian-ocr-bench) and [Open Notebook](https://github.com/mshojaei77/open-notebook).

## Experience

These are calendar date ranges; some roles overlapped. Nova Ventures and Alborz R&D are both current.

{% assign nova = site.data.profile.experience | where: "organization", "Nova Ventures" | first %}
### {{ nova.organization | escape }} · {{ nova.title.en | escape }}
**{{ nova.period.en | escape }}**

I build application infrastructure and connect agents to existing software. That includes authenticated workspaces with isolated tenant data, durable background jobs with checkpoints and recovery, and authorization-aware data gateways that keep agents within existing business permissions. I also work on AI-assisted application generation, cost controls, reusable templates, human-approved actions, and automated integration tests. My main tools here are TypeScript, NestJS, Next.js, PostgreSQL, and MongoDB.

{% assign alborz = site.data.profile.experience | where: "organization", "Alborz R&D" | first %}
### {{ alborz.organization | escape }} · {{ alborz.title.en | escape }}
**{{ alborz.period.en | escape }}**

I work alongside client teams from domain requirements through integration, evaluation, and rollout. Projects have included Persian document question answering and enterprise RAG, voice and text assistants in Persian and Russian, and multilingual speech and media intelligence. I build hybrid retrieval and evidence paths, connect agent tools to existing services, and evaluate model and inference behavior before rollout. My tools include Python, LangGraph, Qdrant, BM25, LlamaIndex, vLLM, LiteLLM, and Docker.

{% assign no_limits = site.data.profile.experience | where: "organization", "No Limits Market Ltd" | first %}
### {{ no_limits.organization | escape }} · {{ no_limits.title.en | escape }}
**{{ no_limits.period.en | escape }}**

In this contract role, I built an eight-stage financial intelligence pipeline for collecting news, researching topics, structuring analysis, and producing and translating reports. I also developed retrieval and reporting agents, with monitoring, deduplication, retries, and checkpoints for recovery. The work used Python, Flask, web scraping, and LLM APIs.

{% assign alpha = site.data.profile.experience | where: "organization", "Alpha Neuroscience" | first %}
### {{ alpha.organization | escape }} · {{ alpha.title.en | escape }}
**{{ alpha.period.en | escape }}**

I developed software for real-time, multichannel EEG recording, visualization, and analysis, including signal-quality checks, artifact handling, and frequency-domain features. I also worked on patient-data workflows, automated reports, and educational and conversational prototypes for neuroscience and mental health. The stack included Python, MNE-Python, NumPy, SciPy, PyQt5, PyQtGraph, and SQLite.

**Education:** {{ site.data.profile.education.degree.en | escape }}, {{ site.data.profile.education.institution.en | escape }}, {{ site.data.profile.education.year.en | escape }}.

**English:** IELTS Academic, overall band score 7.0 (June 2026).

## Tools

I work mostly in Python and TypeScript. For agents and retrieval, I use LangGraph, LangChain, MCP, LlamaIndex, Qdrant, and BM25; for data, PostgreSQL and MongoDB; and for model work, vLLM, LiteLLM, and PyTorch.

## Writing, learning, and research

I write about practical LLM engineering, retrieval and evaluation, model inference, and debugging. Browse my [technical articles](/writing/), [book and paper notes](/reading/), [AI Engineering Roadmap](/roadmap.html), and [research lab](/lab/).

## Get in touch

I’m based in Iran and open to Applied AI and Forward-Deployed AI roles across Europe, including relocation with employer-supported work authorization. I’m also glad to collaborate on open-source projects. For a role, project, or technical conversation, [email me]({{ site.data.profile.links.email }}).
