---
layout: article
lang: en
title: "About — Mohammad Shojaei"
description: "Applied AI and software engineering portfolio: LLM systems, agents, RAG, deployment, evaluation and open source."
permalink: /about.html
nav_order: 6
---

# Mohammad Shojaei

**Applied AI & Software Engineer | LLM Systems, Agents & RAG**

I build end-to-end AI systems for real workflows, from data preparation and model post-training to secure APIs, evidence retrieval, evaluation and self-hosted inference. I have 2.5+ years of professional engineering experience across enterprise AI, conversational systems, software platforms and scientific computing.

[Email](mailto:shojaei.dev@gmail.com) · [LinkedIn](https://www.linkedin.com/in/mshojaei77/) · [GitHub](https://github.com/mshojaei77) · [Hugging Face](https://huggingface.co/mshojaei77) · [فارسی](/fa/about/)

Open to Applied AI, LLM Systems and Forward-Deployed AI engineering opportunities, including European relocation.

## Selected technical portfolio

These case studies describe my engineering contributions at a high level. Client names, internal endpoints, proprietary code and customer data are omitted. Test results are documented project evidence, not independent audits or business KPIs.

### 01 — Enterprise document intelligence

**Challenge:** Reliable Persian-first question answering across versioned documents and structured tables, with explicit provenance and authorization.

**Architecture:** Document ingestion → document/table representation → dense + BM25 retrieval (RRF) → agent tools → evidence-aware answer → authenticated streaming API.

- Implemented hybrid retrieval, structured table access, source-version provenance and deterministic calculation tools.
- Separated AI Core from web and messaging adapters; developed signed service requests, persistent conversation state and release lifecycle safeguards.
- Integrated self-hosted inference and developed diagnostics for ingestion, retrieval and release failures.

**Evidence:** A documented evaluation PR recorded 785 passing tests and three skipped. This is software/regression-test evidence, not answer accuracy. The successor AI Core is an integration candidate; independent semantic and domain acceptance remain open.

**Engineering trade-off:** Keep authorization and evidence handling deterministic while letting the language model interpret meaning. A citation is a source pointer, not proof of correctness.

### 02 — Conversational AI and model post-training

**Challenge:** Adapt multilingual voice workflows to operational constraints, including response time, state continuity and dialogue quality.

**Architecture:** Voice/text input → language routing → state-machine agent → property search and tool calls → streaming response, with asynchronous conversation summaries.

- Developed Persian/Russian property retrieval with DuckDB and Qdrant, LangGraph state management, parallel tools and non-blocking memory extraction.
- Integrated ASR, TTS and LiveKit workflows; built transcript preparation, fine-tuning and scenario evaluation tooling.
- Contributed to Qwen3 outreach and turn-detection model development.

**Evidence:** Compared time to first token and throughput across 11 models under documented benchmark conditions. This is a comparison, not a production latency SLA.

### 03 — Broadcast and speech intelligence

**Challenge:** Convert continuous broadcasts into searchable, source-grounded multilingual evidence.

**Architecture:** Stream capture → FFmpeg/Whisper transcription → durable transcript storage → scoped retrieval → cited conversational analysis.

- Developed capture and transcript workflows and integrated a Next.js control panel with PostgreSQL/LlamaIndex retrieval.
- Implemented retrieval and citation diagnostics for Arabic broadcasts and multilingual queries.

**Evidence:** Built a candidate evaluation ledger of 105 queries across seven broadcast days. Further annotation and review are needed; no final recall, accuracy or cost-saving figure is claimed.

### 04 — Durable AI application-building infrastructure

**Challenge:** Make agent-driven application building recoverable, isolated and testable.

**Architecture:** Authenticated workspace → durable PostgreSQL queue → dedicated worker → persisted events/checkpoints → recoverable project state.

- Implemented server-side ownership checks, scoped resources, worker recovery, admission limits and cost reservation/reconciliation.
- Added reusable application-building infrastructure and automated browser/server verification.

**Evidence:** Merged platform changes passed hosted CI; an earlier candidate run recorded 252/252 passing server tests. The merged work is an internal baseline, not a public launch.

### 05 — Permission-aware enterprise agent integration

**Challenge:** Connect agents to existing business applications without delegating authorization to the language model.

**Architecture:** Authenticated principal → schema-constrained tool → scoped query or approval proposal → current authorization revalidation → transactional write.

- Authored NestJS/TypeScript and MongoDB integrations for constrained reads, safe aggregation and human-approved writes.
- Developed transactional scheduling safeguards and assistant integrations across existing applications.

**Evidence:** Documented 16/16 passing local HTTP-to-MongoDB checks for scoped appointment workflows using synthetic test infrastructure. The relevant integration PRs were under review at the time of this portfolio.

## Professional experience

### Alborz R&D — Applied AI & Software Engineer (Contract)
April 2025 – Present

Ongoing client engagements in banking, real estate and media intelligence. My work spans document QA, conversational AI, speech workflows, model adaptation, secure service integration, evaluation and deployment (case studies 01–03).

### Nova Ventures — AI Platform & Software Engineer
July 2026 – Present

AI application-building infrastructure, authenticated workspaces, durable execution and authorization-aware agent integration (case studies 04–05).

### No Limits Market Ltd — AI Engineer, Financial Intelligence
February 2025 – October 2025

- Built an eight-stage financial intelligence pipeline from RSS/web ingestion and research through analysis, translation and delivery.
- Developed market-data agents, structured reporting, economic-calendar and trading-signal automation, with checkpointing, validation, deduplication and retries.

### Alpha Neuroscience — ML & Scientific Software Engineer
May 2024 – August 2025

- Developed real-time multichannel EEG acquisition, visualization and analysis software with PyQt5, MNE-Python, NumPy and SciPy.
- Implemented preprocessing, artifact detection, FFT/PSD, band-power features, patient workflows, Windows packaging and AI-enabled education prototypes.

### Independent engineering & open source

Independent R&D, document parsing, OCR evaluation, LLM-assisted content automation, public model and dataset releases, and technical education.

## Public work you can inspect

- **[ReActMCP](https://github.com/mshojaei77/ReActMCP)** — MCP web-search server; 145 GitHub stars and 29 forks (December 2026 snapshot).
- **[ParsiEval](https://github.com/mshojaei77/ParsiEval)** — Persian LLM evaluation suite: 364 knowledge questions, 2,137 exam questions and 30 fluency cases, with resumable runners and leaderboard tooling.
- **[Persian Gemma model](https://huggingface.co/mshojaei77/gemma-3n-E4B-persian)** — published Persian model adaptation and [QLoRA experiment](https://github.com/mshojaei77/gemma-3n-E4B-persian-qlora).
- **[Persian Corpus](https://huggingface.co/datasets/mshojaei77/PersianCorpus_merged)** and **[Terminal Command SFT](https://huggingface.co/datasets/mshojaei77/terminal-command-execution-sft)** — corpus curation and conversational instruction-tuning data.
- **[Persian OCR Bench](https://github.com/mshojaei77/persian-ocr-bench)** — reproducible Persian OCR evaluation tooling.
- **[Open Notebook](https://github.com/mshojaei77/open-notebook)** — configurable RAG and knowledge management with Streamlit, LangChain and FAISS.
- **[pytsetmc-api](https://github.com/mshojaei77/pytsetmc-api)** — Python market-data tooling.

Explore more [projects](/work/) and [technical writing](/writing/), including practical lessons on agents, retrieval, model evaluation and inference.

## Technical skills

**Languages & software:** Python, TypeScript, JavaScript, SQL; FastAPI, Flask, Django, NestJS, Next.js, React, Angular; REST, SSE, WebSockets.

**LLM systems:** LangChain, LangGraph, LlamaIndex, MCP, agent orchestration, context management, tool calling, structured outputs, human-in-the-loop workflows.

**Retrieval & ML:** Qdrant, FAISS, BM25/RRF, embeddings, OCR/VLM, PyMuPDF, Docling; PyTorch, Transformers, Unsloth, LoRA/QLoRA, SFT, quantization; Whisper, LiveKit, MNE-Python, NumPy, SciPy.

**Infrastructure & reliability:** RunPod, Vest.AI, private GPU/VPS servers, vLLM, LiteLLM, Docker, Linux, Nginx, systemd, GitHub Actions, Pytest, Playwright; PostgreSQL, MongoDB, Redis, DuckDB, SQLite.

## Education & languages

**B.Sc. Computer Engineering** — Higher Education Complex of Bam, September 2024.

Persian (native); English (IELTS Academic 7.0, June 2026).

## About this site

I publish practical learning material on LLMs, RAG, agents, evaluation and production-oriented AI engineering. My goal is to make the work reproducible: clear concepts, concrete code, realistic failure modes and measurable evidence. I care about systems that expose their limitations rather than hide them.
