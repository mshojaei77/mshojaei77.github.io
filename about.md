---
layout: article
lang: en
title: "About — Mohammad Shojaei"
description: "Selected work in document intelligence, conversational AI, speech systems, and reliable AI platforms."
permalink: /about.html
nav_order: 6
---

# Mohammad Shojaei

**Applied AI · LLM Systems · Forward-Deployed Engineering**

I build applied AI systems for real workflows, including document intelligence, conversational agents, speech pipelines, and permission-aware software integrations. This page presents selected engineering contributions and the evidence available for each.

[Email](mailto:shojaei.dev@gmail.com) · [LinkedIn](https://www.linkedin.com/in/mshojaei77/) · [GitHub](https://github.com/mshojaei77) · [Hugging Face](https://huggingface.co/mshojaei77) · [Technical blog](https://mshojaei77.github.io/) · [فارسی](/fa/about/)

The examples below omit client names, internal endpoints, production data, and proprietary implementation details. Results are project evidence, not independent audits or business KPIs.

## 01 — Enterprise document intelligence

**Challenge:** Enable reliable, Persian-first question answering across versioned documents and structured tables, with explicit source provenance and service authorization.

**Architecture:** Document ingestion → structured document and table representation → dense and BM25 retrieval fused with RRF → agent tools → evidence-aware answer → authenticated streaming API.

**Contributions**

- Implemented hybrid retrieval, structured table access, source-version provenance, and deterministic calculation tools.
- Separated AI Core from web and messaging adapters; developed signed service requests, durable conversation state, and release lifecycle safeguards.
- Integrated self-hosted inference and developed diagnostics for ingestion, retrieval, and release failures.

**Evidence and limits:** A documented evaluation PR recorded 785 passing tests and three skipped. This is regression and software-test evidence; it does not measure answer accuracy. The successor AI Core is an integration candidate. Independent semantic and banking-policy acceptance remain open.

**Design choice:** Keep evidence handling and authorization deterministic while using the language model to interpret meaning. A citation points to a source; it does not establish that the answer is semantically correct.

## 02 — Conversational AI and speech intelligence

The work covers a multilingual conversational agent and a separate broadcast-intelligence workflow.

### Conversational agent

**Architecture:** Voice or text input → language routing → state-machine agent → property search and tool calls → streaming response, with conversation summaries computed asynchronously.

- Developed multilingual retrieval with DuckDB and Qdrant, LangGraph state management, parallel tools, and non-blocking memory extraction.
- Built transcript preparation, fine-tuning, and scenario-evaluation workflows; contributed to outreach and turn-detection model development.
- Compared time to first token and throughput across 11 models in a recorded inference benchmark.

The model benchmark is a comparison under documented conditions, not a production latency SLA.

### Broadcast intelligence

**Architecture:** Continuous stream capture → FFmpeg and Whisper transcription → durable transcript storage → scoped retrieval → citations and conversational analysis.

- Developed capture and transcript workflows and integrated a Next.js control panel with PostgreSQL and LlamaIndex retrieval.
- Implemented retrieval and citation diagnostics, including a candidate evaluation ledger of 105 queries across seven broadcast days.

The ledger is a candidate benchmark that needs further annotation and review. No final recall, accuracy, or cost-saving figure is claimed.

## 03 — Reliable AI platforms and agent integration

**Challenge:** Make agent-driven application building and enterprise data access recoverable, permission-aware, and testable.

### Durable application-building infrastructure

**Architecture:** Authenticated workspace → durable PostgreSQL queue → dedicated worker → persisted events and checkpoints → recoverable project state.

- Implemented server-side ownership checks, scoped resources, worker recovery, admission limits, and cost reservation and reconciliation.
- Merged platform changes passed hosted CI. An earlier candidate run recorded 252/252 passing server tests. The merged work is an internal baseline, not a public launch.

### Permission-aware enterprise agent gateway

**Architecture:** Authenticated principal → schema-constrained tool → scoped query or approval proposal → current authorization revalidation → transactional write.

- Authored NestJS/TypeScript and MongoDB integrations for constrained reads, safe aggregation, and human-approved writes.
- Documented 16/16 passing local HTTP-to-MongoDB checks for scoped appointment workflows using synthetic test infrastructure.

At the time this portfolio was prepared, the gateway PRs were under review. The local test results do not establish live deployment or adoption.

## Public work

- [ReActMCP](https://github.com/mshojaei77/ReActMCP) — MCP web-search server; 145 GitHub stars in the December 2026 snapshot.
- [ParsiEval](https://github.com/mshojaei77/ParsiEval) — Persian evaluation suite with 364 knowledge questions, 2,137 exam questions, and 30 fluency cases.
- [Persian Gemma model](https://huggingface.co/mshojaei77/gemma-3n-E4B-persian) — published Persian model adaptation.
- [Open Notebook](https://github.com/mshojaei77/open-notebook) — configurable RAG and knowledge-management project.

For more engineering notes, see [technical writing](/writing/).
