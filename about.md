---
layout: article
lang: en
title: "About Mohammad Shojaei"
description: "Applied AI work in document intelligence, conversational and speech systems, and AI platform integration."
permalink: /about.html
nav_order: 6
---

# Mohammad Shojaei

**Applied AI · LLM systems · Forward-Deployed Engineering**

I work on applied AI systems that have to fit into larger products: Persian document question answering, multilingual voice agents, broadcast search, and software that connects agents to business applications. Across these projects, retrieval, access control, and dependable services are part of the work alongside model behavior.

[Email](mailto:shojaei.dev@gmail.com) · [LinkedIn](https://www.linkedin.com/in/mshojaei77/) · [GitHub](https://github.com/mshojaei77) · [Hugging Face](https://huggingface.co/mshojaei77) · [Technical blog](https://mshojaei77.github.io/) · [فارسی](/fa/about/)

I’ve left out client names, internal endpoints, production data, and proprietary implementation details. The figures below come from project records, not independent audits or business KPIs.

## 1. Enterprise document intelligence

For an enterprise document system, I worked on Persian question answering over versioned documents and structured tables. Answers needed traceable sources, and the service had to enforce authorization.

Documents are represented as text and tables. I combined dense retrieval and BM25 with RRF, then exposed the retrieved material to agent tools. An authenticated streaming API returns answers grounded in that evidence.

- I implemented hybrid retrieval, structured table access, document source and version tracking, and deterministic calculation tools.
- I separated AI Core from its web and messaging adapters. That included signed service requests, durable conversation state, and release safeguards.
- I integrated self-hosted inference and built diagnostics for failures in ingestion, retrieval, and release.

An evaluation PR recorded 785 passing tests and three skipped. That is software and regression evidence, not a measure of answer accuracy. The successor AI Core remains an integration candidate. Independent semantic and banking-policy acceptance are still open.

I keep authorization and evidence handling in application code, while the language model interprets meaning. A citation points to a source; it does not prove that the answer is right.

## 2. Conversational AI and speech intelligence

For a multilingual property voice agent, I worked on a workflow for both voice and text. Input passes through language routing to a state-machine agent, which searches for properties, calls tools, and streams a response. Conversation summaries are computed asynchronously.

- I built Persian and Russian retrieval with DuckDB and Qdrant. LangGraph managed conversation state, tools ran in parallel, and memory extraction stayed outside the response path.
- I prepared transcripts for fine-tuning and scenario evaluation. I also contributed to outreach and turn-detection model development.
- A recorded benchmark compared time to first token and throughput across 11 models under documented conditions. It is a model comparison, not a production latency SLA.

### Broadcast intelligence

The broadcast workflow captures continuous streams, transcribes them with FFmpeg and Whisper, then stores transcripts for scoped retrieval and cited conversational analysis.

- I developed capture and transcript workflows and connected a Next.js control panel to PostgreSQL and LlamaIndex retrieval.
- I added retrieval and citation diagnostics. The candidate evaluation ledger covers 105 queries across seven broadcast days.

The ledger still needs annotation and review, so it does not support final recall, accuracy, or cost-saving claims.

## 3. Reliable AI platforms and agent integration

I also worked on infrastructure that lets AI agents build applications and on a gateway that controls their access to business data.

### Infrastructure for building applications with AI

An authenticated workspace puts jobs on a durable PostgreSQL queue for a dedicated worker. Events and checkpoints are saved so the project can recover its state.

- I implemented server-side ownership checks, workspace-scoped resources, worker recovery, admission limits, and cost reservation and reconciliation.
- The merged platform changes passed hosted CI. An earlier candidate run recorded 252/252 passing server tests. At that point, the platform changes were an internal baseline and had not launched publicly.

### Enterprise agent gateway

Requests begin with an authenticated principal. Schema-constrained tools run scoped queries or propose actions for approval. The service checks authorization again before making a transactional write.

- I authored NestJS/TypeScript and MongoDB integrations for constrained reads, safe aggregation, and human-approved writes.
- Local tests using synthetic test infrastructure recorded 16/16 passing HTTP-to-MongoDB checks for scoped appointment workflows.

At the time this portfolio was prepared, the gateway PRs were under review. The local test results do not establish live deployment or adoption.

## Public work

- [ReActMCP](https://github.com/mshojaei77/ReActMCP) is an MCP server for web search. The December 2026 snapshot lists 145 stars.
- [ParsiEval](https://github.com/mshojaei77/ParsiEval) is a Persian evaluation suite with 364 knowledge questions, 2,137 exam questions, and 30 fluency cases.
- The [Persian Gemma model](https://huggingface.co/mshojaei77/gemma-3n-E4B-persian) is a published model adaptation for Persian.
- [Open Notebook](https://github.com/mshojaei77/open-notebook) is a configurable RAG and knowledge-management project.

For more engineering notes, see [technical writing](/writing/).
