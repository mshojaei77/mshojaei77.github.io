---
layout: article
lang: en
title: "AI Engineering Roadmap"
description: "A hands-on learning path from neural networks to production LLM systems."
permalink: /roadmap.html
nav_order: 7
---
# AI Engineer Roadmap 2026

> From your first Python program to reliable AI applications.

This roadmap is for anyone who wants to become an **Applied AI Engineer**: a software engineer who builds, evaluates and operates applications powered by AI. It combines programming, backend engineering, machine learning, data, LLM applications and production systems. Training foundation models is an optional specialization, not a requirement for getting started.

## Start here

**New to programming?** Start at 1. If you already develop software, check 1–2 and start at 3. If you have an ML background, make sure you can build a backend before moving into AI applications. Skip a category only if you can meet its checkpoint.

| Learning path | Categories |
| --- | --- |
| Foundations | [1. Programming & Computer Science](#1-programming--computer-science) → [2. Software & Backend Engineering](#2-software--backend-engineering) |
| AI foundations | [3. AI, ML & LLM Fundamentals](#3-ai-ml--llm-fundamentals) → [4. Data Engineering for AI](#4-data-engineering-for-ai) |
| Applied AI | [5. LLM Application Engineering](#5-llm-application-engineering) → [6. Evaluation & Experimentation](#6-evaluation--experimentation) |
| Intelligent systems | [7. RAG & Knowledge Engineering](#7-rag--knowledge-engineering) and [8. Agents & Harness Engineering](#8-agents--harness-engineering) |
| Production | [9. Production AI Engineering](#9-production-ai-engineering) |
| Optional depth | [10. Advanced AI & Specializations](#10-advanced-ai--specializations) |

Follow 1–6 in order. Then study 7 and 8 (RAG first is recommended, but neither depends on the other). Finish the core with 9. Choose a specialization when you meet its prerequisites.

**How to follow the roadmap:** Study the topics in order using the selected resources, complete the practical milestone and demonstrate the checkpoint before moving on. You do not need to finish every linked course. Revisit difficult concepts with a fresh exercise a week or so later. Use peer review when available.

**Start small:** Install Python 3, Git and a code editor. Add FastAPI, PostgreSQL, pytest, a model API or local model, and Docker only when the roadmap introduces them. You do not need a GPU, a paid course or a premium AI subscription. Use public or synthetic data, small datasets and local development. If model access is unavailable, use mock responses for software tests and mark real-model evaluation as pending. Mock tests do not establish AI quality.

### Using AI while learning

Follow one progression: **AI tutor → pair programmer → supervised coding agent.** In 1, use AI for hints, explanations and feedback; write and debug the core exercises yourself. In 2, collaborate on small changes and learn to review Git diffs. From 3 onward, delegate bounded tasks only when you can specify and verify them: define acceptance criteria, review changes and run independent checks. Choose one accessible tool (Claude Code, Codex, OpenCode or Cursor); no need to learn them all. Keep agent permissions limited, protect secrets and follow course AI policies. Return to tutoring for unfamiliar concepts.

This is AI-assisted software engineering, not vibe coding: the goal is verified, maintainable software, not merely a working-looking demo. See [Agentic Engineering Patterns](https://simonwillison.net/guides/agentic-engineering-patterns/) for professional practices.

### Your running project

Build one evolving support-ticket application: a Python script, a conventional backend, an evaluated AI feature, a document assistant and an approval-gated automation workflow. Keep working versions in Git. The same path works with a library, inventory or other fictional application. Three portfolio projects emerge at 6, 7 and 8; at 9, harden one of them rather than starting again.

---

## 1. Programming & Computer Science

**Goal:** Write, understand and debug small programs independently.

### Learn in this order

1. **Python basics:** variables, data types, strings, operators, conditions and loops.
2. **Functions and collections:** parameters, return values, lists, dictionaries, sets, classes and basic object-oriented programming.
3. **Files and errors:** text, CSV, JSON, exceptions, input validation and debugging.
4. **Developer tools:** terminal, modules, packages, virtual environments, type hints, Git and unit tests.
5. **Computer science essentials:** data structures, searching and sorting, time complexity, memory and processes.

**Start with:** [Harvard CS50P](https://cs50.harvard.edu/python/) — weeks 0–6, including problem sets; revisit weeks 7–9 for regex, classes and additional Python features. For the terminal and Git, use the relevant lessons of [MIT's Missing Semester](https://missing.csail.mit.edu/). Keep the [Python virtual environments guide](https://docs.python.org/3/tutorial/venv.html) as a setup reference.

**Build:** A Python script that reads support tickets from CSV, validates missing and duplicate records, categorizes messages using simple rules and includes unit tests.

**Optional first AI experiment:** Try one text request using the [OpenAI quickstart](https://developers.openai.com/api/docs/quickstart) or [Ollama quickstart](https://docs.ollama.com/quickstart), depending on access. Compare a few model classifications with your rules. Do not make this a prerequisite for the next category.

**Move on when:** You can write, explain, modify and debug a small program without generated solutions, including an unfamiliar input and a failing test.

---

## 2. Software & Backend Engineering

**Goal:** Build a reliable conventional backend before adding AI.

### Learn in this order

1. **Web and APIs:** HTTP, requests and responses, REST, JSON, status codes, input validation and error handling.
2. **Databases:** SQL, filtering, joins, relational schemas, primary and foreign keys, indexes, transactions and parameterized queries.
3. **Application design:** routes, business logic, database access, configuration, dependency management, migrations and synchronous versus asynchronous I/O.
4. **Security and testing:** authentication, authorization, user isolation, secrets, unit tests and API/database integration tests.
5. **Packaging:** Docker images, containers, volumes, networks and Compose; reproducible local environments.

**Start with:** [FastAPI tutorial](https://fastapi.tiangolo.com/tutorial/) — First Steps, Path Parameters, Request Body, Handling Errors, Security and Testing. Study chapters 1–2 and the foreign key and transaction sections of chapter 3 in the [PostgreSQL tutorial](https://www.postgresql.org/docs/current/tutorial.html). Use [pytest](https://docs.pytest.org/en/stable/getting-started.html) for assertions and fixtures, and [Docker's beginner guide](https://docs.docker.com/learn/paths/get-started-with-docker-containers/) for packaging.

**Build:** Extend the ticket script into an API with create, list, read and update operations. Start in memory, then add PostgreSQL, authentication, ownership checks and integration tests. Run it locally or in a private test environment. Save this conventional backend as the foundation of Project 1.

**Move on when:** The backend works without any model, persists data across restarts and prevents cross-user access. Independently add a small authorized filter, diagnose a failing test and review the resulting diff.

**Defer:** Microservices, Kubernetes and complex frontend frameworks.

---

## 3. AI, ML & LLM Fundamentals

**Goal:** Understand model behavior, limitations and the trade-offs involved in selecting a model.

### Learn in this order

1. **Machine learning:** features, labels, regression, classification, supervised and unsupervised learning, training versus inference, generalization and overfitting.
2. **Mathematical foundations:** vectors, matrices, dot products, probability, descriptive statistics, loss and gradient descent.
3. **Neural networks:** layers, activations, training objectives and basic optimization.
4. **Language models:** tokenization, embeddings, attention, Transformers, next-token prediction, context windows, sampling and instruction tuning.
5. **Model selection:** task quality, model cards, licensing, supported context and modalities, latency, cost and hosted versus local inference.

**Start with:** [Google ML Crash Course](https://developers.google.com/machine-learning/crash-course) — regression, classification, datasets, generalization, neural networks, embeddings and introductory LLMs. Then study Chapter 1 of the [Hugging Face LLM Course](https://huggingface.co/learn/llm-course/en/chapter1/1). Return to deeper training material in 10 if needed.

**Build:** Complete a small classification experiment with separate training and test data. Inspect tokenization and incorrect predictions. Compare your ticket classification rules with a model if available, and document the model choice and limitations.

**Move on when:** You can explain training versus inference, tokens versus embeddings and why held-out evaluation matters. Given a new task, choose a sensible rule or model baseline and justify it.

**Defer:** Training Transformers from scratch, GPU kernels and advanced optimization.

---

## 4. Data Engineering for AI

**Goal:** Prepare trustworthy, traceable inputs for AI applications.

### Learn in this order

1. **Data collection:** CSV, JSON, authorized APIs, pagination, HTML and public documents; privacy, permissions and licensing.
2. **Document parsing:** text extraction from HTML and PDFs, OCR for scans, document structure, headings, tables and reading order.
3. **Cleaning and validation:** schemas, types, missing values, duplicates, Unicode, dates, numeric values and units.
4. **Repeatable pipelines:** raw versus processed data, source IDs, versions, provenance, failure reporting and idempotent ingestion.
5. **Reference data:** reviewed expected facts, source locations, uncertain labels and extraction coverage.

**Start with:** [pandas introductory tutorials](https://pandas.pydata.org/pandas-docs/stable/getting_started/intro_tutorials/) — reading and writing data, selecting subsets, deriving columns and combining tables. Use [pypdf's extraction guide](https://pypdf.readthedocs.io/en/stable/user/extract-text.html) for native PDF extraction and its limitations.

**Build:** A repeatable ingestion pipeline for a small collection of public or fictional help articles. Preserve source IDs and versions, report missing or failed content, and compare selected text, numbers and tables against their originals. Save this collection for 7.

**Move on when:** Rerunning ingestion does not duplicate records, failed inputs are visible, and you can trace a processed record to its source. Independently repair a validation or extraction defect in a new input.

**Defer:** Distributed ETL, large-scale crawling and custom OCR training.

---

## 5. LLM Application Engineering

**Goal:** Integrate a useful model-powered feature into the backend from 2.

### Learn in this order

1. **Model integration:** model APIs, messages, instructions, examples, provider configuration and a reusable model adapter.
2. **Prompt and context design:** task instructions, few-shot examples, context selection, prompt versions and handling insufficient information.
3. **Structured outputs:** JSON schemas, application-side validation, refusals and malformed responses.
4. **Tool calling:** function schemas, argument validation, read-only tools, application-controlled authorization and untrusted tool results.
5. **Application behavior:** conversation history, context limits, streaming, timeouts, rate limits, bounded retries and cost controls.
6. **AI product design:** user needs, success criteria, simple interfaces, feedback, corrections and clear error states.

**Start with:** [Microsoft Generative AI for Beginners](https://microsoft.github.io/generative-ai-for-beginners/) — model choice, prompt basics and text generation lessons. Use the current documentation of your chosen model provider for implementation. The OpenAI guides on [structured outputs](https://developers.openai.com/api/docs/guides/structured-outputs) and [function calling](https://developers.openai.com/api/docs/guides/function-calling) illustrate the patterns. For interface design, consult the UX lecture in the [Full Stack LLM Bootcamp](https://fullstackdeeplearning.com/llm-bootcamp/).

**Build:** Add ticket categorization and summarization to the conventional backend. Introduce a validated output schema, a read-only ticket lookup tool and a small interface for correcting predictions. Test normal requests, malformed responses, timeouts and unauthorized tool calls. Keep the existing backend functional without the model.

**Move on when:** You can trace the request through the model adapter and validation boundary, handle failures and explain why the model cannot bypass authorization. Independently repair a malformed-output handling defect.

**Defer:** Fine-tuning, complex memory and multi-agent systems.

---

## 6. Evaluation & Experimentation

**Goal:** Measure AI quality and detect regressions instead of relying on impressive demos.

### Learn in this order

1. **Success criteria and metrics:** expected outcomes, accuracy, precision, recall, factual consistency, latency and cost.
2. **Evaluation datasets:** reviewed labels, development versus held-out examples, ambiguity, coverage and data leakage.
3. **Baselines and experiments:** simple rules, model and prompt comparisons, versioning, reproducibility and output variability.
4. **Verification:** deterministic software tests, human review, calibrated model graders and independent acceptance tests. Assess software correctness separately from runtime AI quality.
5. **Error analysis:** identify the failing component, turn failures into regression cases and define quality and safety gates before release.

**Start with:** [Evaluation best practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices) and [scikit-learn common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html). Use the evaluation lessons of [LLM Zoomcamp](https://datatalksclub.github.io/docs/courses/llm-zoomcamp/curriculum/) for guided practice.

### Project 1 — Evaluated AI-powered backend

Finish the ticket application from 2 and 5. Create a small reviewed evaluation set (around 30 cases is enough for practice, not a representative benchmark). Compare the rule baseline and prompt candidates on development cases, then test the selected candidate on held-out examples. Deliver the conventional API, model feature, access controls, software tests and evaluation report. Record measured quality, latency, available cost data and limitations.

**Move on when:** You can reproduce the evaluation, independently calculate a metric, diagnose a new failure and justify the selected approach. If you only tested mock responses, real-model quality remains pending.

---

## 7. RAG & Knowledge Engineering

**Goal:** Build AI applications that answer questions using relevant, authorized evidence.

### Learn in this order

1. **Lexical retrieval:** keyword search, BM25 and exact-match queries.
2. **Semantic retrieval:** chunking, embeddings, similarity, vector search and source metadata.
3. **Grounded generation:** relevant context, verifiable citations, insufficient-evidence responses and citation validation.
4. **Retrieval and answer evaluation:** reviewed relevant passages, hit rate, recall at k, answer correctness and error analysis across extraction, retrieval and generation.
5. **Retrieval improvement:** hybrid search, reranking and persistent indexes when evaluation demonstrates a need.
6. **Knowledge lifecycle:** document versions, updates, retirement, reactivation and access-aware retrieval.

**Start with:** The keyword retrieval, vector search and retrieval evaluation lessons in [LLM Zoomcamp](https://datatalksclub.github.io/docs/courses/llm-zoomcamp/curriculum/). Use [Sentence Transformers semantic search](https://sbert.net/examples/sentence_transformer/applications/semantic-search/README.html) for local retrieval and [pgvector](https://github.com/pgvector/pgvector) when you need persistent vector search in PostgreSQL.

### Project 2 — Document intelligence assistant

Extend Project 1 with the document collection from 4. Build search before adding generation. Compare lexical and semantic retrieval on reviewed questions, then add question answering with citations and abstention when evidence is missing. Test document updates, retirement and cross-user isolation at the retrieval boundary.

**Move on when:** You can verify citations against original sources, reproduce retrieval results and independently locate a wrong answer's first failing stage. Explain whether added retrieval complexity improved the system.

**Defer:** Graph RAG, complex query planning and distributed vector infrastructure.

---

## 8. Agents & Harness Engineering

**Goal:** Build controlled, recoverable AI workflows that can use tools and perform tasks.

### Learn in this order

1. **Workflows first:** ordinary functions, model calls, conditional branches and state machines; when dynamic agent decisions are justified.
2. **Agent loops:** tool registries, tool selection, argument validation, observations, stop conditions and step, time and cost limits.
3. **State and memory:** conversation history, retrieval, durable run identity, checkpoints, cancellation and resumption.
4. **Safe actions:** read/write separation, approval, permission rechecks, stable action IDs, idempotency and reconciliation of uncertain effects.
5. **Agent harnesses:** context management, tool permissions, execution environment, feedback, verification and recovery. Distinguish the coding agent used during development from the application agent running in your product.
6. **Integrations:** MCP and orchestration frameworks after understanding the underlying workflow and authorization boundaries.

**Start with:** [Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) — workflow patterns and when to use agents. Continue with the fundamentals in the [Hugging Face Agents Course](https://huggingface.co/learn/agents-course/en/unit1/introduction). As needed, consult [MCP architecture](https://modelcontextprotocol.io/docs/learn/architecture), [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview) and [Effective harnesses for long-running agents](https://www.anthropic.com/research/effective-harnesses-for-long-running-agents). These are not mandatory frameworks.

### Project 3 — Reliable automation agent

Reuse Project 1's backend (Project 2 is optional). Process a fictional support email, find a ticket and propose an update. Require approval and recheck permissions before writing to the test database. Persist state and action identity. Test rejected approval, revoked access, interruption after a write and restart recovery; do not allow duplicate effects or uncontrolled retries. Evaluate the tool actions and final outcome.

**Move on when:** You can explain the workflow, independently diagnose a state or permission defect and demonstrate safe recovery. A model's success message is not evidence that an action succeeded.

**Defer:** Multi-agent orchestration and unrestricted autonomous execution.

---

## 9. Production AI Engineering

**Goal:** Deliver AI software that is secure, observable, maintainable and recoverable.

### Learn in this order

1. **Security and responsible AI:** least privilege, secrets, user/tenant isolation, prompt injection, output validation, privacy, retention, licensing, fairness and accessibility.
2. **Reliability:** deadlines, bounded retries, background jobs, idempotency, cancellation, backup and restoration.
3. **Observability:** structured logs, metrics, traces, correlation IDs, quality, latency, usage and cost monitoring.
4. **Deployment and release:** Docker, HTTPS, environment configuration, migrations, CI/CD, staging, health/readiness checks, versioned artifacts, smoke tests and rollback.
5. **Performance and improvement:** feedback, regression monitoring, caching, concurrency, queues, rate limits and backpressure; measure bottlenecks before scaling.

**Start with:** [OWASP Top 10 for LLM and GenAI applications](https://genai.owasp.org/llm-top-10/), the responsible AI lesson in [Microsoft's course](https://microsoft.github.io/generative-ai-for-beginners/), [OpenTelemetry's observability primer](https://opentelemetry.io/docs/concepts/observability-primer/) and [GitHub Actions fundamentals](https://docs.github.com/en/actions/get-started/understand-github-actions). Use [Made With ML](https://madewithml.com/) for selected testing, versioning and monitoring lessons. For optional depth, explore [CMU Machine Learning in Production](https://mlip-cmu.github.io/f2026/).

### Production capstone — Upgrade Project 2 or 3

Deploy an existing project to a controlled environment. Automate tests and evaluations before release, verify authenticated behavior on the deployed revision, test isolation and malicious input, trace a request, simulate a failure and demonstrate backup restoration or rollback. Include a clear interface for limitations and feedback. A local container or private staging server is sufficient for practice; label local, staging and live evidence accurately.

**Move on when:** You can reproduce the deployment, independently diagnose a simulated incident and demonstrate recovery. Document the remaining risks and untested behavior. Completing a practice capstone is not the same as operating a real production system.

**Defer:** Kubernetes, multi-region failover and distributed infrastructure until requirements justify them.

---

## 10. Advanced AI & Specializations

**Optional.** Choose one direction based on your interests and the requirements of your work. The core roadmap does not require all of these tracks.

| Specialization | Prerequisites | Learn in order | Suggested project and resources |
| --- | --- | --- | --- |
| Model training & adaptation | 3, 6; deeper math | PyTorch → training → LoRA/QLoRA → held-out evaluation | Adapt a small model and compare with its baseline. [PyTorch basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html), [Hugging Face PEFT](https://huggingface.co/docs/peft/index). |
| Inference & serving | 3, 5, 6; hardware and runtime basics | Serving → memory and KV cache → quantization → batching | Serve a supported model and measure quality, memory and latency. [vLLM](https://docs.vllm.ai/en/latest/). |
| Advanced retrieval & document AI | 4, 7 | Layout-aware parsing → OCR → multilingual retrieval → query planning and knowledge graphs | Evaluate a difficult document collection, separating extraction and retrieval errors. Extend the resources in 4 and 7. |
| Advanced agents | 8, 9 | Long-running tasks → context compaction → verifiers → multi-agent coordination when needed | Extend Project 3 with restart recovery and bounded execution. Use the harness references in 8. |
| Multimodal & voice AI | 3, 5, 6 | Image/audio models → speech recognition and synthesis → streaming → evaluation | Build and evaluate an audio or image feature. [Hugging Face Audio Course](https://huggingface.co/learn/audio-course/chapter0/introduction), [Image classification guide](https://huggingface.co/docs/transformers/tasks/image_classification). |
| AI platform engineering | 9; Linux and networking | Shared model gateways → quotas → evaluation services → orchestration | Build a shared gateway with isolation and usage limits for two applications. [Kubernetes basics](https://kubernetes.io/docs/tutorials/kubernetes-basics/). |
| Applied research & model internals | 3, 6; deeper math and systems | Deep learning → optimization → Transformer implementation → training systems → experimental research | Reproduce a small experiment with a baseline and limitations. [fast.ai](https://course.fast.ai/), [Stanford CS336](https://cs336.stanford.edu/) after meeting its prerequisites. |

**Further professional depth:** [Stanford CS146S — The Modern Software Developer](https://themodernsoftware.dev/) is an optional course for developers with solid programming and systems foundations who want more advanced AI-assisted engineering practice.

**Checkpoint:** Reproduce one experiment, explain its trade-offs and investigate an unfamiliar failure. Scale only when the prerequisites and resources are available.

---

## Your portfolio and next steps

Keep the three projects and capstone as evidence of progress. For each, include a README with the problem, architecture, setup, test and evaluation results, limitations and a failure you investigated. Be ready to explain your design, make a small change independently and review someone else's code. Ask a peer to review a project when possible. Match your demonstrated skills to the responsibilities in actual job descriptions; different AI roles require different depth.

**Resource note:** The links are selected starting points, not a list of mandatory courses. Prioritize official documentation and the assigned course sections. Use current provider documentation when older course examples differ. Choose accessible tools and study at your own pace; the milestones are guidance, not a certification or job guarantee.
