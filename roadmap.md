---
layout: roadmap
lang: en
title: "AI Engineer Roadmap 2026: From Python to Production AI"
last_modified_at: 2026-12-10
description: "A beginner-friendly AI Engineer roadmap: Python, backend development, LLM applications, evaluation, RAG, agents and production AI."
permalink: /roadmap.html
nav_order: 7
---

# AI Engineer Roadmap 2026

> From your first Python script to AI systems that survive production.

A project-driven path for beginners and working developers: Python → backend → AI fundamentals → data → large language models (LLMs) → evaluation → retrieval-augmented generation (RAG) → agents → production. Training foundation models is optional.

**10 stages · 3 portfolio projects + capstone · 9 checkpoints**
{: .roadmap-stats }

[Start learning](#1-programming--computer-science){: .roadmap-start}

*Last updated: 10 December 2026*
{: .roadmap-updated}

## Start here
{: #start-here}

Choose your starting point; skip a stage only if you can demonstrate its checkpoint.

<div class="roadmap-personas">
  <a href="#1-programming--computer-science"><strong>New to coding</strong><small>Start at Stage 1</small></a>
  <a href="#3-ai-ml--llm-fundamentals"><strong>Software developer</strong><small>Verify 1–2, then start at 3</small></a>
  <a href="#2-software--backend-engineering"><strong>ML background</strong><small>Verify backend skills first</small></a>
</div>

Follow **1 → 2 → 3 → 4 → 5 → 6 → 7 → 8 → 9**. RAG comes before agent engineering in this *recommended learning order*, although agents do not universally require RAG. Stage 10 is optional. Build one evolving support-ticket app, with portfolio projects at 6, 7 and 8.

{% include roadmap/route-map.html %}

<div id="roadmap-progress" class="roadmap-progress" hidden></div>

<details class="roadmap-guidance" markdown="1">
<summary>How to follow the roadmap</summary>

Study topics in order, use the relevant lessons and build each milestone. You do not need to complete entire courses. Keep a working example, a failing test you repaired and verification evidence. **Progress by demonstrated checkpoints, not calendar deadlines.**

</details>

<details class="roadmap-guidance" markdown="1">
<summary>Tools and costs</summary>

Start with Python 3, Git and a code editor. Add databases, Docker and models when needed. You can begin without a GPU, paid course or AI subscription. Use public or synthetic data and an accessible hosted or local model. Mock responses test software, **not model quality**.

</details>

<details class="roadmap-guidance" markdown="1">
<summary>Using AI while learning</summary>

Progress from **AI tutor → pair programmer → supervised coding agent**. Write and debug foundational exercises yourself; then delegate only tasks you can specify, review and verify. Protect secrets and follow course policies. AI-generated code is a proposal, not proof. See [Learning to Code with AI](/writing/learning-to-code-with-ai/).

</details>

<details class="roadmap-guidance" markdown="1">
<summary>The continuous project</summary>

Evolve one support-ticket application from a tested Python script into a conventional backend, an evaluated AI feature, a document assistant and an approval-gated automation workflow. Keep working versions in Git. At Stage 9, harden Project 2 or 3 rather than starting over.

</details>

---

## 1. Programming & Computer Science
{: #1-programming--computer-science}
<span id="01-programming--computer-science"></span>

**Goal:** Write, understand and debug small programs independently.
{: .roadmap-goal}

*Illustrative planning range: about 6–10 weeks at 6–8 hours/week, not a promise. The checkpoint decides.*
{: .roadmap-effort }

Generated code you cannot debug becomes a liability when it fails.



### Learn in this order

1. **Python basics:** variables, data types, strings, operators, conditions and loops.
2. **Functions and collections:** parameters, return values, lists, dictionaries and sets.
3. **Files and errors:** text, CSV, JSON, exceptions, input validation and debugging.
4. **Developer tools and program structure:** terminal, modules, packages, virtual environments, Git, unit tests, classes, basic object-oriented programming and type hints.
5. **Computer science essentials:** data structures, searching and sorting, time complexity, memory and processes.

**Recommended resources:** [Harvard CS50P](https://cs50.harvard.edu/python/) — weeks 0–6 with problem sets, then week 8 (classes) and the type-hint material in week 9; revisit regex in week 7 when needed. Use the terminal and Git lessons in [MIT's Missing Semester](https://missing.csail.mit.edu/) and the [Python virtual environments guide](https://docs.python.org/3/tutorial/venv.html). For CS fundamentals, use the concepts in [CS50x](https://cs50.harvard.edu/x/) weeks 3–5; the C assignments are optional here.
{: .roadmap-resources}

**Build:** A Python script that reads support tickets from CSV, validates missing and duplicate records, categorizes messages using simple rules and includes unit tests.
{: .roadmap-milestone}

**Optional first AI experiment:** Make a text request using the [OpenAI quickstart](https://developers.openai.com/api/docs/quickstart) or [Ollama quickstart](https://docs.ollama.com/quickstart). Compare the model's classifications with your rules, and record a few mistakes. Do not make this a prerequisite for the next category.

**Move on when:** You can write, explain and modify a small Python program independently. Repair a failing test on an unfamiliar CSV input without generated solutions.
{: .roadmap-checkpoint data-checkpoint="stage-01"}

[← Previous: Overview](#start-here) · [Next: 2 · Backend engineering →](#2-software--backend-engineering)
{: .roadmap-pager }

---
## 2. Software & Backend Engineering
{: #2-software--backend-engineering}
<span id="02-software--backend-engineering"></span>

**Goal:** Build a reliable conventional backend before adding AI.
{: .roadmap-goal}

*Illustrative planning range: about 6–10 weeks at 6–8 hours/week, not a promise. The checkpoint decides.*
{: .roadmap-effort }

AI features inherit the backend's defects, including authorization failures.



### Learn in this order

1. **Web and APIs:** HTTP, requests and responses, REST, JSON, status codes, input validation and error handling.
2. **Databases:** SQL, filtering, joins, relational schemas, primary and foreign keys, indexes, transactions and parameterized queries.
3. **Application design:** routes, business logic, database access, configuration, dependency management and schema migrations. Start with synchronous I/O.
4. **Security and testing:** authentication, authorization, user isolation, secrets, unit tests and API/database integration tests.
5. **Local packaging, after the API works:** Docker images, containers and Compose; learn volumes and networking as needed.

**Recommended resources:** [FastAPI tutorial](https://fastapi.tiangolo.com/tutorial/) — First Steps, Path Parameters, Request Body, Handling Errors, Security and Testing. Read chapters 1–2 and foreign keys/transactions in chapter 3 of the [PostgreSQL tutorial](https://www.postgresql.org/docs/current/tutorial.html). Connect Python to SQL using [FastAPI's SQL database tutorial](https://fastapi.tiangolo.com/tutorial/sql-databases/) (SQLModel; configure PostgreSQL for your project), then use [Alembic](https://alembic.sqlalchemy.org/en/latest/tutorial.html) for a schema change. Use [pytest](https://docs.pytest.org/en/stable/getting-started.html) for assertions and fixtures and [Docker's beginner guide](https://docs.docker.com/learn/paths/get-started-with-docker-containers/) for packaging.
{: .roadmap-resources}

**Build:** Extend the ticket script in small steps: in-memory API → PostgreSQL persistence → one schema migration → authentication and ownership checks → integration tests. Package the working backend with Docker if supported; otherwise run it locally and revisit containers in 9. This is the foundation of Project 1.
{: .roadmap-milestone}

**Move on when:** The backend works without a model, persists data across restarts and prevents cross-user access. Review a peer's or AI-generated diff with a seeded authorization defect, repair it independently and keep the regression test.
{: .roadmap-checkpoint data-checkpoint="stage-02"}

**Defer:** Async database access until needed, microservices, Kubernetes and complex frontend frameworks.
{: .roadmap-defer}

[← Previous: 1 · Programming](#1-programming--computer-science) · [Next: 3 · AI & ML fundamentals →](#3-ai-ml--llm-fundamentals)
{: .roadmap-pager }

---
## 3. AI, ML & LLM Fundamentals
{: #3-ai-ml--llm-fundamentals}
<span id="03-ai-ml--llm-fundamentals"></span>

**Goal:** Understand model behavior, limitations and the trade-offs involved in selecting a model.
{: .roadmap-goal}

*Illustrative planning range: about 3–5 weeks at 6–8 hours/week, not a promise. The checkpoint decides.*
{: .roadmap-effort }

Tokens, context and sampling explain truncation, cost and variable outputs.

**Read alongside:** [Introduction to LLMs](/writing/intro-to-llms/).

### Learn in this order

1. **Machine learning:** features, labels, regression, classification, supervised and unsupervised learning, training versus inference, generalization and overfitting.
2. **Mathematical foundations:** algebra, vectors, matrices, dot products, probability, descriptive statistics, loss and gradient descent; basic NumPy.
3. **Neural networks:** layers, activations, training objectives and basic optimization.
4. **Language models:** tokenization, embeddings, attention, Transformers, next-token prediction, context windows, sampling and instruction tuning.
5. **Model selection:** task quality, model cards, licensing, supported context and modalities, latency, cost and hosted versus local inference.

**Recommended resources:** Start with [Google ML prerequisites and prework](https://developers.google.com/machine-learning/crash-course/prereqs-and-prework) for math, NumPy and pandas. Use [3Blue1Brown's linear algebra visuals](https://www.3blue1brown.com/topics/linear-algebra) as needed. Continue with [Google ML Crash Course](https://developers.google.com/machine-learning/crash-course) — regression, classification, datasets, generalization, neural networks, embeddings and LLMs. Use [scikit-learn Getting Started](https://scikit-learn.org/stable/getting_started.html) for fitting, prediction and train/test splits, then Chapter 1 of the [Hugging Face LLM Course](https://huggingface.co/learn/llm-course/en/chapter1/1).
{: .roadmap-resources}

**Build:** Run a small CPU-friendly classification experiment with separate training and test data. Inspect incorrect predictions and tokenization. If an LLM is available, compare its ticket classifications with your rules and record limitations.
{: .roadmap-milestone}

**Move on when:** You can explain training versus inference, tokens versus embeddings and why held-out (unseen test data) evaluation matters. Record and justify a baseline for a new classification task.
{: .roadmap-checkpoint data-checkpoint="stage-03"}

**Defer:** Training Transformers from scratch, GPU kernels and advanced optimization.
{: .roadmap-defer}

[← Previous: 2 · Backend engineering](#2-software--backend-engineering) · [Next: 4 · Data engineering →](#4-data-engineering-for-ai)
{: .roadmap-pager }

---
## 4. Data Engineering for AI
{: #4-data-engineering-for-ai}
<span id="04-data-engineering-for-ai"></span>

**Goal:** Prepare trustworthy, traceable inputs for AI applications.
{: .roadmap-goal}

*Illustrative planning range: about 2–4 weeks at 6–8 hours/week, not a promise. The checkpoint decides.*
{: .roadmap-effort }

Extraction mistakes can travel silently into downstream answers.



### Learn in this order

1. **Data collection:** CSV, JSON, authorized APIs, pagination, HTML and public documents; privacy, access permissions and data licensing. Treat external content as untrusted data, not instructions.
2. **Document parsing:** text extraction from HTML and PDFs, Optical Character Recognition (OCR) for scans, document structure, headings, tables and reading order.
3. **Cleaning and validation:** schemas, types, missing values, duplicates, Unicode, dates, numeric values and units.
4. **Repeatable pipelines:** raw versus processed data, source IDs, versions, provenance (origin and history), failure reporting and idempotent ingestion (no duplicate effects on rerun).
5. **Reference data:** reviewed expected facts, source locations, uncertain labels and extraction coverage.

**Recommended resources:** [pandas introductory tutorials](https://pandas.pydata.org/pandas-docs/stable/getting_started/intro_tutorials/) — reading/writing data, selecting subsets, deriving columns and combining tables. Use [Python Unicode utilities](https://docs.python.org/3/library/unicodedata.html) for normalization and [pypdf's extraction guide](https://pypdf.readthedocs.io/en/stable/user/extract-text.html) for native PDF extraction and its limitations.
{: .roadmap-resources}

**Build:** Start with a repeatable ticket-data import: preserve source IDs and versions, validate records and report failures. Before 7, extend it to a small collection of public or fictional help articles; compare selected text, numbers and tables against their originals. For multilingual documents, check normalization, right-to-left reading order and numeric fidelity; preserve the raw source.
{: .roadmap-milestone}

**Move on when:** Rerunning the import does not duplicate records, failures are visible and you can trace a record to its source. Repair a validation defect in a new input. Complete the document extension and verify extraction before 7.
{: .roadmap-checkpoint data-checkpoint="stage-04"}

**Defer:** Advanced OCR and layout handling, distributed ETL and large-scale crawling.
{: .roadmap-defer}

[← Previous: 3 · AI & ML fundamentals](#3-ai-ml--llm-fundamentals) · [Next: 5 · LLM applications →](#5-llm-application-engineering)
{: .roadmap-pager }

---
## 5. LLM Application Engineering
{: #5-llm-application-engineering}
<span id="05-llm-application-engineering"></span>

**Goal:** Integrate a useful model-powered feature into the backend from 2.
{: .roadmap-goal}

*Illustrative planning range: about 3–5 weeks at 6–8 hours/week, not a promise. The checkpoint decides.*
{: .roadmap-effort }

Model output is untrusted input until the application validates it.



### Learn in this order

1. **Model integration:** model APIs, messages, instructions, examples, provider configuration and a reusable model adapter.
2. **Prompt and context design:** task instructions, few-shot examples, context selection, prompt versions and handling insufficient information.
3. **Structured outputs:** JSON schemas, application-side validation, refusals and malformed responses.
4. **Tool calling:** function schemas, argument validation, read-only tools and application-controlled authorization. Learn prompt injection; treat tool results and documents as untrusted data.
5. **Application behavior:** conversation history, context limits, streaming, timeouts, rate limits, bounded retries and cost controls.
6. **AI product design:** user needs, success criteria, simple interfaces, feedback, corrections and clear error states.

**Recommended resources:** [Microsoft Generative AI for Beginners](https://microsoft.github.io/generative-ai-for-beginners/) — model choice, prompt basics and text generation. For implementation choose one path: hosted model docs (for example OpenAI [structured outputs](https://developers.openai.com/api/docs/guides/structured-outputs) and [function calling](https://developers.openai.com/api/docs/guides/function-calling)), or a supported local model with [Ollama API compatibility](https://docs.ollama.com/api/openai-compatibility) and [local structured outputs](https://docs.ollama.com/capabilities/structured-outputs). Check model/tool support; compatibility is partial. Read [OWASP Prompt Injection](https://genai.owasp.org/llmrisk/llm01-prompt-injection/). For a minimal interface use FastAPI's interactive API docs; [Streamlit First Steps](https://docs.streamlit.io/get-started) is optional for a simple UI. For UX principles, see the [Full Stack LLM Bootcamp](https://fullstackdeeplearning.com/llm-bootcamp/) UX lecture.
{: .roadmap-resources}

**Build:** Add ticket categorization, then summarization, validated outputs and a read-only ticket lookup. Add a correction endpoint usable through the API docs. Test malformed responses, timeouts, unauthorized calls and malicious instructions in input. Keep the backend functional without the model.
{: .roadmap-milestone}

**Move on when:** You can trace the request through the model adapter and validation boundary, handle failures and explain why the model cannot bypass authorization. Independently repair a malformed-output handling defect.
{: .roadmap-checkpoint data-checkpoint="stage-05"}

**Defer:** Fine-tuning, complex memory and multi-agent systems.
{: .roadmap-defer}

[← Previous: 4 · Data engineering](#4-data-engineering-for-ai) · [Next: 6 · Evaluation →](#6-evaluation--experimentation)
{: .roadmap-pager }

---
## 6. Evaluation & Experimentation
{: #6-evaluation--experimentation}
<span id="06-evaluation--experimentation"></span>

**Goal:** Measure AI quality and detect regressions instead of relying on impressive demos.
{: .roadmap-goal}

*Illustrative planning range: about 2–3 weeks at 6–8 hours/week, not a promise. The checkpoint decides.*
{: .roadmap-effort }

One successful demo is not a repeatable measurement of quality.

**From my notes and code:** [When chatbot demos meet reality](/writing/ai-engineering-week-02-chapter-01-reading-notes/) · [ParsiEval](https://github.com/mshojaei77/ParsiEval).

### Learn in this order

1. **Success criteria and metrics:** expected outcomes, accuracy, precision, recall, factual consistency, latency and cost.
2. **Evaluation datasets:** reviewed labels, development versus held-out examples, ambiguity, coverage, label disagreement and data leakage.
3. **Baselines and experiments:** simple rules, paired model/prompt comparisons on the same examples, versioning, reproducibility, output variability and uncertainty.
4. **Verification:** deterministic software tests, human review, model graders checked against human judgments and independent acceptance tests. Assess software correctness separately from runtime AI quality.
5. **Error analysis:** identify the failing component, turn failures into regression cases and define quality and safety gates before release.

**Recommended resources:** [Evaluation best practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices) and [scikit-learn common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html). Use the evaluation lessons of [LLM Zoomcamp](https://datatalksclub.github.io/docs/courses/llm-zoomcamp/curriculum/) for guided practice.
{: .roadmap-resources}

### Project 1 — Evaluated AI-powered backend
{: .roadmap-project-title}

Finish the ticket application from 2 and 5. Create around 30 reviewed cases for practice, not a representative benchmark. Compare rules and prompt candidates on the same development cases; evaluate the selected candidate on untouched held-out cases. Report counts, quality, latency, available cost data and limitations. Small differences may be uncertain; record label disagreements and inspect errors rather than declaring a winner from a few cases. If possible, ask another reviewer to label a subset. Deliver the API, model feature, access controls, software tests and evaluation report.

**Move on when:** You can reproduce the evaluation, calculate a metric independently and detect a leaked test example or new failure. Keep the corrected evaluation report. If you only tested mock responses, real-model quality remains pending.
{: .roadmap-checkpoint data-checkpoint="stage-06"}

**Defer:** Formal confidence intervals, bootstrap analysis and large-scale evaluation infrastructure until the task requires them.
{: .roadmap-defer}

[← Previous: 5 · LLM applications](#5-llm-application-engineering) · [Next: 7 · RAG engineering →](#7-rag--knowledge-engineering)
{: .roadmap-pager }

---
## 7. RAG & Knowledge Engineering
{: #7-rag--knowledge-engineering}
<span id="07-rag--knowledge-engineering"></span>

**Goal:** Build Retrieval-Augmented Generation (RAG) systems that answer using relevant, authorized evidence.
{: .roadmap-goal}

*Illustrative planning range: about 3–5 weeks at 6–8 hours/week, not a promise. The checkpoint decides.*
{: .roadmap-effort }

Retrieval can return the wrong passage while generation still sounds confident; measure them separately.

**Explore further:** [Vector databases](/writing/vector-databases/) · [Build a search engine from scratch](/writing/build-search-engine-from-scratch/).

### Learn in this order

1. **Lexical retrieval:** keyword search, BM25 (a classic keyword-scoring function) and exact-match queries.
2. **Semantic retrieval:** chunking, embeddings, similarity, vector search and source metadata.
3. **Grounded generation:** relevant context, verifiable citations, abstention (declining when evidence is missing), citation validation and indirect prompt injection.
4. **Retrieval and answer evaluation:** reviewed relevant passages, hit rate, recall at k, answer correctness and error analysis across extraction, retrieval and generation.
5. **Retrieval improvement:** hybrid search, reranking and persistent indexes when evaluation demonstrates a need.
6. **Knowledge lifecycle:** document versions, updates, retirement, reactivation and access-aware retrieval.

**Recommended resources:** The keyword retrieval, vector search and retrieval evaluation lessons in [LLM Zoomcamp](https://datatalksclub.github.io/docs/courses/llm-zoomcamp/curriculum/). Use [Sentence Transformers semantic search](https://sbert.net/examples/sentence_transformer/applications/semantic-search/README.html) for local retrieval and [pgvector](https://github.com/pgvector/pgvector) when you need persistent vector search in PostgreSQL.
{: .roadmap-resources}

### Project 2 — Document intelligence assistant
{: .roadmap-project-title}

Extend Project 1 with the document collection from 4. Build search before generation. Compare lexical and semantic retrieval on reviewed questions, then add cited answers and abstention. Test updates, retirement, cross-user isolation and a retrieved document containing malicious instructions; it must not grant access or trigger unauthorized actions.

**Move on when:** You can verify citations, reproduce retrieval results and independently locate a wrong answer's first failing stage. Keep the regression case and explain whether added retrieval complexity helped.
{: .roadmap-checkpoint data-checkpoint="stage-07"}

**Defer:** Graph RAG, complex query planning and distributed vector infrastructure.
{: .roadmap-defer}

[← Previous: 6 · Evaluation](#6-evaluation--experimentation) · [Next: 8 · Agent engineering →](#8-agents--harness-engineering)
{: .roadmap-pager }

---
## 8. Agents & Harness Engineering
{: #8-agents--harness-engineering}
<span id="08-agents--harness-engineering"></span>

**Goal:** Build controlled, recoverable AI workflows that can use tools and perform tasks.
{: .roadmap-goal}

*Illustrative planning range: about 3–5 weeks at 6–8 hours/week, not a promise. The checkpoint decides.*
{: .roadmap-effort }

A tool write may succeed even if its response times out; retries must not repeat the effect.

**Real implementations:** [AI agent use cases](/writing/ai-agent-use-cases/) · [ReActMCP](https://github.com/mshojaei77/ReActMCP) · [Invoice-to-Pay Agent](https://github.com/mshojaei77/invoice-to-pay-agent).

### Learn in this order

1. **Workflows first:** ordinary functions, model calls, conditional branches and state machines; when dynamic agent decisions are justified.
2. **Agent loops:** tool registries, tool selection, argument validation, observations, stop conditions and step, time and cost limits.
3. **State and memory:** conversation history, retrieval, durable run identity, checkpoints, cancellation and resumption.
4. **Safe actions:** read/write separation, approval, permission rechecks, stable action IDs, idempotency and reconciliation of uncertain effects.
5. **Agent harnesses:** the execution and control infrastructure around an agent: context, tool permissions, execution environment, feedback, verification and recovery. Distinguish the development coding agent from the application agent.
6. **Integrations:** Model Context Protocol (MCP) and orchestration frameworks after understanding the underlying workflow and authorization boundaries.

**Recommended resources:** [Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) — workflow patterns and when to use agents. Continue with the fundamentals in the [Hugging Face Agents Course](https://huggingface.co/learn/agents-course/en/unit1/introduction). As needed, consult [MCP architecture](https://modelcontextprotocol.io/docs/learn/architecture), [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview) and [Effective harnesses for long-running agents](https://www.anthropic.com/research/effective-harnesses-for-long-running-agents). These are not mandatory frameworks.
{: .roadmap-resources}

### Project 3 — Reliable automation agent
{: .roadmap-project-title}

Reuse Project 1's backend (Project 2 is optional). First build a fixed workflow: read a fictional support email, find a ticket and propose an update. Then add bounded tool selection, persisted state and a stable action ID. Require approval and recheck permissions before any write. Test rejected approval, revoked access, malicious email instructions, interruption after a write and restart recovery without duplicate effects. Evaluate actions and outcomes. Keep one workflow and one test database; advanced orchestration is stretch work.

**Move on when:** You can explain the workflow, independently repair a state or permission defect and demonstrate safe recovery with a persisted action record. A model's success message is not evidence that an action succeeded.
{: .roadmap-checkpoint data-checkpoint="stage-08"}

**Defer:** Multi-agent orchestration and unrestricted autonomous execution.
{: .roadmap-defer}

[← Previous: 7 · RAG engineering](#7-rag--knowledge-engineering) · [Next: 9 · Production AI →](#9-production-ai-engineering)
{: .roadmap-pager }

---
## 9. Production AI Engineering
{: #9-production-ai-engineering}
<span id="09-production-ai-engineering"></span>

**Goal:** Deliver AI software that is secure, observable, maintainable and recoverable.
{: .roadmap-goal}

*Illustrative planning range: about 3–5 weeks at 6–8 hours/week, not a promise. The checkpoint decides.*
{: .roadmap-effort }

Tracing, rollback and recovery turn failures into diagnosable incidents.

**See a real implementation:** [Invoice-to-Pay Agent](https://github.com/mshojaei77/invoice-to-pay-agent), including approval and audit boundaries.

### Learn in this order

1. **Security and responsible AI:** least privilege, secrets, user/tenant isolation, prompt injection, output validation, privacy, retention, licensing, fairness and accessibility.
2. **Reliability:** deadlines, bounded retries, background jobs, idempotency, cancellation, backup and restoration.
3. **Observability:** structured logs, metrics, traces, correlation IDs, quality, latency, usage and cost monitoring.
4. **Deployment and release:** Docker, HTTPS, environment configuration, migrations, continuous integration and delivery (CI/CD), staging, health/readiness checks, versioned artifacts, smoke tests and rollback.
5. **Performance and improvement:** feedback, regression monitoring, caching, concurrency, queues, rate limits and backpressure (slowing intake when work queues up); measure bottlenecks before scaling.

**Recommended resources:** [OWASP Top 10 for LLM and GenAI applications](https://genai.owasp.org/llm-top-10/), the responsible AI lesson in [Microsoft's course](https://microsoft.github.io/generative-ai-for-beginners/), [OpenTelemetry's observability primer](https://opentelemetry.io/docs/concepts/observability-primer/) and [GitHub Actions fundamentals](https://docs.github.com/en/actions/get-started/understand-github-actions). Use [Made With ML](https://madewithml.com/) for selected testing, versioning and monitoring lessons. For optional depth, explore [CMU Machine Learning in Production](https://mlip-cmu.github.io/f2026/).
{: .roadmap-resources}

### Production capstone — Upgrade Project 2 or 3
{: .roadmap-project-title}

Deploy one existing project in a controlled environment. First automate tests/evaluations and package a versioned release; then verify authenticated behavior, isolation and malicious input. Trace a request, simulate a failure and demonstrate backup restoration or rollback. Include limitations and feedback. A local container or private staging server is enough for practice; label local, staging and live evidence accurately. Public hosting and distributed infrastructure are stretch work, not prerequisites.

**Move on when:** You can reproduce the deployment, independently diagnose a simulated incident and demonstrate recovery. Keep a short incident report with evidence, remaining risks and untested behavior. A practice capstone is not real production operation.
{: .roadmap-checkpoint data-checkpoint="stage-09"}

**Defer:** Kubernetes, multi-region failover and distributed infrastructure until requirements justify them.
{: .roadmap-defer}

[← Previous: 8 · Agent engineering](#8-agents--harness-engineering) · [Next: 10 · Specializations →](#10-advanced-ai--specializations)
{: .roadmap-pager }

---
## 10. Advanced AI & Specializations
{: #10-advanced-ai--specializations}

**Optional.** Choose one direction based on your interests and the requirements of your work. The core roadmap does not require all of these tracks.

**Prefer a role-focused route?** [Applied AI Engineering](/writing/applied-ai-roadmap/), [Agent Engineering](/writing/agent-engineering-roadmap/), [Model Engineering](/writing/model-engineering-roadmap/) or [AI Systems Engineering](/writing/ai-systems-roadmap/). These are shorter views of the same roadmap, not extra prerequisites.

| Specialization | Prerequisites | Learn in order | Suggested project and resources |
| --- | --- | --- | --- |
| Model training & adaptation | [3](#3-ai-ml--llm-fundamentals), [6](#6-evaluation--experimentation); deeper math | PyTorch → training → LoRA/QLoRA → held-out evaluation | Adapt a small model and compare with its baseline. [PyTorch basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html), [Hugging Face PEFT](https://huggingface.co/docs/peft/index). |
| Inference & serving | [3](#3-ai-ml--llm-fundamentals), [5](#5-llm-application-engineering), [6](#6-evaluation--experimentation); hardware and runtime basics | Serving → memory and KV cache (cached attention state that speeds generation) → quantization → batching | Serve a supported model and measure quality, memory and latency. [vLLM](https://docs.vllm.ai/en/latest/). |
| Advanced retrieval & document AI | [4](#4-data-engineering-for-ai), [7](#7-rag--knowledge-engineering) | Layout-aware parsing → OCR → multilingual retrieval → query planning and knowledge graphs | Evaluate a difficult document collection, separating extraction and retrieval errors. Extend the resources in 4 and 7. |
| Advanced agents | [8](#8-agents--harness-engineering), [9](#9-production-ai-engineering) | Long-running tasks → context compaction → verifiers → multi-agent coordination when needed | Extend Project 3 with restart recovery and bounded execution. Use the harness references in 8. |
| Multimodal & voice AI | 3, 5, 6 | Image/audio models → speech recognition and synthesis → streaming → evaluation | Build and evaluate an audio or image feature. [Hugging Face Audio Course](https://huggingface.co/learn/audio-course/chapter0/introduction), [Image classification guide](https://huggingface.co/docs/transformers/tasks/image_classification). |
| AI platform engineering | [9](#9-production-ai-engineering); Linux and networking | Shared model gateways → quotas → evaluation services → orchestration | Build a shared gateway with isolation and usage limits for two applications. [Kubernetes basics](https://kubernetes.io/docs/tutorials/kubernetes-basics/). |
| Applied research & model internals | 3, 6; deeper math and systems | Deep learning → optimization → Transformer implementation → training systems → experimental research | Reproduce a small experiment with a baseline and limitations. [fast.ai](https://course.fast.ai/), [Stanford CS336](https://cs336.stanford.edu/) after meeting its prerequisites. |


**Related engineering notes:** [Serving Kimi K2 with vLLM](/writing/serving-kimi-k2-vllm/), [LLM model merging](/writing/llm-model-merging/) and [Voice agent architecture](/writing/voice-agent-architecture/).

**Further professional depth:** [Stanford CS146S — The Modern Software Developer](https://themodernsoftware.dev/) is an optional course for developers with solid programming and systems foundations who want more advanced AI-assisted engineering practice.

**Checkpoint:** Reproduce one experiment, explain its trade-offs and investigate an unfamiliar failure. Scale only when the prerequisites and resources are available.

[← Previous: 9 · Production AI](#9-production-ai-engineering) · [Next: Portfolio →](#portfolio-projects)
{: .roadmap-pager }

---
## Common questions

**Do I need a GPU or paid courses?** No. Start locally with Python and small datasets; rent or borrow hardware only when the optional work needs it.

**Must I train an AI model?** No. Applied AI engineering primarily combines models with reliable software. Model training is optional depth in Stage 10.

**How long will it take?** The ranges above are illustrative for 6–8 hours/week, not measured outcomes. Prior experience changes the pace; advance by checkpoint.

**Is this the same as ML engineering?** No. This core route emphasizes building, evaluating and operating applications; model training and research require additional specialization.

**Can I skip a stage?** Only if you can demonstrate its practical checkpoint, not merely recognize its vocabulary.

## Portfolio and next steps
{: #portfolio-projects}
<span id="skill-levels"></span>
<span id="progress-checklist"></span>
<span id="learning-resources"></span>

Keep evidence from all three projects and the capstone; publish selected projects rather than every exercise. Each README should state the problem, architecture, setup, evaluation results, limitations and one failure investigated. Be ready to justify the design, make a small change independently, review someone else's code and explain the evidence. Match demonstrated skills to responsibilities in actual job descriptions; different AI roles require different depth.



### From evidence to job responsibilities

| Stage evidence | Responsibilities you can demonstrate |
| --- | --- |
| 1–2 · Software foundation | Python, APIs, SQL, tests and access control |
| 3–5 · Model integration | Model selection, data preparation and validated LLM features |
| 6 · Evaluation | Baselines, labeled datasets, regression detection and reproducibility |
| 7 · Retrieval systems | Parsing, indexing, RAG retrieval metrics and evidence-grounded answers |
| 8 · Agent workflows | Tool permissions, approval gates, persisted state and recovery |
| 9 · Operations | Deployment, monitoring, security, incident diagnosis and rollback |
| 10 · Optional depth | Model adaptation, inference serving, platform work or research |

Dexity's July 2026 sample of **390** postings reported evaluation in **56%** and agents in **50%** of its keyword-coded listings. Those are **sample-specific mentions**, not market-wide employment rates. See [AI Engineering Jobs in 2026](/writing/market-analysis/) for source limits and the separate May dataset.

**Why I wrote this:** I build AI systems where data extraction, verification and operational failures matter as much as model output. This roadmap collects the engineering habits I wish every beginner met early. See [About](/about/) and [GitHub projects](https://github.com/mshojaei77).

<details class="roadmap-guidance" markdown="1">
<summary>What changed?</summary>

- **10 Dec 2026:** Clarified the recommended sequential path and added nine optional local progress checkpoints.
- **10 Dec 2026:** Added first-step guidance, realistic planning assumptions and language-aware reading.
- **Earlier revision:** Consolidated ten stages, three connected projects and an optional specialization stage.

</details>

**Built something?** Publish the three strongest projects with their evaluations and limitations. Questions or feedback? Reach me through the [email](mailto:shojaei.dev@gmail.com) and [community](https://t.me/AI_LLMs) links in the footer.

For implementation, prefer current official documentation when older course examples have changed.


[Back to overview](#start-here){: .roadmap-return}
