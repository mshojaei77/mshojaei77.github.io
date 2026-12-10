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

> A project-driven path from your first Python program to reliable AI applications.

Want to become an **Applied AI Engineer**? Follow this practical path from Python and backend development to building, evaluating and operating reliable AI applications. It is designed for beginners and software developers. Training foundation models is an optional advanced track.

[Start learning](#1-programming--computer-science){: .roadmap-start}

*Last updated: 10 December 2026*
{: .roadmap-updated}

## Start here
{: #start-here}

**New to programming?** Start with [Python in Section 1](#1-programming--computer-science). Your first milestone is a small, tested CSV script. If you already develop software, check 1–2 and start at 3. If you have an ML background, make sure you can build a backend before moving into AI applications. Skip a category only if you can meet its checkpoint.

Follow 1–6 in order as the default route. Learn the data basics in 4 before 5; finish document-specific practice before 7, alongside 5–6 if useful. RAG (Retrieval-Augmented Generation) is a useful first choice after 6, but 7 and 8 are independent; complete both before 9. Choose a specialization after meeting its prerequisites.

{% include roadmap/route-map.html %}

**How to follow the roadmap:** Study the topics in order using the selected resources, complete the practical milestone and demonstrate the checkpoint before moving on. You do not need to finish every linked course. For each checkpoint, keep a small artifact: a failing test or example, your fix and verification result. Revisit an unfamiliar exercise about a week later; ask a peer to review it if possible. For example, with six study hours a week, spend two on selected lessons, three building and one reviewing. Adjust the pace to your background; progress by checkpoints, not calendar deadlines.

**Start small:** You only need Python 3, Git and a code editor. Add other tools when each section calls for them. You do not need a GPU, a paid course or a premium AI subscription to begin. If hosted APIs are unavailable or unaffordable, use a small local model when your hardware permits (see 5). Download permitted learning materials for offline study when needed. Use public or synthetic data, small datasets and local development. If model access is unavailable, use mock responses for software tests and mark real-model evaluation as pending. Mock tests do not establish AI quality.

### Using coding assistants while learning

Progress from **AI tutor → pair programmer → supervised coding agent.** In 1, use hints and explanations, but write and debug core exercises independently. In 2, collaborate on small changes and review each Git diff. From 3 onward, delegate bounded tasks only after defining acceptance criteria; review every diff and verify the result independently. Use one accessible tool, limit permissions, protect secrets and follow course policies. Return to tutoring for unfamiliar concepts. AI-generated code is a proposal, not proof: review and test it. This is the difference between AI-assisted engineering and unverified *vibe coding*.

For a fuller discussion, see [Learning to Code with AI](https://mshojaei77.github.io/writing/learning-to-code-with-ai/).

### Continuous project

Build one evolving support-ticket application: a Python script, a conventional backend, an evaluated AI feature, a document assistant and an approval-gated automation workflow. Keep working versions in Git. The same path works with a library, inventory or other fictional application. Three portfolio projects emerge at 6, 7 and 8; at 9, harden one of them rather than starting again.

---

## 1. Programming & Computer Science
{: #1-programming--computer-science}
<span id="01-programming--computer-science"></span>

**Goal:** Write, understand and debug small programs independently.
{: .roadmap-goal}

### Learn in this order

1. **Python basics:** variables, data types, strings, operators, conditions and loops.
2. **Functions and collections:** parameters, return values, lists, dictionaries and sets.
3. **Files and errors:** text, CSV, JSON, exceptions, input validation and debugging.
4. **Developer tools and program structure:** terminal, modules, packages, virtual environments, Git, unit tests, classes, basic object-oriented programming and type hints.
5. **Computer science essentials:** data structures, searching and sorting, time complexity, memory and processes.

**Recommended resources:**
{: .roadmap-resources}

- [Harvard CS50P](https://cs50.harvard.edu/python/) — Weeks 0–6 with problem sets, then week 8 (classes) and type hints in week 9; revisit regex in week 7 when needed.
- [MIT's Missing Semester](https://missing.csail.mit.edu/) — Terminal and Git lessons.
- [Python virtual environments guide](https://docs.python.org/3/tutorial/venv.html) — Virtual environments.
- [CS50x](https://cs50.harvard.edu/x/) — Weeks 3–5 concepts; C assignments optional.
{: .roadmap-resource-list}

**Build:** A Python script that reads support tickets from CSV, validates missing and duplicate records, categorizes messages using simple rules and includes unit tests.
{: .roadmap-milestone}

**Optional first AI experiment:** Make a text request using the [OpenAI quickstart](https://developers.openai.com/api/docs/quickstart) or [Ollama quickstart](https://docs.ollama.com/quickstart). Compare the model's classifications with your rules, and record a few mistakes. Do not make this a prerequisite for the next category.

**Move on when:**
{: .roadmap-checkpoint}

- You can write, explain and modify a small Python program independently.
- Repair a failing test on an unfamiliar CSV input without generated solutions.
{: .roadmap-checklist}

---

## 2. Software & Backend Engineering
{: #2-software--backend-engineering}
<span id="02-software--backend-engineering"></span>

**Goal:** Build a reliable conventional backend before adding AI.
{: .roadmap-goal}

### Learn in this order

1. **Web and APIs:** HTTP, requests and responses, REST, JSON, status codes, input validation and error handling.
2. **Databases:** SQL, filtering, joins, relational schemas, primary and foreign keys, indexes, transactions and parameterized queries.
3. **Application design:** routes, business logic, database access, configuration, dependency management and schema migrations. Start with synchronous I/O.
4. **Security and testing:** authentication, authorization, user isolation, secrets, unit tests and API/database integration tests.
5. **Local packaging, after the API works:** Docker images, containers and Compose; learn volumes and networking as needed.

**Recommended resources:**
{: .roadmap-resources}

- [FastAPI tutorial](https://fastapi.tiangolo.com/tutorial/) — First Steps, Path Parameters, Request Body, Handling Errors, Security and Testing.
- [PostgreSQL tutorial](https://www.postgresql.org/docs/current/tutorial.html) — Chapters 1–2 and foreign keys/transactions in chapter 3.
- [FastAPI's SQL database tutorial](https://fastapi.tiangolo.com/tutorial/sql-databases/) — SQLModel; configure PostgreSQL for your project.
- [Alembic](https://alembic.sqlalchemy.org/en/latest/tutorial.html) — One schema migration.
- [pytest](https://docs.pytest.org/en/stable/getting-started.html) — Assertions and fixtures.
- [Docker's beginner guide](https://docs.docker.com/learn/paths/get-started-with-docker-containers/) — Package the working backend.
{: .roadmap-resource-list}

**Build:** Extend the ticket script in small steps: in-memory API → PostgreSQL persistence → one schema migration → authentication and ownership checks → integration tests. Package the working backend with Docker if supported; otherwise run it locally and revisit containers in 9. This is the foundation of Project 1.
{: .roadmap-milestone}

**Move on when:**
{: .roadmap-checkpoint}

- The backend works without a model, persists data across restarts and prevents cross-user access.
- Review a peer's or AI-generated diff with a seeded authorization defect, repair it independently and keep the regression test.
{: .roadmap-checklist}

**Defer:** Async database access until needed, microservices, Kubernetes and complex frontend frameworks.
{: .roadmap-defer}

---

## 3. AI, ML & LLM Fundamentals
{: #3-ai-ml--llm-fundamentals}
<span id="03-ai-ml--llm-fundamentals"></span>

**Goal:** Understand model behavior, limitations and the trade-offs involved in selecting a model.
{: .roadmap-goal}

### Learn in this order

1. **Machine learning:** features, labels, regression, classification, supervised and unsupervised learning, training versus inference, generalization and overfitting.
2. **Mathematical foundations:** algebra, vectors, matrices, dot products, probability, descriptive statistics, loss and gradient descent; basic NumPy.
3. **Neural networks:** layers, activations, training objectives and basic optimization.
4. **Language models:** tokenization, embeddings, attention, Transformers, next-token prediction, context windows, sampling and instruction tuning.
5. **Model selection:** task quality, model cards, licensing, supported context and modalities, latency, cost and hosted versus local inference.

**Recommended resources:**
{: .roadmap-resources}

- [Google ML prerequisites and prework](https://developers.google.com/machine-learning/crash-course/prereqs-and-prework) — Math, NumPy and pandas.
- [3Blue1Brown's linear algebra visuals](https://www.3blue1brown.com/topics/linear-algebra) — Linear algebra visuals as needed.
- [Google ML Crash Course](https://developers.google.com/machine-learning/crash-course) — Regression, classification, datasets, generalization, neural networks, embeddings and LLMs.
- [scikit-learn Getting Started](https://scikit-learn.org/stable/getting_started.html) — Fitting, prediction and train/test splits.
- [Hugging Face LLM Course](https://huggingface.co/learn/llm-course/en/chapter1/1) — Chapter 1.
{: .roadmap-resource-list}

**Build:** Run a small CPU-friendly classification experiment with separate training and test data. Inspect incorrect predictions and tokenization. If an LLM is available, compare its ticket classifications with your rules and record limitations.
{: .roadmap-milestone}

**Move on when:**
{: .roadmap-checkpoint}

- You can explain training versus inference, tokens versus embeddings and why held-out (unseen test data) evaluation matters.
- Record and justify a baseline for a new classification task.
{: .roadmap-checklist}

**Defer:** Training Transformers from scratch, GPU kernels and advanced optimization.
{: .roadmap-defer}

---

## 4. Data Engineering for AI
{: #4-data-engineering-for-ai}
<span id="04-data-engineering-for-ai"></span>

**Goal:** Prepare trustworthy, traceable inputs for AI applications.
{: .roadmap-goal}

### Learn in this order

1. **Data collection:** CSV, JSON, authorized APIs, pagination, HTML and public documents; privacy, access permissions and data licensing. Treat external content as untrusted data, not instructions.
2. **Document parsing:** text extraction from HTML and PDFs, Optical Character Recognition (OCR) for scans, document structure, headings, tables and reading order.
3. **Cleaning and validation:** schemas, types, missing values, duplicates, Unicode, dates, numeric values and units.
4. **Repeatable pipelines:** raw versus processed data, source IDs, versions, provenance (origin and history), failure reporting and idempotent ingestion (no duplicate effects on rerun).
5. **Reference data:** reviewed expected facts, source locations, uncertain labels and extraction coverage.

**Recommended resources:**
{: .roadmap-resources}

- [pandas introductory tutorials](https://pandas.pydata.org/pandas-docs/stable/getting_started/intro_tutorials/) — Reading/writing, selecting subsets, deriving columns and combining tables.
- [Python Unicode utilities](https://docs.python.org/3/library/unicodedata.html) — Normalization.
- [pypdf's extraction guide](https://pypdf.readthedocs.io/en/stable/user/extract-text.html) — Native PDF extraction and its limitations.
{: .roadmap-resource-list}

**Build:** Start with a repeatable ticket-data import: preserve source IDs and versions, validate records and report failures. Before 7, extend it to a small collection of public or fictional help articles; compare selected text, numbers and tables against their originals. For multilingual documents, check normalization, right-to-left reading order and numeric fidelity; preserve the raw source.
{: .roadmap-milestone}

**Move on when:**
{: .roadmap-checkpoint}

- Rerunning the import does not duplicate records, failures are visible and you can trace a record to its source.
- Repair a validation defect in a new input.
{: .roadmap-checklist}

Complete the document extension and verify extraction before 7.
{: .roadmap-checkpoint-note}

**Defer:** Advanced OCR and layout handling, distributed ETL and large-scale crawling.
{: .roadmap-defer}

---

## 5. LLM Application Engineering
{: #5-llm-application-engineering}
<span id="05-llm-application-engineering"></span>

**Goal:** Integrate a useful model-powered feature into the backend from 2.
{: .roadmap-goal}

### Learn in this order

1. **Model integration:** model APIs, messages, instructions, examples, provider configuration and a reusable model adapter.
2. **Prompt and context design:** task instructions, few-shot examples, context selection, prompt versions and handling insufficient information.
3. **Structured outputs:** JSON schemas, application-side validation, refusals and malformed responses.
4. **Tool calling:** function schemas, argument validation, read-only tools and application-controlled authorization. Learn prompt injection; treat tool results and documents as untrusted data.
5. **Application behavior:** conversation history, context limits, streaming, timeouts, rate limits, bounded retries and cost controls.
6. **AI product design:** user needs, success criteria, simple interfaces, feedback, corrections and clear error states.

**Recommended resources:**
{: .roadmap-resources}

- [Microsoft Generative AI for Beginners](https://microsoft.github.io/generative-ai-for-beginners/) — Model choice, prompt basics and text generation.
- [structured outputs](https://developers.openai.com/api/docs/guides/structured-outputs) — Hosted path: structured outputs.
- [function calling](https://developers.openai.com/api/docs/guides/function-calling) — Hosted path: function calling.
- [Ollama API compatibility](https://docs.ollama.com/api/openai-compatibility) — Alternative local path: API compatibility (partial; check model/tool support).
- [local structured outputs](https://docs.ollama.com/capabilities/structured-outputs) — Local structured outputs; check model support.
- [OWASP Prompt Injection](https://genai.owasp.org/llmrisk/llm01-prompt-injection/) — Untrusted input and prompt injection.
- [Streamlit First Steps](https://docs.streamlit.io/get-started) — Optional simple UI; FastAPI's interactive docs suffice for the first interface.
- [Full Stack LLM Bootcamp](https://fullstackdeeplearning.com/llm-bootcamp/) — UX lecture.
{: .roadmap-resource-list}

**Build:** Add ticket categorization, then summarization, validated outputs and a read-only ticket lookup. Add a correction endpoint usable through the API docs. Test malformed responses, timeouts, unauthorized calls and malicious instructions in input. Keep the backend functional without the model.
{: .roadmap-milestone}

**Move on when:**
{: .roadmap-checkpoint}

- You can trace the request through the model adapter and validation boundary, handle failures and explain why the model cannot bypass authorization.
- Independently repair a malformed-output handling defect.
{: .roadmap-checklist}

**Defer:** Fine-tuning, complex memory and multi-agent systems.
{: .roadmap-defer}

---

## 6. Evaluation & Experimentation
{: #6-evaluation--experimentation}
<span id="06-evaluation--experimentation"></span>

**Goal:** Measure AI quality and detect regressions instead of relying on impressive demos.
{: .roadmap-goal}

### Learn in this order

1. **Success criteria and metrics:** expected outcomes, accuracy, precision, recall, factual consistency, latency and cost.
2. **Evaluation datasets:** reviewed labels, development versus held-out examples, ambiguity, coverage, label disagreement and data leakage.
3. **Baselines and experiments:** simple rules, paired model/prompt comparisons on the same examples, versioning, reproducibility, output variability and uncertainty.
4. **Verification:** deterministic software tests, human review, model graders checked against human judgments and independent acceptance tests. Assess software correctness separately from runtime AI quality.
5. **Error analysis:** identify the failing component, turn failures into regression cases and define quality and safety gates before release.

**Recommended resources:**
{: .roadmap-resources}

- [Evaluation best practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices) — Evaluation design.
- [scikit-learn common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html) — Data leakage and other pitfalls.
- [LLM Zoomcamp](https://datatalksclub.github.io/docs/courses/llm-zoomcamp/curriculum/) — Evaluation lessons for guided practice.
{: .roadmap-resource-list}

### Project 1 — Evaluated AI-powered backend
{: .roadmap-project-title}

Finish the ticket application from 2 and 5. Create around 30 reviewed cases for practice, not a representative benchmark. Compare rules and prompt candidates on the same development cases; evaluate the selected candidate on untouched held-out cases. Report counts, quality, latency, available cost data and limitations. Small differences may be uncertain; record label disagreements and inspect errors rather than declaring a winner from a few cases. If possible, ask another reviewer to label a subset. Deliver the API, model feature, access controls, software tests and evaluation report.

**Move on when:**
{: .roadmap-checkpoint}

- You can reproduce the evaluation, calculate a metric independently and detect a leaked test example or new failure.
- Keep the corrected evaluation report.
{: .roadmap-checklist}

If you only tested mock responses, real-model quality remains pending.
{: .roadmap-checkpoint-note}

**Defer:** Formal confidence intervals, bootstrap analysis and large-scale evaluation infrastructure until the task requires them.
{: .roadmap-defer}

---

## 7. RAG & Knowledge Engineering
{: #7-rag--knowledge-engineering}
<span id="07-rag--knowledge-engineering"></span>

**Goal:** Build Retrieval-Augmented Generation (RAG) systems that answer using relevant, authorized evidence.
{: .roadmap-goal}

### Learn in this order

1. **Lexical retrieval:** keyword search, BM25 and exact-match queries.
2. **Semantic retrieval:** chunking, embeddings, similarity, vector search and source metadata.
3. **Grounded generation:** relevant context, verifiable citations, abstention (no answer without sufficient evidence), citation validation and indirect prompt injection.
4. **Retrieval and answer evaluation:** reviewed relevant passages, hit rate, recall at k, answer correctness and error analysis across extraction, retrieval and generation.
5. **Retrieval improvement:** hybrid search, reranking and persistent indexes when evaluation demonstrates a need.
6. **Knowledge lifecycle:** document versions, updates, retirement, reactivation and access-aware retrieval.

**Recommended resources:**
{: .roadmap-resources}

- [LLM Zoomcamp](https://datatalksclub.github.io/docs/courses/llm-zoomcamp/curriculum/) — Keyword retrieval, vector search and retrieval evaluation lessons.
- [Sentence Transformers semantic search](https://sbert.net/examples/sentence_transformer/applications/semantic-search/README.html) — Local semantic retrieval.
- [pgvector](https://github.com/pgvector/pgvector) — Persistent vector search in PostgreSQL.
{: .roadmap-resource-list}

### Project 2 — Document intelligence assistant
{: .roadmap-project-title}

Extend Project 1 with the document collection from 4. Build search before generation. Compare lexical and semantic retrieval on reviewed questions, then add cited answers and abstention. Test updates, retirement, cross-user isolation and a retrieved document containing malicious instructions; it must not grant access or trigger unauthorized actions.

**Move on when:**
{: .roadmap-checkpoint}

- You can verify citations, reproduce retrieval results and independently locate a wrong answer's first failing stage.
- Keep the regression case and explain whether added retrieval complexity helped.
{: .roadmap-checklist}

**Defer:** Graph RAG, complex query planning and distributed vector infrastructure.
{: .roadmap-defer}

---

## 8. Agents & Harness Engineering
{: #8-agents--harness-engineering}
<span id="08-agents--harness-engineering"></span>

**Goal:** Build controlled, recoverable AI workflows that can use tools and perform tasks.
{: .roadmap-goal}

### Learn in this order

1. **Workflows first:** ordinary functions, model calls, conditional branches and state machines; when dynamic agent decisions are justified.
2. **Agent loops:** tool registries, tool selection, argument validation, observations, stop conditions and step, time and cost limits.
3. **State and memory:** conversation history, retrieval, durable run identity, checkpoints, cancellation and resumption.
4. **Safe actions:** read/write separation, approval, permission rechecks, stable action IDs, idempotency and reconciliation of uncertain effects.
5. **Agent harnesses:** the execution and control infrastructure around an agent: context, tool permissions, execution environment, feedback, verification and recovery. Distinguish the development coding agent from the application agent.
6. **Integrations:** Model Context Protocol (MCP) and orchestration frameworks after understanding the underlying workflow and authorization boundaries.

**Recommended resources:**
{: .roadmap-resources}

- [Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) — Workflow patterns and when to use agents.
- [Hugging Face Agents Course](https://huggingface.co/learn/agents-course/en/unit1/introduction) — Agent fundamentals.
- [MCP architecture](https://modelcontextprotocol.io/docs/learn/architecture) — As needed: protocol architecture.
- [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview) — As needed: stateful workflows; not mandatory.
- [Effective harnesses for long-running agents](https://www.anthropic.com/research/effective-harnesses-for-long-running-agents) — As needed: long-running agent harnesses.
{: .roadmap-resource-list}

### Project 3 — Reliable automation agent
{: .roadmap-project-title}

Reuse Project 1's backend (Project 2 is optional). First build a fixed workflow: read a fictional support email, find a ticket and propose an update. Then add bounded tool selection, persisted state and a stable action ID. Require approval and recheck permissions before any write. Test rejected approval, revoked access, malicious email instructions, interruption after a write and restart recovery without duplicate effects. Evaluate actions and outcomes. Keep one workflow and one test database; advanced orchestration is stretch work.

**Move on when:**
{: .roadmap-checkpoint}

- You can explain the workflow, independently repair a state or permission defect.
- Demonstrate safe recovery with a persisted action record.
{: .roadmap-checklist}

A model's success message is not evidence that an action succeeded.
{: .roadmap-checkpoint-note}

**Defer:** Multi-agent orchestration and unrestricted autonomous execution.
{: .roadmap-defer}

---

## 9. Production AI Engineering
{: #9-production-ai-engineering}
<span id="09-production-ai-engineering"></span>

**Goal:** Deliver AI software that is secure, observable, maintainable and recoverable.
{: .roadmap-goal}

### Learn in this order

1. **Security and responsible AI:** least privilege, secrets, user/tenant isolation, prompt injection, output validation, privacy, retention, licensing, fairness and accessibility.
2. **Reliability:** deadlines, bounded retries, background jobs, idempotency, cancellation, backup and restoration.
3. **Observability:** structured logs, metrics, traces, correlation IDs, quality, latency, usage and cost monitoring.
4. **Deployment and release:** Docker, HTTPS, environment configuration, migrations, continuous integration and delivery (CI/CD), staging, health/readiness checks, versioned artifacts, smoke tests and rollback.
5. **Performance and improvement:** feedback, regression monitoring, caching, concurrency, queues, rate limits and backpressure; measure bottlenecks before scaling.

**Recommended resources:**
{: .roadmap-resources}

- [OWASP Top 10 for LLM and GenAI applications](https://genai.owasp.org/llm-top-10/) — LLM application security.
- [Microsoft's course](https://microsoft.github.io/generative-ai-for-beginners/) — Responsible AI lesson.
- [OpenTelemetry's observability primer](https://opentelemetry.io/docs/concepts/observability-primer/) — Observability primer.
- [GitHub Actions fundamentals](https://docs.github.com/en/actions/get-started/understand-github-actions) — CI/CD fundamentals.
- [Made With ML](https://madewithml.com/) — Selected testing, versioning and monitoring lessons.
- [CMU Machine Learning in Production](https://mlip-cmu.github.io/f2026/) — Optional professional depth.
{: .roadmap-resource-list}

### Production capstone — Upgrade Project 2 or 3
{: .roadmap-project-title}

Deploy one existing project in a controlled environment. First automate tests/evaluations and package a versioned release; then verify authenticated behavior, isolation and malicious input. Trace a request, simulate a failure and demonstrate backup restoration or rollback. Include limitations and feedback. A local container or private staging server is enough for practice; label local, staging and live evidence accurately. Public hosting and distributed infrastructure are stretch work, not prerequisites.

**Move on when:**
{: .roadmap-checkpoint}

- You can reproduce the deployment, independently diagnose a simulated incident and demonstrate recovery.
- Keep a short incident report with evidence, remaining risks and untested behavior.
{: .roadmap-checklist}

A practice capstone is not real production operation.
{: .roadmap-checkpoint-note}

**Defer:** Kubernetes, multi-region failover and distributed infrastructure until requirements justify them.
{: .roadmap-defer}

---

## 10. Advanced AI & Specializations
{: #10-advanced-ai--specializations}

**Optional.** Choose one direction based on your interests and the requirements of your work. The core roadmap does not require all of these tracks.

- **Model training & adaptation**
  - **Prerequisites:** 3, 6; deeper math
  - **Learn in order:** PyTorch → training → LoRA/QLoRA → held-out evaluation
  - **Project & resources:** Adapt a small model and compare with its baseline. [PyTorch basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html), [Hugging Face PEFT](https://huggingface.co/docs/peft/index).
- **Inference & serving**
  - **Prerequisites:** 3, 5, 6; hardware and runtime basics
  - **Learn in order:** Serving → memory and KV cache → quantization → batching
  - **Project & resources:** Serve a supported model and measure quality, memory and latency. [vLLM](https://docs.vllm.ai/en/latest/).
- **Advanced retrieval & document AI**
  - **Prerequisites:** 4, 7
  - **Learn in order:** Layout-aware parsing → OCR → multilingual retrieval → query planning and knowledge graphs
  - **Project & resources:** Evaluate a difficult document collection, separating extraction and retrieval errors. Extend the resources in 4 and 7.
- **Advanced agents**
  - **Prerequisites:** 8, 9
  - **Learn in order:** Long-running tasks → context compaction → verifiers → multi-agent coordination when needed
  - **Project & resources:** Extend Project 3 with restart recovery and bounded execution. Use the harness references in 8.
- **Multimodal & voice AI**
  - **Prerequisites:** 3, 5, 6
  - **Learn in order:** Image/audio models → speech recognition and synthesis → streaming → evaluation
  - **Project & resources:** Build and evaluate an audio or image feature. [Hugging Face Audio Course](https://huggingface.co/learn/audio-course/chapter0/introduction), [Image classification guide](https://huggingface.co/docs/transformers/tasks/image_classification).
- **AI platform engineering**
  - **Prerequisites:** 9; Linux and networking
  - **Learn in order:** Shared model gateways → quotas → evaluation services → orchestration
  - **Project & resources:** Build a shared gateway with isolation and usage limits for two applications. [Kubernetes basics](https://kubernetes.io/docs/tutorials/kubernetes-basics/).
- **Applied research & model internals**
  - **Prerequisites:** 3, 6; deeper math and systems
  - **Learn in order:** Deep learning → optimization → Transformer implementation → training systems → experimental research
  - **Project & resources:** Reproduce a small experiment with a baseline and limitations. [fast.ai](https://course.fast.ai/), [Stanford CS336](https://cs336.stanford.edu/) after meeting its prerequisites.
{: .roadmap-specializations}


**Further professional depth:** [Stanford CS146S — The Modern Software Developer](https://themodernsoftware.dev/) is an optional course for developers with solid programming and systems foundations who want more advanced AI-assisted engineering practice.

**Checkpoint:** Reproduce one experiment, explain its trade-offs and investigate an unfamiliar failure. Scale only when the prerequisites and resources are available.

---

## Portfolio and next steps
{: #portfolio-projects}
<span id="skill-levels"></span>
<span id="progress-checklist"></span>
<span id="learning-resources"></span>

Keep evidence from all three projects and the capstone; publish selected projects rather than every exercise. Each README should state the problem, architecture, setup, evaluation results, limitations and one failure investigated. Be ready to justify the design, make a small change independently, review someone else's code and explain the evidence. Match demonstrated skills to responsibilities in actual job descriptions; different AI roles require different depth.

For implementation, prefer current official documentation when older course examples have changed.


[Back to overview](#start-here){: .roadmap-return}
