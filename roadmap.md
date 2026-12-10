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

> From your first Python program to reliable AI applications.

Want to become an **Applied AI Engineer**? Follow this practical path from Python and backend development to building, evaluating and operating reliable AI applications. It is designed for beginners and software developers. Training foundation models is an optional advanced track.

[Start learning](#1-programming--computer-science){: .roadmap-start}

*Last updated: 10 December 2026*
{: .roadmap-updated}

## Start here
{: #start-here}

**New to programming?** Start with [Python in Section 1](#1-programming--computer-science). Your first milestone is a small, tested CSV script. If you already develop software, check 1–2 and start at 3. If you have an ML background, make sure you can build a backend before moving into AI applications. Skip a category only if you can meet its checkpoint.

Follow 1–6 in order, then complete 7 and 8 in either sequence. Finish the core with 9. Choose a specialization after meeting its prerequisites.

{% include roadmap/route-map.html %}

**How to follow the roadmap:** Study the topics in order using the selected resources, complete the practical milestone and demonstrate the checkpoint before moving on. You do not need to finish every linked course. Revisit difficult concepts with a fresh exercise a week or so later. Use peer review when available.

**Start small:** You only need Python 3, Git and a code editor. Add other tools when each section calls for them. You do not need a GPU, a paid course or a premium AI subscription. Use public or synthetic data, small datasets and local development. If model access is unavailable, use mock responses for software tests and mark real-model evaluation as pending. Mock tests do not establish AI quality.

### Using coding assistants while learning

Progress from **AI tutor → pair programmer → supervised coding agent.** In 1, use hints and explanations, but write and debug core exercises independently. In 2, collaborate on small changes and review each Git diff. From 3 onward, delegate bounded tasks only after defining acceptance criteria; review every diff and verify the result independently. Use one accessible tool, limit permissions, protect secrets and follow course policies. Return to tutoring for unfamiliar concepts. The objective is verified, maintainable software.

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
2. **Functions and collections:** parameters, return values, lists, dictionaries, sets, classes and basic object-oriented programming.
3. **Files and errors:** text, CSV, JSON, exceptions, input validation and debugging.
4. **Developer tools:** terminal, modules, packages, virtual environments, type hints, Git and unit tests.
5. **Computer science essentials:** data structures, searching and sorting, time complexity, memory and processes.

**Recommended resources:** [Harvard CS50P](https://cs50.harvard.edu/python/) — weeks 0–6, including problem sets; revisit weeks 7–9 for regex, classes and additional Python features. For the terminal and Git, use the relevant lessons of [MIT's Missing Semester](https://missing.csail.mit.edu/). Keep the [Python virtual environments guide](https://docs.python.org/3/tutorial/venv.html) as a setup reference.
{: .roadmap-resources}

**Build:** A Python script that reads support tickets from CSV, validates missing and duplicate records, categorizes messages using simple rules and includes unit tests.
{: .roadmap-milestone}

**Optional first AI experiment:** Compare a few expected outputs with actual model results and note mistakes. Try one text request using the [OpenAI quickstart](https://developers.openai.com/api/docs/quickstart) or [Ollama quickstart](https://docs.ollama.com/quickstart), depending on access. Compare a few model classifications with your rules. Do not make this a prerequisite for the next category.

**Move on when:** You can write, explain, modify and debug a small program without generated solutions, including an unfamiliar input and a failing test.
{: .roadmap-checkpoint}

---

## 2. Software & Backend Engineering
{: #2-software--backend-engineering}
<span id="02-software--backend-engineering"></span>

**Goal:** Build a reliable conventional backend before adding AI.
{: .roadmap-goal}

### Learn in this order

1. **Web and APIs:** HTTP, requests and responses, REST, JSON, status codes, input validation and error handling.
2. **Databases:** SQL, filtering, joins, relational schemas, primary and foreign keys, indexes, transactions and parameterized queries.
3. **Application design:** routes, business logic, database access, configuration, dependency management, migrations and synchronous versus asynchronous I/O.
4. **Security and testing:** authentication, authorization, user isolation, secrets, unit tests and API/database integration tests.
5. **Local packaging, after the API works:** Docker images, containers and Compose; learn volumes and networking as needed.

**Recommended resources:** [FastAPI tutorial](https://fastapi.tiangolo.com/tutorial/) — First Steps, Path Parameters, Request Body, Handling Errors, Security and Testing. Study chapters 1–2 and the foreign key and transaction sections of chapter 3 in the [PostgreSQL tutorial](https://www.postgresql.org/docs/current/tutorial.html). Use [pytest](https://docs.pytest.org/en/stable/getting-started.html) for assertions and fixtures, and [Docker's beginner guide](https://docs.docker.com/learn/paths/get-started-with-docker-containers/) for packaging.
{: .roadmap-resources}

**Build:** Extend the ticket script into an API with create, list, read and update operations. Start in memory, then add PostgreSQL, authentication, ownership checks and integration tests. Run it locally or in a private test environment. Save this conventional backend as the foundation of Project 1.
{: .roadmap-milestone}

**Move on when:** The backend works without any model, persists data across restarts and prevents cross-user access. Independently add a small authorized filter, diagnose a failing test and review the resulting diff.
{: .roadmap-checkpoint}

**Defer:** Microservices, Kubernetes and complex frontend frameworks.
{: .roadmap-defer}

---

## 3. AI, ML & LLM Fundamentals
{: #3-ai-ml--llm-fundamentals}
<span id="03-ai-ml--llm-fundamentals"></span>

**Goal:** Understand model behavior, limitations and the trade-offs involved in selecting a model.
{: .roadmap-goal}

### Learn in this order

1. **Machine learning:** features, labels, regression, classification, supervised and unsupervised learning, training versus inference, generalization and overfitting.
2. **Mathematical foundations:** vectors, matrices, dot products, probability, descriptive statistics, loss and gradient descent.
3. **Neural networks:** layers, activations, training objectives and basic optimization.
4. **Language models:** tokenization, embeddings, attention, Transformers, next-token prediction, context windows, sampling and instruction tuning.
5. **Model selection:** task quality, model cards, licensing, supported context and modalities, latency, cost and hosted versus local inference.

**Recommended resources:** [Google ML Crash Course](https://developers.google.com/machine-learning/crash-course) — regression, classification, datasets, generalization, neural networks, embeddings and introductory LLMs. Use [3Blue1Brown's linear algebra visuals](https://www.3blue1brown.com/topics/linear-algebra) for vectors, matrices and dot products. Then study Chapter 1 of the [Hugging Face LLM Course](https://huggingface.co/learn/llm-course/en/chapter1/1). Return to deeper training material in 10 if needed.
{: .roadmap-resources}

**Build:** Complete a small classification experiment with separate training and test data. Inspect tokenization and incorrect predictions. Compare your ticket classification rules with a model if available, and document the model choice and limitations.
{: .roadmap-milestone}

**Move on when:** You can explain training versus inference, tokens versus embeddings and why held-out evaluation matters. Given a new task, choose a sensible rule or model baseline and justify it.
{: .roadmap-checkpoint}

**Defer:** Training Transformers from scratch, GPU kernels and advanced optimization.
{: .roadmap-defer}

---

## 4. Data Engineering for AI
{: #4-data-engineering-for-ai}
<span id="04-data-engineering-for-ai"></span>

**Goal:** Prepare trustworthy, traceable inputs for AI applications.
{: .roadmap-goal}

### Learn in this order

1. **Data collection:** CSV, JSON, authorized APIs, pagination, HTML and public documents; privacy, permissions and licensing.
2. **Document parsing:** text extraction from HTML and PDFs, Optical Character Recognition (OCR) for scans, document structure, headings, tables and reading order.
3. **Cleaning and validation:** schemas, types, missing values, duplicates, Unicode, dates, numeric values and units.
4. **Repeatable pipelines:** raw versus processed data, source IDs, versions, provenance, failure reporting and idempotent ingestion.
5. **Reference data:** reviewed expected facts, source locations, uncertain labels and extraction coverage.

**Recommended resources:** [pandas introductory tutorials](https://pandas.pydata.org/pandas-docs/stable/getting_started/intro_tutorials/) — reading and writing data, selecting subsets, deriving columns and combining tables. Use [pypdf's extraction guide](https://pypdf.readthedocs.io/en/stable/user/extract-text.html) for native PDF extraction and its limitations.
{: .roadmap-resources}

**Build:** A repeatable ingestion pipeline for a small collection of public or fictional help articles. Preserve source IDs and versions, report missing or failed content, and compare selected text, numbers and tables against their originals. Save this collection for 7.
{: .roadmap-milestone}

**Move on when:** Rerunning ingestion does not duplicate records, failed inputs are visible, and you can trace a processed record to its source. Independently repair a validation or extraction defect in a new input.
{: .roadmap-checkpoint}

**Defer:** Distributed ETL, large-scale crawling and custom OCR training.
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
4. **Tool calling:** function schemas, argument validation, read-only tools, application-controlled authorization and untrusted tool results.
5. **Application behavior:** conversation history, context limits, streaming, timeouts, rate limits, bounded retries and cost controls.
6. **AI product design:** user needs, success criteria, simple interfaces, feedback, corrections and clear error states.

**Recommended resources:** [Microsoft Generative AI for Beginners](https://microsoft.github.io/generative-ai-for-beginners/) — model choice, prompt basics and text generation lessons. Use the current documentation of your chosen model provider for implementation. The OpenAI guides on [structured outputs](https://developers.openai.com/api/docs/guides/structured-outputs) and [function calling](https://developers.openai.com/api/docs/guides/function-calling) illustrate the patterns. For interface design, consult the UX lecture in the [Full Stack LLM Bootcamp](https://fullstackdeeplearning.com/llm-bootcamp/).
{: .roadmap-resources}

**Build:** Add ticket categorization and summarization to the conventional backend. Introduce a validated output schema, a read-only ticket lookup tool and a small interface for correcting predictions. Test normal requests, malformed responses, timeouts and unauthorized tool calls. Keep the existing backend functional without the model.
{: .roadmap-milestone}

**Move on when:** You can trace the request through the model adapter and validation boundary, handle failures and explain why the model cannot bypass authorization. Independently repair a malformed-output handling defect.
{: .roadmap-checkpoint}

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
2. **Evaluation datasets:** reviewed labels, development versus held-out examples, ambiguity, coverage and data leakage.
3. **Baselines and experiments:** simple rules, model and prompt comparisons, versioning, reproducibility and output variability.
4. **Verification:** deterministic software tests, human review, calibrated model graders and independent acceptance tests. Assess software correctness separately from runtime AI quality.
5. **Error analysis:** identify the failing component, turn failures into regression cases and define quality and safety gates before release.

**Recommended resources:** [Evaluation best practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices) and [scikit-learn common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html). Use the evaluation lessons of [LLM Zoomcamp](https://datatalksclub.github.io/docs/courses/llm-zoomcamp/curriculum/) for guided practice.
{: .roadmap-resources}

### Project 1 — Evaluated AI-powered backend
{: .roadmap-project-title}

Finish the ticket application from 2 and 5. Create a small reviewed evaluation set (around 30 cases is enough for practice, not a representative benchmark). Compare the rule baseline and prompt candidates on development cases, then test the selected candidate on held-out examples. Deliver the conventional API, model feature, access controls, software tests and evaluation report. Record measured quality, latency, available cost data and limitations.

**Move on when:** You can reproduce the evaluation, independently calculate a metric, diagnose a new failure and justify the selected approach. If you only tested mock responses, real-model quality remains pending.
{: .roadmap-checkpoint}

---

## 7. RAG & Knowledge Engineering
{: #7-rag--knowledge-engineering}
<span id="07-rag--knowledge-engineering"></span>

**Goal:** Build Retrieval-Augmented Generation (RAG) systems that answer using relevant, authorized evidence.
{: .roadmap-goal}

### Learn in this order

1. **Lexical retrieval:** keyword search, BM25 and exact-match queries.
2. **Semantic retrieval:** chunking, embeddings, similarity, vector search and source metadata.
3. **Grounded generation:** relevant context, verifiable citations, insufficient-evidence responses and citation validation.
4. **Retrieval and answer evaluation:** reviewed relevant passages, hit rate, recall at k, answer correctness and error analysis across extraction, retrieval and generation.
5. **Retrieval improvement:** hybrid search, reranking and persistent indexes when evaluation demonstrates a need.
6. **Knowledge lifecycle:** document versions, updates, retirement, reactivation and access-aware retrieval.

**Recommended resources:** The keyword retrieval, vector search and retrieval evaluation lessons in [LLM Zoomcamp](https://datatalksclub.github.io/docs/courses/llm-zoomcamp/curriculum/). Use [Sentence Transformers semantic search](https://sbert.net/examples/sentence_transformer/applications/semantic-search/README.html) for local retrieval and [pgvector](https://github.com/pgvector/pgvector) when you need persistent vector search in PostgreSQL.
{: .roadmap-resources}

### Project 2 — Document intelligence assistant
{: .roadmap-project-title}

Extend Project 1 with the document collection from 4. Build search before adding generation. Compare lexical and semantic retrieval on reviewed questions, then add question answering with citations and abstention when evidence is missing. Test document updates, retirement and cross-user isolation at the retrieval boundary.

**Move on when:** You can verify citations against original sources, reproduce retrieval results and independently locate a wrong answer's first failing stage. Explain whether added retrieval complexity improved the system.
{: .roadmap-checkpoint}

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
5. **Agent harnesses:** context management, tool permissions, execution environment, feedback, verification and recovery. Distinguish the coding agent used during development from the application agent running in your product.
6. **Integrations:** Model Context Protocol (MCP) and orchestration frameworks after understanding the underlying workflow and authorization boundaries.

**Recommended resources:** [Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) — workflow patterns and when to use agents. Continue with the fundamentals in the [Hugging Face Agents Course](https://huggingface.co/learn/agents-course/en/unit1/introduction). As needed, consult [MCP architecture](https://modelcontextprotocol.io/docs/learn/architecture), [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview) and [Effective harnesses for long-running agents](https://www.anthropic.com/research/effective-harnesses-for-long-running-agents). These are not mandatory frameworks.
{: .roadmap-resources}

### Project 3 — Reliable automation agent
{: .roadmap-project-title}

Reuse Project 1's backend (Project 2 is optional). Process a fictional support email, find a ticket and propose an update. Require approval and recheck permissions before writing to the test database. Persist state and action identity. Test rejected approval, revoked access, interruption after a write and restart recovery; do not allow duplicate effects or uncontrolled retries. Evaluate the tool actions and final outcome.

**Move on when:** You can explain the workflow, independently diagnose a state or permission defect and demonstrate safe recovery. A model's success message is not evidence that an action succeeded.
{: .roadmap-checkpoint}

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

**Recommended resources:** [OWASP Top 10 for LLM and GenAI applications](https://genai.owasp.org/llm-top-10/), the responsible AI lesson in [Microsoft's course](https://microsoft.github.io/generative-ai-for-beginners/), [OpenTelemetry's observability primer](https://opentelemetry.io/docs/concepts/observability-primer/) and [GitHub Actions fundamentals](https://docs.github.com/en/actions/get-started/understand-github-actions). Use [Made With ML](https://madewithml.com/) for selected testing, versioning and monitoring lessons. For optional depth, explore [CMU Machine Learning in Production](https://mlip-cmu.github.io/f2026/).
{: .roadmap-resources}

### Production capstone — Upgrade Project 2 or 3
{: .roadmap-project-title}

Deploy an existing project to a controlled environment. Automate tests and evaluations before release, verify authenticated behavior on the deployed revision, test isolation and malicious input, trace a request, simulate a failure and demonstrate backup restoration or rollback. Include a clear interface for limitations and feedback. A local container or private staging server is sufficient for practice; label local, staging and live evidence accurately.

**Move on when:** You can reproduce the deployment, independently diagnose a simulated incident and demonstrate recovery. Document the remaining risks and untested behavior. Completing a practice capstone is not the same as operating a real production system.
{: .roadmap-checkpoint}

**Defer:** Kubernetes, multi-region failover and distributed infrastructure until requirements justify them.
{: .roadmap-defer}

---

## 10. Advanced AI & Specializations
{: #10-advanced-ai--specializations}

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

{: .roadmap-specializations}

**Further professional depth:** [Stanford CS146S — The Modern Software Developer](https://themodernsoftware.dev/) is an optional course for developers with solid programming and systems foundations who want more advanced AI-assisted engineering practice.

**Checkpoint:** Reproduce one experiment, explain its trade-offs and investigate an unfamiliar failure. Scale only when the prerequisites and resources are available.

---

## Portfolio and next steps
{: #portfolio-projects}
<span id="skill-levels"></span>
<span id="progress-checklist"></span>
<span id="learning-resources"></span>

Publish selected projects rather than every exercise. Each README should state the problem, architecture, setup, evaluation results, limitations and one failure investigated. Be ready to justify the design, make a small change independently and explain the evidence. Match demonstrated skills to responsibilities in actual job descriptions; different AI roles require different depth.

For implementation, prefer current official documentation when older course examples have changed.


[Back to overview](#start-here){: .roadmap-return}
