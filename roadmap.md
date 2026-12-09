---
layout: roadmap
lang: en
title: "AI Engineer Roadmap 2026"
description: "A practical, project-based path to Applied AI Engineering, from programming and data to reliable AI systems in production."
permalink: /roadmap.html
nav_order: 7
---

# AI Engineer Roadmap 2026

> Learn to build useful AI applications, understand how they work, and make them reliable enough for real users.

AI engineering brings together software, data, models and product thinking. You don't need to train a language model from scratch to build something useful. You do need to understand what your system is doing, how to measure its quality and what to do when it fails.

This roadmap is for anyone entering **Applied AI Engineering**. It starts with programming, introduces machine learning without drowning you in mathematics, and leads to retrieval, agents and production systems. Model training, research and AI infrastructure are optional directions for deeper study.

## Start here

**Never coded before?** Begin with [01. Programming & Computer Science](#01-programming--computer-science). You only need a computer, an editor and Python. No GPU or paid AI subscription is required to begin.

**Already a software developer?** Check the milestones in 01–02. If you can meet them, start at [03. AI, ML & LLM Fundamentals](#03-ai-ml--llm-fundamentals).

**Coming from machine learning or data science?** Check [02. Software & Backend Engineering](#02-software--backend-engineering), then follow 04–09. Skip familiar material only when you can demonstrate the milestone.

**Already building AI applications?** Start with [06. Evaluation & Experimentation](#06-evaluation--experimentation). Find a real failure in your application, then revisit the topic that explains it.

### Your learning path

| Stage | Topics | What you will achieve |
| --- | --- | --- |
| 🔵 Foundations | [01. Programming](#01-programming--computer-science) → [02. Backend](#02-software--backend-engineering) | Build software that works without AI. |
| 🟣 Understanding AI | [03. AI fundamentals](#03-ai-ml--llm-fundamentals) → [04. Data engineering](#04-data-engineering-for-ai) | Understand models and prepare their inputs. |
| 🟢 Applied AI | [05. LLM applications](#05-llm-application-engineering) → [06. Evaluation](#06-evaluation--experimentation) | Finish Project 1: a tested AI backend. |
| 🟠 Intelligent systems | [07. RAG](#07-rag--knowledge-engineering) → [08. Agents](#08-agents--harness-engineering) | Finish Projects 2 and 3: knowledge and automation. |
| 🔴 Production | [09. Production engineering](#09-production-ai-engineering) | Deploy and harden an existing project. |
| ⚪ Optional depth | [10. Specializations](#10-advanced-ai--specializations) | Choose a direction that interests you. |

{% include roadmap/route-map.html %}

Follow 01–09 in order if you're new. RAG and agents are independent branches after 06; the suggested order is simply RAG first, agents second. You can explore a specialization earlier when you have its prerequisites.

### How to study without getting overwhelmed

1. Read the **Learn in this order** section of your current topic.
2. Use the linked **Start with** resources for those concepts only. Don't finish every course or documentation page before building.
3. Do the small exercise. Keep the code, tests and notes in a Git repository.
4. Check the milestone. If you can demonstrate it, move to the next topic. Return to deeper material when a real problem calls for it.

Spend more time building than collecting tutorials. Keep a short record of what you tried, what broke and what you changed.

### One suggested technology stack

| Need | Start with |
| --- | --- |
| Programming | Python, terminal, Git |
| Backend | FastAPI, Pydantic, PostgreSQL, pytest |
| Model access | One hosted model API **or** a small local model |
| Retrieval | Python and Sentence Transformers; PostgreSQL with pgvector when needed |
| Agents | Ordinary Python functions and state first; an orchestration framework later |
| Deployment | Docker, one server, automated tests |

These are examples, not mandatory brands. Use the tools you can access. Hosted APIs and cloud servers may cost money or require accounts; local models depend on available memory and hardware. Use mock model responses while developing if you cannot access a model. Do not mistake mock tests for evidence of actual model quality.

---

## 01. Programming & Computer Science
{: #01-programming--computer-science}

**Goal:** Write and debug small programs independently, even when a coding assistant helps you.

### Learn in this order

1. Python basics: variables, conditions, loops, functions, lists and dictionaries.
2. Working with files: CSV, JSON, modules, packages and virtual environments.
3. Software habits: exceptions, type hints, basic classes, debugging, tests and readable code.
4. Essential computer science: data structures, basic time complexity, processes, memory, the terminal and Git.

**Start with:** [Harvard CS50P](https://cs50.harvard.edu/python/) — follow the lectures and solve the exercises yourself. Use [MIT's Missing Semester](https://missing.csail.mit.edu/) for the shell, Git and debugging as needed.

**Build:** A command-line tool that reads a CSV of sample support tickets, removes duplicates and prints a summary. Handle a missing file and invalid records. Save the code in Git.

**Move on when:** You can write a function, explain its inputs and outputs, diagnose an error and add a test without blindly accepting generated code.

**Next:** Turn your script into a service other programs can call.

## 02. Software & Backend Engineering
{: #02-software--backend-engineering}

**Goal:** Build a small web service that stores data and enforces access rules. This becomes the foundation for all three portfolio projects.

### Learn in this order

1. HTTP, JSON, REST APIs and request validation. Build a FastAPI endpoint.
2. SQL, relational tables, keys, joins, indexes and transactions. Connect PostgreSQL.
3. Authentication (who is the user?) and authorization (what may they access?). Keep business rules in the backend.
4. Unit and integration tests, dependency management, environment variables, async I/O and timeouts. Package the service with Docker Compose.

{% include roadmap/process-diagram.html id="backend" %}

**Start with:** [FastAPI tutorial](https://fastapi.tiangolo.com/tutorial/) for endpoints and validation, then the [PostgreSQL tutorial](https://www.postgresql.org/docs/current/tutorial.html) for tables and SQL.

**As you build:** [pytest getting started](https://docs.pytest.org/en/stable/getting-started.html) and [Docker's beginner learning path](https://docs.docker.com/learn/paths/get-started-with-docker-containers/).

**Build:** A ticket API that creates, lists and updates tickets. Test invalid input and verify that one user cannot access another user's records. Add a README with setup instructions.

**Move on when:** Someone else can run your service, call its endpoints and run the tests. Keep the backend for 05; you don't need microservices yet.

---

## 03. AI, ML & LLM Fundamentals
{: #03-ai-ml--llm-fundamentals}

**Goal:** Understand what a model learns, what it predicts and why it can be wrong. Start with intuition, not advanced mathematics.

### Learn in this order

1. Machine learning: features, labels, classification, regression, training versus inference, train/test splits and overfitting.
2. Neural networks: vectors, dot products, probability, layers, loss and gradient descent at an intuitive level.
3. Language models: tokens, embeddings, attention, Transformers, next-token prediction, sampling and context windows.
4. Model choices: base versus instruction-tuned models, hosted versus local inference, model cards, licenses and limitations.

{% include roadmap/process-diagram.html id="model" %}

**Start with:** [Google's Machine Learning Crash Course](https://developers.google.com/machine-learning/crash-course) — focus on regression, classification, data, generalization, embeddings and LLMs. Then read Chapter 1 of the [Hugging Face LLM Course](https://huggingface.co/learn/llm-course/en/chapter1/1). Leave the training chapters for later.

**Build:** Try a small classification exercise from the ML course. Inspect correct and incorrect predictions on unseen examples. Explain why training accuracy alone is insufficient.

**Move on when:** You can explain the difference between training and inference, tokens and embeddings, and a plausible answer versus a verified answer. Implementing a Transformer from scratch is not required.

**Next:** Prepare the information your model and applications will use.

## 04. Data Engineering for AI
{: #04-data-engineering-for-ai}

**Goal:** Turn messy information into trustworthy inputs. Good prompts cannot repair information that never reached the model.

### Learn in this order

1. Collect data from files, authorized APIs and public web sources. Respect licenses, privacy and access restrictions.
2. Parse CSV, JSON, HTML and PDF; understand when scanned documents require optical character recognition (OCR).
3. Clean, validate and deduplicate records. Preserve exact values, units, document structure, Unicode and source references.
4. Store original and processed data separately. Record versions, missing content and uncertain labels; make ingestion repeatable.

{% include roadmap/process-diagram.html id="data" %}

**Start with:** [pandas getting-started tutorials](https://pandas.pydata.org/pandas-docs/stable/getting_started/intro_tutorials/) for reading, transforming and joining records. Read [pypdf's text extraction guide](https://pypdf.readthedocs.io/en/stable/user/extract-text.html) to understand PDF extraction and its limitations.

**Build:** Prepare a small knowledge base from public product manuals or synthetic policies. Store each document with a source ID, version, page reference where available and extracted text. Compare a sample with the originals, including a table or numeric value. Report missing pages instead of silently ignoring them.

**Move on when:** You can rerun your pipeline, identify extraction errors and trace a processed record back to its source. Save this dataset for 07.

---

## 05. LLM Application Engineering
{: #05-llm-application-engineering}

**Goal:** Add a model-powered feature to your backend without giving the model control of the application.

### Learn in this order

1. Call a model from Python. Learn messages, instructions, examples and the difference between model input and output.
2. Prompt engineering and context engineering: choose the information the model needs, not every piece of information available.
3. Structured outputs: request a defined JSON shape and validate it in your application.
4. Tool calling: let the model propose a function call; your code checks arguments, permissions and results before executing or returning anything.
5. Handle streaming, timeouts, rate limits, retries, token budgets, provider errors and cost. Start with one model; add routing only when needed.

{% include roadmap/process-diagram.html id="llm_application" %}

**Start with one model:** [OpenAI API quickstart](https://developers.openai.com/api/docs/quickstart) for a hosted example, **or** [Ollama quickstart](https://docs.ollama.com/quickstart) for a local option if your hardware supports it. You can use another provider with its own current documentation.

**Then learn the patterns:** [Structured outputs](https://developers.openai.com/api/docs/guides/structured-outputs) and [Function calling](https://developers.openai.com/api/docs/guides/function-calling) — provider-specific examples of portable concepts.

**Build:** Extend the ticket API from 02. Classify a ticket into a fixed set of categories, produce a short summary and add a read-only ticket lookup. Save normal, ambiguous and failing examples. Start with a simple Python function before using an agent framework.

**Move on when:** Your feature returns validated results, handles provider failure and rejects unauthorized tool calls. Keep the saved examples for evaluation.

## 06. Evaluation & Experimentation
{: #06-evaluation--experimentation}

**Goal:** Measure whether your AI feature is actually useful. A successful API request is not proof of a correct answer.

### Learn in this order

1. Define success for the user task and identify unacceptable failures. Create a small, reviewed set of representative examples.
2. Establish a baseline, such as a rule-based classifier or your first prompt. Choose metrics that match the task: accuracy, precision, recall or a human-reviewed rubric.
3. Compare one change at a time. Separate development examples from held-out tests; avoid data leakage. Record model, prompt, data and configuration versions.
4. Use deterministic checks where possible, human review for ambiguous cases, and model-based graders only after checking their agreement with human judgments.
5. Track latency and cost alongside quality. Analyze failures, add regression cases and rerun evaluations after changes.

{% include roadmap/process-diagram.html id="evaluation" %}

**Start with:** [OpenAI's evaluation best practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices) for practical evaluation design. Use [scikit-learn's common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html) to understand leakage and reliable experimental comparisons.

**Build:** Review a small set of ticket examples from 05, including edge cases. Compare two prompts against the same held-out cases. Report improvements, regressions, uncertainty and cost. Do not claim a tiny test set represents all users.

### 🛠 Project 1 — AI-powered backend

Combine 01–06 into a runnable service: a tested API, database, access controls, model-powered classification or summarization, a reviewed evaluation set and a README. Include one example of a model failure and how you investigated it.

**Move on when:** You can reproduce the evaluation and explain whether a change improved the feature. Project 1 is your first complete AI application, not yet a production acceptance claim.

---

## 07. RAG & Knowledge Engineering
{: #07-rag--knowledge-engineering}

**Goal:** Build an assistant that answers questions using relevant, authorized sources. RAG means retrieval-augmented generation: retrieve information first, then use it to help the model answer.

### Learn in this order

1. Search: keyword matching, embeddings, vector similarity and top-k retrieval (the k highest-ranked results).
2. Document ingestion: reuse 04, split text into meaningful chunks and keep document/page identifiers. Build a small index.
3. Retrieval and ranking: start with semantic or keyword search; learn hybrid search, BM25 and reranking as improvements. Measure before adding complexity.
4. Generation: pass retrieved evidence to the model, include verifiable citations and handle questions with insufficient evidence.
5. Evaluation: check extraction coverage, retrieval relevance and answer quality separately. Test updated, removed and unauthorized sources.

{% include roadmap/process-diagram.html id="rag" %}

**Start with:** [Sentence Transformers: Semantic Search](https://sbert.net/examples/sentence_transformer/applications/semantic-search/README.html). Build a tiny retrieval function before adding generation. When ready, read [Retrieve & Re-Rank](https://sbert.net/examples/sentence_transformer/applications/retrieve_rerank/README.html).

**When you need persistent vector search:** [pgvector documentation](https://github.com/pgvector/pgvector) lets you extend the PostgreSQL database you already know. A separate vector database is not a prerequisite.

### 🛠 Project 2 — Document intelligence assistant

Reuse Project 1's backend and the dataset from 04. Build a question-answering endpoint with source citations and an explicit "not enough evidence" response. Create test questions with known supporting passages and questions that cannot be answered from the collection. Improve retrieval only after measuring the baseline.

**Move on when:** You can show a cited answer, a missing-evidence case and a failure you traced to extraction, retrieval or generation. Test that users cannot retrieve documents outside their permissions.

## 08. Agents & Harness Engineering
{: #08-agents--harness-engineering}

**Goal:** Build systems that can perform tasks safely, not just generate text. A workflow follows predefined steps; an agent can select some of its next steps dynamically. Use the simpler option whenever it meets the need.

### Learn in this order

1. Workflows: compose Python functions, model calls, conditional branches and tools. Add a bounded tool loop only if needed.
2. State and memory: distinguish conversation history from workflow state and durable storage. Save progress and define clear stop conditions.
3. Safe actions: validate arguments, enforce permissions in code, request human approval for sensitive writes and recheck authorization before execution.
4. Agent harnesses: the software around the model that manages context, tools, execution, verification, checkpoints and recovery. Set time, cost and step limits.
5. Integrations: understand Model Context Protocol (MCP) for connecting tools and resources. Learn orchestration frameworks after you understand the underlying control flow.

{% include roadmap/process-diagram.html id="agent" %}

**Start with:** [Anthropic's Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) for workflow patterns and when not to use agents. Treat it as a conceptual guide, not a current SDK tutorial.

**After building a basic workflow:** [MCP architecture](https://modelcontextprotocol.io/docs/learn/architecture) and [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview) if you need standardized integrations or durable orchestration. For long-running tasks, read [Effective harnesses for long-running agents](https://www.anthropic.com/research/effective-harnesses-for-long-running-agents).

### 🛠 Project 3 — Reliable automation agent

Reuse Project 1's backend and evaluation approach. Build a workflow that reads a synthetic support email, classifies it, looks up a ticket and proposes an update. Use a test database, not real customer records. Require approval before the update. Persist progress so an interrupted run can resume without applying the same update twice.

**Move on when:** You can demonstrate a completed task, a denied action, an interrupted run that recovers and a test proving a duplicate update is prevented. If the task works better as a fixed workflow, keep it that way.

---

## 09. Production AI Engineering
{: #09-production-ai-engineering}

**Goal:** Turn a working prototype into a system you can operate, secure and improve. Start with one service on one server; scale when there is a measured need.

### Learn in this order

1. **Security and privacy:** secrets, least privilege, user/tenant isolation, untrusted model and document content, prompt injection, output validation and data retention.
2. **Reliability:** background jobs, bounded retries, deadlines, idempotency (repeating a request without repeating its effect), checkpoints, cancellation and recovery.
3. **Observability:** logs, metrics and traces. Identify where latency, cost and failures occur. Distinguish running, awaiting approval, failed and verified success.
4. **Deployment:** Docker, HTTPS, environment configuration, CI/CD (automated integration and delivery), migrations, health checks, staging, backups and rollback.
5. **System design and scale:** caching, concurrency, queues, rate limits and backpressure. Compare simpler rules, classical ML, LLM calls, RAG and agents before choosing a more complex architecture.

{% include roadmap/process-diagram.html id="production" %}

**Start with:** [OWASP Top 10 for LLM and GenAI applications](https://genai.owasp.org/llm-top-10/) for security risks; [OpenTelemetry's observability primer](https://opentelemetry.io/docs/concepts/observability-primer/) for monitoring concepts; [GitHub Actions fundamentals](https://docs.github.com/en/actions/get-started/understand-github-actions) for automated checks.

### Production capstone — Upgrade, don't restart

Choose Project 2 or 3. Add a small usable interface, deploy to a controlled environment and test the actual deployed application. Try a malicious document instruction, a cross-user access attempt and an interrupted job. Record a trace, practice backup restoration or rollback and document what happened.

**Move on when:** You can explain the architecture, reproduce the setup, show evaluation results, demonstrate recovery and state the remaining risks. Label mocked, local, staging and live evidence accurately. A staging demonstration is not proof of successful real-world operation.

You have now completed the core learning path. Keep improving your projects as you gain experience with real users and requirements.

---

{% include roadmap/practice-tools.html %}

## 10. Advanced AI & Specializations
{: #10-advanced-ai--specializations}

**Optional.** Choose one branch when you have a reason to go deeper. You do not need to complete all of these to start working on applied AI applications.

| Direction | Start after | What to explore | Trusted starting point |
| --- | --- | --- | --- |
| Model training and adaptation | 03, 06 | PyTorch, datasets, fine-tuning, LoRA/QLoRA, held-out evaluation | [PyTorch basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html), [Hugging Face PEFT](https://huggingface.co/docs/peft/index) |
| Inference and serving | 03, 05 | Model weights, quantization, KV cache, GPU memory, batching, latency and throughput | [vLLM documentation](https://docs.vllm.ai/en/latest/) |
| Advanced retrieval and document AI | 04, 07 | Layout-aware parsing, OCR, query planning, knowledge graphs, multilingual retrieval | Extend the extraction and retrieval resources in [04](#04-data-engineering-for-ai) and [07](#07-rag--knowledge-engineering). |
| Advanced agents | 08, 09 | Durable long-running tasks, context compaction, verifiers and multi-agent coordination | Extend the harness and orchestration resources in [08](#08-agents--harness-engineering). |
| Multimodal and voice AI | 03, 05, 06 | Image understanding, speech recognition, text-to-speech, streaming and turn-taking | [Hugging Face Audio Course](https://huggingface.co/learn/audio-course/chapter0/introduction), [Image classification guide](https://huggingface.co/docs/transformers/tasks/image_classification) |
| AI platform engineering | 09 | Shared gateways, quotas, evaluation services, container orchestration and infrastructure delivery | [Kubernetes basics](https://kubernetes.io/docs/tutorials/kubernetes-basics/) |
| Applied research and model internals | 03, 06 | Linear algebra, probability, optimization, neural networks, research reproduction | [fast.ai Practical Deep Learning](https://course.fast.ai/) and the PyTorch basics above |

For your chosen branch, build one small experiment. Compare it with a baseline, record the configuration and limitations, and explain why the result matters. For model serving, verify that the actual runtime supports the requested configuration rather than relying on advertised context length or theoretical memory estimates alone.

---

## Four habits that make you a better AI engineer

Practice these in every topic, not as separate courses.

| Skill | What to do |
| --- | --- |
| Software engineering | Write clear code, test it and understand the trade-offs. |
| AI application engineering | Define success, build a baseline, evaluate and investigate failures. |
| Coding-agent proficiency | Give clear tasks and acceptance criteria, limit permissions, inspect diffs and run independent checks. Never grant a coding agent unrestricted production access. |
| Product judgment | Identify a user problem, define the smallest useful solution, measure its value and decide what not to build. |

## How your skills mature

These levels are a self-assessment, not official job titles, salary bands or years-of-experience requirements.

| Level | Evidence of progress |
| --- | --- |
| 0 — Explorer | Run a prototype and explain one failure. |
| 1 — Application builder | Build a tested model-powered feature with an API and basic evaluation. |
| 2 — Applied AI engineer | Own a complete RAG or automation feature and measure quality, cost and latency. |
| 3 — Production AI engineer | Demonstrate safe deployment, monitoring, diagnosis and recovery under real operating conditions. |
| 4 — AI systems and platform engineer | Deliver shared infrastructure, evaluation and security standards across applications or teams. |

The core curriculum prepares you to work toward Level 3. Real operating experience and collaboration are needed to demonstrate Levels 3–4. You can explore advanced subjects before reaching those levels.

## Your portfolio: three projects, not thirty demos

| Project | Finish after | Show |
| --- | --- | --- |
| 1. AI-powered backend | 06 | API, database, tests, structured outputs and evaluation |
| 2. Document intelligence assistant | 07 | Source-aware retrieval, citations, access controls and failure analysis |
| 3. Reliable automation agent | 08 | Tools, approval, persistent state and safe recovery |
| Production capstone (upgrade 2 or 3) | 09 | Deployment, monitoring, security and recovery evidence |

The support-ticket example is only a suggested theme. You can use education, public information search, inventory management, research assistance or another domain with accessible, lawful data. Keep the engineering goals and reuse your backend, data and evaluation code.

For each project, publish a problem statement, architecture sketch, reproducible setup, test and evaluation results, one failure you fixed, and known limitations. Never publish private data or secrets. If you can safely get feedback from real users, document how it changed the product.

## About the learning resources

The linked resources were selected for their relevance to the specific learning task, identifiable authorship and direct educational or technical content. They are primarily university courses, official documentation and first-party engineering guides. Source pages were checked on December 9, 2026; individual exercises, service availability, prices and code compatibility were not exhaustively tested. Use the documentation for your installed version and provider. No paid course, certificate, particular provider or advanced hardware is required to complete the foundations.

**Start with your current topic. Build something small. Measure it. Fix what breaks. Then move on.**
