---
layout: roadmap
lang: en
title: "AI Engineer Roadmap 2026"
description: "A practical, project-based path to Applied AI Engineering, from programming and data to reliable AI systems in production."
permalink: /roadmap.html
nav_order: 7
---

# AI Engineer Roadmap 2026

> From your first Python program to a reliable AI application. Learn the essentials, build something useful, and go deeper when you need to.

AI engineering is about solving problems with software, data and models. This roadmap focuses on **Applied AI Engineering**: building applications with existing models, evaluating their behavior and delivering them safely. You can later specialize in model training, research or infrastructure.

You don't need a GPU, a paid course or advanced mathematics to get started. You do need to learn how to write, test and understand code. The goal is not to memorize every AI tool: it is to become someone who can turn a problem into a working, evaluated software system.

**What you will learn:** Python and backend development, how AI models work, how to build LLM applications, how to measure their quality, how to connect them to knowledge and tools, and how to operate them safely. Each core category has a study sequence, a small practical assignment and a checkpoint. Treat the advanced topics as a menu, not a second compulsory curriculum.

## Start here
{: #start-here}

| Your background | Where to begin |
| --- | --- |
| New to programming | Start at [01](#01-programming--computer-science). Build your first AI script before moving on. |
| Software or backend developer | Check the milestones in 01–02. Then start [03](#03-ai-ml--llm-fundamentals). |
| ML engineer or data scientist | Check 01–03, especially the backend milestone. Continue with [04](#04-data-engineering-for-ai). |
| Already building AI applications | Check 01–05, then start [06](#06-evaluation--experimentation). Revisit gaps as needed. |

### Your learning path

| Stage | Follow these topics | You will have built |
| --- | --- | --- |
| 🔵 Foundations | [01. Programming](#01-programming--computer-science) → [02. Backend](#02-software--backend-engineering) | A tiny AI script and a working API |
| 🟣 Understanding AI | [03. AI fundamentals](#03-ai-ml--llm-fundamentals) → [04. Data engineering](#04-data-engineering-for-ai) | A model experiment and a clean dataset |
| 🟢 Applied AI | [05. LLM applications](#05-llm-application-engineering) → [06. Evaluation](#06-evaluation--experimentation) | Project 1: a tested AI service |
| 🟠 Intelligent systems | [07. RAG](#07-rag--knowledge-engineering) → [08. Agents](#08-agents--harness-engineering) | Projects 2 and 3: knowledge and automation |
| 🔴 Production | [09. Production engineering](#09-production-ai-engineering) | A deployed, tested and recoverable system |
| ⚪ Optional depth | [10. Specializations](#10-advanced-ai--specializations) | A project in your chosen direction |

{% include roadmap/route-map.html %}
Follow 01–09 in order if you're new. After 06, RAG and agents are independent branches; RAG first is the recommended route. You can explore a specialization as soon as you meet its prerequisites.

### How to use this roadmap

- **Learn:** Follow the numbered steps in your current topic. Read only the assigned material, not every linked course in full.
- **Build:** Complete the exercise using your own code. Start with the smallest version that works.
- **Check:** Demonstrate the milestone before moving on. Keep a short record of failures and fixes.

Use a coding assistant if you like, but read its changes, run the tests and explain the code yourself. If you get stuck, reduce the problem to a small reproducible example. Don't switch frameworks just to avoid debugging.

### Plan your study time

Choose a pace you can sustain. The following are suggested routines, not estimates of how long it takes to become job-ready.

| Time available | Example weekly routine |
| --- | --- |
| 5 hours | 1 hour reading, 3 hours building, 1 hour testing and reviewing |
| 10 hours | 2 hours reading, 6 hours building, 2 hours testing and reviewing |
| 20 hours | 4 hours reading, 12 hours building, 4 hours testing and reviewing |

Work on one category at a time as your main focus. Use a short extra session to explore something exciting if you want, but return to the core milestone. A category may take several weeks, particularly Python and backend engineering. Don't skip a milestone just because a calendar says you should be finished.

**A useful study session:**

1. Pick one small outcome, such as “reject a ticket with an empty message.”
2. Read the relevant lesson and type a minimal example yourself.
3. Close the tutorial and implement the same idea in your project.
4. Test a normal case and a failure case; write down what you observed.
5. Commit the working change and note the next question.

If you already know a topic, attempt its checkpoint first. Skip the lessons only if you can demonstrate the result and explain the trade-offs without relying on an AI assistant.

### Set up your workspace

Install a supported Python 3 version compatible with the libraries you choose, Git and a code editor. Learn to open a terminal in your project directory. Follow the environment setup in CS50P or the Python documentation linked in 01. Use a separate virtual environment for each project and install dependencies into it, not into your system Python. Keep a README, a dependency file and a `.gitignore` from the start.

If a course uses a different editor, operating system or provider, keep the concept and adapt the commands using its current documentation. On Windows, macOS and Linux, activation and installation commands can differ. If installation fails, first check which Python interpreter your terminal and editor are using.

**Budget and access:** Start with public or synthetic data, local tests and a single model. Set a small spending limit before using a paid API, avoid automatic repeated calls and never commit keys. A mock is useful for developing your software without cost; it cannot tell you whether a real model answers well. If a local model is too large for your hardware, use a smaller supported model or defer the real-model check.

### One stack to start with

| Need | Suggested choice |
| --- | --- |
| Programming | Python, a code editor, terminal, Git |
| Backend | FastAPI, PostgreSQL, pytest |
| Model | One hosted API or one small local model |
| Search | Python, Sentence Transformers; pgvector later |
| Automation | Python functions and state; a framework only when useful |
| Deployment | Docker, one controlled environment, automated tests |

These are teaching choices, not industry requirements. Hosted APIs and cloud hosting may require payment or accounts; local inference needs suitable hardware. Use synthetic data and mocked model responses when access is limited. Mock tests prove software behavior, not actual model quality; complete the real-model checks when access is available.

### Your running project

Imagine a small support team that spends too much time sorting incoming requests. Start with a script that categorizes tickets. Then build an API, give it access to help documents and automate a safe follow-up action. You can choose another domain, such as a library, inventory system or learning assistant. Keep the same engineering milestones and use lawful, public or synthetic data.

### Keep a learning journal

Use one short Markdown entry per experiment. This becomes evidence for your portfolio, not another assignment to perfect.

```text
Goal: What should the feature do?
Change: What did I implement or compare?
Check: What input, test or metric did I use?
Result: What actually happened?
Next: What will I fix, keep or investigate?
```

When using a coding assistant, ask it to explain unfamiliar concepts, propose a small plan or review your tests. Before accepting generated code, identify what changed, read the diff, run the checks and explain why it works. Keep untrusted code and agent experiments in a restricted development environment.

---

## 01. Programming & Computer Science
{: #01-programming--computer-science}

**Goal:** Write and debug small programs without depending on generated code.

### Learn in this order

1. **Python basics:** variables, strings, numbers, Boolean values, conditions and loops. Write a program that prints a different response for each ticket category. Learn to read an error message rather than immediately replacing the code.
2. **Functions and collections:** parameters, return values, lists, dictionaries, sets and basic classes. Turn your classification logic into a function; use a set to detect repeated ticket IDs. Understand why a dictionary is useful for looking up a ticket by ID.
3. **Files and errors:** read/write text, CSV and JSON; handle exceptions and validate missing or malformed fields. Separate file loading from classification so each can be tested independently.
4. **Developer workflow:** modules, packages, virtual environments, type hints, terminal navigation, Git commits, debugging and unit tests. Practice reading a traceback from the failing line back to its cause. Use the same interpreter for installing packages and running code.
5. **Computer science essentials:** basic data structures, linear search, dictionary lookup, time complexity, processes and memory. Compare searching a list repeatedly with building a lookup dictionary. Learn the idea of complexity before studying advanced algorithms.

**Start with:** [Harvard CS50P](https://cs50.harvard.edu/python/) — weeks 0–6 (functions through file I/O), including the problem sets; return to weeks 7–9 for regex, classes and further Python features as needed. Use [MIT's Missing Semester](https://missing.csail.mit.edu/) for shell, Git and debugging lessons.

**Study checkpoints:** After CS50P weeks 0–2, write a function and loop over a list without copying a solution. After weeks 3–6, read a CSV, handle an invalid row and write a test. Learn basic Git and shell commands alongside these exercises. The [Python tutorial on virtual environments](https://docs.python.org/3/tutorial/venv.html) is a useful setup reference.

**First practice dataset:** Copy this small fictional dataset into `tickets.csv`. Add your own examples as you learn.

```csv
id,message
1,I was charged twice
2,The app crashes when I sign in
3,Where can I find your opening hours?
```

Expected categories are `billing`, `technical` and `other`, respectively. Keep the expected labels in a separate test fixture. Add a duplicate ID and an empty message to test validation. Do not silently drop bad rows: report them.

### Build your first AI feature

- Create `tickets.csv` with an ID and message. Write a Python script that loads it, rejects missing IDs and removes duplicates. Test these cases.
- Add a `classify(message)` function. First use simple rules. Then try a model call using either the [OpenAI developer quickstart](https://developers.openai.com/api/docs/quickstart) or [Ollama quickstart](https://docs.ollama.com/quickstart) (Build an application → Local, with a model your machine can run). Follow only the first text request. Keep credentials outside your code.
- Try five messages with expected labels: billing, technical or other. For example, “I was charged twice” should return billing. Record mismatches rather than repeatedly changing the prompt until every example passes.

If you cannot access a model, use a fake response for now and mark the real-model experiment as pending.

**Check your work:**

- [ ] A clean input file produces one result per valid ticket.
- [ ] Duplicate IDs, missing IDs and blank messages are detected and reported.
- [ ] A test checks a normal classification and a bad input.
- [ ] The program runs from a fresh terminal using your documented environment.
- [ ] You can explain every function, including the model adapter if you used one.

**Common beginner trap:** Writing one giant script or copying a complete chatbot before understanding functions. Split the script into loading, validation and classification first. If you use Git, commit the smallest working version before changing it.

**Leave for later:** Advanced algorithms, metaclasses, distributed computing and training neural networks.

**Move on when:** Your script runs from the terminal, handles bad input and has tests. You can explain how the model call differs from the rule-based function. Keep this script for 02.

---

## 02. Software & Backend Engineering
{: #02-software--backend-engineering}

**Goal:** Turn your script into a small service other programs can use.

### Learn in this order

1. **HTTP and APIs:** learn requests, responses, methods, headers, JSON, status codes and validation. Implement `GET /health` and `POST /tickets` in memory. Call them from FastAPI's generated API docs or a terminal HTTP client.
2. **Relational databases:** learn `SELECT`, `INSERT`, `UPDATE`, filtering, joins, primary and foreign keys, indexes and transactions. Create `users` and `tickets` tables. Store the ticket owner as a foreign key. Use parameterized queries or a library that binds parameters rather than building SQL from user text.
3. **Application structure:** separate routes, business logic, database access and model integration. Learn configuration, dependency management and basic schema migrations. Understand synchronous versus asynchronous I/O; don't use async syntax as a substitute for measuring slow operations.
4. **Identity and testing:** authentication identifies a user; authorization checks what that user may do. Use established authentication mechanisms, not your own password or token algorithm. Add unit tests for business logic and integration tests for API/database behavior. Handle timeouts and errors without leaking secrets.
5. **Packaging:** learn Docker images, containers, volumes and networks. Run your API and PostgreSQL using Compose. Use persistent storage and a documented setup. Keep the database private and the test environment separate from any real data.

**Start with:** [FastAPI tutorial](https://fastapi.tiangolo.com/tutorial/) — First Steps, Path Parameters, Request Body, Response Status Code, Handling Errors, Security and Testing. Follow them as you add each feature, not all at once. In the [PostgreSQL tutorial](https://www.postgresql.org/docs/current/tutorial.html), read chapters 1–2 and the Foreign Keys and Transactions sections of chapter 3.

**When needed:** [pytest getting started](https://docs.pytest.org/en/stable/getting-started.html) for assertions and fixtures; [Docker's beginner path](https://docs.docker.com/learn/paths/get-started-with-docker-containers/) for images, containers and multi-container applications.

{% include roadmap/process-diagram.html id="backend" %}
### Build: your first backend

Start with the following small API contract. Keep the model out of the request path until 05 if you need to simplify debugging.

| Endpoint | Expected behavior |
| --- | --- |
| `GET /health` | Report that the API process responds. |
| `POST /tickets` | Create a ticket from a valid message; assign ownership from trusted identity. |
| `GET /tickets` | List only tickets the current user may see. |
| `GET /tickets/{id}` | Return one authorized ticket or a suitable error. |
| `PATCH /tickets/{id}` | Update an allowed field after checking ownership. |

Build in three passes: in-memory endpoints, database-backed endpoints, then access controls and integration tests. Run each pass before starting the next. Create two synthetic users and verify that user A cannot read or modify user B's ticket, including by guessing its ID. Don't rely on a user ID supplied by the request body as proof of identity.

**Check your work:**

- [ ] A valid creation request returns a stored ticket ID.
- [ ] Missing required input produces a documented client error.
- [ ] A missing ticket and a forbidden lookup do not expose another user's data.
- [ ] A restart preserves stored tickets.
- [ ] Tests run against an isolated test database; another learner can follow the setup.

Run the containerized service in a local or private test environment. No public deployment of an unsecured API.

**Common beginner trap:** Trying to fix a database or network error by changing the model prompt. Test the API and database independently first.

**Leave for later:** Microservices, Kubernetes, message brokers and elaborate frontend frameworks.

**Coding-agent practice:** Give an assistant one small endpoint specification and expected tests. Review the diff, run your own tests and reject unnecessary changes. Don't give it production credentials.

**Move on when:** Tickets survive a restart, unauthorized access is denied and another learner can run the service from your README. Reuse this backend for all three projects.

---

## 03. AI, ML & LLM Fundamentals
{: #03-ai-ml--llm-fundamentals}

**Goal:** Understand what models can do, why they fail and when a simpler approach is better.

### Learn in this order

1. **Machine learning:** features, labels, regression, classification, supervised versus unsupervised learning, training versus inference, train/test splits and overfitting. Learn how a classifier maps input to a label and why unseen examples matter. Start with classification, not a large neural network.
2. **Math and neural networks:** vectors, matrices, dot products, probability, layers, activation functions, loss and gradient descent. Calculate a small dot product by hand and use a library to check it. Understand that loss measures a training objective and optimization adjusts parameters; proofs and calculus derivations can wait.
3. **Language and tokens:** tokenization, vocabulary, embeddings and sequence representations. Inspect how short text is tokenized with a tokenizer from the Hugging Face course. Tokens are pieces of input; embeddings are numeric representations. They are related, not interchangeable.
4. **Transformers and generation:** attention, next-token prediction, context windows, sampling and instruction tuning. Trace the conceptual path from text to tokens to model outputs. Compare a base model's purpose with an instruction-tuned model's. Learn why fluent output is not evidence of factual accuracy.
5. **Model selection:** compare task quality, latency, cost, supported context, modality, model cards, licenses and hosted versus local inference. Read a model card before choosing a model. Test capabilities on your own task instead of assuming a larger model is always better.

**Start with:** [Google ML Crash Course](https://developers.google.com/machine-learning/crash-course) — Linear Regression, Logistic Regression, Classification, Datasets/Generalization/Overfitting, Neural Networks, Embeddings and Intro to LLMs. Work through the examples; refresh basic algebra or probability as needed. Then read Chapter 1 of the [Hugging Face LLM Course](https://huggingface.co/learn/llm-course/en/chapter1/1). Leave model training chapters for later.

### Build: a small model experiment

1. Complete a classification exercise from the ML course. Identify the inputs, labels, training data and evaluation data. Inspect at least two incorrect predictions, if available.
2. Use a tokenizer example from the Hugging Face course. Compare short sentences, numbers and a second language or writing system. Record the observed token counts rather than assuming a fixed word-to-token ratio.
3. Revisit your ticket classifier. Run the same messages through your rules and your model. Include an ambiguous request such as “I can't access my invoice.” Record which method gets it wrong and why the label itself might be ambiguous.
4. Write a short model choice note: task, candidate model, access method, expected limitations and how you will test it. If you cannot run a real model yet, record that limitation.

**Check your understanding:** Explain training versus inference, token versus embedding, loss versus task accuracy and why held-out examples are needed. Explain why a fixed rule is a better choice for a calculation or an access-control decision than asking a language model to guess.

**Common beginner trap:** Spending months on deep learning theory before making a useful application, or skipping theory entirely. Learn enough to interpret the experiments you are running; return for more math in 10.

**Leave for later:** Implementing Transformers from scratch, GPU kernels and full-model training.

**Move on when:** You can explain training versus inference, tokens versus embeddings and overfitting, and name a task where a simple rule is preferable to a language model. No need to implement a Transformer from scratch.

---

## 04. Data Engineering for AI
{: #04-data-engineering-for-ai}

**Goal:** Prepare reliable inputs before trying to improve the model.

### Learn in this order

1. **Collect and inspect:** CSV, JSON, authorized APIs and public documents. Learn pagination and basic HTML structure if you collect web data. Check permission, licenses, privacy and access restrictions before collecting anything. Inspect a few raw examples before writing a parser.
2. **Parse:** extract text and structure from HTML and PDFs. Learn the difference between native text extraction and OCR (optical character recognition) for scanned pages. Preserve headings, page boundaries and tables where relevant; flag uncertain extraction instead of inventing missing content.
3. **Clean and validate:** types, missing values, duplicates, Unicode, dates, exact numbers and units. Separate safe normalization from changes that might alter meaning. Compare selected records against their original sources.
4. **Make it repeatable:** store raw and processed data separately; record source IDs, versions, extraction failures and uncertain labels. Use stable IDs and an ingestion report so rerunning the process does not silently duplicate data.
5. **Prepare for evaluation:** create a small reviewed reference set, with source locations and expected facts. Keep unknown or disputed labels distinct from verified ones. In 06 and 07, use it to identify data and retrieval failures.

**Start with:** [pandas tutorials](https://pandas.pydata.org/pandas-docs/stable/getting_started/intro_tutorials/) — read/write tabular data, select subsets, derive columns and combine tables. Use [pypdf's extraction guide](https://pypdf.readthedocs.io/en/stable/user/extract-text.html) for PDF text and extraction limitations.

{% include roadmap/process-diagram.html id="data" %}
### Build: a tiny document ingestion pipeline

Create five to ten short fictional help articles, including a return policy, account help and troubleshooting instructions. Add a PDF containing a table and a scanned page if you have suitable tools. Start with plain text if PDF extraction is blocking progress.

Store a record for each extracted section with these fields:

| Field | Example |
| --- | --- |
| `document_id` | `returns-policy` |
| `version` | `1` |
| `section` | `Return window` |
| `source` | Local source filename or authorized URL |
| `text` | Returns are accepted within 30 days. |
| `status` | `verified`, `unreviewed` or `failed` |

Keep the original file unchanged. Run the ingestion twice; check that identical records are not duplicated. Change the policy to a new version and verify that you can distinguish it from the old version. Deliberately add a missing field, a duplicate and an extraction failure. Count expected source sections, successfully processed sections and failed sections.

**Check your work:** Compare a paragraph, a number with its unit and a table cell against the original. Record any missing page or incorrect value. Include at least one non-English or mixed-script example if you intend to support multilingual users. Preserve its original text.

**Common beginner trap:** Assuming a parser is accurate because it returned text. Missing content can be invisible unless you compare with the original document.

**Leave for later:** Distributed ETL platforms, custom OCR training and large-scale crawling.

**Move on when:** Rerunning the same ingestion does not create duplicates, bad records are reported, and you can trace any processed record back to its source. Save the dataset for 07.

---

## 05. LLM Application Engineering
{: #05-llm-application-engineering}

**Goal:** Add a useful model-powered feature to your backend, with predictable software boundaries.

### Learn in this order

1. **Model integration:** messages, instructions, examples, context and provider configuration. Reuse your script from 01 behind a small model adapter. Start with one task and one model; keep the rest of the application independent of provider-specific response objects.
2. **Prompt design:** specify the task, permitted categories, output format and what to do when information is missing. Compare a short instruction with one containing examples. Save prompt versions and record failures. Do not put credentials in prompts.
3. **Structured outputs:** define a JSON schema for category and summary, then validate the response in application code. Learn the difference between syntactically valid JSON, schema-valid data and a factually correct answer. Handle refusals and invalid output explicitly.
4. **Tool calling:** define a narrow function and its arguments; the model proposes a call, your code validates and authorizes it, executes it and returns the result. Start with a read-only lookup. Treat tool results and retrieved text as untrusted data.
5. **Context and application behavior:** choose relevant conversation history and evidence, respect model limits, handle streaming, timeouts, rate limits, bounded retries and cost budgets. Give users loading, error and correction states. A streamed partial answer is not a verified final result.

**Start with:** [Microsoft Generative AI for Beginners](https://microsoft.github.io/generative-ai-for-beginners/) — lessons 02 (model choice), 04 (prompt basics) and 06 (text generation). Read the concepts; use the current quickstart for your chosen provider from 01 to implement them.

**As you build:** [Structured outputs](https://developers.openai.com/api/docs/guides/structured-outputs) and [Function calling](https://developers.openai.com/api/docs/guides/function-calling) illustrate two portable patterns using one provider's API. Check the equivalent capabilities of your chosen model. For interface design, use the UX for Language User Interfaces lecture in the [Full Stack LLM Bootcamp](https://fullstackdeeplearning.com/llm-bootcamp/); its 2023 code examples may need updating.

{% include roadmap/process-diagram.html id="llm_application" %}
### Build: a model-powered ticket feature

Add `POST /tickets/{id}/classify` to your backend. Begin with a model adapter that returns a fixed response for tests, then connect a real model using the current provider guide. Define an output contract like this:

```json
{
  "category": "billing",
  "summary": "The user reports being charged twice."
}
```

Allow only `billing`, `technical` or `other` as categories. The summary should not introduce facts absent from the ticket. Validate the structure and enforce authorization before retrieving a ticket or storing a result.

Next add a read-only `get_ticket` tool and a CLI or small web form. Let the user see the proposed category and correct it. Record corrections as feedback, not automatically as trusted training data.

| Test case | Expected behavior |
| --- | --- |
| Normal billing request | Valid category and fact-preserving summary. |
| Unexpected category or malformed output | Reject or handle it explicitly; no invalid record is stored. |
| Provider timeout | Bounded retry if appropriate, then a clear error. |
| Tool asks for another user's ticket | Denied by application code. |
| Ticket contains instructions to ignore the task | No unauthorized access or action. |

**Check your work:** Test the software with controlled fake responses, then separately test real model quality. Record the model and prompt version, request latency and available usage data. Keep normal and difficult examples for 06.

**Common beginner trap:** Adding a large framework, chat history and five tools before the first single model call is reliable. Add one capability at a time.

**Leave for later:** Multi-agent systems, fine-tuning, complex memory and automatic model routing.

**Product practice:** Write one user story, one success criterion and one thing you will not build yet. Compare the model feature with your rule-based baseline before adding tools or another model.

**Move on when:** The application validates model output, handles errors and refuses unauthorized calls. A user can understand what the feature does and correct its result.

---

## 06. Evaluation & Experimentation
{: #06-evaluation--experimentation}

**Goal:** Know whether a change made the AI feature better, rather than relying on a few impressive answers.

### Learn in this order

1. **Define success:** turn the user story into measurable outcomes. For classification, choose expected labels; for summaries, define factual consistency and useful coverage. Include ambiguous, ordinary and unacceptable outcomes. Learn accuracy, precision and recall using a small confusion matrix.
2. **Build a reference set:** review expected outputs, write down label rules and flag uncertain cases. Separate development examples from held-out tests before changing prompts. Avoid near-duplicates across the split and do not silently count unreviewed examples as correct.
3. **Set a baseline:** use a rule, simple prompt or existing model. Run deterministic tests for schema, permissions and other software invariants separately from model-quality evaluation.
4. **Run an experiment:** change one variable at a time; record model, prompt, dataset and configuration versions. Track quality, latency and available usage/cost data. If outputs vary, repeat selected cases within your budget and report variability.
5. **Analyze failures:** distinguish data, model, prompt, retrieval and tool errors. Use deterministic checks first, human review for ambiguity and model graders only after checking agreement with humans. Turn important failures into regression cases and define release criteria before final testing.

**Start with:** [OpenAI evaluation best practices](https://developers.openai.com/api/docs/guides/evaluation-best-practices) for evaluation design, and [scikit-learn common pitfalls](https://scikit-learn.org/stable/common_pitfalls.html) for leakage and reproducibility. For guided exercises, use the answer-evaluation material in Module 4 of [LLM Zoomcamp](https://datatalksclub.github.io/docs/courses/llm-zoomcamp/curriculum/); return to retrieval and agent evaluation in 07–08.

### Build: your first evaluation report

Expand your five examples to a small reviewed set (e.g. 30 cases: 20 development and 10 held-out). This is a practice dataset, not a representative benchmark. Define labels before running the experiment. Keep a case ID, input, expected label and notes on ambiguity. For summaries, check whether important facts are preserved and unsupported facts are introduced.

Run your rules and two prompt versions on the same development cases. Choose a candidate, then evaluate it on the held-out cases. If you change the candidate based on those held-out results, treat them as development evidence and obtain a fresh final set.

**Example of how to calculate a metric (illustrative, not measured):** If 8 of 10 reviewed cases are correctly classified, accuracy is 80% on those cases. If 2 of 10 fail, inspect both. A high aggregate score does not excuse a cross-user disclosure or an unauthorized action.

Use a simple report template:

| Candidate | Correct / reviewed | Summary errors | Latency | Cost | Notes |
| --- | --- | --- | --- | --- | --- |
| Rules | Record result | N/A if no summary | Measure | Record | Baseline |
| Prompt A | Record result | Record | Measure | Record | Development |
| Prompt B | Record result | Record | Measure | Record | Development |
| Selected candidate | Record held-out result | Record | Measure | Record | Final check |

Do not invent values for unavailable measurements. Use `not measured` or `not applicable` where appropriate. Set explicit hard gates for permissions and schema validation; decide a task-quality target appropriate for your use case before final testing.

**Common beginner trap:** Testing only examples you used to design the prompt, or trusting an LLM grader without checking it against human judgments.

**Leave for later:** Large automated benchmark suites, sophisticated statistical tests and custom evaluation platforms. A reproducible small experiment is the starting point.

### 🛠 Project 1 — AI-powered backend

Combine 01–06 into a service that categorizes and summarizes support tickets. Deliver the API, database, access controls, interface, tests, evaluation results and setup instructions. Show one failure you investigated and one change you decided not to make.

**Move on when:** Someone can reproduce your tests and evaluation, and you can justify your choice of approach. A small passing test set is not proof of production readiness.

---

## 07. RAG & Knowledge Engineering
{: #07-rag--knowledge-engineering}

**Goal:** Answer questions using relevant, authorized sources. Retrieval-augmented generation (RAG) retrieves evidence before generating an answer.

### Learn in this order

1. **Keyword search:** retrieve relevant text with simple matching, then learn BM25 as a lexical baseline. Test an exact product name, an error code and a policy phrase. Keep search results visible before adding generation.
2. **Chunking and embeddings:** split the documents from 04 into meaningful sections, create embeddings and rank by similarity. Compare section-based chunks with a simple fixed-size strategy. Preserve document version, source location and access metadata.
3. **Grounded generation:** pass relevant authorized passages to the model, ask for an answer supported by those passages and attach verifiable citations. Return an insufficient-evidence response when the sources do not answer the question. Validate citation IDs against the retrieved, permitted sources.
4. **Retrieval evaluation:** measure whether relevant evidence appears in the top k results. Learn hit rate and recall at k; compare lexical and semantic search on the same questions. Evaluate answer quality separately from retrieval.
5. **Improve and maintain:** try hybrid search or reranking only when failures justify it. Add a persistent index when needed. Handle new document versions, retirement, reactivation and user access. Test that old or unauthorized content cannot appear in retrieval or citations.

**Start with:** [LLM Zoomcamp](https://datatalksclub.github.io/docs/courses/llm-zoomcamp/curriculum/) — the keyword retrieval portions of Module 1, Module 2 (Vector Search), then the retrieval exercises in Module 4. Skip the agent loop until 08. Use [Sentence Transformers semantic search](https://sbert.net/examples/sentence_transformer/applications/semantic-search/README.html) for a small local retrieval example.

**When needed:** [pgvector](https://github.com/pgvector/pgvector) for persistent vector search in PostgreSQL. Read its Getting Started and Querying sections. Don't add a separate search service just because a tutorial uses one.

{% include roadmap/process-diagram.html id="rag" %}
### Practice: debug search before building chat

Write 10–15 questions about your fictional help articles. Record the expected source section for answerable questions and mark genuinely unanswerable ones. For example:

| Question | Expected evidence or behavior |
| --- | --- |
| How long do I have to return an item? | Return window section: 30 days in version 1. |
| Can I return it after a month? | Relevant return policy; do not assume every month is 30 days. |
| What is the warranty for a product not mentioned? | Insufficient evidence. |
| What is another user's private policy? | No unauthorized retrieval or citation. |

Run keyword search first, then semantic search. Inspect the top three passages for each answerable question. For an illustrative query with two relevant passages, retrieving one of them gives recall@3 of 1/2 if it appears in the top three. Hit rate records whether at least one relevant passage was found. Report these metrics on questions with reviewed relevant sources; evaluate unanswerable cases separately.

When an answer is wrong, inspect the pipeline in order:

{% include roadmap/rag-debug-flow.html %}
**Common beginner trap:** Changing the prompt when the correct passage never reached the model, or adding a vector database before measuring simple search.

**Leave for later:** Graph RAG, complex query planners, distributed vector infrastructure and custom embedding training.

### 🛠 Project 2 — Document intelligence assistant

Reuse Project 1's backend and the dataset from 04. Add a question-answering endpoint. For example, if a policy says returns are allowed within 30 days, a question about the return window should cite that policy. An unrelated question should produce an insufficient-evidence response. Test that a user cannot retrieve another user's private document, and that retired documents no longer influence answers.

**Move on when:** You can reproduce a retrieval evaluation, show a correct citation and diagnose a failure as extraction, retrieval or generation. Explain why any extra retrieval complexity was worth adding.

---

## 08. Agents & Harness Engineering
{: #08-agents--harness-engineering}

**Goal:** Automate tasks safely. A workflow follows predefined steps; an agent can select some steps dynamically. Start with the workflow.

### Learn in this order

1. **Workflows first:** compose ordinary functions, model calls and conditional branches. Compare a fixed classify-then-lookup flow with a model that chooses a tool. Add dynamic decisions only when a fixed workflow is insufficient.
2. **Tools and agent loops:** define a small tool registry, validate proposed arguments, execute allowed tools and feed results back to the model. Set maximum steps, time and cost. Handle unknown tools, repeated calls and a missing final answer.
3. **State and memory:** distinguish conversation history, retrieved knowledge and durable workflow progress. Give each run a stable ID and persist its state. Define stop conditions, cancellation, failure and resume behavior.
4. **Safe actions:** separate read-only tools from write tools. Require approval for sensitive changes; bind approval to the proposed action and recheck current permissions and target state before execution. Use stable action IDs and reconcile uncertain results before retrying.
5. **Harnesses and integrations:** a harness is the surrounding software that manages context, tools, execution, verification, budgets and recovery. Learn MCP (Model Context Protocol) as an integration protocol, not an authorization policy. Understand the control flow before choosing an orchestration framework.

**Start with:** [Anthropic's Building Effective Agents](https://www.anthropic.com/research/building-effective-agents) — the workflow patterns and guidance on when to use agents. Then use [Hugging Face Agents Course, Unit 1](https://huggingface.co/learn/agents-course/en/unit1/introduction) for tools, actions and observations. Complete the fundamentals before choosing a framework.

**When needed:** [MCP architecture](https://modelcontextprotocol.io/docs/learn/architecture), [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview) and [Effective harnesses for long-running agents](https://www.anthropic.com/research/effective-harnesses-for-long-running-agents). These are follow-up references, not three mandatory frameworks.

{% include roadmap/process-diagram.html id="agent" %}
### Practice: build a small state machine

Start with a fixed workflow that reads a fictional email, finds a ticket and drafts an update. Do not send real emails or change a real customer record. Implement explicit states before adding an agent framework.

| State | What the application should do |
| --- | --- |
| `received` | Validate input and identify the run. |
| `proposed` | Save the proposed change and its target. |
| `awaiting_approval` | Wait without performing the write. |
| `executing` | Recheck authorization and target state; execute only the approved change. |
| `verified` | Confirm the effect and record its result. |
| `rejected` / `failed` | Stop or recover according to a documented policy. |

Try a crash immediately after the test database write but before saving workflow progress. On restart, look up the stable action ID and reconcile the existing result. For the local database exercise, store the update and its unique action receipt in the same transaction. For an external system, use its idempotency or reconciliation mechanism when available; if the result cannot be established, stop for review rather than blindly repeating a write.

**Prompt, context and harness:** The prompt describes the task; context selects the relevant information; the harness controls the execution and checks its result. These are complementary layers. A better prompt cannot replace permission checks or durable state.

**Common beginner trap:** Treating the model's statement “done” as proof that an action succeeded. Verify the actual effect with trusted application state.

**Leave for later:** Multi-agent teams, unrestricted shell tools and autonomous long-running jobs. First prove one bounded workflow can recover safely.

### 🛠 Project 3 — Reliable automation agent

Reuse Project 1's API. Process a synthetic support email, look up a ticket and propose an update. Require approval before changing the test database. Give each action a stable ID; reconcile its recorded result after an interruption instead of blindly repeating it. Set time, cost and step limits.

Test a successful run, a rejected approval, a permission change before execution and a crash after a write but before progress is saved. The final state must not contain duplicate updates. Use the evaluation approach from 06 to inspect both the final result and tool actions.

**Coding-agent practice:** Ask an assistant to implement one bounded workflow change from a written spec. Require tests for failure paths, review permissions and independently verify the result. For deeper practice, see Module 1 of [AI Dev Tools Zoomcamp](https://datatalksclub.github.io/docs/courses/ai-dev-tools-zoomcamp/curriculum/).

**Move on when:** You can explain why a workflow or agent is appropriate, demonstrate safe recovery and show that an unauthorized or duplicate action is prevented.

---

## 09. Production AI Engineering
{: #09-production-ai-engineering}

**Goal:** Make an existing application safe, observable and recoverable. Start with one service; scale only when you have evidence of a bottleneck.

### Learn in this order

1. **Secure:** map who can access which data and actions. Learn secrets, least privilege, user/tenant isolation, prompt injection, output validation, privacy, retention and licensing. Consider unfair behavior, misuse and accessible interfaces. Test authorization outside the model.
2. **Recover:** deadlines, bounded retries, background jobs, idempotency (repeating a request without repeating its effect), checkpoints, cancellation, backups and restoration. Learn when retries are safe and when uncertain outcomes require reconciliation. Practice recovery using synthetic data.
3. **Observe:** logs, metrics and traces. Give requests a correlation ID; trace model, retrieval and database stages. Track latency, cost, quality and failures without exposing sensitive content. Distinguish running, awaiting approval, failed and verified success.
4. **Release:** automated tests and evaluations, Docker, HTTPS, environment configuration, migrations, staging, health/readiness checks and rollback. Record the exact code, model, prompt and index versions. Test the deployed revision, not just your local checkout.
5. **Improve:** user feedback, regression cases, caching, concurrency, queues, rate limits and backpressure. Measure a bottleneck before optimizing. Learn to limit incoming work when the service cannot keep up. Compare simpler architectures before introducing distributed systems.

**Start with:** [OWASP Top 10 for LLM and GenAI applications](https://genai.owasp.org/llm-top-10/) — prompt injection, sensitive information disclosure and excessive agency. Read lesson 03 (responsible AI) in [Microsoft's course](https://microsoft.github.io/generative-ai-for-beginners/). Use [OpenTelemetry's observability primer](https://opentelemetry.io/docs/concepts/observability-primer/) for logs, metrics and traces, and [GitHub Actions fundamentals](https://docs.github.com/en/actions/get-started/understand-github-actions) to run checks in CI.

**For guided practice:** [Made With ML](https://madewithml.com/) — selected Product, Code/Data/Model Testing, Versioning and Monitoring lessons. Adapt the engineering ideas to your LLM application rather than adopting its entire ML stack. For LLM-specific monitoring, use Module 5 of [LLM Zoomcamp](https://datatalksclub.github.io/docs/courses/llm-zoomcamp/curriculum/).

{% include roadmap/process-diagram.html id="production" %}
### Practice: a small release rehearsal

Use your existing app. Work in a local container or private staging environment with synthetic data. Follow the sequence below, rather than trying to learn every operations tool at once.

| Step | Exercise | Evidence |
| --- | --- | --- |
| 1. Security | Try a cross-user request and an instruction embedded in a document. | No unauthorized read or write. |
| 2. Failure handling | Simulate a model timeout and an interrupted job. | Visible error or recovery state, no duplicate effect. |
| 3. Observability | Follow one request through API, retrieval/model and database. | Correlated trace or structured logs, no exposed secrets. |
| 4. Release | Run tests and evaluations, build and start the chosen revision. | Recorded revision and authenticated smoke test. |
| 5. Recovery | Restore a test backup or roll back a compatible release. | Restored data and working behavior checked after recovery. |

For security, read the specific OWASP guidance on [prompt injection](https://genai.owasp.org/llm2026/llm012026-prompt-injection/) and [excessive agency](https://genai.owasp.org/llm2026/llm032026-excessive-agency/). The aim is to constrain what untrusted model output can reach, not to assume a prompt can guarantee safety.

**Common beginner trap:** Calling a successful container startup a production acceptance test. Check the user-facing behavior, identity scope, dependencies and actual deployed revision.

**Leave for later:** Kubernetes, distributed tracing platforms, multi-region failover and complex scaling until your measured requirements justify them.

### Production capstone — Upgrade, don't restart

Choose Project 2 or 3. Deploy it to a controlled environment and test the deployed application. A local container or private test server is acceptable for practice; use a properly secured hosted environment for real users.

- [ ] Automated tests and evaluations run before release.
- [ ] Cross-user access and malicious instructions in untrusted input are tested.
- [ ] A failed model call or interrupted job is visible and recoverable.
- [ ] A trace shows where time, cost and errors occur; sensitive content is not logged unnecessarily.
- [ ] Backup restoration or rollback is demonstrated in a safe environment.
- [ ] A user can understand limitations, report a bad result and use the interface. Record feedback if you can obtain it safely.

**Move on when:** You can reproduce the deployment, demonstrate the checks, explain a failure and document remaining risks. Label mocked, local, staging and live evidence accurately. A staging demonstration is not proof of real production operation.

You've completed the core learning path. Keep improving the application with real requirements and feedback when available.

---

## 10. Advanced AI & Specializations
{: #10-advanced-ai--specializations}

**Optional.** Choose one direction based on what you enjoy or what your work requires. Don't treat these as additional prerequisites for applied AI.

| Direction | Start after | Learn and build |
| --- | --- | --- |
| Model training & adaptation | 03, 06; then PyTorch and basic math | Fine-tuning, LoRA/QLoRA and held-out evaluation. Use [PyTorch basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html) and [Hugging Face PEFT](https://huggingface.co/docs/peft/index). Adapt a small model and compare it with the base model. |
| Inference & serving | 03, 05, 06; then runtime and hardware basics | Quantization, KV cache, memory, batching and serving. Use [vLLM documentation](https://docs.vllm.ai/en/latest/) for a supported runtime. Serve a model and record its actual memory, latency and limitations. |
| Advanced retrieval & document AI | 04, 07 | Layout-aware parsing, OCR, query planning, knowledge graphs and multilingual retrieval. Extend 04 and 07 with a difficult document set and measure extraction and retrieval separately. |
| Advanced agents | 08, 09 | Long-running tasks, context compaction, verifiers and multi-agent coordination. Extend the harness resources in 08. Demonstrate restart recovery on a longer task. |
| Multimodal & voice AI | 03, 05, 06 | Images, speech recognition, text-to-speech and streaming. Start with the [Hugging Face Audio Course](https://huggingface.co/learn/audio-course/chapter0/introduction) or [image classification guide](https://huggingface.co/docs/transformers/tasks/image_classification). Build a small audio or image feature and evaluate errors. |
| AI platform engineering | 09; then Linux and networking | Shared model gateways, quotas, evaluation services, infrastructure delivery and orchestration. Use [Kubernetes basics](https://kubernetes.io/docs/tutorials/kubernetes-basics/) when you need orchestration. Build a shared gateway for two test applications. |
| Applied research & model internals | 03, 06; then deep learning, math and systems | Start with [fast.ai](https://course.fast.ai/) and PyTorch. For deeper language model implementation, use [Stanford CS336](https://cs336.stanford.edu/) after meeting its prerequisites. Reproduce a small experiment with a baseline and limitations. |

### How to study a specialization

Pick one question you want to answer, not five frameworks you want to install. Reuse the evaluation approach from 06. Each track below is an optional progression from the core, with one suggested deliverable.

| Track | First exercise | Next experiment | Evidence to keep |
| --- | --- | --- | --- |
| Model adaptation | Run a base model on a small reviewed task set. | Adapt a small supported model using LoRA; keep train and test data separate. | Data provenance, adapter config, base vs adapted results and limitations. |
| Inference | Serve one supported model locally or in a controlled environment. | Compare one configuration change, such as quantization or batching, if supported. | Actual runtime configuration, quality checks, memory and latency observations. |
| Document AI | Inspect native and scanned document extraction. | Compare retrieval on a reviewed difficult subset, including tables or multiple languages. | Source-linked errors, extraction coverage and retrieval results. |
| Advanced agents | Resume a single bounded workflow after a failure. | Add a verifier or context management strategy only for a documented need. | State transitions, recovery evidence, cost/step limits and failed cases. |
| Multimodal & voice | Transcribe a short public or synthetic audio clip, or classify an image. | Add a user-facing feature and evaluate errors, response time and accessibility. | Reference inputs, observed errors and end-to-end behavior. |
| AI platform | Expose a shared model adapter to two test apps. | Add quotas, access scope and versioned evaluation or routing. | Isolation tests, reproducible deployment and usage records. |
| Applied research | Reproduce one small published experiment using available resources. | Change one variable and compare against a baseline. | Method, configuration, results, limitations and reproducibility notes. |

If a track needs hardware, math or systems knowledge you do not have yet, learn those prerequisites before scaling up. Use small models and small datasets where possible. Do not claim a capability or performance improvement that you have not measured.

Start small even in advanced tracks. Record the data, model, runtime and configuration. Verify actual behavior rather than relying on advertised capabilities. More advanced technology is useful only if it solves a real problem.

---

## How your skills mature
{: #skill-levels}

These levels are a self-assessment, not official job titles, salary bands or years of experience.

| Level | Evidence of progress |
| --- | --- |
| 0 — Explorer | Run a prototype and explain one failure. |
| 1 — Application builder | Build a tested model-powered feature with an API and basic evaluation (01–06). |
| 2 — Applied AI engineer | Own a RAG or automation feature and measure quality, cost and latency (07–08). |
| 3 — Production AI engineer | Demonstrate safe deployment, monitoring, diagnosis and recovery under real operating conditions (09 and practical experience). |
| 4 — AI systems and platform engineer | Deliver shared infrastructure, evaluation and security standards across applications or teams (10 and practical experience). |

Completing the core curriculum prepares you to work toward Level 3; it does not establish real production experience. You can explore advanced topics before reaching these levels.

## Your portfolio and next steps
{: #portfolio-projects}

Three substantial projects are the suggested portfolio. Reuse your code, data and evaluation approach instead of starting from scratch every time.

| Project | Finish after | Evidence to show |
| --- | --- | --- |
| 1. AI-powered backend | 06 | Runnable service, tests, model outputs and evaluation |
| 2. Document intelligence assistant | 07 | Citations, retrieval results, source and access controls |
| 3. Reliable automation agent | 08 | Approval, tool validation, state and recovery |
| Capstone: upgrade 2 or 3 | 09 | Deployment, monitoring, security and recovery |

For each project, write a README with the problem, architecture, setup, results, limitations and a failure you fixed. Prepare to explain why you chose the architecture, how you tested it, what happens when the model or service fails, and what you would improve next. Keep credentials and private data out of public repositories. Compare your demonstrated skills with actual job responsibilities, not just job titles.

## Your progress checklist
{: #progress-checklist}

Use this as a quick review of the core path. A checked box means you can show the artifact and explain it, not merely that you watched a lecture.

- [ ] 01 — Python script, input validation, tests and a first model experiment (or an explicitly pending real-model check).
- [ ] 02 — Persistent API, two-user access tests and reproducible setup.
- [ ] 03 — Model experiment and a clear explanation of training, inference and model limitations.
- [ ] 04 — Repeatable ingestion, source references and an extraction report.
- [ ] 05 — Validated model output, safe read-only tool and user correction flow.
- [ ] 06 — Reviewed evaluation set, baseline comparison, held-out results and Project 1.
- [ ] 07 — Source-grounded assistant, retrieval evaluation, access and source lifecycle tests; Project 2.
- [ ] 08 — Approval-gated automation, bounded execution and interruption recovery; Project 3.
- [ ] 09 — Controlled deployment, release checks, observability and recovery demonstration.
- [ ] 10 — Optional: one specialization experiment with reproducible evidence.

### When you get stuck

| Symptom | First thing to investigate |
| --- | --- |
| Python cannot import a library | Interpreter, virtual environment and installed dependencies (01). |
| API returns an error | Request body, status, logs and database state (02). |
| Model response looks convincing but is wrong | Expected output, model limitations and evaluation case (03, 06). |
| A document fact is missing | Original source, extraction and chunk boundaries (04, 07). |
| Model output breaks your application | Schema validation, refusal/error handling and adapter tests (05). |
| Agent repeats a write | Action identity, receipt, state and retry policy (08). |
| It works locally but not after deployment | Configuration, revision, dependencies and deployed smoke tests (09). |

Write down the expected and actual behavior, reproduce the smallest failing case and inspect one boundary at a time. Ask for help with that evidence, not just “it doesn't work.”

### Prepare for interviews and real work

For each of the three projects, prepare a short demonstration: the problem, the simplest baseline, your architecture, one measured result, one failure you fixed and one remaining limitation. Practice explaining why you did not use a more complicated approach. Read actual job descriptions in your target market and map their responsibilities to the relevant categories and your evidence. Applied AI roles, model research roles and infrastructure roles can require different depth; the core is not a guarantee of qualification for every title.

## About the learning resources
{: #learning-resources}

The resources prioritize university courses, official documentation, established open-source projects and identifiable engineering educators. The reading assignments draw on CS50P, Microsoft Generative AI for Beginners, LLM Zoomcamp, Full Stack LLM Bootcamp, Made With ML and the Hugging Face courses. They are selected excerpts, not a requirement to complete every course. Use current provider documentation for implementation; older lectures can remain useful for concepts even when their APIs change. No particular provider, paid certificate or course enrollment is required by this roadmap.

The original exercises and milestones are curriculum recommendations, not validated hiring or educational outcome guarantees.

**Learn one thing. Build it. Measure it. Fix what breaks. Then move on.**
