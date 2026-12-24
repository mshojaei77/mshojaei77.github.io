# V3.1 authoring tracker

Generated view of the existing curriculum and chapter specifications. Edit the source metadata for status, prerequisites and remaining work. Regenerate with `python scripts/book/book_tracker.py --write`.

Batch 1 completes the foundational drafts. Batch 2 completes foundational coverage. Batch 3 completes retrieval engineering. Other unpublished chapters remain planned. Chapters 22 and 23 have been published.

| Chapter | English | Persian | Handoff | Reusable material | Remaining work | Priority | Prerequisites |
|---|---|---|---|---|---|---|---|
| Introduction | published | published | â€” | [Source](../../book/intro.md) | â€” | Published | â€” |
| 1 Â· Introduction to LLMs through Experimentation | published | planned | â€” | [Source](../../book/chapters/01-introduction-to-llms.md) | Persian translation pending | Published | 0 |
| 2 Â· Machine Learning Foundations for LLM Engineers | planned | planned | [Package](writer-handoffs/chapter-02.md) | â€” | Author and review against specification | Batch 2 | 1 |
| 3 Â· LLM Architecture and Internals | planned | planned | [Package](writer-handoffs/chapter-03.md) | [Source](../../docs/book/migrations/chapter-03.md) | QKV tensor shapes, RoPE, GQA/MQA and hybrid architectures | Batch 1 | 2 |
| 4 Â· Tokenization and Text Generation | published | planned | â€” | [Source](../../book/chapters/04-tokenization-generation.md) | Persian translation pending | Published | 3 |
| 5 Â· LLM Evaluation and Benchmarking | planned | planned | [Package](writer-handoffs/chapter-05.md) | [Source](../../docs/book/migrations/chapter-05.md) | Ground truth, judge calibration, uncertainty and contamination | Batch 1 | 4 |
| 6 Â· Error Analysis and Evidence-Driven Improvement | planned | planned | [Package](writer-handoffs/chapter-06.md) | [Source](../../docs/book/migrations/chapter-06.md) | Trace sampling, failure slices and controlled interventions | Batch 1 | 5 |
| 7 Â· Model Selection and Capability Engineering | published | planned | â€” | [Source](../../book/chapters/07-model-selection.md) | Persian translation pending | Published | 6 |
| 8 Â· Prompt Engineering and Structured Generation | published | planned | â€” | [Source](../../book/chapters/08-prompt-engineering.md) | Persian translation pending | Published | 7 |
| 9 Â· Context Engineering | planned | planned | [Package](writer-handoffs/chapter-09.md) | [Source](../../docs/book/migrations/chapter-09.md) | Context budgets, isolation, compression, caching and freshness | Batch 1 | 8 |
| 10 Â· Reasoning Models and Test-Time Compute | planned | planned | [Package](writer-handoffs/chapter-10.md) | â€” | Author and review against specification | Batch 2 | 9 |
| 11 Â· Document Parsing and Knowledge Engineering | planned | planned | [Package](writer-handoffs/chapter-11.md) | â€” | Author and review against specification | Batch 3 | 10 |
| 12 Â· Embeddings and Semantic Search | published | planned | â€” | [Source](../../book/chapters/12-embeddings-search.md) | Persian translation pending | Published | 11 |
| 13 Â· Retrieval-Augmented Generation | published | planned | â€” | [Source](../../book/chapters/13-rag.md) | Persian translation pending | Published | 12 |
| 14 Â· Advanced Retrieval and RAG Optimization | planned | planned | [Package](writer-handoffs/chapter-14.md) | â€” | Author and review against specification | Batch 3 | 13 |
| 15 Â· RAG Evaluation and Failure Analysis | planned | planned | [Package](writer-handoffs/chapter-15.md) | â€” | Author and review against specification | Batch 3 | 14 |
| 16 Â· LLM Tool Use, Function Calling and MCP | planned | planned | [Package](writer-handoffs/chapter-16.md) | â€” | Author and review against specification | Planned | 15 |
| 17 Â· Agent Architectures and Control Loops | planned | planned | [Package](writer-handoffs/chapter-17.md) | â€” | Author and review against specification | Planned | 16 |
| 18 Â· Agent State and Durable Execution | planned | planned | [Package](writer-handoffs/chapter-18.md) | â€” | Author and review against specification | Planned | 17 |
| 19 Â· Agent Memory and Long-Horizon Context | planned | planned | [Package](writer-handoffs/chapter-19.md) | â€” | Author and review against specification | Planned | 18 |
| 20 Â· Agentic RAG and Adaptive Knowledge Retrieval | planned | planned | [Package](writer-handoffs/chapter-20.md) | â€” | Author and review against specification | Planned | 19 |
| 21 Â· Multi-Agent Systems and Agent Evaluation | planned | planned | [Package](writer-handoffs/chapter-21.md) | â€” | Author and review against specification | Planned | 20 |
| 22 Â· LLM Inference Fundamentals and Optimization | published | planned | â€” | [Source](../../book/chapters/22-inference-fundamentals.md) | Persian translation pending | Published | 21 |
| 23 Â· High-Performance LLM Serving | published | planned | â€” | [Source](../../book/chapters/23-llm-serving.md) | Persian translation pending | Published | 22 |
| 24 Â· LLM Training and Data Engineering | planned | planned | [Package](writer-handoffs/chapter-24.md) | â€” | Author and review against specification | Planned | 23 |
| 25 Â· Supervised Fine-Tuning and Parameter-Efficient Adaptation | planned | planned | [Package](writer-handoffs/chapter-25.md) | â€” | Author and review against specification | Planned | 24 |
| 26 Â· Preference Alignment and Reinforcement Learning | planned | planned | [Package](writer-handoffs/chapter-26.md) | â€” | Author and review against specification | Planned | 25 |
| 27 Â· Model Distillation and Capability Enhancement | planned | planned | [Package](writer-handoffs/chapter-27.md) | â€” | Author and review against specification | Planned | 26 |
| 28 Â· Vision-Language Models and Multimodal Reasoning | planned | planned | [Package](writer-handoffs/chapter-28.md) | â€” | Author and review against specification | Planned | 27 |
| 29 Â· Audio-Language Models and Real-Time Voice Intelligence | planned | planned | [Package](writer-handoffs/chapter-29.md) | â€” | Author and review against specification | Planned | 28 |
| 30 Â· LLM Observability and Continuous Quality Engineering | planned | planned | [Package](writer-handoffs/chapter-30.md) | â€” | Author and review against specification | Planned | 29 |
| 31 Â· LLM Security, Safety and Behavioral Control | planned | planned | [Package](writer-handoffs/chapter-31.md) | â€” | Author and review against specification | Planned | 30 |
| 32 Â· LLM System Design and Engineering Judgment | planned | planned | [Package](writer-handoffs/chapter-32.md) | â€” | Author and review against specification | Planned | 31 |
