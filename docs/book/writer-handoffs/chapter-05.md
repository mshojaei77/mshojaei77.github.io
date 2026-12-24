# Chapter 5 — LLM Evaluation and Benchmarking

Writer-agent assignment · English · Unpublished

Chapter identity: `llm-evaluation` · Part 2 · Difficulty: Foundations

## Assignment

Complete the chapter against the approved scope. Reuse the material below where technically sound. Keep measured results distinct from proposed experiments. Do not mark the chapter published until the acceptance criteria are met.

## Central engineering question

How can an engineer explain and measure llm evaluation and benchmarking?

## Prerequisites

Chapter identities: 4. Review their published material or record unavailable prerequisites. Define terms before using them.

## Learning objectives

- Explain datasets
- Explain ground truth
- Explain metrics
- Explain human evaluation
- Explain LLM judges
- Explain calibration
- Explain pairwise comparison
- Explain uncertainty
- Explain contamination
- Explain reproducibility

## Mandatory coverage

- datasets
- ground truth
- metrics
- human evaluation
- LLM judges
- calibration
- pairwise comparison
- uncertainty
- contamination
- reproducibility

## Mathematical requirements

- Estimate paired score uncertainty
- State assumptions, units and limitations where applicable

## Misconceptions

- A leaderboard score need not transfer to a workload

## Failure modes

- Judge position bias

## Out of scope

- Failure intervention methodology belongs to 6

## Experiment and laboratory

- **baseline**
  Fixed task set and default configuration
- **independent variables**
  - Compare calibrated judges with human labels
- **controlled variables**
  - task set
  - model revision
  - evaluation protocol
- **metrics**
  - agreement and uncertainty
- **expected learning outcomes**
  - Explain changes in agreement and uncertainty with limitations

Laboratory 2. Record actual environment, inputs, outputs and limitations.

## Research questions and sources

- **questions**
  - Which primary evidence supports the assumptions behind llm evaluation and benchmarking?
- **primary sources**
  - None recorded in the approved specification.
- **claims requiring verification**
  - A leaderboard score need not transfer to a workload
  - Check version-specific behavior against primary documentation

Further reading
- None recorded in the approved specification.

## Chapter boundaries

Own measurement validity and metrics. Chapter 6 owns failure investigation; Chapters 15, 21 and 30 apply evaluation in their domains.

Ownership
- **primary**
  - datasets
  - ground truth
  - metrics
  - human evaluation
  - LLM judges
  - calibration
  - pairwise comparison
  - uncertainty
  - contamination
  - reproducibility
- **deferred**
  - Failure intervention methodology belongs to 6

## Reusable material

- {"source": "https://github.com/mshojaei77/mshojaei77.github.io/blob/4e7fbd47aca25c33193452db0ea52256c2179add/book/legacy/ch2.md", "legacy_url": "/book/ch2.html", "target": 5, "disposition": "split", "sections": ["Model Selection Criteria", "Closed and Open Models", "API, Hosted, and Local Access", "Capability and Task Fit", "Benchmarks and Product Tests", "LLM Leaderboards", "Cost, Latency, and Reliability", "Model Decision Records", "Hands-On Exercise"], "note": "Select LLM-specific passages; retain legacy edition until successors are ready."}

Companion projects
- None recorded in the approved specification.

## Acceptance criteria

- Cover the mandatory concepts with accurate definitions and scoped examples.
- Provide a reproducible baseline, one controlled variation and a measurable outcome.
- Explain failure cases and limitations; verify claims against cited primary sources.
- Respect chapter ownership and omit generic infrastructure tutorials.
- Check links, code, diagrams and equations; distinguish measured results from proposed work.
- Provide English front matter and canonical path per integration instructions. Leave Persian unavailable until an approved translation exists.

## Specific additions required

- Define task ground truth and dataset sampling, splits and contamination checks.
- Calibrate human and model judges with paired labels and position-bias checks.
- Report uncertainty and limits of benchmark transfer with paired comparisons.

## Editorial sequence and acceptance

1. **Measurement contract** — Define task, label unit and ground truth. Reuse the benchmark-versus-product-test distinction from the legacy selection chapter.
2. **Dataset and metrics** — Add sampling, held-out splits, contamination checks and metric limitations. Separate human labels from model judgments.
3. **Calibration and uncertainty** — Add paired judge comparisons, position checks and uncertainty estimates. Reference Chapter 7 for selection decisions.
4. **Acceptance** — Give a small labeled dataset and a paired comparison with uncertainty. Explain when the benchmark cannot support a conclusion.

## Existing editorial draft

Source excerpts below remain unverified working material. Use these excerpts as the draft spine. Keep source attribution and diagrams. Move material owned by published chapters to cross-references; do not repeat their tutorials.

### Benchmarks and Product Tests

Public benchmarks are useful, but they are not deployment decisions. They are screening tools.

Leaderboards and arenas can help you shortlist candidates. Examples include human-preference arenas, open-model leaderboards, coding benchmarks, reasoning benchmarks, latency and price comparison sites, and provider-published evals. They are useful signals, but they do not know your product.

Benchmarks should be treated carefully:

*   **Static benchmarks** are useful, but they can be contaminated if models saw similar tasks during training.
*   **Live benchmarks** reduce contamination by using fresher or delayed-release tasks.
*   **Human preference arenas** capture what people like in side-by-side comparisons, but preference is not the same as factual correctness or workflow reliability.
*   **Automated leaderboards** depend heavily on harness configuration, prompt format, scoring method, and benchmark choice.
*   **LLM-as-judge workflows** scale well, but judges can be biased and should be calibrated with human review.
*   **Provider claims** should be verified on your own prompts, data, latency target, and output contracts.

When you evaluate open-weight models, the first place to look is often the model card. A model card helps you perform both legal and technical due diligence.

A quick model-card checklist:

1. **License:** Can you use it commercially? Can you fine-tune it? Are there field-of-use restrictions?
2. **Intended use:** Was it built for chat, code, embeddings, vision, tool calling, or something else?
3. **Training notes:** Are there known data restrictions, domain gaps, safety concerns, or evaluation caveats?
4. **Maintenance status:** Is the model actively maintained?
5. **Usage constraints:** Is access gated, restricted, or subject to an acceptable-use policy?
6. **Serving requirements:** What precision, context length, VRAM, and inference engine are expected?

File format also matters because model distribution is part of your supply chain:

*   **Safetensors** is preferred for safer tensor loading.
*   **GGUF** is widely used for efficient local inference, especially with `llama.cpp`.

It is also important to distinguish three terms that people often blur together:

*   **Open source:** The full training and release story is meaningfully open.
*   **Open weight:** The weights are available, but the training pipeline is not fully open.
*   **Open-washing:** The marketing says "open," but the license or restrictions make that claim misleading.

Leaderboards are most useful as shortlists. They help you narrow the field, not choose the winner blindly.

The decisive step is building a **golden dataset** for your own workload. Public benchmarks do not know your business rules, internal jargon, user behavior, edge cases, data quality, latency needs, safety policy, or formatting contracts. Your private evaluation set should.

A good starter golden dataset often includes:

*   Real user tasks from logs, beta traffic, support tickets, or subject-matter experts.
*   Human-approved target outputs or grading rubrics.
*   Deterministic checks for schemas, citations, tool arguments, and policy constraints.
*   Adversarial cases such as prompt injection attempts and malformed inputs.
*   Edge cases based on domain terminology, rare documents, and ambiguous requests.
*   Regression cases based on past failures.

Even 50 to 100 carefully chosen examples can catch major regressions when swapping models.

A practical private-evaluation workflow is:

1. Sample representative tasks.
2. Define success criteria and unacceptable failures.
3. Write or approve target answers, grading rubrics, or deterministic checks.
4. Run candidate models with the same prompts, retrieval settings, and decoding parameters.
5. Score outputs by task success, factuality, format validity, latency, cost, and escalation behavior.
6. Review failures manually and update the golden dataset with important misses.
7. Repeat before changing models, prompts, retrieval, or decoding settings.

Early exploration can include quick "vibe checks" across several models, especially when product requirements are still forming. But vibe checks are not launch criteria. Launch criteria require repeatable tests on your data.


### LLM Leaderboards

An **LLM leaderboard** is a website that compares models using benchmark results and operational measurements. A good leaderboard helps you shortlist models before you spend time integrating them.

[Artificial Analysis](https://artificialanalysis.ai/) is a production-oriented example. It compares models across practical dimensions such as quality, output speed, latency, pricing, context window, and provider availability. Other useful references include human-preference arenas such as LMSYS Chatbot Arena, open-model leaderboards such as Hugging Face's Open LLM Leaderboard, and task-specific benchmarks such as coding or agentic leaderboards.

Leaderboards exist because model marketing is noisy. A model can be strong on reasoning but slow, cheap but weak, fast but expensive through one provider, or impressive in chat but poor at your structured extraction task.

When reading a leaderboard, look for:

*   **Quality or intelligence score:** a broad signal of model capability.
*   **Output speed:** how many tokens per second the model produces.
*   **Time to first token:** how quickly the first streamed token appears.
*   **Price:** input and output cost, usually per million tokens.
*   **Context window:** how many tokens the model can consider at once.
*   **Provider:** who serves the model and under what access mode.
*   **Specialized scores:** coding, agentic, multimodal, voice, or other domain-specific views.

A practical leaderboard workflow:

1. Start with your task: chat, coding, extraction, RAG answer generation, summarization, or tool calling.
2. Use a production-oriented leaderboard such as Artificial Analysis to shortlist models with acceptable quality, speed, context, and price.
3. Cross-check a human-preference arena if the task is conversational or writing-heavy.
4. Cross-check an open-model leaderboard if you are considering open-weight models.
5. Remove models that fail your privacy, licensing, provider, or operational constraints.
6. Test the remaining candidates on your own prompts and golden dataset.

Engineering consequence: leaderboards are directional signals, not deployment decisions. They help you avoid bad starting points, but they do not know your users, documents, schemas, latency target, or budget.

Common mistakes:

*   Choosing the top-ranked model without checking cost or latency.
*   Trusting one leaderboard as the whole truth.
*   Comparing benchmark scores from different dates or harnesses as if they were identical.
*   Ignoring provider-specific performance for the same open model.
*   Skipping your own product tests after leaderboard shortlisting.
