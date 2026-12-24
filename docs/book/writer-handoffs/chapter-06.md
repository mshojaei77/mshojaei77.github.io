# Chapter 6 — Error Analysis and Evidence-Driven Improvement

Writer-agent assignment · English · Unpublished

Chapter identity: `error-analysis` · Part 2 · Difficulty: Foundations

## Assignment

Complete the chapter against the approved scope. Reuse the material below where technically sound. Keep measured results distinct from proposed experiments. Do not mark the chapter published until the acceptance criteria are met.

## Central engineering question

How can an engineer explain and measure error analysis and evidence-driven improvement?

## Prerequisites

Chapter identities: 5. Review their published material or record unavailable prerequisites. Define terms before using them.

## Learning objectives

- Explain baseline
- Explain trace sampling
- Explain failure taxonomy
- Explain hypotheses
- Explain dataset promotion
- Explain slices
- Explain ablation
- Explain regressions

## Mandatory coverage

- baseline
- trace sampling
- failure taxonomy
- hypotheses
- dataset promotion
- slices
- ablation
- regressions

## Mathematical requirements

- Track failure slices against a frozen baseline
- State assumptions, units and limitations where applicable

## Misconceptions

- A single failure example does not establish a cause

## Failure modes

- Intervention changes multiple variables

## Out of scope

- Use only decoding, basic examples and model comparison

## Experiment and laboratory

- **baseline**
  Fixed task set and default configuration
- **independent variables**
  - Compare decoding and basic few-shot variants against a baseline
- **controlled variables**
  - task set
  - model revision
  - evaluation protocol
- **metrics**
  - slice-level success and regressions
- **expected learning outcomes**
  - Explain changes in slice-level success and regressions with limitations

Laboratory 2. Record actual environment, inputs, outputs and limitations.

## Research questions and sources

- **questions**
  - Which primary evidence supports the assumptions behind error analysis and evidence-driven improvement?
- **primary sources**
  - None recorded in the approved specification.
- **claims requiring verification**
  - A single failure example does not establish a cause
  - Check version-specific behavior against primary documentation

Further reading
- None recorded in the approved specification.

## Chapter boundaries

Use Chapter 5 metrics. Restrict interventions to decoding, basic examples and model comparison. Defer prompt design to 8, context to 9 and RAG to 13.

Ownership
- **primary**
  - baseline
  - trace sampling
  - failure taxonomy
  - hypotheses
  - dataset promotion
  - slices
  - ablation
  - regressions
- **deferred**
  - Use only decoding, basic examples and model comparison

## Reusable material

- {"source": "https://github.com/mshojaei77/mshojaei77.github.io/blob/4e7fbd47aca25c33193452db0ea52256c2179add/book/legacy/ch2.md", "legacy_url": "/book/ch2.html", "target": 6, "disposition": "split", "sections": ["Model Selection Criteria", "Closed and Open Models", "API, Hosted, and Local Access", "Capability and Task Fit", "Benchmarks and Product Tests", "LLM Leaderboards", "Cost, Latency, and Reliability", "Model Decision Records", "Hands-On Exercise"], "note": "Select LLM-specific passages; retain legacy edition until successors are ready."}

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

- Sample traces without leaking sensitive content; define a reproducible failure taxonomy.
- Compare slices with denominators and separate hypotheses from verified causes.
- Run one-variable decoding, basic few-shot or model-selection interventions; preserve regression cases.

## Editorial sequence and acceptance

1. **Baseline and traces** — Reuse the decision-record structure to freeze a model, settings and task set. Add privacy-aware trace sampling.
2. **Failures and slices** — Define a taxonomy, denominators and a procedure for promoting representative failures into regression cases.
3. **Controlled interventions** — Compare decoding settings, basic few-shot examples or models one variable at a time. Treat causal explanations as hypotheses until tested.
4. **Acceptance** — Show a baseline, a slice-level failure analysis and a controlled intervention with regressions. Refer to Chapter 5 for measurement theory and Chapter 7 for model selection.

## Existing editorial draft

Source excerpts below remain unverified working material. Use these excerpts as the draft spine. Keep source attribution and diagrams. Move material owned by published chapters to cross-references; do not repeat their tutorials.

### Model Decision Records

Model choice should not live as tribal knowledge inside Slack messages. Treat it as an engineering decision that deserves a written record.

A **model decision record (MDR)** is the model-selection equivalent of an architecture decision record. It captures what you chose, why you chose it, what you tested, what risks remain, and when the decision should be revisited.

A simple model decision record can include this matrix:

| Criterion | Engineering Question |
| :-------- | :------------------- |
| **Use Case** | What exact workflow, user, and business outcome does this model support? |
| **Task Fit** | What exact job must the model do? |
| **Candidates** | Which models and access modes were compared? |
| **Quality** | What error rate is acceptable, and how was quality measured? |
| **Latency & Cost** | Is it fast enough, and what is the cost per successful task? |
| **Context** | Do we truly need long context, or should we build retrieval? |
| **Output Reliability** | Can it reliably produce the required format? |
| **Privacy / License** | Can the data leave our infrastructure, and is the model legally usable? |
| **Operational Burden** | Who owns monitoring, rate limits, fallbacks, and incident response? |
| **Migration** | How easily can we swap providers, models, or versions later? |
| **Review Trigger** | What event forces reevaluation: price change, model deprecation, quality drift, volume growth, or new compliance requirement? |

This record forces the team to document assumptions instead of hand-waving them.

A minimal MDR can look like this:

```text
Decision:
  Use Model X through Provider Y for customer-support answer generation.

Context:
  The system answers questions over indexed help-center documents.
  The target latency is under 3 seconds to first useful output.
  Customer PII may appear in prompts, so enterprise data controls are required.

Candidates:
  Model A through managed API.
  Model B through hosted inference.
  Model C self-hosted with vLLM.

Evaluation:
  120 golden examples from real support tickets.
  Metrics: answer correctness, citation correctness, JSON validity, TTFT,
  total latency, cost per successful answer, and escalation rate.

Decision Rationale:
  Model A had the best citation correctness and lowest retry rate.
  Model C was cheaper at projected volume but required GPU operations
  the team cannot support yet.

Risks:
  Vendor pricing may change.
  Long-context requests are expensive.
  A fallback model is required for provider incidents.

Review:
  Reevaluate after 90 days, after a major price change, or when traffic
  exceeds 1 million requests per month.
```

You should also plan for migration from day one. Providers deprecate models. Behavior drifts. Safety tuning changes. Prices move. Rate limits tighten. Open-weight model licenses change. Better small models appear. A system that cannot swap models cleanly is fragile.

Practical migration defenses include:

*   Versioned model configuration.
*   A routing layer between your code and providers.
*   Provider adapters with common request and response contracts.
*   Golden-dataset regression tests.
*   Fallback models for outages or throttling.
*   Output validation at the application boundary.
*   Monitoring for quality, latency, cost, and invalid-output drift.

The goal is not to predict the perfect model forever. The goal is to make model choice measurable, documented, and reversible.


### Hands-On Exercise

Use leaderboard pages to create a simple model decision record for a support assistant. You do not need to run a full benchmark yet. The goal is to practice turning public model data into a shortlist, then documenting why the shortlist is not enough.

Scenario:

```text
You are building a customer-support assistant for a small SaaS product.
It answers questions from help-center text, classifies support messages,
and drafts short replies for human agents to review.
The team has a limited budget and no GPU operations experience.
Some prompts may contain customer email addresses or account IDs.
```

Requirements:

1. Open a production-oriented leaderboard such as [artificialanalysis.ai](https://artificialanalysis.ai/).
2. Choose three candidate models or access modes:
   * one managed API model
   * one cheaper or smaller model
   * one open-weight or hosted open-weight option
3. For each candidate, record visible leaderboard information:
   * quality or intelligence score
   * output speed or latency
   * input and output price
   * context window
   * provider or access mode
4. Cross-check at least one other source, such as a human-preference arena, an open-model leaderboard, or the model's official model card.
5. Build a comparison table with these columns:
   * task fit
   * expected quality
   * latency risk
   * cost risk
   * privacy risk
   * operational burden
   * migration difficulty
6. Pick a default model and one fallback model.
7. Write a short model decision record that explains:
   * why you chose the default
   * what the leaderboard helped you understand
   * what the leaderboard could not prove
   * what you would measure before launch
   * when you would revisit the decision

Expected lesson: leaderboards are useful for shortlisting, especially when they include cost and latency. They do not replace your own evals on real support questions, private documents, and product constraints.


---
