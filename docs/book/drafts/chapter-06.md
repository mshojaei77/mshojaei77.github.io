# Chapter 6 — editorial draft

Editorial working material. These excerpts require review and expansion before publication. The source excerpts are linked to their Git history.


Source: [legacy chapter 2](https://github.com/mshojaei77/mshojaei77.github.io/blob/4e7fbd47aca25c33193452db0ea52256c2179add/book/legacy/ch2.md), section Model Decision Records.

## Model Decision Records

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


Source: [legacy chapter 2](https://github.com/mshojaei77/mshojaei77.github.io/blob/4e7fbd47aca25c33193452db0ea52256c2179add/book/legacy/ch2.md), section Hands-On Exercise.

## Hands-On Exercise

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
