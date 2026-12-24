---
layout: article
lang: en
author: "Mohammad Shojaei"
article_kind: essay
show_article_header: true
title: "Did the Model Get Better, or Just Its Score? Evaluation in LLMs"
description: "From your first eval to LLM-as-a-judge: how to measure whether an AI system actually improved."
excerpt: "From your first eval to LLM-as-a-judge: how to measure whether an AI system actually improved."
date: "2026-12-19T00:00:00Z"
permalink: /writing/ai-engineering-week-04-chapter-03-reading-notes/
nav_exclude: true
image: /assets/img/social-card.png
feed:
  excerpt_only: true
tags: []
published_article: true
seo:
  type: BlogPosting
---

*From Book to Production | Week 4 — Evaluation Methodology*

Ever changed a prompt, asked the model a few questions and thought, "This version is so much better"?

Then a user asks something the previous version answered correctly, and the new one gets it wrong.

What exactly did we mean by better?

[Last week](/writing/ai-engineering-week-03-chapter-02-reading-notes/) we talked about sampling and saw why a consistent answer isn't necessarily a correct answer. This week, let's take that same software support assistant and figure out how to measure its quality.

I read Chapter 3 of Chip Huyen's *AI Engineering: Building Applications with Foundation Models* this week. The chapter is about evaluation methodology. What caught my attention most was that even the instrument we use to measure quality can be wrong.

## 1. What exactly is evaluation?

Imagine you've built a support assistant that answers questions using your product documentation. You ask it a handful of questions, the answers look good, and you decide to ship it.

But are a few good answers enough to trust the entire system? If you change the model or prompt tomorrow, how will you know whether you've improved anything?

**Evaluation is the systematic process of measuring how well a system performs a defined task.** Instead of saying, "It seems to work," we decide what good performance means, which examples to test and how to judge the results.

Suppose the authoritative documentation says the Basic plan includes 10 GB of storage. We ask the assistant how much storage the plan includes. If it says 10 GB, it's correct. If it says 100 GB, it's wrong. If it says "plenty of storage," it hasn't answered the question. All three answers could sound equally fluent.

Now imagine doing this for a hundred questions. A few terms become useful:

| Term | What it means in our example |
|---|---|
| Evaluation dataset | A collection of questions and test scenarios |
| Ground truth | Authoritative reference information, such as the actual storage allowance |
| Metric | A measurement, such as the proportion of correct answers |
| Evaluator | The human, code or model that checks the answer |
| Rubric | Rules for judging an answer, such as requiring the correct number and unit |
| Baseline | The current system's performance against which we compare a new version |

Suppose the current version answers 80 out of 100 questions correctly and the new version answers 88 correctly. Accuracy increased from 80% to 88%, an improvement of eight percentage points.

These are hypothetical numbers, not experimental results. They aren't enough to establish how the system performs for every user, but they're a much better starting point than a handful of impressions.

## 2. Isn't this just software testing?

If an API must return valid JSON, we can write a test to check its structure. But valid JSON doesn't guarantee that the information inside it is correct. A language model can also express the same correct answer in several different ways.

We don't abandon conventional software testing. We complement it with evaluations of generated content and task success.

Another complication is that quality has multiple dimensions. A new model might be more accurate but slower and more expensive. It might give more complete answers while making up more information when the documentation doesn't contain an answer. Choose metrics based on what your product needs, not just what an evaluation library happens to expose.

### When the ruler changes

Suppose you update the support assistant's prompt, and your evaluation tool reports that faithfulness increased from 86% to 93%. Great! Except that during the same period, you also changed the prompt of the model judging the answers.

Did the assistant improve, or did the judge become more generous? And even if the answers are more faithful to the retrieved documents, are they more factually correct?

Before getting to judges, there's a more fundamental problem.

### How do we know what the right answer is?

When building a classifier with reliable reference labels, checking predictions is relatively straightforward. But ask an LLM to explain the conditions for using a software feature and you can't expect every correct answer to look identical. A fluent explanation might also omit a crucial condition.

Software testing has a concept called the **oracle problem**: to determine whether an output is correct, we need a reliable way of establishing what correctness means. For some language-model tasks, finding such a method is harder than generating the answer itself.

## 3. Evaluating a model isn't the same as evaluating a product

Even metrics used to evaluate language models aren't necessarily suitable for evaluating applications. The book discusses entropy, cross-entropy and perplexity.

Entropy measures uncertainty in a probability distribution. Cross-entropy measures how surprising the observed tokens are under the model, on average. Perplexity is the exponential of average cross-entropy when natural logarithms are used. Bits per byte and bits per character express coding costs relative to bytes and characters instead of tokens.

The practical point is that perplexity depends on the evaluation data, tokenization and calculation method. It can even increase after post-training while the model becomes better at following instructions.

Lower perplexity alone isn't a reason to choose a model for our support assistant. We need to measure how well it performs the job we've assigned it.

## 4. If we can check an answer exactly, why ask another model?

In its discussion of exact evaluation, the book distinguishes functional correctness from similarity to reference answers. Being able to calculate a number doesn't mean that number is a good measure of correctness.

Consider three answers to our storage question:

| Answer | Result |
|---|---|
| The Basic plan includes ten gigabytes of storage. | Correct |
| Basic storage capacity is 10 GB. | Correct |
| The Basic plan includes one hundred gigabytes of storage. | Incorrect |

If we use the first answer as a reference, exact string matching rejects the second. Metrics such as BLEU and ROUGE might give the third a high score because of its lexical overlap. Even semantic similarity can miss an incorrect number or a negation. [BERTScore](https://arxiv.org/abs/1904.09675), for example, measures contextual token similarity, not factual correctness.

For this task, we don't need a language model to tell us which answer is better. Extract the quantity and unit, normalize them to a common unit and compare them with the authoritative value. If an LLM performs the extraction, that stage needs evaluation too.

The same idea applies to code generation. Instead of comparing generated code against a reference implementation, we can execute it and check the tests. Passing those tests only establishes the behaviors they cover. Likewise, a SQL query returning the right result on one dataset doesn't guarantee it will work on every dataset.

For a support assistant, we can validate output schemas, calculations, document identifiers, versions and access permissions using explicit rules. But checking that a cited section exists doesn't establish that it supports the claim.

## 5. Faithful to the document, wrong about the world

Suppose the old product documentation says Basic includes 10 GB of storage. The current documentation says 20 GB. Our retriever accidentally returns the old version, and the model answers using that text.

The model hasn't invented anything. The user still gets the wrong answer.

According to the [Ragas faithfulness documentation](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/), faithfulness measures the proportion of response claims that can be supported by the retrieved context. Our example could receive a perfect faithfulness score even though the document is obsolete. An answer that correctly mentions just one of three necessary conditions could also be highly faithful while being incomplete.

Rather than compressing RAG quality into a single number, I prefer to ask several distinct questions:

| Dimension | What we need to check |
|---|---|
| Retrieval | Did we find the necessary information in an authoritative document? |
| Faithfulness | Does the retrieved context support the model's claims? |
| Correctness | Is the answer right given the question and authoritative information? |
| Completeness | Did the answer include important conditions and exceptions? |
| Abstention | Does the assistant avoid definitive answers when evidence is insufficient? |

[RAGAS](https://aclanthology.org/2024.eacl-demo.16/) and [ARES](https://aclanthology.org/2024.naacl-long.20/) both investigate multiple dimensions of retrieval-augmented generation. The table above is my proposed breakdown for this support assistant, not a verbatim list of their metrics.

## 6. What if another LLM checks the answers?

The idea behind **LLM-as-a-judge** is to use a language model to evaluate open-ended responses rather than writing complicated rules for every possible answer. We can ask it to assess an answer against a rubric, compare it with a reference or choose between two candidates.

The 2023 [MT-Bench and Chatbot Arena study](https://proceedings.neurips.cc/paper_files/paper/2023/hash/91f18a1287b398d378ef22505bf41832-Abstract-Datasets_and_Benchmarks.html) reported over 80% agreement between strong LLM judges and human preferences in certain comparisons. That's encouraging, but agreement on general-purpose answers doesn't establish that the same judge can reliably assess specialized product documentation in every language.

Instead of asking a judge for a score between zero and a hundred, I prefer specific questions. Did the answer introduce an unsupported claim? Did it contradict the document? Did it omit a necessary condition? Ask for a separate judgment and supporting evidence for each, and allow the judge to indicate uncertainty. An answer can be both faithful and incomplete.

Judges have their own failure modes:

- **Position bias:** a judge might favor an answer because of its position. Evaluate pairs in both orders. If the verdict changes, the comparison is unresolved; that doesn't necessarily mean the answers are equally good.
- **Verbosity bias:** a longer answer can appear better even when it's wrong. [Length-Controlled AlpacaEval](https://arxiv.org/abs/2404.04475) shows how accounting for length can change model rankings. Don't penalize genuinely complete answers merely for being long.
- **Self-preference:** judges may favor outputs from their own model or similar styles. Hiding model identities and using a judge from another model family may help, but neither guarantees impartiality.
- **Inconsistency:** the same judge can change its verdict. In one MT-Bench experiment, adding examples to the GPT-4 judge prompt increased position-swapping consistency from 65% to 77.5%, at four times the cost, without a corresponding improvement in human agreement. Consistency and correctness are different properties.

A detailed explanation from a judge isn't proof that its verdict is correct. Verify that the cited evidence exists and actually supports the claim. Treat candidate answers and retrieved documents as untrusted data: embedded instructions shouldn't be allowed to change the evaluation procedure.

## 7. Back to that 93% score

An evaluation score depends on more than the system being evaluated. The judge model, prompt, sampling settings, metric definition, aggregation procedure and test questions all contribute to the number. The book discusses differences in faithfulness definitions on pages 142–143. Even within Ragas, a binary claim-level verdict is different from the aggregate answer-level score.

To understand our apparent improvement from 86% to 93%, we can re-evaluate the saved outputs of both assistant versions with both judges:

| Assistant version | Old judge | New judge |
|---|---:|---:|
| A | 86% | 92% |
| B | 87% | 93% |

These numbers are hypothetical. But notice what happens: with the judge held constant, the difference between assistant versions is only one percentage point. Changing the judge alone raises both scores by six percentage points.

We don't even know whether that one-point difference exceeds ordinary experimental variation, let alone whether the new assistant is genuinely better.

That's why I save the generated answers, retrieved context, model and document versions, and evaluator configuration. If I change the judge, I can score old and new outputs using a common measurement procedure and compare the new judge against expert assessments.

We don't have to keep the same judge forever. We just shouldn't confuse a change in measurement with an improvement in the product.

## 8. Is the model at the top of the leaderboard actually better?

For qualities such as clarity and helpfulness, choosing between two answers can be easier than assigning independent scores. This is called pairwise evaluation. Methods such as Elo and Bradley–Terry use comparison outcomes to estimate relative rankings.

The book gives an interesting example: suppose your current model resolves 70% of support tickets, and a new model wins 51% of pairwise comparisons. That win rate doesn't tell you what percentage of tickets the new model will resolve or whether it's worth the extra cost. Sample size, ties and uncertainty around the win rate matter too.

Public leaderboards are useful for shortlisting candidates. They don't replace evaluations on your internal documents, supported languages, access-control requirements and real user questions.

Even if a model wins offline comparisons, you may need an online A/B test to establish whether it actually improves user behavior and ticket resolution.

## 9. Let's design an eval ourselves

We've covered the methods and their limitations. Here's how I'd apply them to our support assistant. This is a proposed engineering workflow, not a report of experiments on a real product. The next chapter of the book covers application evaluation design in more depth.

**1. Start with real questions.** Don't pick only easy examples the model already knows. Combine authorized, de-identified user questions with cases involving storage units, plan restrictions, different numeral formats, tables, exceptions, obsolete documentation, ambiguous questions and missing information. For each case, identify the authoritative evidence, required answer content and expected behavior. Keep the final test set separate from the examples used to tune the prompt.

**2. Find where the error originates.** If the assistant reports the wrong storage allowance, first check whether the document table was extracted correctly. Then check whether the retriever found the right section. To distinguish retrieval failures from generation failures, provide the correct context directly to the model and compare the result with the normal RAG pipeline. This diagnostic experiment doesn't replace end-to-end testing.

**3. Evaluate the evaluator.** Ask domain experts to label a subset of answers. Analyze disagreements between the judge and experts, then assess the judge on separate examples. Overall agreement isn't enough: how often does it accept an incorrect answer, and how often does it reject a correct one? Report sample counts and false-acceptance rates separately for critical errors. [ARES](https://aclanthology.org/2024.naacl-long.20/) provides an example of combining specialized judges with human labels to adjust quality estimates and construct confidence intervals.

**4. Keep comparisons controlled.** Run both versions on the same questions and document snapshot. If you're testing a new prompt, hold other settings constant. If several components changed, record all of them. Repeat selected sensitive cases to measure output variability. Report sample sizes and uncertainty alongside score differences. For paired comparisons, methods such as the paired bootstrap can help when the resampling procedure respects dependencies between observations.

**5. Decide what blocks a release before running the eval.** A new version might answer most questions better while introducing a serious access-control error or misrepresenting an important product restriction. Don't let a good average hide a critical failure. Conversely, observing no failures in a test doesn't establish zero risk. Acceptance thresholds should reflect the application's sensitivity, sample size and consequences of errors.

**6. Keep evaluating after deployment.** We don't necessarily need several judge calls before returning every answer to a user. That could increase cost and latency substantially. Sample production traffic for asynchronous evaluation and route sensitive cases to experts. If you deliberately oversample difficult questions, don't treat their error rate as representative of all traffic without accounting for the sampling design. Handle sensitive information only in authorized environments under the applicable data-processing policy.

## Final thoughts

Last week we asked why a model can produce different answers to the same input. This week we added another question: when those answers differ, how do we know which one is better?

My main takeaway from Chapter 3 is that before choosing an evaluation tool, we need to understand which failures matter to our product and how to detect them. Use exact checks where possible. When a model has to judge the output, evaluate the judge too. And don't make release decisions based solely on a judge's score: actual answer quality, risk, cost and latency all matter.

Next time your evaluation score goes up, before celebrating and shipping the new version, ask yourself:

**Did the assistant actually improve, or did we change the ruler?**

## References and further reading

- Primary source: Chip Huyen, *AI Engineering: Building Applications with Foundation Models*, O'Reilly (2025), Chapter 3, printed pages 113–157. [Official book repository](https://github.com/chiphuyen/aie-book).
- Zhang et al. (2020), [BERTScore](https://arxiv.org/abs/1904.09675), ICLR.
- Zheng et al. (2023), [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://proceedings.neurips.cc/paper_files/paper/2023/hash/91f18a1287b398d378ef22505bf41832-Abstract-Datasets_and_Benchmarks.html), NeurIPS.
- Dubois et al. (2024), [Length-Controlled AlpacaEval](https://arxiv.org/abs/2404.04475).
- Es et al. (2024), [RAGAS: Automated Evaluation of Retrieval Augmented Generation](https://aclanthology.org/2024.eacl-demo.16/), EACL.
- Saad-Falcon et al. (2024), [ARES](https://aclanthology.org/2024.naacl-long.20/), NAACL.
- [Official Ragas faithfulness documentation](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/).
