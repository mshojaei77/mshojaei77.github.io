---
layout: book-chapter
lang: en
book_id: llm-engineering
chapter_number: 0
book_order: 0
book_status: published
title: "Introduction: Modern LLM Engineering"
description: "LLM Engineering in Action — Introduction: Modern LLM Engineering"
permalink: /book/intro.html
nav_exclude: true
---
# Introduction: Modern LLM Engineering

## A model gives the wrong answer

Imagine asking a language model whether an expense is reimbursable. You give it the relevant policy, including an exception that applies to the expense. The model answers confidently, quotes the general rule, and ignores the exception. The information it needed was right there.

You rewrite the prompt. The answer improves, but a slightly different question exposes the same problem. You try a larger model. Its explanation is more convincing. That doesn't tell you whether it's more correct.

What would you fix? The way the document was represented? The information supplied to the model? The instructions? The model itself? Before choosing, you'd need to distinguish these possibilities. Otherwise, you're changing things and hoping for the best.

This example is hypothetical, but the underlying problem is documented. In [Lost in the Middle](https://aclanthology.org/2024.tacl-1.9/), researchers found that moving relevant information within the input could change performance on the models and tasks they tested. Providing evidence and getting a model to use it are different problems. The same investigative approach applies when a model generates invalid tool arguments, a training intervention damages an existing capability, or inference becomes unexpectedly slow.

The central question of this book is: **How can we understand, measure and improve the behavior of language models under real engineering constraints?**

## What is LLM engineering?

LLM engineering is the discipline of understanding, executing, evaluating and adapting language models. It also means controlling the information and conditions they operate under. It is, in part, systems engineering for probabilistic software. But the model itself is also an object of engineering, not just a component with an interface.

To understand a model, we need to know how it represents information, how attention operates and how a distribution over possible tokens becomes generated text. To supply information to it, we need to understand context, retrieval and the limitations of external evidence. To execute it efficiently, we need to understand what happens to computation and memory during generation. To adapt it, we need to understand how training changes its behavior and how those changes can be evaluated.

Evaluation connects these activities. A model can be better at answering questions and worse at following a required output format. Better for which task, under which constraints? The [Holistic Evaluation of Language Models (HELM)](https://crfm.stanford.edu/2022/11/17/helm.html) makes this distinction explicit by comparing models across scenarios and multiple metrics, rather than treating a single score as a complete description of capability.

Modern LLM engineering is not prompt engineering with a better job title. Prompting is a useful way to influence behavior, but it doesn't change model weights, eliminate every knowledge gap or resolve every execution bottleneck.

The most appropriate fix may belong to a different area from the one where its symptoms appear.

## The engineering mindset

Start with a simple rule: establish what happens before deciding what should change. A baseline gives an intervention something to compete against. Keep the workload and evaluation procedure comparable. If you change the model, prompt and dataset together, you won’t know which change deserves the credit. A plausible improvement is a hypothesis until a baseline and a controlled comparison support it.

Use deterministic computation where the task has an explicit, reliable procedure. A parser, validator, SQL query or state machine may be sufficient. Don't spend tokens asking a model to calculate something you can calculate directly. This doesn't mean deterministic code can resolve every ambiguous interpretation; use a model where its language capabilities demonstrably help.

Separate retrieval failure from generation failure before changing either. If relevant evidence never reaches the model, rewriting the prompt may address the wrong problem. If the evidence is present but misunderstood, retrieving more documents may simply add noise. Errors can also propagate between stages, so fixing the first visible symptom may leave the underlying problem intact.

Treat model outputs as candidates for validation when correctness matters. A valid output format doesn't guarantee a correct value. A citation can look legitimate and still be invented. The [NIST generative AI risk profile](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf) discusses this problem under confabulation, including the risk of trusting convincing but erroneous explanations. Even model-based evaluators need checking: [research on LLM judges](https://arxiv.org/abs/2306.05685) documents sensitivity to answer order and verbosity. Calibrate judge scores against reference judgments rather than treating them as ground truth.

Retrying a failed generation is also different from retrying a tool action that changes external state. For high-impact actions, preserve authorization, appropriate human oversight and accountability rather than assuming a plausible model response constitutes permission.

Observe enough of the model's inputs, outputs, timing and execution behavior to diagnose failures. Collecting everything isn't automatically better: sensitive content, retention requirements and instrumentation costs constrain what should be recorded.

Above all, **choose the simplest adequate intervention**. Deterministic computation, prompting, context engineering, retrieval, tool use, agents and model adaptation are alternatives, not a mandatory escalation ladder. Adequacy depends on measured quality, latency, cost, resource requirements and safety constraints. A more elaborate approach earns its place when the evidence justifies it. Complexity isn't a performance metric.

## What this book covers — and what it does not

The scope is language model engineering, from the mechanisms inside a model to the behavior we observe when it is used. We'll study generation, evaluation, context, retrieval, agents, inference, training, multimodality, reliability, security and the decisions that connect them.

Some chapters examine mathematical mechanisms; others investigate their behavior under realistic workloads. A working implementation is useful, but understanding why it works, and when it stops working, is the point.

**What this book is not:**

- A general software engineering or Python programming textbook.
- A collection of framework-specific tutorials.
- A cloud infrastructure or DevOps handbook.
- An encyclopedia of machine learning.
- A prompt-template library.
- A career-preparation course.
- An argument that every problem needs a language model.

These boundaries don't make the surrounding engineering disciplines unimportant. They keep the book focused. Knowing how to deploy an application, for instance, is useful; understanding why its model consumes too much memory during generation is the question we investigate here.

## How the book teaches

The chapters begin with engineering problems and build the mental models needed to investigate them. Where mathematics clarifies a mechanism, we'll work through the notation, assumptions and numerical examples. Where code helps, we'll use small implementations, sometimes from scratch, rather than hide the interesting part behind an abstraction.

You'll establish a baseline, change one thing where possible, and look at what happened. Sometimes nothing happens. That's a useful result, too: perhaps the bottleneck was somewhere else. We'll also examine what each technique doesn't solve and what evidence would justify choosing an alternative.

Quantitative examples and results use the following evidence conventions:

| Label | Meaning |
|---|---|
| **Measured** | Observed in an executed experiment with its environment and provenance documented. |
| **Published** | Empirical result reported by an independent external source; methodology cited. |
| **Worked** | Arithmetic or derivation from explicit assumptions. |
| **Illustrative** | Synthetic or toy values chosen to expose a mechanism. |
| **Vendor** | A vendor's claim about its own product; not independent. |
| **Estimated** | Approximation or extrapolation; basis stated. |

These labels describe provenance, not quality. A measured result can still come from a poorly designed experiment. A published result is evidence about the conditions studied, not a promise that your workload will behave the same way.

Advanced material marked *Optional depth: skip on first reading* can be revisited without losing the main argument.

The chapters use small cumulative artifacts; the first is introduced in Chapter 1. The nine cumulative laboratories follow these themes:

- Minimal chat and generation behavior.
- Golden dataset and controlled baseline comparison.
- Prompt, context and reasoning improvements.
- Evaluated permission-aware retrieval-augmented generation (RAG).
- Stateful tool agents and recovery/approval evaluation.
- Inference fundamentals and serving benchmarks.
- Adapted model regression evaluation.
- Multimodal extraction and reasoning.
- Comparative technical engineering report.

Getting the code to run is the beginning, not the finish line. In the laboratories, you'll need to explain what changed, why it mattered and what you still don't know.

## How the book is organized

The book has 32 chapters arranged in nine parts. We start by observing generation, then look inside the model. Evaluation comes early because it gives us a way to test the techniques that follow. Here’s the map.

| Part | Chapters | Central question |
|---|---|---|
| I — Foundations | 1–4 | How do language models represent and generate information? |
| II — Evaluation and Model Selection | 5–7 | How do we know whether a model or technique works? |
| III — Prompt, Context and Reasoning | 8–10 | How can we improve behavior without changing model weights? |
| IV — Retrieval and Knowledge | 11–15 | How can models access and reason over external knowledge? |
| V — Tool Use and Agentic Engineering | 16–21 | How can models interact with tools, maintain state, and execute tasks? |
| VI — Inference | 22–23 | How can we execute and serve models efficiently? |
| VII — Training and Adaptation | 24–27 | How can we change a model's capabilities and behavior? |
| VIII — Multimodal | 28–29 | How do language models process visual and audio information? |
| IX — Reliability, Security and Judgment | 30–32 | How do we maintain quality, control risk, and choose interventions? |

Notice where evaluation sits. Before we start adding techniques, we need a way to tell whether they actually help. A leaderboard can help you shortlist models; it cannot tell you whether your own task is solved. Inference and training have their own parts because executing a model efficiently and changing its learned behavior are different engineering problems.

The final part brings the earlier decisions together. Reliability and security aren't subjects we postpone until then; their relevant constraints appear throughout the book. As [OWASP explains](https://genai.owasp.org/llmrisk/llm01-prompt-injection/), retrieval and fine-tuning do not eliminate prompt injection, where input steers a model toward unintended behavior. Enforce permissions outside the model. The final chapters consolidate these concerns and examine how competing interventions can be compared under shared requirements.

## Who should read this

This book is primarily for beginner and intermediate AI engineers who want to understand language models deeply enough to make evidence-based decisions. It's also for experienced software engineers moving into LLM engineering who want to understand the mechanisms behind the interfaces they already know how to use.

You don't need to have trained a model or built an agent. If you can read and write basic Python, you can start here. Expect to encounter some unfamiliar mathematics along the way; that's part of the point.

| Knowledge | Preparation |
|---|---|
| Basic Python | Assumed |
| Basic programming | Assumed |
| NumPy and tensor operations | Introduced when needed |
| Linear algebra | Helpful; foundations and optional depth provided |
| Probability and statistics | Developed through generation and evaluation |
| Calculus and optimization | Introduced before training |
| GPU programming | Introduced in inference |
| Prior LLM experience | Not required |
| Advanced software architecture | Outside scope |

The mathematical depth increases as the questions demand it. Some experiments also require more computational resources than others; check their stated hardware requirements before running them. You don't need a rack of GPUs to understand why an experiment works. Just don't confuse understanding a result with having reproduced it.

## How to read, experiment, and continue

If you're new to language models, read the book in order. If you've already built basic chatbots, skim the foundations you genuinely understand, but return to them when later explanations depend on unfamiliar mechanisms. Experienced engineers may find the evaluation and diagnostic material particularly useful before moving into their chosen specialization.

Chapters are modular, but they share terminology, evidence conventions and running artifacts. Check the prerequisites when reading out of order. When working through an experiment, keep the baseline, record the configuration and predict what a change will do before running it. Compare your observation with your prediction. If they disagree, investigate. Record model revisions, decoding settings and relevant hardware or software versions so the comparison means something later. An experiment that contradicts the explanation is worth keeping.

Choose a reading path by the questions you need to answer, not the sophistication of the techniques.

Chapter 1, *Introduction to LLMs through Experimentation*, begins with the question: what can a language model actually do, and how can we observe its behavior for ourselves? Your first artifact will be a minimal chat loop for experimenting with model responses, conversation history and token usage.
