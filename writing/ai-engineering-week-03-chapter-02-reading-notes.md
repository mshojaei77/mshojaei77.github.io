---
layout: article
lang: en
author: "Mohammad Shojaei"
article_kind: essay
show_article_header: true
title: "One Question, One Model, Ten Different Answers: Sampling in LLMs"
description: "Understand logits, temperature, sampling, hallucinations and how to debug inconsistent LLM responses with controlled experiments."
excerpt: "Understand logits, temperature, sampling, hallucinations and how to debug inconsistent LLM responses with controlled experiments."
date: "2026-12-11T00:00:00Z"
permalink: /writing/ai-engineering-week-03-chapter-02-reading-notes/
nav_exclude: true
image: /assets/img/social-card.png
feed:
  excerpt_only: true
tags: []
published_article: true
seo:
  type: BlogPosting
---

*From Book to Production | Week 3 — Understanding Foundation Models*

Ever sent a prompt to an LLM, got a brilliant answer, and thought, "Finally, I fixed it"?

Then you run it again and get a completely different answer. On the third try, the model decides to make something up.

That's usually when we start rewriting prompts, switching models and adding another three variations of "You MUST NOT" to the system prompt. Before rewriting that prompt for the twentieth time, though, it might help to understand what's happening under the hood.

This week I read Chapter 2 of Chip Huyen's *AI Engineering: Building Applications with Foundation Models*. It covers training data, architectures, model size, post-training and generation. The part that caught my attention most was **sampling**. It helps explain some of the weird behavior we see in LLM applications, and it gives us a practical way to change that behavior without retraining a model or buying another GPU.

Let's start with what the model actually does when it generates a response.

## 1. The model hasn't written the whole answer yet

An autoregressive language model produces its answer one token at a time. Imagine the prompt: "A good programming language for beginners is..."

The continuation might be Python, JavaScript or something less obvious. A token isn't necessarily a whole word; depending on the tokenizer, it can be part of a word, punctuation or a fragment of a character's byte representation.

At each step, the model assigns a raw score, called a **logit**, to every token in its vocabulary. Logits aren't probabilities. Softmax transforms them into a probability distribution. A decoding strategy then selects a token, appends it to the sequence and repeats the process until a stopping condition is reached.

**[FIGURE-01 — Next-token generation: follow the selected token from logits through softmax and sampling into the next generation step.]**

The simplest strategy is greedy decoding: always choose the highest-scoring available token. That can be a reasonable starting point for tightly constrained tasks, but choosing the best local continuation doesn't necessarily produce the best complete sequence. For creative writing it may also produce repetitive or uninteresting text.

Alternatively, we can sample from the distribution. If three options have probabilities of 60%, 30% and 10%, many independent draws from that *fixed* distribution should approximately follow those proportions.

Here's the interesting part: once a different token is selected, the next step has a different context, potentially changing its entire distribution. A tiny difference early on can lead to very different answers.

## 2. Temperature: the famous little knob

You've probably seen something like `temperature = 0.7` in an API call. The usual advice is to turn it up for creative work and down for factual tasks. That's a starting point, not a law.

For positive temperature T, the standard operation is to divide each logit by T before applying softmax. Suppose a toy model has just three candidate tokens A, B and C, with logits 2, 1 and 0.

| Temperature | A | B | C |
|---|---:|---:|---:|
| 0.5 | 86.7% | 11.7% | 1.6% |
| 1.0 | 66.5% | 24.5% | 9.0% |
| 2.0 | 50.6% | 30.7% | 18.6% |

These are calculated probabilities from synthetic logits, not measured LLM results.

**[FIGURE-02 — Temperature scaling: three bar charts on a shared 0–100% axis using the exact softmax probabilities above.]**

Notice that A remains the highest-ranked candidate. Temperature changes how concentrated the distribution is, not the ranking of these fixed logits. Lower temperatures favor the highest-scoring options; higher temperatures give less likely alternatives more room.

### Does temperature zero make the model correct?

No. Dividing by zero is undefined; implementations that accept zero generally interpret it as a request for greedy decoding. In [Hugging Face Transformers](https://huggingface.co/docs/transformers/main_classes/text_generation), you can explicitly select greedy decoding with `do_sample=False` and `num_beams=1`.

If the wrong token already has the highest score, greedy decoding picks it.

**Temperature controls sampling, not truth.**

Some APIs expose token log probabilities, or logprobs. Those can be useful for inspecting generation or constructing calibrated task-specific classifiers. But a token with 99% probability doesn't mean the factual claim containing it is 99% likely to be true. Don't confuse next-token likelihood with factual confidence.

## 3. Top-k and top-p: who gets to enter the lottery?

Temperature reshapes the distribution. Top-k and top-p restrict which tokens can participate in sampling.

Imagine five candidates with probabilities 50%, 25%, 15%, 7% and 3%.

- **Top-k = 2:** keep A and B. Renormalize their probabilities to about 66.7% and 33.3%.
- **Top-p = 0.8:** keep the smallest descending-probability prefix whose cumulative mass reaches at least 80%. A and B add up to 75%, so C stays too. Renormalize to about 55.6%, 27.8% and 16.7%.

**[FIGURE-03 — Top-k versus top-p: show the original distribution, retained candidates and renormalized distributions.]**

Top-k keeps a fixed number of candidates; top-p adapts the number to the shape of the distribution. The original [nucleus sampling paper](https://arxiv.org/abs/1904.09751) is worth reading if you're curious about why this matters for open-ended generation.

What settings should you use? Start with low-temperature or greedy generation for document extraction and grounded QA, constrained outputs for classification, and more diverse sampling for brainstorming. For coding, evaluate against tests rather than assuming a temperature is optimal. These are hypotheses to test, not universal defaults.

Change one parameter at a time. If you change temperature, top-p and top-k together, you won't know which change helped. Check your model's API documentation, too: not every endpoint exposes these controls, and their interaction and order can vary.

## 4. Different answers aren't necessarily wrong answers

Imagine a support assistant for a fictional software product. Its documentation says the Basic plan has 10 GB of storage.

Ask it the same question three times:

| Run | System A | System B | System C |
|---|---|---|---|
| 1 | 10 GB | 100 GB | 10 GB |
| 2 | Ten gigabytes | 100 GB | 100 GB |
| 3 | 10 gigabytes | 100 GB | 50 GB |

System B looks perfectly stable. There's just one tiny problem: it's wrong every time.

System A changes its wording but preserves the meaning and gets the answer right. System C contradicts itself and sometimes gets the answer wrong.

**[FIGURE-04 — Consistency and correctness: visualize repeated answers and their relationship to the reference, distinguishing wording changes from factual errors.]**

Separate four things: lexical variability (wording changes), semantic inconsistency (meaning changes), correctness (agreement with the reference or reality) and groundedness (support from the supplied evidence).

A true claim can be unsupported by the retrieved document; a faithfully quoted but outdated document can support a wrong claim. Evaluate the two dimensions separately. Research on [semantic entropy](https://www.nature.com/articles/s41586-024-07421-0) uses meaning rather than exact strings to estimate uncertainty, but cannot catch every kind of hallucination, especially a consistent false answer.

### What about fixing the seed?

A seed initializes a pseudorandom number generator. Holding it constant along with model, input and generation settings can help reproduce outputs in suitable conditions. It isn't a universal guarantee. Model versions, numerical precision, batching and serving backends can matter even for greedy decoding when scores are close. See [vLLM's reproducibility documentation](https://docs.vllm.ai/en/latest/usage/reproducibility/).

Also, repeating one exact input isn't the same as testing robustness to paraphrases. "How much storage does Basic have?" and "What's the Basic storage limit?" mean the same thing, but their inputs differ. Test both separately.

## 5. Why does the model confidently explain something it got wrong?

Sampling explains how generation can follow different paths. It doesn't explain by itself why a false claim receives a high probability in the first place.

Chapter 2 discusses two interesting mechanisms.

### A small mistake becomes a bigger one

Imagine asking a model why your Python program crashes. Without sufficient evidence it assumes a dependency is missing. That assumption becomes part of the generated context, and the model proceeds to invent installation instructions and explanations. The actual problem could simply be a typo.

**[FIGURE-05 — Hallucination snowballing: two branches from the same prompt, showing a supported premise versus an unsupported premise followed by compounding errors.]**

[How Language Model Hallucinations Can Snowball](https://proceedings.mlr.press/v235/zhang24ay.html) investigates cases where models produce further false claims to justify earlier mistakes, even when they can identify those claims as false independently. Asking the same model to elaborate isn't equivalent to checking its answer.

### Learning to answer when knowledge is missing

Pre-training teaches a model patterns and information from its data. Supervised fine-tuning (SFT) teaches desired responses through examples. Preference optimization, including methods such as RLHF or DPO, encourages preferred outputs over less desirable ones.

If examples require facts a model hasn't learned well, teaching it how to answer doesn't necessarily teach it when to abstain. [Gekhman and colleagues](https://aclanthology.org/2024.emnlp-main.444/) found evidence of increased hallucinations in specific experiments involving fine-tuning on new factual knowledge.

That doesn't make fine-tuning inherently bad. Likewise, the [InstructGPT study](https://arxiv.org/abs/2203.02155) reports results that depend on the comparison baseline and task: its RLHF models improved hallucination rates relative to base GPT-3 on selected tasks, while a comparison with SFT-only models was less favorable. These are not universal properties of RLHF.

For a real application, I'd rather provide reliable evidence, require references for important claims, verify them independently and allow the model to abstain than simply add "don't hallucinate" to the prompt.

## 6. What changes when the product is in Persian?

Chapter 2 highlights the uneven distribution of training data. In the historical Common Crawl analysis cited in the book ([Lai et al., 2023](https://aclanthology.org/2023.findings-emnlp.878/)), English accounted for approximately 45.88% of the measured corpus. That's not the training-data composition of every modern model.

Huyen also discusses [Yennie Jun's small 2023 experiment](https://www.artfish.ai/p/gpt4-project-euler-many-languages) on six Project Euler problems, where GPT-4 performed better in English than Persian and Armenian. It's not a general benchmark of today's models. The practical lesson is to evaluate your model on your actual language and tasks. [Advancing Persian LLM Evaluation](https://aclanthology.org/2025.findings-naacl.147/) is a more directly relevant research resource.

Real Persian support requests contain formal and colloquial language, mixed English terms, Persian and Latin digits, half-spaces, typos and domain-specific vocabulary.

Tokenization matters, too: equivalent text may consume different numbers of tokens depending on the tokenizer. That affects effective context capacity, cost and potentially latency.

**[FIGURE-06 — Multilingual tokenization: compare equivalent Persian and English sentences using real token boundaries from a named tokenizer. No estimated counts.]**

Translation through English is an option to evaluate, not an automatic fix. It adds a transformation that can lose information or change meaning.

## 7. Valid JSON isn't necessarily a valid answer

Structured output matters because another program often consumes the model's answer. Suppose the support assistant returns:

```json
{"plan": "Basic", "storage_gb": 100}
```

The JSON parses. The types match. Your backend is happy. The actual value is 10.

Prompting, validation, retries and constrained decoding can all help achieve a required format. Constrained decoding restricts allowed tokens to produce a supported grammar or schema. But a schema cannot establish the true storage limit.

Even APIs with strict schema guarantees have conditions such as refusals or truncated responses to handle, and semantic errors are still possible. See [OpenAI's Structured Outputs guide](https://developers.openai.com/api/docs/guides/structured-outputs).

Validate important values against authoritative data before storing them or triggering actions.

## 8. Can more generation make a better answer?

Instead of generating one answer, generate several candidates and select the best. This is best-of-N, one form of test-time compute.

For a coding agent, imagine generating three implementations of a Python function, running the same unit tests against each and selecting a passing candidate. Diversity becomes useful. The tests still need sufficient coverage.

**[FIGURE-07 — Best-of-N with verification: branch into three code candidates, run identical tests and select a passing candidate; show a conceptual example, not measured performance.]**

The key is the quality of the verifier. Generating extra candidates and choosing badly just adds cost. In [Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168), an experiment discussed in the book observed degradation after roughly 400 candidates for a particular verifier. That's not a universal best-of-N limit.

Test-time compute also includes other strategies for spending additional computation during inference, not just independent sampling. Extra output tokens and verification add cost; total cost need not be exactly N times higher if input computation is shared or cached. Measure quality, latency and cost together.

## 9. Let's design an experiment instead of guessing

Back to the inconsistent Persian RAG assistant. Before changing the model, isolate the possible causes.

In [Week 2](/writing/ai-engineering-week-02-chapter-01-reading-notes/), we discussed defining a usefulness threshold. The same principle applies here: decide what improvement means before testing.

### Experiment A: isolate sampling

Bypass retrieval and give the model the relevant reference passage directly. Build a small set of questions with reference answers and supporting evidence. Include answerable and unanswerable questions, numeric values and paraphrases. Keep paraphrases grouped rather than counting them as identical input repeats.

```json
{
  "question_id": "q001",
  "question": "How much storage does Basic have?",
  "context": "The Basic plan includes 10 GB of storage.",
  "expected_value": 10,
  "expected_unit": "GB"
}
```

| Variable | Proposed setting |
|---|---|
| Questions | 20 |
| Temperature | 0, 0.3, 0.8 |
| Repetitions per question and setting | 10 |
| Model, prompt and reference context | Fixed for each question |
| Top-p, top-k and output limit | Fixed where supported |
| Response cache | Disabled |

That's 600 generations for this experiment. It's a proposed pilot, not a production-scale evaluation or a result.

**[FIGURE-08 — Controlled experiment: fixed model and context branch into three temperature groups, ten repeated runs each, then a shared evaluator. Leave results blank.]**

Use independent draws or a recorded set of different seeds for variability. If the API supports seeds, reuse the same seed set across comparable stochastic configurations. Test same-seed reproducibility separately. Record the actual parameters and model version.

Measure correctness, groundedness, citation accuracy, semantic consistency, format validity, appropriate abstention, latency and cost. Define the rubric before running. Normalize equivalent numeric answers carefully, preserving units and meaningful differences. For open-ended answers, use human review or a validated model judge; hide configuration labels from human reviewers when feasible.

Suppose five hypothetical runs produce 10, 10, 100, 10 and 50 GB. Correctness is 3/5 (60%); modal semantic agreement, the share of the most frequent meaning, is also 60%. Five repetitions of 100 GB would instead have 100% agreement and 0% correctness. These are examples of metric calculations, not measured results.

### Experiment B: evaluate the full RAG pipeline

Now repeat the matched questions and settings through the actual retriever, reranker and prompt builder. Record the evidence that actually reaches the model, not just the final answer.

**[FIGURE-09 — Failure attribution: parallel reference-context and end-to-end RAG paths, with evidence checkpoints and a shared evaluator.]**

If the model succeeds with reference evidence but fails in the full pipeline, investigate retrieval and context construction first. If it fails even with the correct evidence, investigate instructions, model capability and generation settings. This comparison provides clues, not conclusive causal proof: context length and composition can differ as well.

## 10. Where I'd start debugging in production

| Symptom | First investigation |
|---|---|
| Relevant document is missing | Retrieval |
| Document found but important evidence absent | Context construction |
| Correct evidence, wrong answer | Prompt, model capability, decoding |
| Different wording, same meaning | Usually not a factual defect |
| Lower temperature, stable wrong answers | Grounding and model capability |
| Paraphrases contradict each other | Retrieval and prompt robustness |
| Incomplete JSON | Schema controls, output limits, finish reason |
| Identical-looking requests differ | Actual input, sampling, version, runtime |
| Old answer after document update | Data versioning and cache |

Log model and prompt versions, context hash, retrieved document IDs, knowledge-base version, sampling settings, seed when available, finish reason, token usage, latency and evaluation outcome. Be careful about sensitive data and access controls when recording prompts and documents.

Response caching can save time and money. But if you cache the wrong answer, congratulations: you've built a very stable system that delivers the wrong answer faster! A previously correct answer can also become stale. Scope caches to relevant data and model/prompt versions, user permissions and expiry policy.

## Final thoughts

The most useful takeaway from Chapter 2 wasn't memorizing softmax or top-p. It was learning to treat LLM behavior as something we can observe and test.

Training data, architecture, post-training, context, decoding and runtime all influence the result. Sometimes a different temperature helps. Sometimes retrieval is the culprit. Sometimes you actually need a better model.

A consistent answer isn't necessarily correct, a different answer isn't necessarily wrong, and temperature zero doesn't turn a model into a source of truth.

Next time an LLM gives you a weird answer, find out what changed before shopping for another model. You might need a better experiment, not a bigger model.

## References and further reading

- Chip Huyen, *AI Engineering: Building Applications with Foundation Models*, O'Reilly (2025), Chapter 2, pp. 49–111; Training Data pp. 50–57, Post-Training pp. 78–88, Sampling pp. 88–95, Test Time Compute pp. 96–99, Structured Outputs pp. 99–104, Probabilistic Nature pp. 105–111. [Official companion repository](https://github.com/chiphuyen/aie-book).
- [Holtzman et al. — The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751), 2020.
- [Cobbe et al. — Training Verifiers to Solve Math Word Problems](https://arxiv.org/abs/2110.14168), 2021.
- [Ouyang et al. — Training Language Models to Follow Instructions with Human Feedback](https://arxiv.org/abs/2203.02155), 2022.
- [Lai et al. — ChatGPT Beyond English](https://aclanthology.org/2023.findings-emnlp.878/), 2023; [Jun — GPT-4 Can Solve Math Problems, but Not in All Languages](https://www.artfish.ai/p/gpt4-project-euler-many-languages), 2023.
- [Zhang et al. — How Language Model Hallucinations Can Snowball](https://proceedings.mlr.press/v235/zhang24ay.html), 2024.
- [Gekhman et al. — Does Fine-Tuning LLMs on New Knowledge Encourage Hallucinations?](https://aclanthology.org/2024.emnlp-main.444/), 2024.
- [Farquhar et al. — Detecting Hallucinations in Large Language Models Using Semantic Entropy](https://www.nature.com/articles/s41586-024-07421-0), 2024.
- [Advancing Persian LLM Evaluation](https://aclanthology.org/2025.findings-naacl.147/), 2025.
- Official documentation: [Transformers generation configuration](https://huggingface.co/docs/transformers/main_classes/text_generation), [vLLM reproducibility](https://docs.vllm.ai/en/latest/usage/reproducibility/), [batch invariance](https://docs.vllm.ai/en/latest/features/batch_invariance/), [OpenAI Structured Outputs](https://developers.openai.com/api/docs/guides/structured-outputs).
