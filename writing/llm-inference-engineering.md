---
layout: article
lang: en
author: "Mohammad Shojaei"
article_kind: essay
show_article_header: false
title: "LLM Inference Engineering: Beyond Just Running a Model"
description: "Six practical inference engineering interview scenarios covering GPU memory, MoE, speculative decoding, scheduling, capacity and prefix caching."
excerpt: "Six practical inference engineering interview scenarios covering GPU memory, MoE, speculative decoding, scheduling, capacity and prefix caching."
date: "2026-12-24T00:00:00Z"
permalink: /writing/llm-inference-engineering/
nav_exclude: true
image: /assets/img/social-card.png
feed:
  excerpt_only: true
tags: []
published_article: true
seo:
  type: BlogPosting
---

# LLM Inference Engineering: Beyond Just Running a Model

Getting an LLM to run on your GPU is one thing. Getting it to serve multiple users without running out of memory, slowing down or wasting hardware resources is a completely different engineering problem.

Yesterday, I posted six inference engineering interview challenges in our [AI Engineers community](https://t.me/LLMEngineers). The questions gradually moved from basic GPU memory management to debugging a distributed inference service.

There's a common thread connecting all six: understanding what the GPU is actually doing when an LLM generates a response.

## 1. Your model fits on the GPU. Your workload doesn't.

Suppose you've loaded a 4-bit quantized 31B model that occupies around 20 GB on a GPU with 24 GB of VRAM.

Everything works fine until 20 users start sending long prompts simultaneously. Suddenly, you're getting out-of-memory errors.

The model hasn't become any bigger. So what's consuming the memory?

When you send a prompt to an LLM, it first processes your input tokens. This phase is called **prefill**. It then generates the response token by token, during a phase called **decode**.

Here's the interesting part: generating a new token requires information about previous tokens. Recomputing all that information at every generation step would be wasteful, so the inference engine keeps the Key and Value representations of previous tokens in memory.

That's the **KV Cache**. You're essentially spending memory to avoid repeating computation.

For a conventional full-attention transformer, you can estimate its size using:

`KV Cache = 2 × layers × KV heads × head dimension × bytes per element × cached tokens`

The two comes from Key and Value. The token count includes the retained input and generated tokens across active requests.

Suppose your model needs 128 KiB of KV memory per token. Here's what happens when each user has 4,096 cached tokens:

| Active requests | KV Cache |
|---:|---:|
| 1 | 512 MiB |
| 4 | 2 GiB |
| 8 | 4 GiB |
| 20 | 10 GiB |

These are illustrative numbers, not measurements of a specific model. But you can already see the problem.

And we haven't accounted for intermediate computations, temporary buffers or CUDA runtime overhead yet.

Another detail worth remembering: **4-bit weights don't imply a 4-bit KV Cache.** Weight quantization and cache quantization are separate decisions.

Engines like vLLM manage KV memory in blocks using [PagedAttention](https://arxiv.org/abs/2309.06180). This reduces memory fragmentation and allows the scheduler to manage requests within a bounded cache pool.

Depending on the engine, you can also reduce context limits, quantize the cache, queue requests or offload some cached data to RAM. Offloading saves GPU memory but introduces data-transfer overhead.

The interesting interview question isn't just what caused the OOM. It's how you'd design the service so that excessive demand results in controlled queueing rather than a crashed process.

## 2. A 35B model with 3B active parameters is still a 35B model

Model names such as `Qwen4-35B-A3B` can be misleading if you're unfamiliar with the architecture.

The 35B describes the total parameter count. The A3B describes approximately how many parameters participate in processing an individual token.

In a **Mixture of Experts (MoE)** architecture, a router selects a subset of specialized neural networks, called experts, for each token. Instead of running every expert, the model runs the selected ones.

Imagine a program with 35 GB of resources that only accesses 3 GB during a particular operation. That doesn't mean the entire program requires just 3 GB of storage.

Same idea here.

At four bits per parameter, the raw weights of a hypothetical 35B model alone require around 17.5 GB. That's before quantization metadata, KV Cache and runtime allocations.

| Total parameters affect | Active parameters affect |
|---|---|
| Weight storage | Computation per token |
| Model residency | Selected weight reads |
| Hardware capacity requirements | Potential inference efficiency |

You can keep some experts in system RAM and transfer them when needed. This is called **expert offloading**.

But transferring weights isn't free. With multiple users, different tokens can activate different experts, potentially increasing the amount of weight data accessed during each batch.

And no, a 35B-A3B model isn't automatically as fast as a dense 3B model. Attention, routing, memory bandwidth, kernel efficiency and batching still matter.

The distinction to remember is between **how much the model stores and how much work it performs**.

## 3. Generating several tokens without waiting for several generation steps

Autoregressive generation is inherently sequential. You normally need the current token before you can generate the next one.

This makes decode particularly interesting from a performance engineering perspective.

What if a cheap model could guess the next few tokens, and the expensive model could check them together?

That's the idea behind **Speculative Decoding**.

A smaller draft model proposes a sequence of tokens. The target model evaluates those candidates in a single forward pass. Accepted tokens become part of the output, while rejected candidates are corrected using the verification algorithm.

With the appropriate lossless verification procedure, the output distribution remains that of the target model.

The [DFlash paper](https://arxiv.org/abs/2602.06036) extends this approach using block diffusion to draft multiple tokens in parallel.

But speculative decoding isn't a universal speed multiplier.

Imagine paying for an extra model that proposes eight tokens, only for the target model to reject most of them. You've introduced additional computation without eliminating much sequential work.

The useful quantities are the number of accepted tokens per verification step, the cost of drafting and the cost of verification.

This also explains why impressive single-user speculative decoding benchmarks don't necessarily translate into equally impressive multi-user serving results.

If your GPU is already busy processing large batches, the additional computation may cancel out the benefit.

I'd benchmark speculative decoding under the actual production workload before enabling it by default.

## 4. Why one long prompt can ruin someone else's streaming experience

Imagine a chatbot that's responding smoothly to several users. A few new users upload documents containing 32,000 tokens, and suddenly everyone else's responses start arriving with noticeable pauses.

The existing requests aren't necessarily running out of memory. They're competing with a different kind of work.

Prefill processes many input tokens together and can require substantial computation. Decode repeatedly generates small amounts of output while accessing model weights and cached attention state.

When both phases share the same GPU, a large prefill operation can delay ongoing decode operations.

This is called **Prefill-Decode Interference**.

Before optimizing it, you need to distinguish three latency metrics:

| Metric | What you're measuring |
|---|---|
| TTFT | Time until the first output token |
| ITL | Delay between consecutive tokens |
| TPOT | Average time per output token after the first |

In this scenario, users are primarily experiencing worse ITL. Their responses have already started, but generation is becoming irregular.

vLLM uses **Continuous Batching**, allowing requests to join and leave the active batch during generation.

It also supports **Chunked Prefill**, which breaks large prefill operations into smaller chunks so that ongoing decode requests can continue making progress.

One important tuning parameter is `--max-num-batched-tokens`.

A smaller token budget can improve streaming responsiveness at the expense of slower processing of long prompts. A larger budget can improve prefill efficiency but increase interference.

The [vLLM optimization guide](https://docs.vllm.ai/en/stable/configuration/optimization/) is a good starting point for understanding this trade-off.

For larger deployments, separating prefill and decode onto different GPU workers is another option. That's called disaggregated serving, and it introduces its own challenge: transferring KV state between workers.

## 5. How many users can a single GPU actually serve?

Suppose the product team wants to serve 1,000 users with a 35B MoE model on a single RTX A6000 with 48 GB of VRAM.

I'd resist the temptation to immediately calculate how many copies of the KV Cache fit into memory.

First, what does 1,000 users mean?

A thousand registered users sending occasional messages is a completely different workload from a thousand simultaneously active generation requests.

You need to know the peak request rate, concurrency, input and output lengths, traffic bursts and acceptable latency.

Then there's another distinction: memory capacity versus memory bandwidth.

Capacity tells you how much data fits in VRAM. Bandwidth tells you how quickly the GPU can access it.

Small-batch decode is often limited by the speed at which the GPU reads model weights. With longer contexts, reading KV state can become a significant bottleneck too.

Batching allows the GPU to reuse weight reads across multiple requests, improving aggregate throughput. But each generation step can also take longer.

Here's an illustrative example:

| Concurrent users | Tokens/s per user | Total tokens/s |
|---:|---:|---:|
| 1 | 60 | 60 |
| 4 | 45 | 180 |
| 16 | 20 | 320 |
| 32 | 12 | 384 |

The server is doing more useful work overall, yet each individual user receives a slower response.

That's the **latency-throughput trade-off**.

As batches grow, the GPU may also become compute-bound rather than bandwidth-bound. MoE routing and inefficient kernels can introduce further limitations.

This is why theoretical matrix multiplication complexity isn't enough to predict practical inference performance. You need to understand the shape of the computation and how efficiently the hardware executes it.

Capacity planning should start with a performance target, not a GPU specification.

For example, if your requirement is that 95% of requests receive their first token within two seconds, measure how much traffic the system can sustain while meeting that target.

## 6. Prefix caching is enabled. Nothing got faster.

This is probably my favorite interview scenario because it tests whether someone can debug a production optimization rather than simply explain it.

Suppose your agent sends the same long system prompt with every request.

Instead of recomputing that shared portion repeatedly, the engine can reuse its previously calculated KV state. vLLM calls this [Automatic Prefix Caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/).

The catch is that the prefix must match at the token level. Semantic similarity doesn't count.

Consider these two prompt structures:

- System instructions → user identifier → user question
- User identifier → system instructions → user question

The first structure gives requests a potentially reusable prefix. In the second, a changing identifier can invalidate most of that opportunity.

Now suppose prefix caching is enabled, but TTFT hasn't improved.

The first thing I'd check is the prefix cache hit rate, separately for each serving replica.

In Prometheus, for vLLM versions exposing these counters, that can look like:

`rate(vllm:prefix_cache_hits_total[5m]) / rate(vllm:prefix_cache_queries_total[5m])`

A low hit rate could indicate dynamic timestamps, changing tool definitions, different chat templates, cache eviction or requests being distributed across replicas with independent caches.

Even identical requests may miss when they arrive before the cache has warmed up. Cache isolation between tenants can also intentionally prevent reuse.

If the hit rate is high, I'd stop blaming the cache and break TTFT down into its components: queueing, remaining prefill work, scheduling and network overhead.

Prefix caching saves input-processing work. It doesn't magically accelerate everything else in the request lifecycle.

## How I'd learn this stuff

You don't need a cluster of expensive GPUs. A small model running locally with llama.cpp or vLLM is enough to start developing the right intuition.

Try increasing context length while monitoring memory usage. Then increase concurrency and compare individual generation speed with total throughput. Send long and short prompts together and watch ITL. Finally, experiment with identical and slightly modified prompt prefixes.

For each experiment, change one variable and record what happens.

The point isn't to memorize the KV Cache formula or a collection of vLLM flags. It's to develop a mental model of the system that lets you explain unfamiliar behavior.

In an interview, that means identifying the likely bottleneck, explaining its mechanism, choosing a metric to verify your hypothesis and discussing the cost of your proposed solution.

That's a useful starting point for inference engineering.

For the deeper technical material, I've separated the subject into two chapters of [LLM Engineering in Action](https://mshojaei77.github.io/book/):

- **Chapter 22 — LLM Inference Fundamentals and Optimization:** GPU architecture, numerical precision, attention kernels, KV Cache internals, quantization, speculative decoding and performance profiling.
- **Chapter 23 — High-Performance LLM Serving:** scheduling, distributed inference, cache management, benchmarking, capacity planning and production serving architecture.

This article is the interview-oriented entry point. Those chapters develop the engineering details behind these problems.

## References

- [Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)
- [Paper: Fast Inference from Transformers via Speculative Decoding](https://arxiv.org/abs/2211.17192)
- [Paper: DFlash — Block Diffusion for Flash Speculative Decoding](https://arxiv.org/abs/2602.06036)
- [Documentation: vLLM Optimization and Tuning](https://docs.vllm.ai/en/stable/configuration/optimization/)
- [Documentation: vLLM Automatic Prefix Caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/)
- [Repository: llama.cpp](https://github.com/ggml-org/llama.cpp)
