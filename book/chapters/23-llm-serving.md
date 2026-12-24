---
layout: book-chapter
lang: en
book_id: llm-engineering
chapter_number: 23
book_order: 23
book_status: published
title: "High-Performance LLM Serving"
description: "runtimes, TTFT, TPOT, ITL, throughput, batching, PagedAttention, prefix caching, RadixAttention, chunked prefill, scheduling, fairness, tensor parallelism, pipeline parallelism, data parallelism, expert parallelism, context parallelism, disaggregation, KV routing, goodput, capacity, token economics"
permalink: /book/v31/llm-serving.html
nav_exclude: true
---
# Chapter 23 — High-Performance LLM Serving

*Part VI — LLM Inference Engineering · Curriculum V3.1 · Edition: December 2026*

**Central question.** How can language-model inference be scheduled, batched,
distributed, and operated to serve realistic workloads while satisfying quality,
latency, throughput, and cost requirements?

**Learning objectives.** Explain the architecture of a serving engine; measure
and interpret serving performance precisely; understand continuous batching,
paged KV management, and prefix caching; choose parallelism strategies; evaluate
prefill–decode disaggregation; compare runtimes with reproducible evidence; plan
capacity from measured goodput; diagnose serving pathologies; and justify
architecture decisions economically.

**Prerequisites and ownership.** This chapter applies Chapter 22's execution
model (prefill/decode physics, KV sizing, roofline, quantization, speculation)
without re-deriving it. Request lifecycle, scheduling, allocation, distribution,
benchmarks, capacity, and economics are owned here. Capability-based model
selection ("which model should answer?") belongs to Chapter 7; this chapter
routes *execution* ("which replica should run it?"). Generic API/web/Kubernetes
administration is out of scope; only inference-specific resource mechanics are
taught.

**Running example.** The Chapter 22 document assistant grows: one engineer → a
team → an organization. Same model family, same quality bar, radically different
systems problem at each stage.

---

## 23.1 From model execution to inference serving

Ten users now submit requests to one model. Calling `model.generate()` ten times
in a loop is correct and catastrophically inefficient: each call re-reads all
weights for one sequence (Chapter 22's bandwidth floor, paid ten times), finished
calls hold memory until the longest finishes, and a single 32K-token prompt
stalls everyone. A **serving engine** exists to amortize weights across users,
recycle memory the instant a request finishes, and keep interactive streams
smooth while heavy prompts pass through.

**Vocabulary.** A **request** is one API call. A **sequence** is one generating
token stream (a request with `n=4` samples owns four sequences). A **session** is
a multi-turn conversation whose turns share history. **Workers** execute model
shards on GPUs; a **replica** is a complete model instance (possibly sharded
across several GPUs); the **scheduler** decides, every iteration, which sequences
advance; the **memory manager** owns the KV pool; the **runtime** wires kernels,
samplers, and communication together.

**The life of a request.**

```
client ─TLS─► gateway (auth, quotas, token budgets)
                │
                ▼
        router (model alias, replica health, queue depth, prefix locality)
                │
                ▼
   ┌──────────────────────── serving replica ────────────────────────┐
   │ 1 tokenize + apply pinned chat template                         │
   │ 2 admit / queue (bounded; token-aware)                          │
   │ 3 scheduler iteration: mix decode steps + (chunked) prefill     │
   │ 4 prefill: reuse cached prefix blocks; compute the rest         │
   │ 5 decode loop: append KV, sample, detokenize incrementally      │
   │ 6 stream tokens (SSE); watch for client disconnect              │
   │ 7 finish (EOS/stop/limit) or cancel → free KV blocks            │
   │ 8 emit usage + latency metrics; optionally retain prefix blocks │
   └──────────────────────────────────────────────────────────────────┘
```

Tokenization and detokenization are CPU work on the critical path; incremental
detokenization matters because a token's text can depend on neighbors
(byte-fallback pieces). **Streaming** sends tokens as Server-Sent Events; proxies
must not buffer them, or measured TTFT becomes proxy latency. **Cancellation**
must propagate: when a client disconnects, the engine should stop generating and
reclaim blocks — otherwise you pay for orphaned answers. **Resource reclamation**
is the quiet hero: the instant a sequence ends, its KV blocks return to the pool
and a waiting request takes its slot. That sentence is continuous batching
(§23.4) and paged allocation (§23.5) in embryo.

---

## 23.2 Serving metrics and performance objectives

"Fast" is meaningless without a metric, a percentile, a workload, and a load
level. Define everything on a timeline:

```
arrival      queue           prefill        decode stream
  │── t_q ──│──── t_p ────│─Δ─│─Δ─│─Δ─│ … │─Δ─│ finish
  │                        ▲ first token         ▲ last token
  │◄────── TTFT ──────────►│
  │◄────────────────── E2E latency ──────────────────►│
                            Δ = inter-token gaps (ITL)
```

| Metric | Definition | User meaning |
|---|---|---|
| **TTFT** | arrival → first token delivered (includes queue + prefill + network) | initial wait |
| **ITL** | gap between consecutive streamed *events* | stream smoothness/jitter |
| **TPOT** | `(E2E − TTFT) / (N_out − 1)` | average per-token pace |
| **E2E latency** | arrival → final token | total task wait |
| **Queue time** | arrival → admission to the running batch | congestion |
| **Request throughput** | completed requests/s | capacity |
| **Input / output token throughput** | prompt tokens/s, generated tokens/s | prefill vs decode capacity |
| **Aggregate token throughput** | all tokens/s across users | hardware utilization proxy |
| **Per-request generation speed** | tokens/s within one stream | reading experience |
| **Concurrency** | requests in flight (queued + running) | load |

ITL and TPOT diverge when multiple tokens arrive per event (speculative decoding,
batched streaming): ITL measures events, TPOT measures tokens. Frameworks also
differ in where clocks start — server-side token timing excludes network and
proxy buffering; client-observed timing includes them. Report which you measured;
client timing is what users feel, server timing is what you can control.

*(Worked)* A request queues 120 ms, prefills 180 ms, then streams 200 tokens at
40 ms gaps: TTFT = 300 ms; E2E = 300 + 199×40 = 8,260 ms; TPOT = (8260−300)/199 =
40 ms. If a speculative engine delivers 3 tokens per 120 ms event, ITL = 120 ms
while TPOT stays 40 ms — a smoother *average* with chunkier *arrival*.

**Percentiles and tails.** Report p50, p95, p99 for TTFT, TPOT/ITL, and E2E.
Averages hide the users having a miserable time: one 32K prompt can leave p50
untouched while p99 ITL explodes. A **service-level indicator (SLI)** is the
measured quantity; a **service-level objective (SLO)** is the target, e.g.
"p99 TTFT < 1.0 s and p99 TPOT < 50 ms at the declared workload." SLOs must name
the workload — an SLO without a length distribution and arrival rate is
untestable.

**Goodput** is throughput that *satisfies the SLOs* [8]. *(Illustrative)* A
server completes 100 req/s but 30% miss the latency SLO: throughput 100, goodput
70. Pushing batch sizes to chase peak tokens/s almost always converts goodput
into badput. **Quality-adjusted goodput** goes further: requests that are timely
*and* correct. If 90% meet latency SLOs and 95% of those pass task-level quality
checks (Chapters 5–7's evaluation methodology), quality-adjusted goodput =
100 × 0.90 × 0.95 = 85.5 tasks/s. High token throughput ≠ high task throughput:
a reasoning model emitting 5,000 invisible thinking tokens per answer can top a
tokens/s leaderboard while completing few tasks per second. And cheap tokens ≠
cheap successes (§23.15): **cost per successful task** is the metric that
survives contact with a budget.

---

## 23.3 Workload characterization

Optimization begins with the workload, not the engine. Measure or declare:
input- and output-length *distributions* (usually heavy-tailed, not constants);
arrival process (mean rate *and* burstiness — real traffic is closer to bursty
Markov-modulated than to smooth Poisson); concurrency; shared-prefix structure;
streaming fraction; and multi-turn session patterns. Then classify:

| Profile | Input | Output | Arrival | Distinctive stress |
|---|---|---|---|---|
| **Interactive chat** | 100–2K, growing history | 50–500 | bursty, diurnal | TTFT + smooth ITL; multi-turn prefix reuse |
| **Enterprise RAG** | 2K–16K (shared system + retrieved docs) | 100–400 | business hours | prefill compute; shared-prefix caching; retrieval quality separate |
| **Document understanding** | 16K–128K+ | 200–1K | batchy | long-context KV; prefill stalls; chunking |
| **Reasoning-heavy** | 0.5–4K | 1K–30K incl. hidden reasoning | spiky | decode-dominated; budget by *total* generated tokens; time-to-first-*visible* token |
| **Autonomous agents** | 4K–64K, growing transcripts | short bursts × many calls | machine-speed loops | prefix reuse across steps; tool latency dominates E2E *task* time; strict tool-arg validation |
| **Offline extraction** | 1K–8K × millions | 50–300 | job deadline | cost/token; huge batches; latency irrelevant |

*(Profiles are illustrative planning templates — replace with your measured
distributions.)*

Reasoning workloads deserve special accounting: track total generated tokens,
visible tokens, and wall-clock separately where the API exposes them; treat long
reasoning jobs as a separate scheduling class when they interfere with chat.
Structured generation adds grammar-compilation and token-masking overhead on the
CPU/scheduler path (§23.11). Multimodal requests add media decode, vision-encoder
compute, and visual-token expansion *before* LLM prefill — a text-only token
count does not bound their cost.

**Why fixed-length synthetic benchmarks lie.** Constant 512-in/128-out prompts
exercise one scheduler path, one cache size, zero prefix diversity, and no
tail. Production mixes 200-token chats with 60K-token documents; the tail drives
preemption, chunking, and p99. Synthetic sweeps are excellent *controlled
experiments* (§23.13) and terrible *capacity proofs*. Always replay a realistic
length/arrival trace — vLLM's benchmark CLI can even replay timed public traces
such as Mooncake's conversation trace [13, 20].

---

## 23.4 Batching strategies

**Why batch at all.** Chapter 22's arithmetic: one decode step reads all weights
for one token; `B` sequences read the same weights for `B` tokens. Batching
multiplies weight reuse until the linear layers approach the compute roofline.
It is the single largest serving efficiency lever.

**Static batching** collects a fixed group and runs it until *every* member
finishes. LLM outputs vary wildly, so short requests sit idle holding slots:

```
static (batch of 4; lengths 32, 64, 256, 512 steps)
A ██████····························  done at 32, slot idle 480 steps
B ████████████······················  done at 64
C ████████████████████████████████··  done at 256
D ████████████████████████████████████████████████████████ 512
useful slot-steps = 864 / 2048 = 42%          (Worked)
```

**Dynamic batching** waits briefly to assemble a batch before starting — better
occupancy, added queue delay, still lockstep completion.

**Continuous batching** (iteration-level scheduling, introduced by **Orca**,
OSDI 2022 [1]) re-decides batch membership *every decode iteration*: when a
sequence emits EOS, its memory is freed and a waiting request joins at the next
iteration. Orca also contributed *selective batching* — batch the token-wise
linear ops across ragged sequences while running attention per-sequence — which
is how engines batch requests at different positions without padding.

```
continuous: A finishes → E enters immediately; C finishes → F enters
A ██████│E ████████████████│…
B ████████████│G ██████████│…
C ████████████████████████████████│H …
D ████████████████████████████████████████████████████████│…
slots stay full; utilization ≈ 100% while a queue exists (idealized)
```

Modern engines (vLLM, SGLang, TensorRT-LLM, TGI, and even Transformers'
continuous-batching serving [14]) implement variants of this idea; the research
contribution was the *granularity* (per-iteration, per-token), not merely
"batching."

**Three different knobs, often confused.** *Batch size* (sequences running
concurrently, e.g. vLLM `--max-num-seqs`); *scheduled-token budget* (total tokens
processed per iteration across prefill+decode, `--max-num-batched-tokens`); and
*padding policy* (ragged/varlen kernels avoid wasting compute on pad tokens —
modern engines are ragged by construction). Raising sequence count beyond what
the KV pool holds causes preemption thrash (§23.5), not more throughput.

**Head-of-line blocking.** Even with continuous batching, a long prefill
monopolizes an iteration and stalls everyone's decode — the pathology that
chunked prefill (§23.7) exists to fix. Batching trades per-user speed for
aggregate capacity (Chapter 22's B=32 example: 66 tok/s each, 2,126 tok/s total);
whether that trade is acceptable is an SLO question, not an engine question.

---

## 23.5 KV-cache allocation and PagedAttention

Chapter 22 sized the cache; this section manages it under churn.

**The contiguous-allocation problem.** Early engines reserved one contiguous
buffer per request sized for its *maximum possible* length. A request that might
reach 8K but generates 200 tokens wastes the reserved tail (**internal
fragmentation**); freed gaps between live buffers become unusable holes
(**external fragmentation**). The PagedAttention paper measured that existing
systems wasted the majority of KV memory under real workloads [2].

**PagedAttention** (vLLM, SOSP 2023 [2]) borrows OS virtual memory:

```
logical sequence:  [tok 0..15][tok 16..31][tok 32..47]…
                       │           │           │
block table:           7           2           19        ← per-request map
                       ▼           ▼           ▼
physical KV pool:  ┌──┬──┬──┬──┬──┬──┬──┬──┬──┬──┬──┐
                   │b0│b1│b2│…│b7│…│  │  │  │b19│… │
                   └──┴──┴──┴──┴──┴──┴──┴──┴──┴──┴──┘
blocks allocated ON DEMAND as the sequence grows; freed on completion
```

The pool is divided into fixed-size **blocks** (e.g., 16 tokens). Each request
owns a **block table** mapping logical positions to arbitrary physical blocks.
Consequences: internal waste is bounded by *less than one block per sequence*
(`block_size − 1` tokens), external fragmentation effectively vanishes, and
blocks can be **shared** — two requests with identical prefixes point at the same
physical blocks, with **reference counting** and **copy-on-write** when one
diverges. The paper reported 2–4× throughput improvements at equal latency on
its evaluated workloads versus then-current systems — a workload-specific
result, not a universal multiplier.

**Block-size trade-off.** Small blocks minimize tail waste and enable finer
prefix sharing; large blocks shrink block-table metadata and kernel indirection.
16 is a common default; engines expose it (vLLM `--block-size`) and some
backends constrain it.

**Cache pressure, preemption, and the OOM distinction.** When the pool fills,
the scheduler *preempts*: it evicts a running sequence's blocks and either
**recomputes** them later (re-prefill; vLLM V1's default `RECOMPUTE` mode [13])
or **swaps** them to host memory where supported. Preemption is visible as
latency spikes and a rising preemption counter — *not* as a crash. A true CUDA
out-of-memory error is a different failure: weights + workspaces + activations
exceeded physical memory, often from an over-aggressive memory-utilization
setting, a competing process, or an activation spike. Diagnose them separately:
preemption → reduce concurrency/context or add cache capacity; OOM → fix the
static budget. Offloading inactive blocks to CPU/NVMe (LMCache, Mooncake-style
tiering [15, 16]) extends capacity only when reload beats recompute — measure
transfer time against prefill time before enabling it on a latency-sensitive
path.

**PagedAttention ≠ FlashAttention.** FlashAttention (Chapter 22) is an attention
*kernel* that avoids materializing scores; PagedAttention is a *memory allocator*
plus attention kernels that read paged layouts. They compose: modern engines run
FlashAttention/FlashInfer-style math over paged blocks.

---

## 23.6 Prefix caching and reusable computation

Many workloads re-send enormous identical prefixes: system prompts, tool
schemas, few-shot blocks, retrieved documents, growing agent transcripts.
**Prefix caching** retains computed KV blocks for seen token prefixes so later
requests skip that prefill entirely. It is *not* response caching — the model
still generates a fresh answer; only internal state is reused.

**Mechanisms.** vLLM's automatic prefix caching hashes each full block over
*(parent block hash, block tokens, extras)* — extras include LoRA adapter ID,
multimodal input hashes, and an optional `cache_salt` [17]. Matching walks the
chain from the first block; only **full blocks** are cached, so up to
`block_size − 1` trailing tokens are recomputed. Since v0.11 the default hash is
SHA-256 (collision-resistant); `sha256_cbor` gives cross-version reproducible
hashes, and non-cryptographic options trade a documented multi-tenant risk for
speed [17]. SGLang's **RadixAttention** [3] instead maintains a token-level
**radix tree** (prefix tree) over cached sequences, so partial, non-block-aligned
overlaps still hit — advantageous for branching, messy agent histories.

```
shared prefix P (2,000 tok) ──► blocks b0..b124 (warm)
request 1: P + q1 ─► reuse 125 blocks, prefill only q1
request 2: P + q2 ─► reuse 125 blocks, prefill only q2
one edited token inside P ─► every block AFTER the edit invalidates
```

*(Worked)* 100 requests share a 2,000-token system prefix and carry 100 unique
tokens each. Uncached prefill: 100×2,100 = 210,000 tokens. Cached: 2,000 +
100×100 = 12,000 tokens — a **94.3% prefill reduction** (2,000 = 125×16 blocks,
perfectly aligned). Decode cost is untouched: all 100 answers still generate
token-by-token, reading the full cached context every step. Prefix caching
attacks TTFT and prefill compute, never the decode bandwidth floor.

**Hit rate and cached-token ratio.** Measure `rate(hits)/rate(queries)` per
replica *and* the fraction of prompt tokens actually served from cache — a high
block-hit rate on tiny prefixes can coexist with negligible savings. Silent
killers: timestamps, request IDs, or nondeterministic JSON key order at the
*start* of the prompt (the first block's hash changes and everything downstream
misses); any one-token edit mid-history; eviction under KV pressure (LRU deletes
warm prefixes before reuse); and round-robin routing scattering a session across
cold replicas (§23.12).

**Identity and isolation.** A cache key must bind model revision, tokenizer,
chat template, adapter identity, and multimodal content — two LoRA adapters must
never share blocks. Across tenants, shared blocks create a **timing side
channel**: faster TTFT reveals that a guessed prefix exists in someone else's
prompt. CVE-2025-46570 documented exactly this for vLLM < 0.9.0 (patched; CVSS
2.6) [18]. Mitigate with a gateway-injected per-tenant `cache_salt` (never
client-supplied); note vLLM's own caveat that salting is not a complete security
boundary for hostile tenants in one process — use separate instances for strict
isolation [17, 19].

**Adjacent caches, distinct concepts.** *Response caching* returns a stored
answer (no generation). *Semantic caching* matches by embedding similarity
(approximate; a quality risk). *Multimodal preprocessing caches* store processed
media/encoder outputs so repeated images skip re-encoding — vLLM enables
processor and IPC caching automatically [13]. They compose with KV-prefix
caching but answer different questions.

---

## 23.7 Scheduling and chunked prefill

**The interference problem.** Continuous batching mixes phases in one engine.
A 32K-token prefill is hundreds of milliseconds of dense GEMM; while it runs,
every decoding user's stream freezes. p99 ITL spikes; TTFT for short requests
behind it spikes too — head-of-line blocking at iteration granularity.

**Chunked prefill** (Sarathi-Serve, OSDI 2024 [4]; earlier Sarathi [5]) slices
long prefills into chunks and interleaves them with ongoing decodes under a
per-iteration **token budget**, producing near-uniform iteration times
("stall-free" schedules). vLLM V1 enables it by default: each iteration schedules
all pending decode tokens first, then fills the remaining
`--max-num-batched-tokens` budget with prefill tokens, chunking any prompt that
does not fit [13].

```
unchunked:  D D D │██████████ 32K prefill (~1–2 s, illustrative) ██████████│ D D D
                  └── every stream stalls here ──┘
chunked (budget 2048, 20 decodes running):
            [20 D + 2028 P] [20 D + 2028 P] … ×16 iterations
            each iteration ≈ tens of ms → streams keep flowing
```

*(Worked)* 32,768 prefill tokens / 2,028 per iteration ≈ 16 iterations; decode
gaps stay near the normal step time instead of one multi-second stall.

**Tuning the budget.** Smaller `max_num_batched_tokens` (512–2048) → smoother
ITL, slightly worse TTFT for huge prompts and lower peak prefill efficiency.
Larger (4096–16384+) → better prefill throughput and long-prompt TTFT, chunkier
decode. vLLM's documentation recommends >8192 for pure-throughput small-model
serving [13]. There is no universally optimal value: it is a dial between two
SLOs. When chunked prefill is *disabled*, the budget must exceed
`max_model_len` or the engine cannot schedule a maximal prompt at all [13].

**Policy space.** FCFS is simple and starvation-free but lets long jobs stall
short ones. Decode-prioritized (vLLM V1's default) protects streams. Length-aware
and deadline-aware policies (FastServe's skip-join MLFQ preemption [6];
SLO-aware schedulers) approximate shortest-remaining-processing-time to cut mean
latency — at the cost of needing length predictions and risking starvation of
long jobs unless aging/fairness bounds are added. **Fairness** across tenants
requires per-tenant concurrency caps, weighted shares, or separate pools;
define starvation limits explicitly. **Admission control and backpressure**:
bound queues, enforce token budgets at the gateway, and fail fast (429/503)
rather than accumulating work users will abandon. **Cancellation** frees
capacity mid-flight. **Workload isolation** — separate pools for reasoning jobs
vs interactive chat — is often simpler and more robust than any clever mixed
policy.

---

## 23.8 Inference engines and runtime architecture

A checkpoint is numbers on disk; a serving stack is layers:

```
application / OpenAI-compatible API + gateway
  └─ scheduler (batching, chunking, preemption, priorities)
      └─ KV manager (paged pool, prefix cache, offload connectors)
          └─ runtime (model impl, sampler, CUDA Graphs/compile, parallelism)
              └─ kernel libraries (FlashAttention/FlashInfer, quantized GEMM)
                  └─ CUDA / ROCm / Metal / CPU + driver + hardware
```

**Version-specific comparison (verified December 2026; behavior changes
rapidly — re-verify on your pinned release).**

| Engine (version, date) | Hardware | Batching / prefix cache | Parallelism | Speculation | Structured / MM / LoRA | Notes |
|---|---|---|---|---|---|---|
| **vLLM 0.35.0** (Dec 8, 2026) [13, 21] | NVIDIA (CUDA 13 builds since 0.32), AMD ROCm, TPU, others | continuous + chunked prefill default; hash prefix cache default (SHA-256) | TP/PP/DP/EP; P/D via KV connectors | draft-model, n-gram, MTP/EAGLE-family | xgrammar structured; broad multimodal; multi-LoRA | default general-purpose choice; rich metrics/bench CLI; Python 3.11+ |
| **SGLang 1.0.1** (Dec 18, 2026) [22] | NVIDIA, AMD | continuous; RadixAttention token-level cache; HiCache tiering | TP/DP/EP; P/D | EAGLE-family, adaptive | strong structured/agent programs; MM; LoRA | agentic/shared-prefix workloads; v1.0 stabilized serving stack |
| **TensorRT-LLM 1.3.0** (Nov 20, 2026) [23] | NVIDIA only | in-flight batching; prefix reuse; tuned FP8/FP4 kernels | TP/PP/EP, multi-node | draft/MTP/EAGLE | structured; MM; LoRA | 1.3 removed the TensorRT engine backend — PyTorch is now the default/only backend; plan migrations accordingly |
| **llama.cpp** (rolling builds) [24] | CPU, CUDA, Metal, Vulkan, ROCm; RPC multi-host | server slots; per-slot prompt cache | layer offload; RPC split | lookup/self drafts | GBNF grammars; MM (mtmd); LoRA | GGUF k-quants; the consumer/edge path |
| **HF Transformers** (current) [14] | torch backends | continuous batching + serving now provided | device_map / TP basics | assisted generation | via processors | research/prototyping; dedicated engines still win on scheduler/kernels/ops |
| **ExLlamaV3** [25] | consumer NVIDIA (AMD progress) | dynamic batching (tabbyAPI) | flexible multi-GPU split | draft model | EXL3 trellis quantization | best-in-class low-bit single-user serving |
| **MLX / mlx-lm 0.33.x** [26a] | Apple silicon | single/few-stream; distributed via mx | multi-device | some draft support | quantized formats | unified-memory Macs; laptops to studios |

There is **no universal winner**: engines trade kernel depth, scheduler
sophistication, hardware breadth, and operational complexity. Benchmark
candidates on the *same* model revision, precision, lengths, concurrency, and
SLOs (§23.13). For Laboratory 6 we use **vLLM** (broad docs, first-class
benchmark CLI, default-on chunking/prefix caching) with **llama.cpp** as the
consumer-hardware alternative.

Two version-behavior notes that bite people: vLLM's `--gpu-memory-utilization`
semantics changed with the extensible KV cache (current stable documents
different defaults on CUDA/ROCm than older fixed-pool releases — set it
explicitly) [13]; and TensorRT-LLM's backend removal means pre-1.3 deployment
recipes do not carry forward [23].

---

## 23.9 Distributed inference and model parallelism

*Difficulty: intermediate; communication math advanced-optional.*

Two reasons to add accelerators: **capacity** (weights + cache do not fit) and
**throughput/latency** (one GPU cannot meet the SLOs). Five strategies, often
combined:

**Data parallelism (DP).** Full replicas; a router spreads requests. Zero
per-step communication; near-linear throughput scaling; memory duplicated;
cache locality is a routing problem (§23.12). *Default first move when the model
fits.*

**Tensor parallelism (TP).** Shard weight matrices *within every layer* across
`n` GPUs. Column-parallel shards split output features (each GPU computes part
of Q/K/V or MLP-up); row-parallel shards split input features and **all-reduce**
partial sums. A conventional Transformer layer performs ~2 collectives per layer
(attention output, MLP output); implementations vary in count and overlap.

```
TP=4, one MLP:   x ─► [W_up shard0]─┐
                 x ─► [W_up shard1]─┤ partial results
                 x ─► [W_up shard2]─┤ ALL-REDUCE (sum) ─► y
                 x ─► [W_up shard3]─┘
every layer, every step → interconnect is on the critical path
```

*Collectives:* **all-reduce** (sum across ranks, result everywhere),
**all-gather** (concatenate shards everywhere), **reduce-scatter** (sum, then
each rank keeps its slice), **all-to-all** (each rank sends distinct data to
each other rank — MoE dispatch). Ring all-reduce moves ≈ `2(n−1)/n · M` bytes
per rank for message size `M`; time ≈ that ÷ link bandwidth, plus per-collective
latency that dominates small messages.

*(Worked)* Llama-70B, TP=8, decode batch 32: activation message
`M = 32×8192×2 B = 0.5 MiB`; 160 all-reduces per step (80 layers × 2). Ring time
at 450 GB/s effective NVLink ≈ 2.0 µs each → 0.33 ms total, but ~160 × few-µs
launch/latency overheads add ~1–2 ms — comparable to the ≈ 2.6 ms compute floor
(70.55 GB FP8 ÷ 8 ÷ 3,350 GB/s). Over PCIe-class links (~50 GB/s effective),
transfer alone ≈ 2.9 ms *plus* overheads — communication exceeds compute.
**Rule:** TP inside an NVLink node; never span TP across ordinary Ethernet.

**Pipeline parallelism (PP).** Partition consecutive layers into stages across
GPUs/nodes; activations pass point-to-point. Lower bandwidth needs than TP, but
**pipeline bubbles** (idle stages awaiting microbatches) hurt low-batch decode
latency; microbatching fills the pipe at the cost of memory and scheduling
complexity. Use PP to cross slow interconnects; balance stages by measured time,
not layer count.

**Expert parallelism (EP).** Place MoE experts on different GPUs; tokens are
dispatched and returned via **all-to-all**. Scales massive MoE cleanly, but hot
experts create stragglers; expert replication and load-balancing (EPLB-style
placement) are active engineering areas [21].

**Context/sequence parallelism (CP).** Split the *sequence* and attention state
across GPUs (ring-attention-style) for 100K–1M+ contexts. Inference differs from
training: no backward pass, but the KV cache itself is distributed, and decode
requires coordinating one new token across all context shards. High
communication; reserve for genuinely long-context workloads.

```
DP:  [full model]×N, requests split      TP: every layer sharded, collectives/step
PP:  layers 0–39 → GPU0 → layers 40–79 → GPU1 (microbatches)
EP:  experts E0..E7 spread; all-to-all token dispatch/combine
CP:  tokens 0–64K → GPU0, 64K–128K → GPU1; distributed attention
```

**Why speedup is not proportional.** Collectives serialize with compute at small
batch; stragglers stall the group; memory skew (one rank's KV shard fills first)
caps concurrency; and one crashed rank can take down the whole TP/PP replica.
Combined layouts (e.g., TP=8 within a node × DP across nodes; TP×EP for MoE)
must respect the interconnect hierarchy. Memory math: sharding divides weights
and (with head-aligned sharding) KV per rank — Chapter 22's Case-A/B budgets
apply per rank, and the *smallest* rank's headroom governs.

---

## 23.10 Prefill–decode disaggregation

*Difficulty: advanced-optional.*

Co-located serving makes prefill and decode fight for the same SMs even with
chunking. **Disaggregation** runs them on separate pools: **DistServe** (OSDI
2024 [7]) showed that separating the phases lets each meet its own SLO
(TTFT vs TPOT) with independently chosen parallelism and hardware; **Splitwise**
(ISCA 2024 [8a]) demonstrated phase-splitting across machine types on Azure
traces; **Mooncake** (FAST 2025, best paper [16]) built Kimi's production
platform around a KVCache-centric disaggregated design with a pooled, tiered
KV store. Engines now ship the plumbing: vLLM/SGLang/TensorRT-LLM support P/D via
KV connectors and transfer libraries (NIXL, Mooncake Transfer Engine) [13, 22].

```
            ┌── prefill pool (compute-dense GPUs) ──┐
requests ─► │ chunked prefill; build KV for prompt  │
            └──────────────┬─────────────────────────┘
                           │ KV transfer (NVLink / RDMA)
            ┌──────────────▼─────────────────────────┐
            │ decode pool (bandwidth/capacity-rich)   │ ─► streams
            └─────────────────────────────────────────┘
```

**Transfer cost model.** After prefill, the prompt's KV must reach the decode
worker:

$$t_{\text{transfer}} \approx \frac{M_{\text{KV,prompt}}}{BW_{\text{link}}} + t_{\text{setup}}$$

*(Worked)* Llama-3.1-8B, 8K prompt, BF16 KV = 1.074 GB. Over 400 Gb/s RDMA
(~50 GB/s): ≈ 21.5 ms; at 25 GB/s effective: ≈ 43 ms. The same prompt's prefill
compute is ≈ 149 TFLOP → ≈ 0.38 s at 40% of H100 BF16 peak *(Worked)*. Transfer
adds ~6–11% to TTFT — acceptable if decode-pool ITL improves enough to matter.
Now halve the context to 512 tokens: KV = 67 MB, transfer ≈ 1.3 ms, but prefill
is only ~24 ms — setup latencies and queueing at two pools can dominate. On slow
networks (5 GB/s effective), the 8K transfer alone is ~215 ms: disaggregation
can be *worse* than co-location.

**When it pays.** Sustained mixed workloads where prefill interference is the
binding SLO problem; fleets large enough to size two pools independently;
fast fabrics; long shared prefixes that make KV a reusable, transferable asset
(Mooncake's pool). **When co-location wins.** Small fleets, short prompts, slow
interconnects, tight TTFT budgets, or operational simplicity. Disaggregation
does not eliminate interference — it moves it into networks, transfer queues,
and routing; shared storage and cache eviction become new failure domains, and
a failed transfer must fall back to re-prefill. Start co-located with chunked
prefill; disaggregate when measurements demand it.

---

## 23.11 Specialized serving workloads

Only the *serving* implications are owned here; reasoning/agent/multimodal
concepts live in their own chapters.

**Long context.** KV grows linearly (Ch. 22); prefill compute grows
quadratically in attention. Serve with chunked prefill, FP8 KV, prefix caching
of stable document blocks, and length-aware admission. Metric: TTFT *by length
bucket*, plus ITL of co-resident short requests (the interference tax).

**Reasoning models.** Output length is unpredictable and huge; budget *total*
generated tokens and wall-clock, expose time-to-first-visible-token, and
consider a separate pool so 20K-token thinking runs don't starve chat.
Speculation acceptance can be high on structured reasoning traces — measure.

**Grammar-constrained / structured output.** Engines compile a schema into a
token mask (xgrammar, outlines, GBNF). Costs: schema compilation (cache compiled
grammars!), per-step masking on the scheduler path, and possible batch
fragmentation. Syntactic validity ≠ semantic correctness — keep task-level
evaluation. Benchmark with structured workloads explicitly (vLLM ships a
structured-output benchmark suite [13]).

**Tool calling & agents.** Many short calls over a growing transcript: prefix
caching/RadixAttention is the dominant lever; cache-aware routing keeps turns on
warm replicas; E2E *task* latency includes tool execution, so optimize the loop,
not just the LLM call. Validate tool arguments outside the model; never replay
side-effecting tool actions on stream retry — use idempotency keys.

**Multimodal.** Measure media decode/resize, encoder forward, visual-token
expansion, and LLM prefill separately (vLLM's mm-processor benchmark does
exactly this [13]). Cap image counts/dimensions; processor and encoder caches
avoid re-encoding repeated media; consider separate encoder serving when vision
compute dominates. Text token limits do not bound media cost — enforce media
budgets at admission [19].

**MoE serving.** Expert parallelism with all-to-all; watch expert-load imbalance
and the batch-union bandwidth effect (Ch. 22.11); hot-expert replication and
placement rebalancing are the operational levers.

**Multi-LoRA.** One base model in VRAM; tiny adapters swapped/batched per
request. Adapter identity must join the prefix-cache key; adapter residency and
batch composition add scheduler constraints; dynamic adapter loading is a
privileged operation, not a public endpoint [19].

**Offline batch.** Maximize `max_num_seqs` and token budget, disable interactive
throttles, bucket by length to reduce ragged waste, use FP8/INT4, reuse shared
rubrics via prefix cache, run on cheap/preemptible capacity with checkpointed
retries. Metric: cost per million *useful* tokens against the job deadline.

---

## 23.12 Routing and inference resource management

Chapter 7 chooses *which model* answers; this section chooses *which replica
executes* and *whether to admit at all*.

**Routing signals, weakest to strongest.** Round-robin ignores everything.
Least-loaded uses queue depth. **Queue-aware** uses waiting requests and KV
pressure (`vllm:num_requests_waiting`, `vllm:kv_cache_usage_perc`).
**Token-aware** routing estimates a request's cost (input tokens, requested
max output) and places it where that cost fits — a 60K-token document should not
land on the replica already holding 90% KV usage. **KV/prefix-aware** routing
adds *affinity*: hash the prompt prefix (or consult replica KV-index events) and
prefer the replica holding warm blocks, while still respecting load so one hot
prefix doesn't melt a single replica. The Kubernetes Gateway API Inference
Extension standardizes this pattern [27]; Llumnix (OSDI 2024) showed live
*migration* of running requests across instances to defragment load and drain
nodes [9].

**Admission based on token budgets.** Requests-per-minute is blind to LLM cost:
100 requests × 100 tokens is 200× cheaper than 100 × 20K. Enforce per-tenant
input-token, max-output, and active-concurrency budgets at the gateway; verify
the checks are actually enabled (declaring limits in a proxy's metadata does
nothing unless enforcement is switched on), and keep the engine's
`max_model_len` as the final authority. **Load shedding**: bounded queues,
explicit timeouts, 429/503 with retry guidance — shedding early beats generating
answers nobody will read.

**Fairness and prioritization.** Per-tenant concurrency caps; weighted fair
scheduling or separate pools for interactive vs batch vs reasoning; starvation
limits for low-priority classes. For streaming, distinguish failure before any
output (safe to retry) from failure after partial output (retry may duplicate or
diverge — surface a terminal error; use idempotency keys for side effects).

**Warm-up, cold starts, scaling signals.** Loading tens of GB of weights plus
graph capture takes minutes; cache weights on fast local storage, keep warm
baseline replicas, and measure cold-start time as a release metric. Raw GPU
utilization is a *poor* autoscaler — bandwidth-bound decode reads ~100%
"utilized" while idle compute waits. Scale on waiting requests, queue latency,
KV saturation, token arrival rate, and SLO burn rate. Distinguish startup
(allow slow load), readiness (route only when ready), and liveness (never tie to
inference latency, or overload triggers restart loops) probes; drain streams
gracefully on shutdown. These are inference-resource mechanics, not generic
cluster administration.

---

## 23.13 Benchmarking methodology

**Three benchmark classes.** *Microbenchmarks* time one kernel or one forward
pass (Ch. 22). *Offline benchmarks* push a fixed dataset through the engine at
maximum batch — they measure capacity ceilings, not user experience. *Online
serving benchmarks* generate arrivals against a running server and measure
latency distributions under load.

**Open-loop versus closed-loop — and coordinated omission.** A closed-loop test
keeps `C` clients issuing the next request only after the previous completes;
when the server slows, the clients *politely slow down too*, hiding queueing
collapse. An open-loop test issues arrivals at a fixed rate (e.g., Poisson λ)
regardless of completions — exposing saturation. Worse, if a closed-loop harness
records latency only from when it *actually sends* (after waiting for a free
slot), it erases the queueing delay entirely: **coordinated omission** [28].
Record latency from the *scheduled* arrival time, or use a proper open-loop
generator.

**Protocol.** (1) Pin model revision, tokenizer, chat template, engine version,
driver, GPU SKU, and full CLI. (2) Warm up (exclude load, compilation, graph
capture; report cold start separately). (3) Sweep arrival rate open-loop; plot
goodput and p50/p95/p99 TTFT/TPOT/E2E versus offered load; find the knee where
tails diverge — that is saturation. (4) Repeat ≥ 3 trials; report variability;
use enough requests for credible p99 (hundreds minimum, thousands preferred).
(5) Never drop failures — timeouts and errors are results. (6) Sweep context
length, concurrency, and scheduler budgets *one at a time*. (7) Re-run quality
probes on every candidate (quantization/speculation especially). (8) Archive
raw JSON, workload fixtures, and the manifest.

**Tools (verified Dec 2026).** `vllm bench serve` (open-loop `--request-rate`,
`--max-concurrency`, random/sharegpt/prefix-repetition/timed-trace datasets,
`--save-result`) and `vllm bench throughput` / `bench startup` / `bench
mm-processor` [13]; SGLang's `python -m sglang.bench_serving` (comparable
online sweeps) [22]; NVIDIA **GenAI-Perf** (client-side TTFT/ITL/TPS against any
OpenAI-compatible endpoint; the AIPerf project is now the canonical home) [29];
**MLPerf Inference** (v5.1 added Llama-3.1-8B and DeepSeek-R1 tasks and an
*interactive* scenario with TTFT/TPOT constraints — the industry's audited
comparison point) [30]. Results across different models, precisions, lengths,
arrival processes, or engine versions are *incomparable* — most published
"engine X is N× faster" claims collapse under workload matching.

**Reporting template (required for every experiment).**

```
model+revision SHA | tokenizer+template | engine+version | GPU SKU×count | driver/CUDA
precision (weights/KV/activations) | full server CLI | parallelism layout
workload: dataset, input/output length distributions, arrival process+rate, concurrency cap
warm-up policy | trials | failure counts
results: p50/p95/p99 TTFT, TPOT, ITL, E2E; req/s; input/output tok/s; goodput@SLO
quality: task-suite scores vs baseline | cold-start time | raw artifacts path
```

---

## 23.14 Capacity planning

**Little's Law.** For any stable system in steady state,

$$N = \lambda \times W$$

`N` = mean in-flight requests, `λ` = mean arrival rate (req/s), `W` = mean
request duration (s). *Assumptions:* stability (arrivals ≈ departures over the
window), long-run averages; it says nothing about tails or bursts. It is an
identity, not a performance model — its power is forcing consistency between
rate, latency, and concurrency.

**Queued ≠ resident.** In-flight requests include *queued* requests (no GPU KV
yet), *prefilling* requests (partial KV), and *decoding* sequences (full prompt
KV + growing output). Sizing KV from total in-flight count overestimates;
sizing from active-sequence caps alone ignores queue growth. Model the three
populations separately.

**Complete worked example** *(Worked planning model; assumptions explicit, not
measurements)*. 70B chat API: λ = 200 req/s; 2,000 input / 300 output tokens
each → 400K input tok/s + 60K output tok/s offered. Assume queue 0.2 s, prefill
0.3 s, mean inter-token 40 ms → `W = 0.2 + 0.3 + 299×0.04 = 12.46 s` →
`N = 2,492` in flight: ≈ 40 queued, 60 prefilling, 2,392 decoding. Mean resident
KV tokens (uniform prefill progress ≈ half the prompt; uniform decode progress
≈ prompt + half the output): `60×1,000 + 2,392×2,150 = 5,202,800` tokens. At FP8
KV for 70B (163,840 B/token): ≈ **852 GB** of cache fleet-wide — a *mean
occupancy* estimate, not a safe limit (distributions, block rounding, per-rank
skew add margin).

Compute cross-check: dense linear work ≈ `2·P` per token →
`2×70.6e9×460,000 ≈ 64,952 TFLOP/s` before attention. At an assumed 40–50% of
H100's 1,979 dense-FP8 TFLOP/s, that is ≈ **66–83 GPUs** for the linear algebra
alone; decode bandwidth and communication may demand more. Treat this as a
sanity envelope, never a procurement number.

**The actual method: measured replica capacity.** Benchmark one full replica
with the target workload and joint SLOs. Suppose a 4-GPU replica sustains
**5 SLO-compliant req/s** at its chosen operating point *(illustrative)*.
Reserve 30% *spare* capacity (operate at ≤ 70% of measured): fleet =
`ceil(200 / (5×0.70)) = 58` replicas = **232 GPUs**. Contrast "add 30% capacity"
(`ceil(200/5 × 1.3) = 52` replicas): that runs at ~77% utilization — a different,
smaller safety margin. State which convention you use; do not double-count
headroom already embedded in the benchmark operating point. Add failure-domain
constraints: verify the surviving fleet absorbs traffic after a node loss.

**Bottleneck migration.** As you fix one limit, the next appears: more
concurrency → KV pressure → preemption; FP8 KV → capacity relief → bandwidth
relief → compute ceiling; more replicas → router/cache-locality problems.
Re-run the sweep after every change. Bursts need either spare capacity or
explicit shedding — Little's Law averages will not save you at the 99th
percentile of arrival.

**Calculator — `capacity.py`** (CPU-only; includes self-tests):

```python
#!/usr/bin/env python3
import math, argparse
def plan(lam, tin, tout, tq, tp, itl_s, kv_bytes_per_tok, replica_goodput, spare):
    if lam < 0 or tin < 1 or tout < 1 or min(tq, tp, itl_s) < 0 or kv_bytes_per_tok <= 0 or replica_goodput <= 0 or not 0 <= spare < 1:
        raise ValueError("invalid capacity assumptions")
    W = tq + tp + max(0, tout-1)*itl_s
    N = lam*W
    queued, prefilling = lam*tq, lam*tp
    decoding = lam*(max(0,tout-1)*itl_s)
    resident = prefilling*tin/2 + decoding*(tin + tout/2)   # uniform-progress means
    kv_gb = resident*kv_bytes_per_tok/1e9
    replicas = math.ceil(lam/(replica_goodput*(1-spare)))
    return dict(W_s=W, in_flight=N, queued=queued, prefilling=prefilling,
                decoding=decoding, resident_tokens=resident, kv_GB=kv_gb,
                replicas=replicas)
def cost_per_1M_out(c_hour, tok_s): return c_hour*1e6/(3600*tok_s)
def cost_per_success(c_attempt, p_success, c_fallback):
    if not 0 < p_success <= 1 or min(c_attempt, c_fallback) < 0:
        raise ValueError("invalid cost assumptions")
    return (c_attempt + (1-p_success)*c_fallback)/p_success
def selftest():
    r = plan(200,2000,300,0.2,0.3,0.04,163840,5,0.30)
    assert abs(r["W_s"]-12.46)<1e-9 and abs(r["in_flight"]-2492)<1e-6
    assert abs(r["kv_GB"]-852.4)<0.5 and r["replicas"]==58
    assert abs(cost_per_1M_out(4.0,1000)-1.111)<0.001
    assert abs(cost_per_success(0.03,0.50,0.25)-0.31)<1e-9
    print("selftest OK")
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--lam", type=float, default=200); p.add_argument("--tin", type=int, default=2000)
    p.add_argument("--tout", type=int, default=300); p.add_argument("--tq", type=float, default=0.2)
    p.add_argument("--tp", type=float, default=0.3); p.add_argument("--itl", type=float, default=0.04)
    p.add_argument("--kv-bytes", type=float, default=163840)
    p.add_argument("--replica-goodput", type=float, required=False, default=5)
    p.add_argument("--spare", type=float, default=0.30)
    a = p.parse_args()
    if a.selftest: selftest()
    else:
        for k,v in plan(a.lam,a.tin,a.tout,a.tq,a.tp,a.itl,a.kv_bytes,a.replica_goodput,a.spare).items():
            print(f"{k}: {v:,.2f}" if isinstance(v,float) else f"{k}: {v}")
```

Replace the assumed `tq/tp/itl` and `replica_goodput` with *your* Lab-6
measurements before believing any output.

---

## 23.15 Token economics and quality-adjusted serving

**Cost primitives.** Accelerator-hours are the unit of self-hosted cost. With
sustained output throughput `T` (tok/s) over the *billed* window at `C_hour`
($/hr for the whole replica):

$$C_{\text{1M output}} = \frac{C_{\text{hour}} \times 10^6}{3600 \times T}$$

*(Illustrative)* Two GPUs at $2.00/GPU-hr sustaining 1,000 output tok/s →
**$1.11 per 1M output tokens** ($2,880 per 30-day month) — excluding CPU,
network, storage, idle troughs, and retries. Always use *sustained billed-interval*
throughput, never peak benchmark throughput: idle nights are billed too.
Input-token cost is usually lower (prefill amortizes), but reasoning tokens are
output tokens you pay for and users never see — track them separately.

**Cost per successful task.** With per-attempt cost `c`, task success
probability `p`, and additional cost `f` per failed attempt, the following ratio counts only primary-attempt successes. It assumes the extra cost does not itself produce a counted success:

$$C_{\text{success}} = \frac{c + (1-p)\,f}{p}$$

If fallback resolves a fraction `q` of primary failures, use denominator `p + (1-p)q` instead; measure fallback cost and quality separately. Do not count fallback successes as failures.

*(Worked)* Model A: $0.03/attempt, p = 0.50, f = $0.25 → **$0.310/success**.
Model B: $0.05/attempt, p = 0.95, f = $0.25 → **$0.066/success**. B costs 67%
more per attempt and is **4.7× cheaper per success**. The cheapest model per
token is routinely the most expensive model per outcome. Quality-adjusted
goodput tells the same story in throughput units: at 100 req/s with 90% SLO
attainment, assuming the stated success rates hold among timely requests, A yields 100×0.9×0.5 = 45 successful tasks/s; B yields 85.5.

**Utilization and break-even.** Self-hosting amortizes fixed GPU cost over
volume. *(Illustrative)* $2,880/month of GPUs versus an API at $10 per 1M output
tokens breaks even at 288M output tokens/month ≈ **111 tok/s sustained average**
— achievable only with real, sustained traffic. Low/spiky volume, frontier
proprietary models, or zero-ops preferences favor APIs; high sustained volume,
data residency, custom adapters, or cache/latency control you cannot buy favor
self-hosting. Compute break-even with *your* measured utilization and prices;
this book invents no cloud prices.

**The cost of misses.** Cache misses re-pay prefill; preemptions re-pay decode;
retries re-pay everything; over-provisioning pays for idle; under-provisioning
pays in SLO violations and abandoned users. Track cost per 1M *useful* tokens
and per successful task as first-class dashboards, next to p99.

---

## 23.16 Serving diagnosis and optimization methodology

Change one variable at a time; verify against workload-specific SLOs and
quality; keep the regression gate (reject changes that violate predeclared
quality, error-rate, or joint-latency targets even when throughput improves).

| Symptom | Likely causes | Measure | Experiment / intervention | Trade-off / regression risk |
|---|---|---|---|---|
| High TTFT, normal TPOT | queueing; uncached prefill; cold replicas | split queue vs prefill time; APC hit rate; prompt lengths | prefix caching + affinity routing; more prefill capacity; chunk budget ↑ | TTFT↑ vs ITL; cache isolation |
| High ITL/TPOT, normal TTFT | decode bandwidth; prefill interference; KV pressure | batch size; KV usage; unchunked long prompts | chunk budget ↓; FP8 KV; speculation at low batch | long-prompt TTFT↑; spec quality checks |
| Good mean, terrible p99 | mixed lengths; replica imbalance; eviction | per-replica traces; length buckets | length-aware routing; separate pools; chunking | complexity; fairness |
| Low aggregate throughput | small batches; launch overhead; conservative limits | running seqs; token budget; timeline gaps | raise max-num-seqs/budget to KV limit; graphs | tail latency; preemption |
| High GPU util, poor goodput | bandwidth-bound at oversized batch | achieved GB/s; SLO attainment vs batch | reduce batch to SLO knee; quantize bytes | peak tokens/s ↓ (goodput ↑) |
| Low GPU util | queue empty; CPU/tokenizer bound; proxy buffering | arrival rate; CPU profile; SSE path | fix client/proxy; admission upstream | none if truly idle |
| Excessive queueing | arrival > capacity; unbounded queues | queue time; waiting count | token-aware admission; shed 429; scale replicas | rejected traffic |
| Frequent preemptions | KV pool too small for admitted seqs | preemption counter; KV usage | ↓ max-num-seqs/context; FP8 KV; more memory | concurrency ↓ |
| Cache thrashing | hot prefixes evicted under pressure | hit rate vs KV usage | more cache headroom; pin hot prefixes; tiering | offload latency |
| Prefix hits ≈ 0 | timestamps/IDs early; JSON order; round-robin | hits/queries per replica; prompt diff | deterministic serialization; stable prefix order; affinity | routing complexity |
| Long ctx hurts everyone | unchunked prefill; KV hogging | ITL during long prefills | chunking; separate long-doc pool | long-doc TTFT ↑ |
| Unfair tenant share | one tenant monopolizes slots | per-tenant running/queued | per-tenant caps; weighted fairness | top tenant throughput ↓ |
| Distributed comm bottleneck | TP over slow links; stragglers | NCCL timelines; per-rank times | TP within NVLink; PP across nodes; rebalance | layout migration cost |
| Expert imbalance (MoE) | hot experts; poor placement | per-expert token counts; all-to-all times | EPLB rebalancing; expert replication | memory; migration |
| Unexpectedly expensive requests | reasoning blowups; huge n; media bombs | per-request token/media accounting | budgets: max tokens, n, media caps | capability limits |
| Regression after upgrade | scheduler/default changes; kernel switches | diff release notes; A/B same workload | pin versions; canary + rollback | release velocity |

---

## 23.17 Practical laboratory — Laboratory 6, Part 2: high-performance serving

Completes cumulative Laboratory 6 using Chapter 22's model, manifest, quantized
checkpoint, and quality suite. **Single-GPU path is complete; multi-GPU is
optional. No results are claimed here — every number you report is measured by
you.** Pin the environment: record `vllm==0.35.0` (or the exact compatible
release for your driver; CUDA-13 builds require a supporting driver [13, 21]),
`uv pip freeze > requirements.lock.txt`, the model revision SHA, GPU/driver via
`nvidia-smi`, and the full server CLI. Consumer alternative: run Experiments
A–D against `llama-server` with the Chapter 22 GGUF and the a streaming benchmark client compatible with the pinned server; note which experiments the alternative cannot support.

**Baseline server (used by A–F unless an experiment overrides it):**

```bash
vllm serve Qwen/Qwen2.5-1.5B-Instruct --revision "$MODEL_SHA" \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 8192 --gpu-memory-utilization 0.85 --max-num-seqs 64
curl -fsS http://127.0.0.1:8000/v1/models   # readiness
```

All experiments: warm up first; ≥ 3 trials; unique result filenames; record
failures; respect `input + output ≤ 8192` (restart with a larger supported
`--max-model-len` for longer contexts — never silently truncate).

**A — Baseline serving.** *Question:* what does one operating point look like?
*Hypothesis:* TTFT dominated by prefill at low load; TPOT near Chapter 22's
single-stream measurement. *Variables:* none (baseline). *Command:*
`vllm bench serve --backend openai --endpoint /v1/completions --model
Qwen/Qwen2.5-1.5B-Instruct --dataset-name random --random-input-len 512
--random-output-len 128 --num-prompts 200 --request-rate 1 --save-result
--result-dir results --result-filename A.json`. *Metrics:* p50/p95/p99 TTFT,
TPOT, ITL, E2E; req/s; tok/s; `nvidia-smi` memory; startup KV-capacity log vs
`memcalc`. *Acceptance:* manifest complete; metrics internally consistent
(TPOT ≈ (E2E−TTFT)/(N−1)); no failures. *Failure modes:* proxy buffering
inflating TTFT; cold-start contamination.

**B — Concurrency sweep (closed-loop).** *Question:* where does per-user speed
sacrifice to aggregate throughput? *Variable:* separate runs with `--max-concurrency` set to 1, 4, 16, and 64
at `--request-rate inf`. *Hypothesis:* aggregate tok/s rises then plateaus;
per-request tok/s falls (Ch. 22 B=32 math). *Acceptance:* a plotted
throughput–latency curve with the knee identified. *Risk:* KV preemption at 64 —
log the preemption counter.

**C — Request-rate sweep (open-loop).** *Question:* what is maximum
SLO-compliant goodput? *Variable:* separate runs with `--request-rate` set to 1, 2, 5, 10, 20, and 40 (200+
prompts each). *Declare SLOs first* (e.g., p99 TTFT < 1 s, p99 TPOT < 60 ms —
choose for your hardware). *Hypothesis:* tails diverge at saturation; goodput
peaks then collapses while raw throughput plateaus. *Deliverable:* goodput vs
offered-load curve; the saturation rate. *Failure mode:* coordinated omission
if you substitute a closed-loop harness — don't.

**D — Context sensitivity.** *Variable:* separate runs with `--random-input-len` set to 128, 512, 2048, and 4096
(output 128; within limit). *Hypothesis:* prefill time and KV usage grow with
length; decode slows as cache reads grow. *Metrics:* TTFT by length; KV usage;
ITL. *Acceptance:* measured trends explained using Ch. 22 formulas; investigate deviations rather than requiring monotonicity.

**E — Prefix-cache experiment.** *Variable:* workload structure, engine fixed.
Use `--dataset-name prefix_repetition --prefix-repetition-prefix-len 2048
--prefix-repetition-suffix-len 128 --prefix-repetition-num-prefixes 4
--prefix-repetition-output-len 128` versus `--dataset-name random` at matched
lengths. *Hypothesis:* repeated-prefix TTFT and prefill time drop sharply;
decode unchanged. *Metrics:* the ratio of cached-token hits to queried tokens over the same interval (inspect the pinned server’s `/metrics` for exact counter names and units);
cached-token ratio; TTFT p50/p99. *Then break it:* prepend a per-request
timestamp via a custom dataset and watch hits collapse — the §23.6 silent
killer, reproduced. *Acceptance:* hit-rate and TTFT evidence for both regimes.

**F — Scheduling experiment.** *Variable:* restart with
`--max-num-batched-tokens 512 / 2048 / 8192`; mixed workload (stream of short
requests + periodic 4K-token prompts via a custom dataset or two concurrent
bench runs). *Hypothesis:* small budget → smooth ITL, worse long-prompt TTFT;
large budget → the reverse. *Metrics:* ITL p99 of short streams during long
prefills; long-prompt TTFT. *Acceptance:* the trade-off curve, with a chosen
budget defended by your SLOs.

**G — Quantized serving.** *Variable:* weights precision only: BF16 baseline vs
the Chapter 22 `Qwen2.5-1.5B-Instruct-AWQ` (or GPTQ-Int4) checkpoint [Ch. 22 ref
46]; optionally add `--kv-cache-dtype fp8` where supported. Re-run C's best
operating point. *Metrics:* goodput, memory, KV capacity log; **quality suite
from Chapter 22 re-scored**. *Acceptance:* report speed *and* per-capability
quality deltas; reject if quality gates fail even when faster.

**H — Distributed serving (optional, ≥ 2 GPUs).** Compare `--tensor-parallel-size
2` vs two DP replicas behind a simple router at matched total GPUs. *Hypothesis:*
for this 1.5B model, DP wins throughput (no collectives); TP helps only
single-stream latency slightly and costs communication. *Metrics:* goodput,
p99, NCCL time if profiling. *Acceptance:* a justified parallelism choice for
this model size — the lesson generalizes inversely for 70B.

**I — Capacity and economics.** Feed C's measured per-replica goodput and D's
KV measurements into `capacity.py` for a target λ of your choosing; compute
replica count with 30% spare; compute cost per 1M output tokens and per
successful task using your measured throughput, your (clearly labeled) price
assumptions, and your quality-suite success rates. *Deliverable:* a one-page
capacity-and-cost memo with every assumption listed. *Acceptance:* Little's Law
consistency check (`N ≈ λW` from measured data) and explicit headroom
convention.

**Final deliverables (Laboratory 6 complete).** Manifest + lockfile; all raw
JSON; comparison tables A–I; goodput curve; bottleneck diagnosis per experiment;
quality tables; capacity memo; and a recommendations section that names, for
each change you propose, the evidence, the trade-off, and the regression risk.

---

## 23.18 Engineering synthesis

**Architecture selection framework.** Decide in this order:

1. **Quality first:** which model/precision passes the task suite (Ch. 22 lab,
   Ch. 5–7 evaluation)? Everything downstream serves that choice.
2. **Does it fit one accelerator?** Weights + KV at target context/concurrency
   + overhead. No → quantize (with quality gates), or shard (TP within NVLink;
   PP across nodes; EP for MoE).
3. **Does one replica meet the SLOs at peak λ?** Measure goodput, not tokens/s.
   No → DP replicas + queue/prefix-aware routing first; TP for latency only when
   the model or SLO demands it.
4. **Is prefill interference the binding problem at scale?** Chunked prefill
   first; disaggregation only with fast fabrics and enough fleet to size two
   pools.
5. **Self-host or API?** Sustained utilization vs break-even (§23.15), privacy,
   adapters, control.

| Choice | When it is right |
|---|---|
| CPU / consumer GPU (llama.cpp, MLX, ExLlama) | small quantized models, low concurrency, edge, laptops |
| Single data-center GPU + vLLM/SGLang | model fits; moderate traffic; the default starting point |
| Replicated DP + smart routing | model fits; scale throughput; isolate failures |
| TP within a node | model too big, or single-stream latency needs aggregate bandwidth |
| PP across nodes | huge models, slower interconnects; accept bubbles |
| EP (+TP/DP) | large MoE; manage imbalance |
| Disaggregated P/D | large mixed fleets, strict split SLOs, fast fabric |
| Hosted API | spiky/low volume, frontier models, zero-ops |

**Misconceptions corrected here.** "Larger batches always improve serving"
(they trade per-user speed and can collapse goodput). "Higher throughput improves
UX" (tails and quality decide UX). "More GPUs give proportional speedup"
(collectives, stragglers, skew). "Prefix caching eliminates long-context cost"
(decode still reads the cache every step). "Disaggregation is universally
superior" (transfer + queueing can dominate). "GPU utilization measures
efficiency" (bandwidth-bound decode saturates the counter). "Maximum throughput
is production capacity" (capacity is SLO-compliant goodput with headroom).
"Cheapest per token is cheapest per success" (§23.15's 4.7× reversal).

**Review questions.** 1. Why does continuous batching dominate static batching
under variable lengths? 2. What exactly does PagedAttention bound, and what does
it not fix? 3. Derive the 94% prefill saving and explain why decode is unchanged.
4. When does chunked prefill hurt TTFT? 5. Why must TP stay inside NVLink? 6.
Distinguish queued, prefilling, and resident-decode populations in Little's Law.
7. Why is open-loop load generation mandatory for capacity claims? 8. Compute
cost per success for c=$0.04, p=0.8, f=$0.30 *(answer: (0.04+0.2×0.30)/0.8 =
$0.125)*.

**Numerical exercises.** E1. λ=50, W=6 s → N? *(300.)* E2. 8B model, FP8 KV,
mean resident 400K tokens → cache GB? *(400,000×65,536 ≈ 26.2 GB.)* E3. Replica
goodput 8 req/s, λ=100, 25% spare → replicas? *(ceil(100/6)=17.)* E4. $6/hr,
1,500 tok/s sustained → $/1M output? *($1.11.)* E5. 8K-prompt KV transfer for
70B FP8 over 25 GB/s? *(8,192×163,840 B ≈ 1.34 GB → ≈ 54 ms.)*

**Advanced research exercises.** R1. Replay Mooncake's public conversation trace
against your server with `--dataset-name timed_trace`; compare goodput to
synthetic Poisson at matched mean rate. R2. Implement prefix-affinity routing
over two replicas and quantify hit-rate and p99 TTFT gains versus round-robin.
R3. Build a two-pool P/D prototype with a KV connector; measure transfer time
against the §23.10 model across context lengths. R4. Measure MoE expert-load
skew under real traffic and evaluate a rebalancing policy.

**Closing.** The production acceptance criterion is not that a model starts or
returns HTTP 200. It is that the service delivers correct, authorized, timely
responses within its resource budget, at a defensible cost per successful task,
and recovers from failures. Everything in Part VI — execution physics in
Chapter 22, resource engineering in Chapter 23 — exists to make that sentence
measurably true.

---

## References (Chapter 23)

[1] Yu et al., *Orca: A Distributed Serving System for Transformer-Based Generative Models*, OSDI 2022. usenix.org/conference/osdi22/presentation/yu
[2] Kwon et al., *Efficient Memory Management for LLM Serving with PagedAttention*, SOSP 2023. https://arxiv.org/abs/2309.06180
[3] Zheng et al., *SGLang: Efficient Execution of Structured Language Model Programs* (RadixAttention), NeurIPS 2024. https://arxiv.org/abs/2312.07104; lmsys.org/blog/2024-01-17-sglang/
[4] Agrawal et al., *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve*, OSDI 2024. usenix.org/conference/osdi24/presentation/agrawal; https://arxiv.org/abs/2403.02310
[5] Agrawal et al., *SARATHI: Efficient LLM Inference by Piggybacking Decodes with Chunked Prefills*, 2023. https://arxiv.org/abs/2308.16369
[6] Wu et al., *Fast Distributed Inference Serving for Large Language Models* (FastServe), 2023. https://arxiv.org/abs/2305.05920
[7] Zhong et al., *DistServe: Disaggregating Prefill and Decoding for Goodput-optimized LLM Serving*, OSDI 2024. https://arxiv.org/abs/2401.09670
[8] Goodput framing per DistServe [7]; SLO practice: Google SRE Book, monitoring & canarying — sre.google/sre-book/monitoring-distributed-systems/, sre.google/workbook/canarying-releases/
[8a] Patel et al., *Splitwise: Efficient Generative LLM Inference Using Phase Splitting*, ISCA 2024. https://arxiv.org/abs/2311.18677
[9] Sun et al., *Llumnix: Dynamic Scheduling for Large Language Model Serving*, OSDI 2024. usenix.org/conference/osdi24/presentation/sun-biao
[10] Little, *A Proof for the Queuing Formula L = λW*, Operations Research, 1961.
[11] NVIDIA NCCL User Guide (collectives). https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/
[12] NVIDIA NVLink / NVSwitch documentation; PCIe Gen5 bandwidth per PCI-SIG.
[13] vLLM stable documentation (v0.35.0): optimization & chunked prefill (https://docs.vllm.ai/en/stable/configuration/optimization/), prefix-caching design (…/design/prefix_caching/), benchmark CLI (…/benchmarking/cli/), metrics (…/usage/metrics/), parallelism (…/serving/parallelism_scaling/), quantization (…/features/quantization/), structured outputs (…/features/structured_outputs/).
[14] Hugging Face Transformers, *Continuous batching*. https://huggingface.co/docs/transformers/en/continuous_batching
[15] LMCache. docs.lmcache.ai
[16] Qin et al., *Mooncake: A KVCache-centric Disaggregated Architecture for LLM Serving*, FAST 2025 (best paper). usenix.org/conference/fast25/presentation/qin; https://github.com/kvcache-ai/Mooncake (public traces)
[17] vLLM prefix-caching design: block hashing, SHA-256 default since v0.11, `cache_salt`. https://docs.vllm.ai/en/stable/design/prefix_caching/
[18] CVE-2025-46570 (vLLM < 0.9.0, prefix-cache TTFT timing side channel; patched 0.9.0). nvd.nist.gov/vuln/detail/CVE-2025-46570
[19] vLLM security documentation (API-key scope limits, unauthenticated `/metrics` and operational endpoints, media limits, dev-mode warnings). https://docs.vllm.ai/en/stable/usage/security/
[20] vLLM benchmark CLI: timed-trace replay of Mooncake conversation traces. https://docs.vllm.ai/en/stable/benchmarking/cli/
[21] vLLM releases & blog (v0.35.0, Dec 8, 2026; CUDA-13 builds since 0.32; EPLB/async balancing posts). https://github.com/vllm-project/vllm/releases; blog.vllm.ai; https://pypi.org/project/vllm/
[22] SGLang releases (v1.0.0 Dec 4, 2026; v1.0.1 Dec 18, 2026) & docs. https://github.com/sgl-project/sglang/releases; docs.sglang.io
[23] TensorRT-LLM release notes (1.3.0, Nov 20, 2026; PyTorch default/only backend; TensorRT engine backend removed). nvidia.github.io/TensorRT-LLM/release-notes.html
[24] llama.cpp (server, RPC, benchmarks). https://github.com/ggml-org/llama.cpp
[25] ExLlamaV3 / EXL3. https://github.com/turboderp-org/exllamav3
[26a] MLX / mlx-lm. https://github.com/ml-explore/mlx-lm; ml-explore.github.io/mlx/
[27] Kubernetes Gateway API Inference Extension. gateway-api-inference-extension.sigs.k8s.io
[28] Tene, *How NOT to Measure Latency* (coordinated omission); HdrHistogram. hdrhistogram.org
[29] NVIDIA GenAI-Perf / AIPerf. https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/perf_analyzer/genai-perf/; https://github.com/ai-dynamo/aiperf
[30] MLCommons, *MLPerf Inference v5.1 results* (Sep 2025; Llama-3.1-8B, DeepSeek-R1, interactive scenario). https://mlcommons.org/2025/09/mlperf-inference-v5-1-results/
[31] OWASP Top 10 for LLM Applications (unbounded consumption). owasp.org; genai.owasp.org
[32] Prometheus instrumentation practices (low-cardinality labels). prometheus.io/docs/practices/instrumentation/
