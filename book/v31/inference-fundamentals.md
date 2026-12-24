---
layout: book-chapter
lang: en
book_id: llm-engineering
chapter_number: 22
book_order: 22
book_status: published
title: "LLM Inference Fundamentals and Optimization"
description: "training versus inference, CPU, GPU, memory hierarchy, precision, weight memory, prefill, decode, KV cache, roofline, attention kernels, FlashAttention, quantization, GPTQ, AWQ, speculative decoding, profiling"
permalink: /book/v31/inference-fundamentals.html
nav_exclude: true
---
# Chapter 22 — LLM Inference Fundamentals and Optimization

*Part VI — LLM Inference Engineering · Curriculum V3.1 · Edition: December 2026*

**Central question.** What happens computationally when a language model generates
tokens, what limits its performance, and how can its execution be optimized?

**Learning objectives.** By the end of this chapter you will be able to explain the
computational lifecycle of LLM inference; reason about GPU hardware well enough to
predict bottlenecks; estimate weight and KV-cache memory from a model's
`config.json`; distinguish compute-bound, bandwidth-bound, and capacity-bound
execution; explain the mechanisms behind the major inference optimizations;
evaluate quantization and speculative decoding trade-offs; profile execution; and
choose a model, precision, and configuration for the hardware you actually have.

**How to read this chapter.** Sections 22.1–22.6 are foundational. Sections
22.7–22.11 build the performance model and the optimization toolbox; the
derivations marked *Advanced* can be skipped on a first reading without losing the
thread. Section 22.12 teaches diagnosis, and 22.13 is the first half of cumulative
Laboratory 6. Chapter 23 then asks what happens when *many* requests share the
machine; everything about scheduling, paging, prefix sharing, and fleets is
deliberately deferred there.

**Running example.** A document assistant built on `Qwen/Qwen2.5-1.5B-Instruct` —
a small, openly available model that fits on a laptop GPU — serves one engineer.
Its prompts contain a shared instruction prefix, retrieved passages, and a
question. We use it for every hands-on measurement, and we use the public
Llama-3.1-8B/70B configurations for worked math because their dimensions are
round and well documented [24, 25].

**Evidence conventions.** *(Worked)* marks a number computed from stated
assumptions — an estimate, not a benchmark. *(Illustrative)* marks a hypothetical
scenario. Hardware figures are quoted from vendor specifications; engine behavior
is quoted from the stable documentation of the versions named in the text. No
measurement in this chapter was produced on the authors' hardware unless
explicitly labeled; the laboratory ships with self-tests instead of claimed
results.

---

## 22.1 What LLM inference actually means

Machine learning systems have two phases. During **training**, a model adjusts
its internal numbers to fit data. During **inference**, an already-trained model
reads those fixed numbers and applies them to new inputs. This chapter is only
about inference — but inference is not one workload. It is at least two, with
different physics, as we will see.

| | Training | Inference |
|---|---|---|
| Parameters | Updated every step | Fixed |
| Computation | Forward + backward passes | Forward passes only |
| Optimizer state | Large (gradients, moments) | None |
| Objective | Model quality | Quality, latency, throughput, cost |

**Parameters, tensors, checkpoints.** A model's learned numbers are its
**parameters** (or **weights**), stored in multidimensional arrays called
**tensors** (a vector is 1-D, a matrix 2-D). "8B" means roughly eight billion
parameters. A **checkpoint** is the saved collection of tensors plus configuration
(`config.json`) and tokenizer assets. The configuration file is the single most
important document for inference engineering: layer count, hidden width, attention
head counts, and vocabulary size determine almost every memory and speed estimate
in this chapter.

**Forward passes and autoregression.** Passing an input once through all of the
model's stacked **layers** is a **forward pass**. For next-token generation, the
output at the final position is a vector of **logits** — one raw score per
vocabulary entry. A decoding policy turns logits into a token: *greedy* picks the
maximum; *sampling* draws from a probability distribution shaped by temperature,
top-k, and top-p (Chapter 4 covers tokenization and decoding policies; we do not
repeat them here). Generation is **autoregressive**: the chosen token is appended
to the sequence and another forward pass predicts the next one, until an
end-of-sequence token, a stop string, or the output limit is hit [1].

This is why *generating* 1,000 tokens is computationally different from
*processing* a 1,000-token prompt. A prompt can be processed in one parallel pass:
all 1,000 positions flow through the network together, and the hardware gets to
reuse each weight it loads across all of them. Generation cannot: token 501
depends on token 500, so 1,000 output tokens require roughly 1,000 sequential
steps, each of which must re-read the model's weights from memory to produce a
single token per sequence. One is a wide, parallel computation; the other is a
long, narrow, serial one. Almost every optimization in this chapter exploits that
asymmetry.

**Offline versus interactive.** An offline job (summarize 50 million documents
overnight) cares about total tokens per second and cost; nobody watches any
individual request. An interactive assistant cares about *time to first token*
and the smoothness of the stream. The same GPU can be excellent at one and poor
at the other. Inference performance is therefore a property of the
*(model, hardware, workload, objective)* tuple — never of the model alone.

**Context budget.** The **context window** is the maximum total sequence length
the server accepts. Prompt and output share it: on an 8,192-token limit, a
7,700-token prompt cannot reserve 1,000 output tokens. Qwen2.5-1.5B-Instruct
supports 32,768 tokens of context [26]; Llama 3.1 supports 131,072 [24]. Long
context is not free, as §22.6 quantifies.

---

## 22.2 The computational anatomy of a language model

To predict performance we must know what arithmetic a forward pass actually
performs. Two kernel shapes dominate.

**GEMV and GEMM.** A **matrix–vector product** (GEMV, *general matrix–vector
multiply*) computes `y = Wx`: every element of `W` is read once and used in
exactly one multiply–add. A **matrix–matrix product** (GEMM) computes `Y = WX`
where `X` has many columns: every element of `W` is read once but reused across
all columns. GEMV does ~2 floating-point operations per weight read; GEMM does
~2 per weight *per column*. This reuse is the entire reason prompts are cheap per
token and generation is expensive.

**Counting FLOPs.** A multiply–add on an `m×k` by `k×n` product costs `2·m·k·n`
floating-point operations (**FLOPs** — a count of work). **FLOP/s** is a rate.
Confusing the two is the most common beginner error in performance discussions:
"a 70B model needs 140 GFLOP per token" is a work statement; "the GPU delivers
989 TFLOP/s" is a rate statement; dividing them gives a time only if the hardware
can actually be kept busy.

**One Transformer layer, annotated.** Take Llama-3.1-8B's public configuration
[24]: hidden size `d = 4096`, 32 query heads of dimension 128, 8 key/value heads
of dimension 128, feed-forward width 14,336, 32 layers, vocabulary 128,256. For a
batch of `T` tokens (one prompt of length `T`, or `T` sequences each contributing
one decode token), the layer computes:

```
x [T, 4096]
 ├─ RMSNorm(x)                          elementwise, ~O(T·d)
 ├─ Q = x·Wq   Wq [4096, 4096]  → [T, 32, 128]     GEMM/GEMV
 ├─ K = x·Wk   Wk [4096, 1024]  → [T,  8, 128]     (8 KV heads!)
 ├─ V = x·Wv   Wv [4096, 1024]  → [T,  8, 128]
 ├─ attention: softmax(QKᵀ/√128 + causal mask)·V   (see §22.5–22.6)
 ├─ out = attn·Wo  Wo [4096, 4096] → [T, 4096]
 ├─ residual: x ← x + out
 ├─ RMSNorm(x)
 ├─ MLP (SwiGLU): down( silu(x·Wg) ⊙ (x·Wu) )
 │     Wg, Wu [4096, 14336], Wd [14336, 4096]
 └─ residual: x ← x + mlp_out
```

*Normalization* (RMSNorm/LayerNorm) rescales activations for numerical stability;
*activation functions* (SiLU here) introduce nonlinearity; *residual connections*
add the block's input to its output so gradients and information flow across
depth. These elementwise operations are cheap in FLOPs but still cost memory
traffic and kernel launches — which is why engines fuse them (§22.8). The final
**output projection** (`lm_head`, `[4096, 128256]`) maps the last hidden state to
vocabulary logits; at inference it is needed only at positions where a next token
is actually sampled.

**Parameter and operation counts** *(Worked)*. Per layer: attention projections
`4096² + 2·4096·1024 + 4096² = 41.9M` parameters; MLP `3·4096·14336 = 176.2M`;
total ≈ 218.1M. Across 32 layers: 6.98B; plus embedding and `lm_head`
(`2·128256·4096 = 1.05B`) ≈ **8.03B** — matching the advertised count. A useful
rule follows: for dense models, the linear layers cost ≈ **2·P FLOPs per token**,
where `P` is the number of parameters actually traversed. Attention adds a
sequence-length-dependent term (§22.5). Parameter count is therefore a good
*first* estimate of per-token work — but it says nothing about memory traffic,
kernel efficiency, sequence length, or sparsity, which is why it cannot predict
latency alone.

**Dense versus sparse execution.** A dense model traverses every parameter for
every token. A Mixture-of-Experts (MoE) model routes each token through a few
"expert" MLPs, so per-token work scales with *active* parameters while memory
must hold *total* parameters (§22.11). "3B active" describes compute, not
footprint.

---

## 22.3 GPU architecture for LLM engineers

You do not need to write CUDA to serve models, but you do need the machine's
mental model.

**CPU versus GPU.** A CPU has a few powerful cores optimized for branching,
operating-system work, and low-latency serial tasks. A GPU has thousands of
simpler arithmetic units built for massively parallel numeric work, paired with
far higher memory bandwidth. In GPU-backed serving the CPU still parses HTTP,
tokenizes, runs the scheduler, and launches GPU work; the GPU executes the
network. CPUs remain practical for small models, single-user local use, and
edge devices.

**Execution model.** NVIDIA GPUs are organized into **Streaming Multiprocessors
(SMs)** (AMD: *compute units*). Work is issued as **kernels** — compiled functions
launched from the host. Each kernel runs a grid of **thread blocks**; each block
contains **warps** of 32 threads executing in **SIMT** fashion (*single
instruction, multiple threads*: one instruction stream drives 32 lanes, and
divergent branches serialize). **Tensor Cores** are specialized units inside SMs
that multiply small low-precision matrix tiles at very high rates; AMD's
equivalents are Matrix Cores, and Apple GPUs expose similar capabilities through
Metal. **Occupancy** is the fraction of available warp slots actually resident on
an SM; low occupancy can leave latency unhidden, but high occupancy is neither
necessary nor sufficient for speed — Tensor-Core GEMMs often run best at moderate
occupancy.

**Memory hierarchy.** Speed decreases and capacity increases as you move away
from the compute units:

```
            fast, small
  ┌────────────────────────────┐
  │ Registers (per thread)     │  ~TB/s aggregate, KBs per thread
  ├────────────────────────────┤
  │ Shared memory / L1 (per SM)│  on-chip SRAM; programmer-managed tiles
  ├────────────────────────────┤
  │ L2 cache (device-wide)     │  tens of MB
  ├────────────────────────────┤
  │ Global device memory       │  HBM (data center) or GDDR (consumer)
  │  = "VRAM"                  │  24–288 GB; 0.77–8 TB/s
  ├────────────────────────────┤
  │ Host RAM (over PCIe)       │  ~64 GB/s per direction, Gen5 x16
  └────────────────────────────┘
            slow, large
```

**HBM** (*High Bandwidth Memory*) stacks DRAM dies vertically next to the GPU on
an extremely wide bus; **GDDR** is the cheaper graphics memory on consumer cards.
The distinction that matters for inference is not the marketing name but two
independent numbers: **capacity** (how many bytes fit) and **bandwidth** (how fast
bytes reach the compute units). *Latency* — the delay of a single access — is
hidden by running many warps; *bandwidth* cannot be hidden, and it is what
low-batch decoding lives on (§22.7).

**Launches and transfers.** Every kernel launch costs microseconds of CPU-side
work; a decode step for a small model may contain hundreds of kernels, so launch
overhead can dominate (CUDA Graphs, §22.8, exist for this reason). Moving tensors
between host and device crosses **PCIe** (~64 GB/s per direction for Gen5 x16);
moving them between GPUs crosses **NVLink** (900 GB/s bidirectional per GPU on
Hopper, 1.8 TB/s on Blackwell) or the network. Keep weights and KV cache resident
on the device; anything that streams over PCIe per token is suspect.

**Representative accelerators.** Verified vendor specifications, December 2026
[27–33]. Peak compute figures are *dense* (no structured sparsity); advertised
"with sparsity" numbers are typically 2×.

| Accelerator | Memory | Peak bandwidth | Dense low-precision compute | Interconnect |
|---|---|---|---|---|
| RTX A6000 (Ampere) | 48 GB GDDR6 | 768 GB/s | BF16/FP16 Tensor Cores | NVLink bridge (2-way) |
| RTX 4090 (Ada) | 24 GB GDDR6X | 1,008 GB/s | BF16/FP16, FP8 | PCIe only |
| RTX 5090 (Blackwell) | 32 GB GDDR7 | 1,792 GB/s | BF16/FP16, FP8, FP4 | PCIe only |
| RTX PRO 6000 (Blackwell WS) | 96 GB GDDR7 | 1,792 GB/s | BF16/FP16, FP8, FP4 | PCIe only |
| A100 SXM (Ampere) | 80 GB HBM2e | ~2.0 TB/s | BF16/FP16 (312 TFLOP/s) | NVLink 3 |
| H100 SXM (Hopper) | 80 GB HBM3 | 3.35 TB/s | 989 TF BF16 / 1,979 TF FP8 | NVLink 4 (900 GB/s) |
| H200 SXM (Hopper) | 141 GB HBM3e | 4.8 TB/s | same compute as H100 | NVLink 4 |
| B200 (Blackwell) | 180–192 GB HBM3e¹ | 8 TB/s | ~4.5 PF FP8 / ~9 PF FP4 | NVLink 5 (1.8 TB/s) |
| AMD MI300X | 192 GB HBM3 | 5.3 TB/s | FP8 Matrix Cores | Infinity Fabric |
| AMD MI355X | 288 GB HBM3e | 8 TB/s | FP8/FP6/FP4 Matrix Cores | Infinity Fabric |

¹ The DGX B200 datasheet lists 1,440 GB across 8 GPUs (180 GB/GPU); other B200
platform documents list 192 GB. Check the exact SKU [30].

Two lessons from the table. First, **more VRAM does not mean faster**: an RTX PRO
6000 holds 96 GB but moves bytes at half the H100's rate; a 70B model that fits on
either will *decode* faster on the H100 at low batch. Second, **compute and
bandwidth scale independently**: H200 has the same FLOP/s as H100 but 43% more
bandwidth and 76% more capacity — a decode-and-concurrency upgrade, not a prefill
upgrade. There is no universal ranking; §22.7 turns these numbers into
predictions for *your* workload.

**Software platforms.** NVIDIA's stack is **CUDA** (kernels, libraries, driver);
AMD's is **ROCm**; Apple's is **Metal**, with the **MLX** array framework and
`mlx-lm` providing LLM inference on unified-memory Apple silicon [34, 35].
CPU execution (llama.cpp and friends) is viable for small quantized models.
Kernel availability — not raw specs — often decides what is fast on a given
platform (§22.9).

---

## 22.4 Numerical precision and model memory

**Bits, bytes, and formats.** 8 bits = 1 byte. An *integer* format represents
equally spaced whole numbers. A *floating-point* format splits bits into a
**sign**, an **exponent** (which sets *dynamic range* — the span from smallest to
largest representable magnitude), and a **mantissa** (which sets *precision* —
the relative spacing between neighboring values). Two formats with the same bit
count can behave very differently: FP16 (5 exponent, 10 mantissa bits) is precise
but overflows easily; BF16 (8 exponent, 7 mantissa bits) trades precision for
FP32-like range, which is why it became the default serving dtype.

| Format | Bits | Bytes | Notes |
|---|---|---|---|
| FP32 | 32 | 4 | Reference precision; rare for serving weights |
| TF32 | 19 (stored in 32) | 4 | Ampere+ *compute* mode for FP32 tensors: 8-bit exponent, 10-bit mantissa; not a storage format |
| FP16 | 16 | 2 | Precise, narrow range |
| BF16 | 16 | 2 | Wide range; standard unquantized serving |
| FP8 (E4M3 / E5M2) | 8 | 1 | Two variants: more mantissa vs more range [12]; native Tensor Cores on Ada/Hopper/Blackwell |
| INT8 | 8 | 1 | Uniform grid; needs scale (and optionally zero point) |
| INT4 | 4 | 0.5 | Weight-only in practice |
| FP4 (E2M1) | 4 | 0.5 | Native on Blackwell; block-scaled as NVFP4/MXFP4 (§22.9) |

**Storage precision ≠ compute precision ≠ accumulation precision.** A W4A16
checkpoint *stores* 4-bit weights but *computes* in 16-bit after dequantization.
FP8 GEMMs typically *accumulate* in FP16/FP32 to avoid error buildup across long
dot products. TF32 changes compute precision while storage stays FP32. And
**hardware support ≠ software support**: FP8 Tensor Cores exist on Ada and later,
not on A100; FP4 Tensor Cores require Blackwell; a format listed in a framework's
docs may still lack a kernel for your model's architecture. Always verify the
triple *(format, GPU generation, engine version)*.

**Weight memory.** With `P` parameters stored at `b` bits each:

$$M_{\text{weights}} \approx \frac{P \times b}{8} \quad \text{bytes}$$

*Variables:* `P` = parameter count (dimensionless), `b` = bits per stored weight.
*Assumptions:* uniform precision, no metadata. *Where it fails:* quantized
checkpoints add scales/zero points (a few percent, more with small groups);
embeddings and norms are often kept at higher precision; and it excludes
everything else the runtime allocates (§22.6, and the full budget below).

*(Worked)* Nominal sizes, with exact figures for two well-documented checkpoints:

| Model | P | BF16 | FP8 | INT4 (ideal) |
|---|---|---|---|---|
| 7B (nominal) | 7.0e9 | 14.0 GB (13.0 GiB) | 7.0 GB | 3.5 GB |
| 14B (nominal) | 14.0e9 | 28.0 GB (26.1 GiB) | 14.0 GB | 7.0 GB |
| 32B (nominal) | 32.0e9 | 64.0 GB (59.6 GiB) | 32.0 GB | 16.0 GB |
| 70B (nominal) | 70.0e9 | 140.0 GB (130.4 GiB) | 70.0 GB | 35.0 GB |
| Llama-3.1-8B (exact) | 8.03e9 | 16.06 GB (14.96 GiB) | 8.03 GB | 4.02 GB |
| Llama-3.1-70B (exact) | 70.55e9 | 141.1 GB | 70.55 GB | 35.3 GB |
| Qwen2.5-1.5B (lab) | 1.54e9 | 3.09 GB (2.88 GiB) | 1.54 GB | 0.77 GB |

**GB versus GiB.** Vendors quote decimal GB (10⁹ bytes); allocators and
`nvidia-smi`-adjacent tooling often report binary GiB (2³⁰ bytes ≈ 1.074 GB).
Mixing them causes ~7.4% sizing errors. This book uses decimal GB for vendor
specs and GiB where binary units are natural (KV blocks), and labels both.

**The complete runtime budget.** Fitting weights is necessary, not sufficient:

$$\text{VRAM} = M_{\text{weights}} + M_{\text{KV}} + M_{\text{activations/buffers}} + M_{\text{runtime}} + M_{\text{draft}}$$

Runtime overhead includes the CUDA context, workspace buffers, allocator
fragmentation, and captured CUDA Graphs. Serving engines reserve a pool for the
KV cache after accounting for weights and workspaces; the fraction is controlled
by flags such as vLLM's `--gpu-memory-utilization`, whose *default and allocation
policy vary by release* — current stable vLLM documents an extensible KV cache on
CUDA/ROCm with different defaults than older fixed-pool releases [36]. Set it
explicitly in experiments.

---

## 22.5 Prefill and decode

Every autoregressive request splits into two phases with different hardware
behavior.

```
prompt tokens ──► PREFILL: all prompt positions in ONE parallel pass
                  (GEMM everywhere; writes KV cache; emits token 1)
                        │
                        ▼
                  DECODE: one new position per sequence per step
                  step k: read weights + read cached K/V ─► token k+1
                  token 2 ─► token 3 ─► … ─► EOS
```

**Prefill** processes the whole prompt together. Because all positions are known,
the linear layers are GEMMs: each weight read is amortized across `S` prompt
tokens. Attention is computed for all positions with a **causal mask** (position
`i` may attend only to positions `≤ i`), so no future information leaks. Prefill
produces the first output token and fills the KV cache (§22.6).

**Decode** generates one token per sequence per step. The linear layers become
GEMVs (one new position), while attention reads the growing cache. Steps are
strictly sequential per sequence.

**Complexity.** For a dense model with `P` traversed parameters, `L` layers,
hidden width `d`, and prompt length `S`:

- Prefill linear work ≈ `2·P·S` FLOPs; causal attention work ≈ `2·L·S²·d` FLOPs
  (the full `QKᵀ` and `·V` products would be `4·L·S²·d`; causality halves it).
- Decode step work ≈ `2·P + 4·L·H_q·S_ctx·d_head` FLOPs per sequence, where
  `S_ctx` is the current cached length — linear in context, not quadratic,
  *because the cache exists*.

*(Worked)* Llama-3.1-8B, `S = 4096`: linear ≈ 57.2 TFLOP, causal attention ≈
4.4 TFLOP, total ≈ 61.6 TFLOP. At an assumed 40% of H100's 989 dense-BF16 TFLOP/s
(a plausible sustained fraction for large GEMMs, not a measurement), prefill
takes ≈ 156 ms. A decode step at 8K context is ≈ 19.3 GFLOP — over 3,000× less
work — yet takes ~5–20 ms in practice, because it is not limited by arithmetic
(§22.7). That mismatch is the core of inference engineering.

**When the usual labels hold — and when they fail.** "Prefill is compute-bound"
holds for long prompts on modern GPUs, where weight reuse pushes arithmetic
intensity past the roofline ridge. It fails for short prompts (tens of tokens),
small models, or launch-overhead-dominated stacks, where prefill is
latency/overhead-bound. "Decode is memory-bound" holds at low batch. It fails
when (a) batching grows large enough that the *linear* layers become
compute-bound (§22.7), (b) speculative decoding verifies several tokens per pass,
turning decode GEMVs into small GEMMs, or (c) MoE routing activates enough
distinct experts across a batch that weight traffic approaches the dense case.
Attention's KV reads remain bandwidth-bound at any batch, because distinct
sequences do not share cache reads. Treat the labels as defaults to verify, not
laws.

**Batch and context effects.** Batching `B` sequences multiplies weight reuse by
`B` but multiplies KV traffic by `B` as well — it amortizes weights, not cache.
Growing context leaves linear-layer cost unchanged but grows attention cost and
KV traffic linearly per step. Variable input/output lengths are why serving
schedulers (Chapter 23) exist at all.

---

## 22.6 KV-cache internals

**Why a cache exists.** In attention, each token produces a query `Q` ("what am
I looking for?"), a key `K` ("what do I contain?"), and a value `V` ("what do I
supply when matched?"). A new token's query must be compared against *all
previous* keys and combine their values. Crucially, previous tokens' `K` and `V`
do not change when new tokens arrive — the causal mask guarantees the past never
attends to the future. Without caching, generating token 500 would recompute
`K/V` for tokens 1–499 from scratch at every step (turning generation into
repeated prefills, quadratic total work). The **KV cache** stores them once;
each decode step computes `K/V` only for the newest token and appends [1, 3].
We trade memory for compute.

Two clarifications that prevent persistent confusion. First, the cache stores
`K` and `V` vectors — *not* the `S×S` attention score matrix; exact kernels like
FlashAttention never materialize that matrix in device memory (§22.8). Second, a
*cold* prefill writes the cache; a *warm* prefill can reuse an existing prefix
cache and skip computation — that is a serving feature owned by Chapter 23.

**Shapes and growth.** Per layer, the cache holds two tensors of shape
`[B, H_kv, S, d_head]` (batch, KV heads, cached length, head dimension). Each new
token appends one slice per layer:

```
layer ℓ, sequence i:      K: [H_kv, S, d]   V: [H_kv, S, d]
after 1 decode step:               S → S+1     (one new row per head)
memory ∝ B × S   (linear in both; never S²)
```

**The standard formula.** For a homogeneous, full-attention Transformer with no
prefix sharing:

$$M_{\text{KV}} = 2 \cdot L \cdot H_{\text{KV}} \cdot D \cdot S \cdot B \cdot C \quad \text{bytes}$$

| Variable | Meaning | Units |
|---|---|---|
| 2 | K and V | — |
| `L` | `num_hidden_layers` | layers |
| `H_KV` | `num_key_value_heads` (**not** query heads) | heads |
| `D` | `head_dim` (or `hidden_size / num_attention_heads`) | elements/head |
| `S` | cached tokens per sequence (prompt + generated so far) | tokens |
| `B` | number of sequences | sequences |
| `C` | bytes per cached element (2 for BF16/FP16, 1 for FP8) | bytes |

*Assumptions:* every layer is full attention with uniform shape; each sequence
owns its cache; no sharing, no sliding windows, no latent compression. *Where it
fails:* hybrid/local-attention, recurrent, and MLA models (below), and shared
prefixes (Chapter 23). The classic trap is plugging in query heads: for
Llama-3.1-8B, using 32 instead of 8 overestimates the cache 4×.

**Worked examples** *(Worked; configs from [24, 26])*:

| Model | L / H_kv / D | Bytes/token (BF16) | 8K seq | 32K seq | 128K seq |
|---|---|---|---|---|---|
| Llama-3.1-8B | 32 / 8 / 128 | 131,072 = 128 KiB | 1.074 GB (1.00 GiB) | 4.295 GB | 17.18 GB (16 GiB) |
| Llama-3.1-70B | 80 / 8 / 128 | 327,680 = 320 KiB | 2.684 GB (2.50 GiB) | 10.74 GB | 42.95 GB (40 GiB) |
| Qwen2.5-1.5B | 28 / 2 / 128 | 28,672 = 28 KiB | 0.235 GB | 0.94 GB | — (32K max) |
| Qwen2.5-7B | 28 / 4 / 128 | 57,344 = 56 KiB | 0.470 GB | 1.88 GB | — |
| Qwen2.5-14B | 48 / 8 / 128 | 196,608 = 192 KiB | 1.61 GB | 6.44 GB | — |
| Qwen2.5-32B | 64 / 8 / 128 | 262,144 = 256 KiB | 2.15 GB | 8.59 GB | — |

Read the 8B row slowly: **one** 128K-context user needs 16 GiB of cache — more
than the model's entire BF16 weights. FP8 KV halves every cell. Concurrency
multiplies rows: 20 simultaneous 8K sessions on the 8B model need ≈ 21.5 GB of
cache in BF16. This is why "the 4-bit model fits in 24 GB" and "20 long prompts
OOM" are both true: weight quantization does not shrink the cache. The maximum
number of full-length sequences is approximately

$$N_{\max} \approx \left\lfloor \frac{\text{VRAM}_{\text{usable}} - M_{\text{weights}} - M_{\text{overhead}}}{\text{bytes/token} \times S} \right\rfloor$$

an upper bound that ignores fragmentation and activations; Chapter 23 explains
what engines do when the pool fills (queue, preempt, recompute — not necessarily
crash).

**MHA, GQA, MQA.** Architectures shrink the cache *at training time* by sharing
K/V heads across query heads [4, 5]:

```
MHA:  q1 q2 q3 q4 q5 q6 q7 q8      GQA (groups of 4):        MQA:
      │  │  │  │  │  │  │  │       q1..q4   q5..q8           q1..q8
      k1 k2 k3 k4 k5 k6 k7 k8        │        │                 │
      v1 v2 v3 v4 v5 v6 v7 v8       k1,v1    k2,v2             k1,v1
      (8 KV heads)                  (2 KV heads)              (1 KV head)
```

*(Worked)* Apples-to-apples at `L=80, H_q=64, D=128`, BF16 (the 70B shape; MHA and
MQA rows are hypothetical for that model):

| Design | Elements/token/layer | Bytes/token | One 8K seq |
|---|---|---|---|
| MHA | 2·64·128 | 2.50 MiB | 21.47 GB |
| GQA (H_kv=8) — actual Llama-3.1-70B | 2·8·128 | 320 KiB | 2.68 GB |
| MQA (H_kv=1) | 2·1·128 | 40 KiB | 0.336 GB |
| MLA (d_c=512, d_R=64) — hypothetical shape | 576 | 90 KiB | 0.755 GB |

GQA gives near-MHA quality at a fraction of the cache, which is why Llama 3 and
Qwen 2.5/3 adopt it; MQA is more aggressive with slightly higher quality risk.

**MLA.** *Multi-head Latent Attention*, introduced in DeepSeek-V2 [16], stores one
compressed latent vector per token (`d_c = 512`) plus a small decoupled
positional key (`d_R = 64`) instead of full per-head K/V, reconstructing heads
via absorbed projections. The paper reports a 93.3% KV reduction and 5.76× higher
maximum generation throughput versus DeepSeek-67B. At DeepSeek-V2's actual 60
layers, MLA stores 69,120 bytes/token (67.5 KiB) in BF16. The formula above does
not apply; use the architecture's own accounting.

**Sliding windows and hybrids.** Mistral-7B attends only within a 4,096-token
window: its per-layer cache is bounded by the window, not the sequence. Gemma 3
interleaves several local (windowed) layers per global layer [37]; hybrid models
such as Jamba and Qwen3-Next mix recurrent/linear-attention layers — which keep a
*fixed-size state per sequence* — with a minority of full-attention layers [38,
39]. For these, only the full-attention layers contribute growing KV; the
standard formula overestimates badly. **Always read `config.json` and the model
card before budgeting.** State-space and recurrent architectures (Mamba and
successors) eliminate the growing cache entirely on their recurrent layers, at
the cost of different kernels and different long-range recall behavior.

**KV quantization and offloading.** Storing the cache in FP8 (or INT8/INT4
schemes such as KIVI [13]) multiplies token capacity and halves attention read
bytes; quality must be evaluated, especially for long-context retrieval. Moving
inactive cache to host RAM or SSD (LMCache-style tiering [40]) only pays when
reload beats recompute — a serving decision developed in Chapter 23.

**Calculator.** The laboratory (§22.13) ships `memcalc.py`, which reads supported
uniform full-attention configs, refuses hybrid ones, and self-tests the exact
numbers in this section.

---

## 22.7 Performance modeling and the roofline model

*Difficulty: intermediate; the derivations are optional on first reading.*

Before benchmarking, predict. A GPU can only do math on bytes it has fetched.
Every kernel is therefore capped by one of two ceilings: arithmetic throughput
or memory bandwidth. The **roofline model** [2] formalizes this.

**Arithmetic intensity** `AI` = FLOPs performed ÷ bytes moved from device memory
(FLOP/byte). Then:

$$P_{\text{attainable}} \le \min\!\left(P_{\text{peak}},\; BW \times AI\right)$$

*Variables:* `P_peak` = peak FLOP/s for the relevant precision; `BW` = device
memory bandwidth (bytes/s); `AI` = workload intensity. *Assumptions:* perfect
overlap, no launch/communication overhead, all traffic counted at HBM. The
**crossover (ridge) point** is `P_peak / BW`: below it, bandwidth binds; above it,
compute binds.

```
 FLOP/s (log)
   │                    ┌─────────────────  P_peak (compute ceiling)
   │                 ╱──┘
   │              ╱        slope = BW  (bandwidth ceiling)
   │           ╱
   │        ╱   ● decode GEMV (AI≈1)      ● prefill GEMM (AI≈10³–10⁴)
   └─────────────────────┬────────────────────────── AI (log)
                    ridge ≈ 295
```

*(Worked)* H100 SXM, dense BF16: ridge = 989e12 / 3.35e12 ≈ **295 FLOP/byte**;
FP8: 1,979e12 / 3.35e12 ≈ 591. A BF16 GEMV reads 2 bytes per weight and does
2 FLOPs → `AI ≈ 1`, nearly 300× below the ridge: attainable ≈ 3.35 TFLOP/s,
0.34% of peak. The Tensor Cores are idle waiting for bytes. Attention during
decode has intensity `2·H_q / (H_kv·C)` (4·H_q·S·d FLOPs over 2·H_kv·S·d·C
bytes): MHA ≈ 1, GQA(64q/8kv) ≈ 8, MQA(64q/1kv) ≈ 64 — all still below the ridge.
Prefill GEMMs at `S = 4096` reach `AI ≈ 3,700` (§22.5 numbers): firmly
compute-bound.

**Bandwidth-limited decode estimate.** For low-batch decoding, the idealized
minimum step time is

$$t_{\text{step}} \ge \frac{M_{\text{active weights}} + B \times M_{\text{KV/seq}}}{BW}, \qquad \text{tok/s per user} \le \frac{1}{t_{\text{step}}}$$

*(Worked)* on H100 (3,350 GB/s):

| Scenario | Bytes/step | Step floor | Ceiling |
|---|---|---|---|
| 8B BF16, 8K ctx, B=1 | 16.06 + 1.074 GB | 5.11 ms | 196 tok/s |
| 8B BF16, 32K ctx | 16.06 + 4.295 GB | 6.08 ms | 165 tok/s |
| 8B BF16, 128K ctx | 16.06 + 17.18 GB | 9.92 ms | 101 tok/s |
| 8B FP8 weights + FP8 KV, 8K | 8.03 + 0.537 GB | 2.56 ms | 391 tok/s |
| 70B FP8 weights, KV ignored | 70.55 GB | 21.1 ms | 47.5 tok/s |
| 3B-active MoE @ 4-bit, A6000 | ~1.5 GB | 1.95 ms | 512 tok/s |
| Qwen2.5-1.5B BF16, 4K, RTX 4090 | 3.09 + 0.117 GB | 3.18 ms | 314 tok/s |

**Why this is an approximation, not a law.** Real steps are slower (launch
overhead, sampling, scheduling, imperfect bandwidth utilization — small models
like our 1.5B lab model are usually *overhead-bound*, far below the ceiling).
Occasionally measurements *exceed* the naive ceiling: weights partially resident
in L2, speculative decoding emitting several tokens per weight read, MoE
activating fewer bytes than assumed, or quantized traffic miscounted. Investigate
before declaring a benchmark invalid — and before trusting a model that ignores
these effects. The estimate's job is to tell you *which knob matters*: at 128K
context, cache bytes dominate weight bytes, so KV quantization and GQA/MLA matter
more than weight precision; at 8K single-user, weight bytes dominate, so weight
quantization and bandwidth matter most.

**Batch sensitivity.** Batching amortizes weight reads: intensity of the linear
layers becomes ≈ `2B/C` FLOP/byte, crossing the BF16 ridge near `B ≈ 295`
concurrent tokens (FP8 W8A8 crosses at the same token count: both peak and
intensity double). But KV reads do not amortize. *(Worked)* 8B BF16, B=32 at 8K:
step floor = (16.06 + 32×1.074)/3350 = 15.05 ms → 66 tok/s per user but **2,126
tok/s aggregate** — 10.9× the single-user aggregate, at one-third the per-user
speed. That is the latency–throughput trade-off in one line, and the reason
Chapter 23 exists.

**Capacity-bound** is the third regime: the workload does not fit (§22.6), so no
amount of bandwidth helps. **Communication-bound** appears when tensors cross
PCIe/network per step (Chapter 23's parallelism). **Launch-bound** appears when
per-kernel overheads exceed kernel durations — the small-model regime. Diagnose
which regime you are in *before* choosing an optimization; §22.12 shows how.

---

## 22.8 Attention optimization and efficient kernels

*Difficulty: intermediate; the tiling walkthrough is advanced-optional.*

**The naïve problem.** Computing `softmax(QKᵀ/√d)·V` literally materializes the
`S×S` score matrix in HBM: write it, read it back for softmax, write
probabilities, read them for the value product. For `S = 32K` and 32 heads that
is tens of gigabytes of traffic per layer — the kernel is bandwidth-bound on
*intermediate* tensors, not on useful data.

**FlashAttention** [6] removes that traffic while computing *exact* attention
(within floating-point tolerance). Two ideas:

1. **Tiling:** load blocks of `Q`, `K`, `V` into on-chip SRAM (shared memory /
   registers), compute the block's partial scores and value contributions there,
   and never write the score matrix to HBM.
2. **Online softmax:** softmax needs a global maximum and sum, which a block
   cannot know. Keep running statistics `(m, ℓ)` — max so far, exponent sum so
   far — and rescale the accumulated output when a new block's maximum exceeds
   the old one. After the last block, the result equals the true softmax.

```
for each Q-tile (rows of queries):
  acc ← 0; m ← −∞; ℓ ← 0
  for each K/V-tile (columns of keys), causal-masked:
     load K_tile, V_tile into SRAM
     s ← Q_tile·K_tileᵀ/√d            (SRAM only)
     m_new ← max(m, rowmax(s))
     p ← exp(s − m_new)
     acc ← acc·exp(m − m_new) + p·V_tile     ← rescale old work
     ℓ  ← ℓ·exp(m − m_new) + rowsum(p);  m ← m_new
  out ← acc / ℓ                        ← write O(S·d), not O(S²)
```

**What changed and what did not.** FLOP complexity is still `O(S²)` —
FlashAttention is IO-aware, not approximate. HBM traffic drops from `O(S²)` to
roughly `O(S·d)` plus tile re-reads; intermediate memory drops from `O(S²)` to
`O(S)`. This is *kernel optimization*, not architecture modification: the model
is unchanged. (Approximate attentions — sparse, low-rank, linear — change the
math and the model's behavior; they are different tools.)

**Generations.** FlashAttention-2 [7] improved work partitioning and parallelism
across warps and sequence blocks. FlashAttention-3 [8] exploits Hopper's
asynchronous Tensor Cores and TMA (tensor memory accelerator) to overlap data
movement with math, adds warp specialization, and supports FP8 attention with
error-reduction techniques — reaching ~75% of H100 BF16 peak in the paper.
FlashAttention-4 (2026) co-designs algorithm and kernel pipelining for Blackwell's
larger Tensor-Core tiles and is implemented in CuTeDSL, reporting >1.6 PFLOP/s
BF16 on B200 [9]. The lesson generalizes: *attention kernels are
hardware-generation-specific*; the "fastest attention" on your GPU is whichever
kernel your engine selects for that architecture, dtype, and shape.

**Decode-specific kernels.** With one query row and a long cache, there is no
`S×S` matrix to tile; the bottleneck is streaming K/V. *Split-K* / Flash-Decoding
approaches partition the cached sequence across thread blocks, compute partial
softmaxes in parallel, and merge — restoring parallelism at batch 1. Libraries
such as FlashInfer [10] provide composable prefill/decode/append kernels,
including paged layouts (Chapter 23).

**Fusion, graphs, compilation.** Kernel fusion combines elementwise chains
(norm → projection epilogue, activation → multiply) to avoid round-trips through
HBM and extra launches. **CUDA Graphs** record a fixed sequence of kernel launches
once and replay them, eliminating per-launch CPU overhead — decisive for
small-model decode, at the cost of memory and shape rigidity (dynamic shapes need
padding or re-capture) [11]. `torch.compile` and Triton [41] generate fused,
shape-specialized kernels; engines like vLLM and TensorRT-LLM compile or capture
at startup, which is why cold starts are slow and warm benchmarks must exclude
them.

**FlashAttention ≠ PagedAttention.** They solve different problems and coexist:
FlashAttention reduces *attention kernel traffic*; PagedAttention (Chapter 23)
manages *KV cache allocation*. Confusing them is a classic interview failure.

---

## 22.9 Quantization

*Difficulty: intermediate; substantial and practical.*

**The map.** Quantization represents values with fewer bits. Affine integer
quantization approximates a real weight as

$$w \approx s \cdot (q - z)$$

where `q` is a low-bit integer, `s` (scale) maps integer steps to real magnitude,
and `z` (zero point) shifts the grid. *Symmetric* schemes set `z = 0`;
*asymmetric* schemes use the full range when values are lopsided. Granularity
trades metadata for fidelity: **per-tensor** (one scale for everything),
**per-channel** (one per output row/column), **group-wise** (one per `g` weights,
e.g. 64–128; smaller groups fit local ranges better but add scale storage and
kernel complexity). **Dequantization** reconstructs approximate values at
compute time; W4A16 kernels dequantize 4-bit weights to 16-bit inside the GEMV.

**A worked micro-example** *(Worked; verified arithmetic)*. Take
`w = [0.12, −0.45, 0.78, 0.03, −0.99, 0.55, 0.31, −0.12]`, symmetric INT8
per-tensor: `s = max|w|/127 = 0.99/127 ≈ 0.0077953`. Then
`q = round(w/s) = [15, −58, 100, 4, −127, 71, 40, −15]`, reconstruction
`ŵ = q·s ≈ [0.1169, −0.4521, 0.7795, 0.0312, −0.9900, 0.5535, 0.3118, −0.1169]`.
Maximum absolute error 0.0035 ≤ s/2 ≈ 0.0039 (the rounding bound); RMSE ≈ 0.00224.
Splitting into two groups of four (scales 0.78/127 and 0.99/127) lowers RMSE to
≈ 0.00212 — the first group no longer pays for the second group's outlier. Scale
this intuition to billions of weights and you understand both why group-wise
quantization wins and why one extreme outlier can wreck a per-tensor scheme.

```
real line:   −0.99        0        +0.78
              │─────┬─────┼─────┬─────│
INT8 grid:  −127 … −58 … 0 … 15 … 100 … 127     step s = 0.0078
error per weight ≤ s/2;  outliers stretch s for everyone in the group
```

**What to quantize — three independent targets.**

| Target | Notation | Benefit | Typical methods |
|---|---|---|---|
| Weights only | W4A16 | Static VRAM ↓; bandwidth-bound decode ↑ | GPTQ, AWQ, EXL3, GGUF k-quants |
| Weights + activations | W8A8 (FP8/INT8) | Fast Tensor-Core GEMMs; prefill & big-batch ↑ | FP8, SmoothQuant |
| KV cache | FP8 / INT8 / INT4 | Concurrency ↑; long-context decode ↑ | engine KV dtype flags; KIVI |

**Algorithms versus formats versus runtimes.** These are different layers and
must not be conflated. *Algorithms* decide the numbers: **GPTQ** [14] quantizes
layer-by-layer using approximate second-order (Hessian) information to minimize
output error; **AWQ** [15] protects the small fraction of salient weights
identified by activation magnitudes; **SmoothQuant** [17] mathematically migrates
difficulty from activations to weights so both fit INT8 — motivated by the
observation that a few activation channels carry extreme **outliers** (the
LLM.int8() line of work [18]); **QAT** simulates quantization during training and
generally preserves more quality at aggressive bit widths than **PTQ**
(post-training quantization), which compresses a finished checkpoint using a
small **calibration dataset** to estimate ranges. *Formats* serialize the result:
Safetensors (standard tensors), GGUF (llama.cpp's portable container with
k-quant schemes like Q4_K_M), EXL3 (ExLlamaV3's trellis-coded scheme derived from
QTIP [42]). *Runtimes* provide the kernels: the same "4-bit" label can be fast in
one engine and unsupported in another.

**FP8 and FP4.** FP8 (E4M3 for weights/activations, E5M2 where range matters
[12]) is the current data-center default for W8A8: halved bytes, native Tensor
Cores on Ada/Hopper/Blackwell, accumulation in higher precision. Modern 4-bit
floating schemes are *block-scaled*: **NVFP4** stores E2M1 values with one FP8
(E4M3) scale per 16-value block plus an FP32 per-tensor scale; **MXFP4** (OCP MX)
uses 32-value blocks with power-of-two E8M0 scales [19]. Finer scales recover
much of INT4's lost fidelity, and Blackwell executes them natively. A bit width
alone never establishes quality or hardware support.

**Why lower precision does not automatically mean faster.** (1) *Dequantization
overhead:* W4A16 unpacks weights before math; if the workload is already
compute-bound (long prefill, huge batch), it can be *slower* than BF16/FP8.
(2) *Kernel coverage:* a format without a tuned kernel for your architecture/GPU
falls back to slow paths or fails outright — e.g., FP8 Tensor Cores do not exist
on A100, and FP8 KV may be unsupported by a particular attention backend.
(3) *Bottleneck mismatch:* shrinking weights does nothing for a KV-bound 128K
workload. Quantization helps exactly when it shrinks the bytes (or enables the
math) that your roofline analysis says dominate.

**Why quality loss is not predictable from bit width.** Loss depends on the
method, calibration data, group size, and — decisively — the *task*. Aggressive
quantization tends to damage the capabilities that rely on precise, low-margin
logit decisions first: multi-step arithmetic and reasoning, code, strict JSON/tool
arguments, long-context retrieval, and lower-resource languages (for a
Persian-English assistant, evaluate Persian separately — tokenizer fertility and
training coverage make non-English text a distinct stress case). Evaluate before
shipping:

1. Freeze a task suite representative of production: reasoning (e.g., GSM8K-style
   items), multilingual generation and instruction-following in every target
   language, structured-output validity *and* semantic correctness, tool-call
   argument accuracy, long-context retrieval probes.
2. Run the unquantized baseline and each candidate with identical prompts,
   decoding parameters, and seeds; score with task-appropriate metrics.
3. Gate on predeclared tolerances per capability — not on average perplexity,
   which hides exactly the tail behaviors quantization breaks.

---

## 22.10 Speculative decoding and accelerated generation

*Difficulty: intermediate; the acceptance proof sketch is advanced-optional.*

Low-batch decode leaves Tensor Cores mostly idle (§22.7). **Speculative decoding**
spends that spare compute: a cheap **draft** mechanism proposes `k` future tokens;
the **target** model verifies all `k` in *one* parallel forward pass — a small
GEMM that costs nearly the same bandwidth time as generating one token — and
accepts the longest valid prefix [20, 21].

```
draft (cheap):   "The cat sat on the ___" → proposes [mat, ., It, was]
target (1 pass): computes its own distribution at all 4 positions
accept:          mat ✓   . ✓   It ✗  → keep "mat .", resample 1 corrected token
net:             3 tokens emitted for ~1 target step + 4 draft steps
```

**Exact acceptance.** When the draft proposes token `x` with probability `q(x)`
and the target assigns `p(x)`, accept with probability `min(1, p(x)/q(x))`; on
rejection, resample from the normalized positive part `norm(max(0, p − q))`. The
marginal distribution of the emitted token is exactly `p` — the target
distribution is preserved *in distribution*. Two consequences beginners miss:
(a) with sampling, the token sequence need **not** match the target's sequence
under the same random seed — the guarantee is distributional, not
seed-deterministic; (b) *greedy* verification can preserve greedy outputs exactly,
while *approximate* acceptance schemes (e.g., Medusa's typical acceptance) trade
that guarantee for speed and must be quality-evaluated like quantization.

**Speedup model.** With per-token acceptance probability `α`, draft length `k`,
and relative draft cost `c = t_draft/t_target` (assumptions: independent constant
acceptance, one target pass ≈ one baseline step):

$$\text{Speedup} \approx \frac{1 - \alpha^{k+1}}{(1 - \alpha)\,(1 + c\,k)}$$

The numerator over `(1−α)` is the expected number of tokens emitted per
verification (accepted prefix + one corrected/bonus token). *(Worked)* `k=4,
c=0.05`: `α=0.8` → 3.36 tokens/step → **2.80×**; `α=0.4` → 1.65 tokens/step →
**1.37×**, often erased by real verification overhead. Acceptance is
workload-dependent: code and structured text are predictable (high α); creative
prose at high temperature is not.

**Draft mechanisms.**
- *Standalone draft model:* a small same-family model sharing the tokenizer
  (e.g., a 0.5B drafting for a 7B). Simple; costs extra VRAM and its own decode
  steps.
- *Self-speculative:* the target drafts for itself by skipping layers or early
  exiting (Draft & Verify [22]); no second model.
- *Medusa* [23]: extra prediction heads on the target propose several future
  positions at once, verified with tree attention; typically approximate
  acceptance.
- *EAGLE / EAGLE-2 / EAGLE-3* [24a]: draft autoregressively from the target's
  intermediate hidden features; EAGLE-3 replaces feature prediction with direct
  token prediction and a "training-time test" procedure, reporting up to 6.5×
  speedups on chat and reasoning models.
- *Multi-token prediction (MTP)* [25a]: prediction heads co-trained with the
  model (DeepSeek-V3 ships an MTP module usable for speculation).
- *Prompt lookup / n-gram:* copy candidate continuations from the prompt itself —
  nearly free, and excellent for retrieval-heavy or edit-heavy workloads where
  output echoes input.

**When it stops helping.** Large batches (Tensor Cores already busy — verifying
`k` extra tokens per user slows everyone); low α (domain mismatch, high
temperature); expensive drafts; insufficient memory for draft weights alongside
target and cache; and engines whose verification path adds scheduling overhead
that exceeds the savings. Speculation is a *low-batch latency* tool, not a
throughput tool. Measure acceptance rate and end-to-end TPOT, not just tokens per
verification.

---

## 22.11 Architecture-aware inference optimization

Different architectures break different assumptions; the optimization portfolio
must follow.

**Dense Transformers.** Everything above applies directly: GQA shrinks cache,
FlashAttention shrinks traffic, quantization shrinks bytes, speculation spends
idle compute.

**Mixture-of-Experts.** A router selects `k` of `E` expert MLPs per token per
layer. *Total* parameters govern weight VRAM — every expert must be resident
(unless offloaded) because different tokens and users hit different experts.
*Active* parameters approximate per-token linear FLOPs. The subtlety is the
**union across a batch**: weight traffic per step depends on the *distinct*
experts selected by all tokens together, not on one token's `k`. *(Worked)* With
`E=8, k=2` (Mixtral-style [26a]) and 16 concurrent tokens, the expected number of
distinct experts hit is `8·(1 − (6/8)^16) ≈ 7.92` — essentially all of them. So
batching erodes MoE's bandwidth advantage even as it amortizes dense layers;
expert-parallel placement and hot-expert caching become serving problems
(Chapter 23). Examples: Mixtral-8x7B (46.7B total / ~12.9B active), DeepSeek-V3
(671B total / 37B active [27a]). MoE does not eliminate the KV cache.

**GQA/MQA/MLA** change cache bytes per token (§22.6) and attention intensity
(§22.7): MQA's intensity of 64 is still below H100's ridge, but MLA's tiny cache
makes very long contexts and large batches dramatically cheaper.

**Sliding-window and hybrid/recurrent models.** Windowed layers cap cache at the
window; linear-attention/recurrent layers (Mamba, Gated DeltaNet hybrids) keep
fixed-size state [38, 39]. For these, concurrency is bounded by *state per
sequence* plus the minority full-attention layers' KV — budget from the config,
never from the dense formula. Kernel support is also narrower: a hybrid model may
have one fast implementation and several slow ones.

**State-space models** eliminate growing cache on recurrent layers entirely;
their decode cost is dominated by state updates and the remaining attention
layers, and their long-range recall differs from full attention — an
architecture-level quality question, not just a speed one.

The engineering rule: **read the architecture first, then choose levers.** A
lever that shrinks a resource the architecture doesn't use is wasted effort.

---

## 22.12 Profiling and bottleneck diagnosis

**Benchmarking** answers "how fast is this configuration under this load?"
**Profiling** answers "*where does the time go?*" You need both, in that order:
establish a baseline, then look inside.

**What to look at.**
- *GPU utilization* (`nvidia-smi`) only says kernels were resident — a
  bandwidth-bound decode shows ~100% "utilization" while Tensor Cores idle. It is
  not an efficiency metric.
- *Achieved memory bandwidth* and *SM/Tensor-Core activity* per kernel
  (Nsight Compute) tell you which roofline ceiling you are near.
- *Kernel durations and gaps* (Nsight Systems timeline) expose launch overhead,
  CPU-side stalls, synchronization, and host–device transfers.
- *Memory allocation* over time (PyTorch memory history; engine startup logs)
  exposes capacity problems and fragmentation.
- *Occupancy* is a hint about latency hiding, not a verdict.

**Tools.** PyTorch Profiler (`torch.profiler`) gives op-level CPU/CUDA times and
memory with minimal setup [43]. **Nsight Systems** traces the whole timeline —
CPU threads, kernel launches, NCCL, memcpy — and is the first tool for gaps and
interference. **Nsight Compute** drills into one kernel's bandwidth, intensity,
and occupancy [44]. On AMD, `rocprof`/Omnitrace play similar roles; on Apple,
Metal system traces and MLX's tooling. Profiling perturbs timing; collect
production latency separately.

**Reading a trace.** A healthy large-batch step is a dense staircase of long
GEMMs. A launch-bound small-model step looks like this:

```
CPU:  launch▸launch▸launch▸launch▸launch▸launch▸ …   (Python + dispatch)
GPU:  ▮   ▮    ▮   ▮     ▮    ▮        ← tiny kernels, big gaps
      └── gaps ≈ launch overhead → CUDA Graphs / fusion territory
```

A bandwidth-bound decode shows long attention/GEMV kernels at high DRAM
throughput and low Tensor-Core activity. A prefill-interference spike shows one
huge GEMM cluster starving the decode stream (Chapter 23 fixes this with
chunking).

**Diagnostic workflow.**
1. Establish a baseline (fixed model revision, precision, prompts, hardware).
2. Separate prefill from decode timing.
3. Inspect memory: weights, cache, overhead — compare to §22.4/22.6 estimates.
4. Identify dominant kernels and gaps.
5. Classify the bottleneck: capacity / bandwidth / compute / launch / transfer.
6. Change **one** variable.
7. Measure again under the same workload.
8. Check quality regressions (especially quantization/speculation).

**Troubleshooting patterns.**

| Symptom | Likely regime | First check | Typical fix |
|---|---|---|---|
| OOM at load | Capacity | Weight estimate vs VRAM | Smaller precision/model; more GPUs |
| OOM/preemption under concurrency | Capacity (KV) | Cache budget; engine KV log | Shorter ctx, FP8 KV, fewer seqs (Ch. 23) |
| ~100% util, slow tokens/s, low batch | Bandwidth | Achieved GB/s vs peak | Quantize weights/KV; faster-bandwidth GPU |
| Slow despite tiny model | Launch-bound | Timeline gaps | CUDA Graphs, fusion, compiled engine |
| Quantized slower than BF16 | Kernel/compute | Kernel names; prefill vs decode | Use supported format/kernel; W8A8 for prefill |
| Degrades with context | KV traffic | Attention kernel time vs S | FP8 KV, GQA/MLA model, split-K decode kernels |
| CPU pegged, GPU idle gaps | Host overhead | Profiler CPU share | Fewer Python ops; engine-side sampling; graphs |
| Speculation no speedup | Low α / overhead | Acceptance rate; batch size | Better draft; disable at high batch |
| "Unsupported dtype/arch" | Kernel coverage | Engine docs + release notes | Match format↔GPU↔engine triple |

---

## 22.13 Practical laboratory — Laboratory 6, Part 1: single-model execution

**Goal.** Measure, on your own hardware, everything this chapter predicted:
loading memory, KV growth, prefill and decode speed, context and precision
effects, and quality regression. All results you produce are *your measurements*;
this text claims none.

**Model (both paths).** `Qwen/Qwen2.5-1.5B-Instruct` [26] — 28 layers, 12 query /
2 KV heads, head_dim 128, 32K context. Record the exact revision SHA you download.

**Environment manifest (deliverable).** Save before measuring:

```yaml
# manifest.yaml — fill in
date: …
gpu: …            # nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
cpu: …; ram_gb: …
os: …; python: …
torch: …; transformers: …; vllm: …        # pip freeze > requirements.lock.txt
llama_cpp_build: …                        # llama-cli --version
model_repo: Qwen/Qwen2.5-1.5B-Instruct
model_revision_sha: …
gguf_file: …      # e.g. qwen2.5-1.5b-instruct-q4_k_m.gguf (official GGUF repo)
```

**Calculator — `memcalc.py`** (CPU-only; extends the source manuscript's
`kvcalc.py` with weights, roofline, and concurrency; self-tests the chapter's
numbers):

```python
#!/usr/bin/env python3
import argparse, json
def kv_per_token(L, Hkv, D, C=2.0): return 2*L*Hkv*D*C          # bytes/token
def weight_bytes(P, bits): return P*bits/8
def max_seqs(gpus, gpu_gb, util, weights_gb, overhead_gb, per_tok, S):
    budget = gpus*gpu_gb*1e9*util - (weights_gb+overhead_gb)*1e9
    return max(0, int(budget // (per_tok*S)))
def decode_ceiling(weight_gb, kv_gb, bw_gbps):                  # tok/s, B=1
    return bw_gbps/(weight_gb+kv_gb)
def from_config(path):
    c = json.load(open(path)); c = c.get("text_config", c)
    if c.get("model_type") not in {"llama","qwen2"} or (c.get("use_sliding_window", True) and c.get("sliding_window")) \
       or any(t != "full_attention" for t in c.get("layer_types", [])):
        raise ValueError("only uniform full-attention llama/qwen2 supported")
    h = c["num_attention_heads"]
    D = c.get("head_dim") or c["hidden_size"]//h
    return c["num_hidden_layers"], c.get("num_key_value_heads", h), D
def selftest():
    assert kv_per_token(32,8,128) == 131072          # Llama-3.1-8B
    assert kv_per_token(80,8,128) == 327680          # 70B
    assert kv_per_token(28,2,128) == 28672           # Qwen2.5-1.5B
    assert max_seqs(4,80,.9,70.6,10,327680,8192) == 77
    assert max_seqs(8,80,.9,141.1,20,327680,32768) == 38
    assert abs(decode_ceiling(16.06,1.074,3350) - 195.5) < 0.5
    print("selftest OK")
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--selftest", action="store_true"); p.add_argument("--config")
    p.add_argument("--bytes", type=float, default=2.0); p.add_argument("--context", type=int, default=8192)
    p.add_argument("--gpus", type=int, default=1); p.add_argument("--gpu-gb", type=float, default=24)
    p.add_argument("--util", type=float, default=0.9); p.add_argument("--weights-gb", type=float, default=3.1)
    p.add_argument("--overhead-gb", type=float, default=2); p.add_argument("--bw", type=float, default=0)
    a = p.parse_args()
    if a.selftest: selftest()
    else:
        if not a.config: p.error("--config or --selftest required")
        L,H,D = from_config(a.config); t = kv_per_token(L,H,D,a.bytes)
        n = max_seqs(a.gpus,a.gpu_gb,a.util,a.weights_gb,a.overhead_gb,t,a.context)
        print(f"L={L} Hkv={H} D={D}; KV/token={t/1024:.1f} KiB; "
              f"{a.context}-tok seq={t*a.context/1e9:.3f} GB; full-length seqs fit={n}")
        if a.bw: print(f"B=1 decode ceiling ≈ {decode_ceiling(a.weights_gb, t*a.context/1e9, a.bw):.0f} tok/s")
```

Run: `python3 memcalc.py --selftest` → expect `selftest OK`. Then
`hf download Qwen/Qwen2.5-1.5B-Instruct config.json --local-dir qwen` and
`python3 memcalc.py --config qwen/config.json --gpu-gb 16 --weights-gb 3.1 --bw <your GPU's GB/s>`.
Expect 28 KiB/token; if not, open the config and multiply by hand.

**GPU path — `bench_single.py`** (Transformers; measures load memory, KV growth,
prefill and decode separately; standard library + torch/transformers only):

```python
#!/usr/bin/env python3
import argparse, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
p = argparse.ArgumentParser()
p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
p.add_argument("--revision", required=True)
p.add_argument("--prompt-tokens", type=int, default=1024)
p.add_argument("--new-tokens", type=int, default=128)
p.add_argument("--dtype", default="bfloat16", choices=["bfloat16","float16"])
a = p.parse_args()
if a.prompt_tokens < 1 or a.new_tokens < 2: p.error("positive prompt and at least two generated tokens required")
dev = "cuda"; dt = getattr(torch, a.dtype)
tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
torch.cuda.reset_peak_memory_stats(); t0 = time.perf_counter()
m = AutoModelForCausalLM.from_pretrained(a.model, revision=a.revision, torch_dtype=dt).to(dev).eval()
torch.cuda.synchronize()
print(f"load_s={time.perf_counter()-t0:.2f} weights_GiB={torch.cuda.memory_allocated()/2**30:.3f}")
ids = torch.randint(1000, tok.vocab_size-1, (1, a.prompt_tokens), device=dev)  # synthetic; quality probes use real text
with torch.inference_mode():
    warm = m(ids[:, :min(128, a.prompt_tokens)], use_cache=True)
    del warm
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize(); t0 = time.perf_counter()
    out = m(ids, use_cache=True)                      # PREFILL
    torch.cuda.synchronize(); prefill = time.perf_counter()-t0
    kv = out.past_key_values
    nbytes = sum(t.numel()*t.element_size() for layer in kv for t in layer[:2])
    print(f"prefill_ms={prefill*1e3:.1f} tok_per_s={a.prompt_tokens/prefill:.0f} KV_MiB={nbytes/2**20:.1f}")
    nxt = out.logits[:, -1].argmax(-1, keepdim=True); steps = []
    for _ in range(a.new_tokens-1):                   # DECODE
        torch.cuda.synchronize(); t0 = time.perf_counter()
        out = m(nxt, past_key_values=kv, use_cache=True); kv = out.past_key_values
        nxt = out.logits[:, -1].argmax(-1, keepdim=True)
        torch.cuda.synchronize(); steps.append(time.perf_counter()-t0)
    steps.sort()
    print(f"decode_ms_p50={steps[len(steps)//2]*1e3:.2f} tok_per_s={1/steps[len(steps)//2]:.1f} "
          f"peak_GiB={torch.cuda.max_memory_allocated()/2**20/1024:.3f}")
```

Sweep `--prompt-tokens` over 128 / 1024 / 4096 / 8192 (watch KV_MiB match
28 KiB × tokens) and compare decode tok/s to `memcalc`'s ceiling. Expect to be
*below* it — often far below at this model size; use the profiler to see launch
gaps. Pass `--revision "$MODEL_SHA"` using the recorded model commit. Repeat each setting ≥ 3 times after warm-up; record raw numbers.

**Consumer path (no CUDA GPU).** Use llama.cpp [45] with the official GGUF:
`llama-bench -m qwen2.5-1.5b-instruct-q4_k_m.gguf -p 512,2048,8192 -n 128 -fa 1`
reports separate prefill (`pp`) and generation (`tg`) tests. For decode at a populated context, use combined prompt/generation tests (`-pg`) or a server benchmark; consult the pinned build’s help. Separate `-p` and `-n` sweeps do not measure decode at each prompt length. Compare Q4_K_M
vs Q8_0 vs F16 files (quality and speed), and try KV quantization
(`--cache-type-k q8_0 --cache-type-v q8_0 -fa 1` in `llama-server`/`llama-cli`).
On Apple silicon, `mlx-lm` [35] is the equivalent path. CPU-only runs are valid
submissions — label the hardware.

**Precision/quantization comparison.** GPU: BF16 (script above) vs the official
`Qwen2.5-1.5B-Instruct-AWQ` / `-GPTQ-Int4` checkpoints [46] loaded through
Transformers or, better, through vLLM in Chapter 23's lab. Consumer: GGUF
Q4_K_M/Q8_0/F16. Record load memory, prefill, decode, and peak memory for each.

**Quality probes (required).** Build a 20-item suite: 6 arithmetic/reasoning,
6 instruction-following (3 English, 3 Persian or your target language),
4 strict-JSON outputs, 4 tool-argument constructions. Run every precision variant
with greedy decoding and identical prompts; score exact/structural correctness.
Report a per-capability table, not an average.

**Optional advanced.** (a) Speculative decoding: vLLM with a Qwen2.5-0.5B draft
or n-gram speculation on a retrieval-style prompt; log acceptance and TPOT.
(b) Profiling: wrap the decode loop in `torch.profiler` and export a trace; or
`nsys profile python bench_single.py --revision "$MODEL_SHA"`; identify the three longest kernels and
the gap fraction.

**Deliverables.** Manifest; calculator output; raw measurement CSVs; comparison
tables (context × precision); one trace if available; a one-page bottleneck
diagnosis naming the regime for each configuration; quality table; and a
recommendation paragraph justified by your numbers. Carry the manifest, the
quantized checkpoint choice, and the quality suite forward — Chapter 23 reuses
all three.

---

## 22.14 Chapter synthesis

**The equations that matter.**

| Relationship | Formula | Use |
|---|---|---|
| Weight memory | `P·b/8` | First fit check |
| KV memory | `2·L·H_kv·D·S·B·C` | Concurrency & context budget |
| Per-token work (dense) | `≈ 2·P` FLOPs | Compute estimates |
| Roofline | `P ≤ min(P_peak, BW·AI)` | Regime classification |
| Decode floor | `t ≥ (W + B·KV)/BW` | Speed hypotheses |
| Quantization | `w ≈ s(q−z)`, err ≤ s/2 | Fidelity reasoning |
| Speculation | `(1−α^{k+1})/((1−α)(1+ck))` | When to draft |

**Decision framework.** (1) Does it fit? Budget weights + KV + overhead.
(2) Which regime? Roofline + a quick profile: capacity → shrink bytes or add
memory; bandwidth → quantize weights/KV, GQA/MLA, faster-bandwidth hardware;
compute → lower precision math, better kernels, more compute; launch → graphs,
fusion, compiled engine. (3) Change one lever, re-measure, re-check quality.
(4) Only then consider serving-level machinery.

**Misconceptions corrected here.** "Fits in VRAM ⇒ performs well" (capacity ≠
bandwidth ≠ kernels). "Parameter count determines cost" (context, batch, sparsity,
precision, kernels). "Prefill always compute-bound / decode always
memory-bound" (§22.5 conditions). "Quantization always speeds up / loses a
predictable amount of quality" (§22.9). "KV size follows parameter count" (it
follows L, H_kv, D, S, B). "All architectures cache the same way" (§22.6, §22.11).
"FlashAttention vs PagedAttention are rivals" (different layers of the stack).
"MoE only needs active parameters in memory" (union across batch; residency).
"Speculation always accelerates" and "exact sampling reproduces seeded
sequences" (§22.10).

**Review questions.** 1. Why is a 1,000-token prompt cheaper than 1,000 generated
tokens? 2. Derive KV bytes/token for Llama-3.1-8B from its config. 3. Why does
batching amortize weights but not KV reads? 4. Compute H100's BF16 ridge point.
5. When does W4A16 lose to FP8? 6. What does online softmax rescale, and why?
7. Why does exact speculative sampling preserve the target distribution but not
the seeded sequence? 8. A hybrid model's cache budget — what do you read first?

**Numerical exercises** (answers in brief). E1. Qwen2.5-32B, FP8 weights, BF16 KV,
one 16K sequence: weights + KV? *(32.8 GB + 4.29 GB ≈ 37.1 GB — fits 48 GB, barely,
before overhead.)* E2. 70B FP8 on H200 (4.8 TB/s), KV ignored: decode ceiling?
*(≈ 68 tok/s.)* E3. Speculation α=0.6, k=3, c=0.08: speedup?
*((1−0.6⁴)/(0.4·1.24) ≈ 1.75×.)* E4. INT8 symmetric scale for max|w|=2.54;
max error? *(s=0.02, err ≤ 0.01.)* E5. B=64, 8B BF16, 4K ctx on H100: step floor
and aggregate? *((16.06+64×0.537)/3350 ≈ 15.0 ms; ≈ 4,260 tok/s aggregate,
≈ 66.6/user.)*

**Advanced research exercises.** R1. Re-derive attention decode intensity for
MLA and compare to GQA at equal quality budgets. R2. Instrument FlashAttention-2
vs a split-K decode kernel across context 1K→128K on your GPU; explain the
crossover with the roofline. R3. Measure MoE expert-union coverage vs batch size
on Mixtral and relate it to decode bandwidth.

**Further reading.** The roofline paper [2]; FlashAttention 1–3 [6–8]; GQA/MQA
[4,5]; DeepSeek-V2 MLA [16]; GPTQ/AWQ/SmoothQuant [14,15,17]; speculative decoding
[20,21] and EAGLE-3 [24a]; the vLLM optimization documentation [36].

**Bridge to Chapter 23.** You can now execute one model efficiently and predict
why it behaves as it does. The moment a second user arrives, new questions
appear: who runs next, where does their cache live, what gets reused, and what
happens when memory fills. Those are scheduling, allocation, and distributed-
systems questions — the subject of Chapter 23.

---

## References (Chapter 22)

[1] Vaswani et al., *Attention Is All You Need*, NeurIPS 2017. https://arxiv.org/abs/1706.03762
[2] Williams, Waterman, Patterson, *Roofline: An Insightful Visual Performance Model for Multicore Architectures*, CACM 2009. https://doi.org/10.1145/1498765.1498785
[3] Hugging Face, *Caching / KV cache explained*: https://huggingface.co/docs/transformers/main/en/cache_explanation
[4] Ainslie et al., *GQA: Training Generalized Multi-Query Transformer Models*, 2023. https://arxiv.org/abs/2305.13245
[5] Shazeer, *Fast Transformer Decoding: One Write-Head Is All You Need*, 2019. https://arxiv.org/abs/1911.02150
[6] Dao et al., *FlashAttention*, NeurIPS 2022. https://arxiv.org/abs/2205.14135
[7] Dao, *FlashAttention-2*, 2023. https://arxiv.org/abs/2307.08691
[8] Shah et al., *FlashAttention-3: Fast and Accurate Attention with Asynchrony and Low-precision*, 2024. https://arxiv.org/abs/2407.08608
[9] Dao et al., *FlashAttention-4: Algorithm and Kernel Pipelining for Blackwell*, 2026 — tridao.me/blog; PyTorch blog, *Low Precision Flash Attention 4*, Sep 2026. https://pytorch.org/blog/low-precision-flash-attention-4-end-to-end-block-scaled-attention-for-blackwell/
[10] Ye et al., *FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving*, 2025. https://arxiv.org/abs/2501.01005
[11] NVIDIA, *CUDA C++ Programming Guide* (CUDA Graphs). https://docs.nvidia.com/cuda/cuda-c-programming-guide/
[12] Micikevicius et al., *FP8 Formats for Deep Learning*, 2022. https://arxiv.org/abs/2209.05433
[13] Liu et al., *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache*, 2024. https://arxiv.org/abs/2402.02750
[14] Frantar et al., *GPTQ*, ICLR 2023. https://arxiv.org/abs/2210.17323
[15] Lin et al., *AWQ: Activation-aware Weight Quantization*, MLSys 2024. https://arxiv.org/abs/2306.00978
[16] DeepSeek-AI, *DeepSeek-V2* (MLA), 2024. https://arxiv.org/abs/2405.04434
[17] Xiao et al., *SmoothQuant*, ICML 2023. https://arxiv.org/abs/2211.10438
[18] Dettmers et al., *LLM.int8()*, NeurIPS 2022. https://arxiv.org/abs/2208.07339
[19] NVIDIA, *Introducing NVFP4 for Efficient and Accurate Low-Precision Inference*, 2025. https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/; OCP Microscaling Formats (MX) Specification v1.0.
[20] Leviathan et al., *Fast Inference from Transformers via Speculative Decoding*, ICML 2023. https://arxiv.org/abs/2211.17192
[21] Chen et al., *Accelerating LLM Decoding with Speculative Sampling*, 2023. https://arxiv.org/abs/2302.01318
[22] Zhang et al., *Draft & Verify: Self-Speculative Decoding*, ACL 2024. https://arxiv.org/abs/2309.08168
[23] Cai et al., *Medusa: Multiple Decoding Heads*, ICML 2024. https://arxiv.org/abs/2401.10774
[24a] Li et al., *EAGLE* (https://arxiv.org/abs/2401.15077), *EAGLE-2* (https://arxiv.org/abs/2406.16858), *EAGLE-3* (https://arxiv.org/abs/2503.01840), NeurIPS 2025.
[25a] Gloeckle et al., *Better & Faster LLMs via Multi-token Prediction*, ICML 2024. https://arxiv.org/abs/2404.19737
[24] Meta, *The Llama 3 Herd of Models*, 2024. https://arxiv.org/abs/2407.21783; configs: https://huggingface.co/meta-llama
[25] Llama-3.1-70B config, https://huggingface.co/meta-llama/Llama-3.1-70B
[26] Qwen2.5 model card & config: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct; Qwen2.5 Technical Report, https://arxiv.org/abs/2412.15115
[26a] Jiang et al., *Mixtral of Experts*, 2024. https://arxiv.org/abs/2401.04088
[27a] DeepSeek-AI, *DeepSeek-V3 Technical Report*, 2024. https://arxiv.org/abs/2412.19437
[27] NVIDIA RTX A6000 / RTX 4090 specs: nvidia.com (product pages)
[28] NVIDIA GeForce RTX 5090 specs (32 GB GDDR7, 1,792 GB/s): nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5090/
[29] NVIDIA H100 / H200 datasheets: nvidia.com/en-us/data-center/h100/, /h200/
[30] NVIDIA DGX B200 datasheet (1,440 GB total GPU memory; FP4/FP8 figures): resources.nvidia.com/en-us-dgx-systems/dgx-b200-datasheet
[31] NVIDIA A100 datasheet: nvidia.com/en-us/data-center/a100/
[32] AMD Instinct MI300X / MI355X product pages and briefs (288 GB HBM3E, 8 TB/s): amd.com/en/products/accelerators/instinct/mi350/mi355x.html
[33] NVIDIA RTX PRO 6000 Blackwell Workstation Edition specs: nvidia.com
[34] AMD ROCm documentation: rocm.docs.amd.com
[35] Apple MLX & mlx-lm: https://github.com/ml-explore/mlx, https://github.com/ml-explore/mlx-lm; developer.apple.com/videos/play/wwdc2025/298/
[36] vLLM optimization & chunked prefill (stable, v0.35.0, Dec 2026): https://docs.vllm.ai/en/stable/configuration/optimization/
[37] Gemma Team, *Gemma 3 Technical Report*, 2025. https://arxiv.org/abs/2503.19786
[38] Gu & Dao, *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*, 2023. https://arxiv.org/abs/2312.00752
[39] Qwen3-Next model documentation (hybrid Gated DeltaNet + attention): qwenlm.github.io; AI21 Jamba documentation.
[40] LMCache: docs.lmcache.ai
[41] Triton: triton-lang.org; Tillet et al., MAPL 2019.
[42] ExLlamaV3 / EXL3: https://github.com/turboderp-org/exllamav3; QTIP: https://arxiv.org/abs/2406.11235
[43] PyTorch Profiler: https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html
[44] NVIDIA Nsight Systems / Nsight Compute: https://docs.nvidia.com/nsight-systems/, /nsight-compute/
[45] llama.cpp (llama-bench, server, RPC): https://github.com/ggml-org/llama.cpp
[46] Qwen official quantized checkpoints: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-AWQ, /Qwen2.5-1.5B-Instruct-GPTQ-Int4, /Qwen2.5-1.5B-Instruct-GGUF
