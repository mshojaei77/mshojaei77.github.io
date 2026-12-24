# Chapter 3 — LLM Architecture and Internals

Writer-agent assignment · English · Unpublished

Chapter identity: `llm-architecture` · Part 1 · Difficulty: Foundations

## Assignment

Complete the chapter against the approved scope. Reuse the material below where technically sound. Keep measured results distinct from proposed experiments. Do not mark the chapter published until the acceptance criteria are met.

## Central engineering question

How can an engineer explain and measure llm architecture and internals?

## Prerequisites

Chapter identities: 2. Review their published material or record unavailable prerequisites. Define terms before using them.

## Learning objectives

- Explain language modeling
- Explain Transformers
- Explain QKV
- Explain RoPE
- Explain normalization
- Explain residuals
- Explain FFN
- Explain MHA
- Explain GQA
- Explain MQA
- Explain dense
- Explain MoE
- Explain state-space
- Explain hybrid

## Mandatory coverage

- language modeling
- Transformers
- QKV
- RoPE
- normalization
- residuals
- FFN
- MHA
- GQA
- MQA
- dense
- MoE
- state-space
- hybrid

## Mathematical requirements

- Compute Q K transpose with dimensions
- State assumptions, units and limitations where applicable

## Misconceptions

- Attention weights do not establish causal explanation

## Failure modes

- Incorrect head dimensions

## Out of scope

- Generation algorithms belong to 4

## Experiment and laboratory

- **baseline**
  Fixed task set and default configuration
- **independent variables**
  - Trace attention tensor shapes across head configurations
- **controlled variables**
  - task set
  - model revision
  - evaluation protocol
- **metrics**
  - tensor shapes and memory estimates
- **expected learning outcomes**
  - Explain changes in tensor shapes and memory estimates with limitations

Laboratory 1. Record actual environment, inputs, outputs and limitations.

## Research questions and sources

- **questions**
  - Which primary evidence supports the assumptions behind llm architecture and internals?
- **primary sources**
  - {"title": "Attention Is All You Need", "url": "https://arxiv.org/abs/1706.03762", "role": "Foundational reading; verify applicability to the model and workload"}
- **claims requiring verification**
  - Attention weights do not establish causal explanation
  - Check version-specific behavior against primary documentation

Further reading
- None recorded in the approved specification.

## Chapter boundaries

Own architecture, tensor shapes and attention. Chapter 4 owns generation; Chapter 22 owns execution optimization.

Ownership
- **primary**
  - language modeling
  - Transformers
  - QKV
  - RoPE
  - normalization
  - residuals
  - FFN
  - MHA
  - GQA
  - MQA
  - dense
  - MoE
  - state-space
  - hybrid
- **deferred**
  - Generation algorithms belong to 4

## Reusable material

- {"source": "https://github.com/mshojaei77/mshojaei77.github.io/blob/4e7fbd47aca25c33193452db0ea52256c2179add/book/legacy/ch1.md", "legacy_url": "/book/ch1.html", "target": 3, "disposition": "split", "sections": ["Generation Loop", "Tokenization and Subwords", "Token-Count Lab: Measure Before You Guess", "Decoder-Only Transformers", "Tokens, Attention, and KV Cache", "Logits and Sampling", "Decoding Controls", "Generation Failure Scenarios", "Chat Playgrounds", "Generation as an Engineering Measurement Problem", "Hands-On Exercise", "References"], "note": "Select LLM-specific passages; retain legacy edition until successors are ready."}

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

- Derive Q, K, V shapes and causal attention for batch, sequence and head dimensions.
- Explain positional encoding and RoPE with a small example.
- Compare MHA, GQA and MQA KV cache shapes; cover dense, MoE, state-space and hybrid trade-offs.

## Editorial sequence and acceptance

1. **Decoder and attention** — Start with the legacy “Decoder-Only Transformers” explanation. Define the batch, sequence, head and head-dimension axes before multiplying Q and K.
2. **Positions and memory** — Use “Tokens, Attention, and KV Cache” for the cache intuition. Add RoPE and causal masking, with explicit shape checks.
3. **Architecture variants** — Compare MHA, GQA and MQA KV heads, then dense and MoE feed-forward layers. Add the state-space and hybrid boundary. Leave serving scheduling to Chapters 22–23.
4. **Acceptance** — A reader can calculate attention shapes and explain which KV tensors change under GQA. Include a small shape-check experiment and limitations.

## Existing editorial draft

Source excerpts below remain unverified working material. Use these excerpts as the draft spine. Keep source attribution and diagrams. Move material owned by published chapters to cross-references; do not repeat their tutorials.

### Decoder-Only Transformers

If autoregressive generation explains *how* text is emitted, the model architecture explains *why* generation has the performance profile it does.

Most modern text-generation systems are built around Transformer-style architectures, introduced in the 2017 paper *Attention Is All You Need*. Transformers replaced older recurrent architectures by processing sequences in parallel during training, which made scaling practical.

There are three broad Transformer families:

**Encoder-only models** read the full input bidirectionally. They are excellent for representation tasks such as embeddings, classification, reranking, and retrieval.

**Encoder-decoder models** read the input with an encoder and generate output with a decoder. They are useful for sequence-to-sequence tasks such as translation, transcription, and summarization.

**Decoder-only models** read from left to right and are optimized for next-token prediction. This is the architecture most people mean when they talk about modern LLMs used for chat, coding, tool calling, and open-ended generation.

Decoder-only models use **causal masking**. During training and generation, each token can attend only to earlier tokens, not future tokens. This preserves the next-token prediction task and prevents the model from using information it would not have at inference time.

A decoder-only prompt lifecycle looks like this:

1. Raw text is tokenized into integer IDs.
2. Each token ID is converted into an embedding vector.
3. Positional information is added so the model can distinguish order.
4. Transformer blocks update each token representation using masked self-attention and feed-forward layers.
5. The final layer outputs logits for the next possible token.
6. A decoding strategy selects the next token.
7. The loop starts again.

Current models are not identical to the original Transformer. Many use implementation improvements such as rotary positional embeddings, grouped-query attention, RMSNorm, SwiGLU feed-forward layers, mixture-of-experts routing, or specialized attention kernels. We do not need to memorize every variant in Chapter 1. What matters is the engineering implication: the architecture is designed to scale next-token prediction.

This design has two major advantages:

*   Training can process many token positions in parallel using known next tokens from the training data.
*   Inference uses a simple loop that can generate arbitrary-length text, code, JSON, tool arguments, or reasoning traces.

It also has tradeoffs:

*   Generation remains sequential at decode time.
*   Errors can compound because generated tokens become future context.
*   Long context creates memory and attention costs.
*   The model is not inherently grounded in truth, tools, or current data unless the application provides that grounding.

For a software engineer, architecture is not trivia. It determines which tasks a model is suited for, how it uses memory, and where latency and cost come from.


### Tokens, Attention, and KV Cache

If token embeddings represent *what* tokens are, **attention** represents how they relate to one another in context.

Consider the word `bank` in these two sentences:

*   `I sat by the river bank.`
*   `I deposited money in the bank.`

The token may look similar, but the meaning changes based on surrounding words. Through **self-attention**, the model updates the representation of each token by looking at other relevant tokens in the sequence.

Modern LLMs use **multi-head attention**, which means the model learns several different patterns of attention at once. One head may track syntax, another long-range references, another code structure, and another factual association. In practice, attention is not a neat explanation of reasoning, but it is the core mechanism that lets tokens interact.

Because text generation is autoregressive, decoder-only models apply causal masking. A token can only attend to earlier tokens, not future ones. That is what prevents the model from "cheating" during next-token prediction.

This leads to one of the most important concepts in LLM engineering: the **context window**. The context window is the maximum number of tokens the model can consider at one time. If your system prompt, retrieved documents, chat history, tool results, and user message exceed that limit, something must be truncated, summarized, retrieved selectively, compressed, or dropped.

Long-context models are useful, but the advertised context window is not the same thing as effective context. A model may technically accept 128k, 1M, or more tokens, yet still miss important facts buried in the middle. This is often called the **lost-in-the-middle** problem. More context can also dilute attention, increase cost, and make debugging harder.

**Rule of thumb: context window ≠ useful context.** Consider these practical consequences:

* **Lost in the middle:** The Lost in the Middle paper found that models often perform best when relevant information is near the beginning or end of context and worse when it is buried in the middle.
* **Scattered instructions:** A long system prompt with careful guidance can be less effective than a concise, positionally strong top instruction followed by a separate tool schema area.
* **Overfeeding noise:** Dumping all retrieved chunks or all conversation history without compression can overwhelm the model's effective attention without improving answers.
* **Hardware constraints:** Technical context limits in tokens may be higher than practical context limits due to KV cache memory, GPU memory, and batching constraints.

In practice, treat the technical context window as an upper bound, not a guarantee of better answers. Focus on keeping critical instructions and evidence near strong positions, do not stack everything in the middle, and measure whether added context actually improves performance.

Attention also explains why long prompts are expensive. In standard attention, each token can interact with many other tokens in the sequence, so compute and memory costs rise sharply as context grows. Naive self-attention has quadratic scaling with sequence length. Inference engines in deployed services use optimized kernels, batching, paging, and KV caches to make this manageable, but the constraint does not disappear.

During generation, inference engines avoid recomputing the entire history from scratch by using a **KV cache**. The model stores intermediate key and value states for previous tokens in GPU memory and reuses them for each next-token step.

That cache is one of the main reasons long contexts are expensive in practice. When a self-hosted model hits an out-of-memory error, the KV cache is often a major factor, especially with quantized models or long conversations. A practical memory-pressure example:

```
Example model: Llama 3.1 8B
batch_size = 8
sequence_length = 8,192
num_layers = 32
num_kv_heads = 8
head_dim = 128
precision = fp16 = 2 bytes

KV cache ≈ 8 × 8192 × 32 × 2 × 8 × 128 × 2 bytes
≈ 8.6 GB
```

This is an approximation because exact memory can vary by runtime, cache implementation, quantization, tensor dtype, padding, batching, and allocator overhead. The key insight: longer tokens means more GPU memory pressure, which can silently reduce concurrent users or trigger out-of-memory errors.

If the system slows down as conversations grow, inspect context length and concurrency before blaming the model.

Context management is therefore an architecture problem, not just a prompt-writing problem. Common strategies include:

*   **RAG:** Retrieve only the most relevant external knowledge instead of stuffing every document into the prompt.
*   **Summarization:** Compress old conversation history or long documents into shorter state.
*   **Sliding windows:** Keep recent interaction history while dropping or summarizing older turns.
*   **Memory diffs:** Store only what changed or what matters instead of replaying every event.
*   **Structured context:** Separate instructions, facts, examples, tool results, and user input so the model can use them predictably.

A more useful engineering question is: "What context does this task actually need, and how do I keep it small, current, and verifiable?"
