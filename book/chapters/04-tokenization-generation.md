---
layout: book-chapter
lang: en
book_id: llm-engineering
chapter_number: 4
book_order: 4
book_status: published
title: "Tokenization and Text Generation"
description: "tokenizers, vocabulary, special tokens, chat templates, multilingual tokens, logits, softmax, sampling, stopping, streaming, finish reasons, accounting"
permalink: /book/v31/tokenization-generation.html
nav_exclude: true
---
# Chapter 4: Tokenization and Text Generation

## Tokenization and Subwords

Neural networks do not process raw English. Before text reaches the model, it must be converted into discrete units called **tokens**.

A token is not always a word. Modern LLMs usually rely on **subword tokenization**, which breaks text into pieces that are efficient for the model to process. Common words may map to a single token, while rare words, code identifiers, unusual names, and non-English text may be split into multiple tokens.

Why not tokenize by whole words? Because the vocabulary would explode in size. New words, typos, domain jargon, product names, code symbols, and multilingual text would make the lookup table too large and too brittle.

Why not tokenize by single characters? Because sequences would become too long, which would make computation slower and weaken semantic meaning.

The compromise used in many modern systems is subword tokenization. Common approaches include:

*   **Byte-Pair Encoding (BPE):** Starts from small units and repeatedly merges frequent pairs. Many GPT-style tokenizers use BPE or byte-level BPE variants.
*   **WordPiece:** Similar in spirit to BPE and historically common in BERT-style models.
*   **SentencePiece and Unigram tokenization:** Often used for multilingual models because they can work directly from raw text without relying on whitespace in the same way English-centric tokenizers do.

Subword tokenization allows the model to handle words it did not memorize as complete vocabulary entries. For example, a word like `unhappiness` might be represented as pieces such as `un` and `happiness`, depending on the tokenizer. A code identifier like `getCustomerInvoiceById` may split into many more pieces.

A rough rule of thumb in English is that **1 token is often about 0.75 words**, but this varies widely by language, punctuation, whitespace, code, tables, JSON, and formatting.

Tokenization has direct engineering consequences:

*   Billing is based on tokens, not words.
*   Long code snippets, JSON payloads, tables, and multilingual inputs can consume tokens much faster than plain English prose.
*   Context limits are enforced in tokens, so prompt length must be measured with the model's tokenizer.
*   A model can behave differently when the same visible string is tokenized differently by another model family.
*   Domain terms, product names, IDs, and mixed-language text may fragment into more tokens, increasing cost and latency.

Tokenizers also insert **special tokens** that are invisible to users but important to the model. These can mark boundaries between system prompts, user messages, assistant messages, tool calls, tool results, or end-of-sequence signals.

Tokenization also explains some famous model weaknesses. If the model sees text as token IDs rather than literal letters, it may struggle with tasks like counting characters inside a word, reversing exact strings, or reasoning about punctuation-heavy formats. Many "prompt problems" are actually token boundary problems.

The decision rule is simple: count tokens before optimizing prompts. Guessing by pages, words, or characters is how teams accidentally build slow and expensive requests.



## Token-Count Lab: Measure Before You Guess

Before sending any request to an LLM API, count tokens. Token count is what limits context windows, drives latency, and triggers pricing models.

To see this in practice, run this Python snippet with tiktoken (or your provider's tokenization tool):

```python
import tiktoken

# Replace this with the exact model you use.
# Token counting can change between model versions, so treat this as an estimate.
model = "gpt-5.5"

try:
    encoder = tiktoken.encoding_for_model(model)
except KeyError:
    # Fallback when the exact model mapping is unavailable.
    # If encoding_for_model does not know the newest model yet, use the closest
    # documented encoding and treat the count as an estimate.
    encoder = tiktoken.get_encoding("o200k_base")

text = "The sky is blue in the daytime and black at night."
tokens = encoder.encode(text)
print(f"Text: {text}")
print(f"Token count: {len(tokens)}")
print(f"Tokens: {tokens}")
print(f"Decoded: {encoder.decode(tokens)}")
```

Compare the token count with the length of each input. Ratios vary with language, punctuation, identifiers and the tokenizer. Run the same examples through the encoding for your target model before using a ratio for cost estimates.

Then examine how the same text appears in a different encoding if your model changes. Token counting is an estimate, and the mapping can change between model versions. Always test with the specific model's tokenizer, not a generic one.

This lab illustrates the rule: always count tokens before requesting generation. It is not just a curiosity; it is a cost and latency control mechanism.

When I first tested this, code was the surprise. A short function looked small on the page, but the tokenizer treated punctuation, indentation, symbols, and identifiers as many small pieces. That changed how I looked at prompts. A "short" code block is not always short to the model.



## Logits and Sampling

After the prompt has passed through the Transformer network, the model produces **logits** for the next token. A logit is a raw numerical score for each possible token in the vocabulary.

Those scores are not probabilities yet. To convert them into probabilities, the system applies **softmax**, which turns the logits into a distribution whose values add up to 1.

For example, after the prompt `"The sky is"`, the model might internally assign probabilities like this:

*   `" blue"`: 0.80
*   `" gray"`: 0.12
*   `" falling"`: 0.03
*   other tokens: the remaining probability mass

The model then has to choose what to do with that distribution. If it always picks the highest-probability token, the output becomes more deterministic. If it samples from the distribution, the output becomes more varied.

Temperature changes this step by scaling logits before softmax. Lower temperature sharpens the distribution, making high-probability tokens dominate. Higher temperature flattens the distribution, giving lower-probability tokens more chance to appear.

This is where determinism ends. The model does not select a complete answer in one step. It repeatedly produces a probability distribution, samples or chooses one token, appends it, and continues. Hallucinations, repetition, creativity, and formatting drift all emerge from how the model's probability distribution is shaped and how the decoding step samples from it.

Engineers sometimes manipulate logits directly. For example, an API may support `logit_bias` to make certain tokens more or less likely, or a constrained decoder may restrict the next token to those allowed by a JSON schema or grammar. These techniques are powerful, but they should be used with care because token-level manipulation can have surprising side effects.

For engineers, the practical takeaway is simple: the model never "knows" the answer in a human sense. It continually assigns probabilities to token continuations and emits one token at a time.

**Code Repository**
The complete runnable lab for this part of the chapter is available in the book repository:

[github.com/mshojaei77/llm-engineering-in-action/chapter-01-generation-lab](https://github.com/mshojaei77/llm-engineering-in-action/tree/main/chapter-01-generation-lab)

The lab does not call an LLM API. It prints token pieces for several strings and samples from a tiny set of toy logits at different temperatures. That makes the mechanics visible without adding provider accounts, API keys, cost, or network failures to Chapter 1.



## Decoding Controls

Once we have logits and probabilities, we need a policy for selecting the next token. That policy is the **decoding strategy**, and API parameters let us control it.

The most important controls are:

**Greedy decoding**
Picks the highest-probability token at each step. It is deterministic, but it can be brittle, repetitive, or too narrow for open-ended tasks. Some APIs approximate greedy behavior with `temperature: 0`.

**Temperature**
Adjusts how sharp or flat the probability distribution feels during sampling. Lower values push outputs toward deterministic. Higher values increase variation. Extraction, classification, factual question answering, code generation, and tool invocation usually need low randomness. Brainstorming and creative writing can tolerate more.

**Top-p and top-k**
`top_p` (nucleus sampling) limits sampling to the smallest set of tokens whose cumulative probability reaches the threshold `p`. This adapts to the shape of the distribution. `top_k` limits sampling to the `k` most likely tokens, which is simpler but less adaptive.

**Min-p and typical sampling**
Some local inference stacks expose newer sampling options such as `min_p` or typical sampling. These can help filter very low-probability tokens while preserving diversity, but they are model- and task-dependent.

**Frequency and presence penalties**
`frequency_penalty` reduces the chance of repeating tokens that have already appeared often. `presence_penalty` reduces the chance of revisiting concepts that have appeared at all, even if not repeated heavily.

**Maximum token limits and stop sequences**
`max_tokens` or `max_completion_tokens` acts as a hard ceiling on output length. This is a cost-control and latency-control tool. `stop` lets you define strings or markers where generation should halt.

**Seed and logit bias**
`seed` can help make testing more reproducible in systems that support deterministic sampling. `logit_bias` lets you nudge the probability of specific tokens. This is a sharp tool and easy to misuse.

**Structured output and grammar constraints**
Structured-output controls help when the response must be consumed by software. They reduce format drift by constraining the output toward a schema or grammar. Different providers expose this with different parameter names, but the engineering rule is stable: use schema-constrained output when available, then validate the result in application code. JSON Schema structured output is preferred over older JSON mode for models that support it.

**Streaming**
`stream` returns partial tokens as they are generated, reducing perceived latency for end users. Streaming does not make the model generate faster, but it makes the application feel more responsive.

Decoding choices are task-dependent. A conservative heuristic:

| Task | Temperature | Top-p | Max tokens | Key pattern |
| --- | --- | --- | --- | --- |
| Factual QA over provided docs | 0.0-0.3 | 0.8-1.0 | Short | Low randomness, citations, refusal behavior |
| Code generation | 0.0-0.2 | 0.9-1.0 | 512-2048 | Test-enabled, linter-checked |
| Tool call / arg extraction | 0.1-0.3 | 0.9-1.0 | 128 | Schema + validator, low repetition |
| Creative writing | 0.7-1.0 | 0.9-1.0 | 256-1024 | Low penalization, moderate diversity |
| Summarization | 0.0 | 0.9-1.0 | 300 | Document-grounded, low hallucination |

Avoid changing temperature and top-p blindly. Official docs recommend changing one at a time because they strongly interact. In practice, public examples often use settings that are too loose for coding, extraction, or tool calls. Start conservative, change one parameter at a time, and judge the result with tests rather than taste.

My default starting point for most tasks: temperature 0.1, top-p 0.95. I raise temperature only when I want variation. I lower top-p only when the model keeps picking unlikely tokens. Most teams I see over-adjust both at once and then cannot tell which parameter caused the change.

Structured-output modes reduce the chance of malformed machine-readable output. They do not remove the need for runtime validation, business-rule checks, missing-field handling, and safe fallback behavior.

The decision rule: when you ship, validate schema strictly with runtime checks and verify decoding did not silently degrade reliability via format drift or truncation.



## Generation Failure Scenarios

The first failure that changed my approach was not a dramatic hallucination. It was a clean-looking answer with a broken structure. The text sounded fine, but the JSON parser failed. That is when I stopped treating formatting as a prompt-style problem and started treating it as an output-contract problem.

Text generation fails in predictable ways, and any deployed system needs to anticipate them.

**Hallucination**
The model produces plausible-sounding but unsupported content. This often happens when the prompt is ambiguous, the necessary facts are missing from context, or the model is pushed beyond what it actually knows.

**Structured-output violations**
A model can produce valid-looking but structurally wrong or incomplete outputs. Schema support reduces format failure, but runtime validation is still required.

**Inconsistency**
The same prompt, or a slightly rephrased version of it, produces meaningfully different answers. This is especially dangerous in customer support, compliance, finance, healthcare, and workflow automation.

**Repetition and looping**
Poor decoding settings, weak prompt structure, or model distribution collapse can cause the model to repeat phrases, restate itself, or get stuck in structural loops.

**Compounding errors**
An early wrong token, wrong assumption, wrong tool call, or malformed structure becomes part of the context for the next token. In agents, this can turn one weak step into a chain of bad decisions.

**Truncation**
The response stops early because it hit a token limit, a stop sequence, a context constraint, or a timeout. This can silently break JSON, code blocks, SQL, or multi-step instructions.

**Format drift**
The model was asked for JSON, SQL, markdown, XML, YAML, or another strict format but gradually deviates from the contract. This is common when prompts are underspecified or the output is long.

**Lost context**
Important information is technically present in the prompt but not used well by the model, especially in long contexts or when relevant facts are buried between unrelated chunks.

**Latency blowups**
Long prompts, reasoning-heavy outputs, tool loops, retries, and large completion limits can make a system feel broken even when it is technically functioning correctly.

**Memory failures**
Long context windows, long outputs, large batches, and high concurrency increase KV-cache pressure and can trigger GPU out-of-memory errors on self-hosted systems.

**Safety and security failures**
Prompt injection, unsafe tool calls, data leakage, and policy-violating output are generation failures at the system level, even if the text looks fluent.

The engineering lesson is that generation quality is not just a model issue. It is a systems issue. Prompt design, retrieval quality, context management, decoding parameters, output validation, tool permissions, observability, and serving infrastructure all shape the final result.

Common mitigations include:

*   Ground factual answers with retrieval and citations.
*   Evaluate retrieval separately from generation.
*   Use schemas, parsers, and validators for structured outputs.
*   Add retries with targeted repair prompts for recoverable failures.
*   Keep deterministic work in code.
*   Limit tool permissions and require human review for high-impact actions.
*   Track prompts, retrieved chunks, outputs, token counts, latency, and errors.
*   Run regression tests before changing prompts, models, retrieval settings, or decoding parameters.

Mastering text generation mechanics is what separates prompt users from LLM engineers. The loop is simple, but every practical concern in this book flows from it: tokens drive cost, attention drives context limits, logits drive sampling behavior, decode drives latency, and autoregressive errors drive the need for evaluation and guardrails.



## Streaming Response Handling

Latency matters. A long answer can take several seconds to generate. If the interface stays blank until the full response is ready, users may assume the app has stalled. With **streaming** and `stream=True`, the interface can display text as chunks arrive. Measure time to first token and total latency separately.

Streaming does not deliver one perfect word at a time. It sends partial chunks, often called **deltas**. In a CLI application, we print each chunk as it arrives while also collecting the pieces so we can reconstruct the full assistant reply afterward.

Under the hood, many streaming APIs use Server-Sent Events (SSE). If you use raw HTTP, you may see lines of event data and a final done marker. If you use the SDK, most of that parsing is handled for you.

One subtle point matters here: streaming APIs do not always return token usage unless you ask for it, and provider support varies. Passing `stream_options={"include_usage": True}` can instruct compatible providers to send a final metadata chunk with usage information.

```python
stream = client.chat.completions.create(
    model=OPENAI_MODEL,
    messages=request_messages,
    max_tokens=1000,
    stream=True,
    stream_options={"include_usage": True},
)
```

Sampling parameters depend on the model and provider. This example uses the provider defaults. [OpenAI's GPT-5.4 guidance](https://developers.openai.com/api/docs/guides/latest-model?model=gpt-5.4) explains that older GPT-5 models reject temperature and top-p settings, while GPT-5.4 supports them only with reasoning effort set to none. Check the model documentation before adding either parameter.

Then process the chunks incrementally:

```python
reply_parts = []
prompt_tokens = 0
completion_tokens = 0

print("Assistant: ", end="", flush=True)

for chunk in stream:
    if getattr(chunk, "usage", None):
        prompt_tokens = chunk.usage.prompt_tokens
        completion_tokens = chunk.usage.completion_tokens
        continue

    if not chunk.choices:
        continue

    delta = chunk.choices[0].delta
    text = getattr(delta, "content", None)

    if text:
        reply_parts.append(text)
        print(text, end="", flush=True)

print()
assistant_reply = "".join(reply_parts)
```

Because we collect the streamed pieces into `reply_parts`, we still end up with one complete assistant string that can be stored in the message history.

Streaming has a few production details to remember:

*   Some chunks contain metadata, role changes, usage, or finish signals instead of visible text.
*   A stream can fail halfway through, leaving a partial answer.
*   In a web UI, users expect a stop button. That means your frontend needs an abort mechanism and your backend needs to handle cancellation.
*   Streaming makes moderation and validation more complicated because the user may see partial output before the final answer is complete.
*   Tool calling and structured outputs can stream differently from plain text, so test the exact provider and model you plan to use.


## Chat templates and reproducibility

A chat template serializes roles and messages into the token sequence expected by a particular model. The same visible messages can produce different tokens with a different template. Use the template supplied for the model revision and avoid applying it twice when an API already formats messages.

Record model and tokenizer revisions, template, decoding settings, input, output limit and finish reason. A length limit can truncate a response. A stop sequence can end it earlier. Streaming delivers partial output as it becomes available, and a disconnected stream may leave usage unknown. Record the final usage only when the provider supplies it.

## Controlled decoding exercise

Keep the prompt set fixed and vary one sampling parameter at a time. Compare output variation, task success and token counts. Greedy decoding can reduce variation, but hardware, serving implementations and model revisions can still affect reproducibility. Use the provider's documented parameter semantics.
