# Chapter 9 — Context Engineering

Writer-agent assignment · English · Unpublished

Chapter identity: `context-engineering` · Part 3 · Difficulty: LLM Engineering

## Assignment

Complete the chapter against the approved scope. Reuse the material below where technically sound. Keep measured results distinct from proposed experiments. Do not mark the chapter published until the acceptance criteria are met.

## Central engineering question

How can an engineer explain and measure context engineering?

## Prerequisites

Chapter identities: 8. Review their published material or record unavailable prerequisites. Define terms before using them.

## Learning objectives

- Explain budgets
- Explain history
- Explain growth
- Explain trimming
- Explain selection
- Explain ordering
- Explain compression
- Explain isolation
- Explain pollution
- Explain effective context
- Explain prompt cache
- Explain response cache
- Explain semantic cache
- Explain freshness

## Mandatory coverage

- budgets
- history
- growth
- trimming
- selection
- ordering
- compression
- isolation
- pollution
- effective context
- prompt cache
- response cache
- semantic cache
- freshness

## Mathematical requirements

- Move evidence through the context
- State assumptions, units and limitations where applicable

## Misconceptions

- A larger context window does not guarantee effective recall

## Failure modes

- Relevant evidence is trimmed

## Out of scope

- Persistent agent memory belongs to 19

## Experiment and laboratory

- **baseline**
  Fixed task set and default configuration
- **independent variables**
  - Vary history trimming on a fixed dialogue set
- **controlled variables**
  - task set
  - model revision
  - evaluation protocol
- **metrics**
  - task success and token usage
- **expected learning outcomes**
  - Explain changes in task success and token usage with limitations

Laboratory 3. Record actual environment, inputs, outputs and limitations.

## Research questions and sources

- **questions**
  - Which primary evidence supports the assumptions behind context engineering?
- **primary sources**
  - {"title": "Lost in the Middle", "url": "https://arxiv.org/abs/2307.03172", "role": "Foundational reading; verify applicability to the model and workload"}
- **claims requiring verification**
  - A larger context window does not guarantee effective recall
  - Check version-specific behavior against primary documentation

Further reading
- None recorded in the approved specification.

## Chapter boundaries

Own information selection and context assembly. Chapter 8 owns instructions; Chapter 19 owns persistent agent memory; Chapter 13 owns grounded retrieval.

Ownership
- **primary**
  - budgets
  - history
  - growth
  - trimming
  - selection
  - ordering
  - compression
  - isolation
  - pollution
  - effective context
  - prompt cache
  - response cache
  - semantic cache
  - freshness
- **deferred**
  - Persistent agent memory belongs to 19

## Reusable material

- {"source": "https://github.com/mshojaei77/mshojaei77.github.io/blob/4e7fbd47aca25c33193452db0ea52256c2179add/book/legacy/ch3.md", "legacy_url": "/book/ch3.html", "target": 9, "disposition": "split", "sections": ["Chat API Structure", "Roles and Message History", "Environment and API Keys", "Streaming Response Handling", "Command-Line Chatbot Design", "Context Growth Management", "Runtime Error Handling", "Capstone Project"], "note": "Select LLM-specific passages; retain legacy edition until successors are ready."}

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

- Define token budgets including instructions, output reserve and history.
- Compare selection, ordering, trimming and summarization on follow-up tasks.
- Specify context isolation, contamination, cache keys, invalidation and freshness.

## Editorial sequence and acceptance

1. **Context as input** — Use the legacy history example to show what is sent on each request. Refer to Chapter 1 for the basic chat loop.
2. **Budget and selection** — Add an explicit input/output budget and compare trimming, ordering and compression on the same follow-up tasks.
3. **Isolation and freshness** — Add trust boundaries, context pollution, cache keys, invalidation and stale evidence. Use Chapter 8 for instruction design and Chapter 19 for persistent memory.
4. **Acceptance** — Demonstrate a bounded context builder with a retained instruction, a dropped relevant turn and a freshness test. Measure task success and token usage.

## Existing editorial draft

Source excerpts below remain unverified working material. Use these excerpts as the draft spine. Keep source attribution and diagrams. Move material owned by published chapters to cross-references; do not repeat their tutorials.

### History reference

Use the message-history example in Chapter 1. The legacy diagram at /assets/img/books/llm-engineering/ch3-1.png remains available in the original chapter.

### Context Growth Management

As users keep chatting, the `messages` list grows forever unless you control it. Before each request, trim the history to avoid blowing past the context window or paying for unnecessary tokens.

The simplest approach is a sliding window over recent turns:

```python
def trim_messages(messages, max_messages=20):
    system = messages[:1]
    history = messages[1:]
    recent = history[-max_messages:]
    return system + recent
```

This is crude, but it is enough for a first chatbot. It preserves the system prompt and keeps only the most recent dynamic history.

The weakness is obvious: naive trimming can delete important facts from earlier in the conversation. A slightly better pattern is to maintain a summary of older turns and include that summary before the recent messages.

```python
def build_request_messages(messages, summary=None, max_messages=20):
    system = messages[:1]
    history = messages[1:]
    recent = history[-max_messages:]

    if summary:
        summary_message = {
            "role": "system",
            "content": f"Conversation summary so far: {summary}",
        }
        return system + [summary_message] + recent

    return system + recent
```

Some providers prefer a single system message. If you see role-handling differences, merge the summary into the main system prompt or store it as a dedicated assistant summary message. Provider compatibility should always be tested with your exact model and endpoint.

Later chapters will cover more advanced context strategies such as token-aware trimming, summarization, retrieval, vector memory, prompt caching, and long-term memory layers.

There is also a direct cost reason to manage history. Providers bill by token count. If your history contains ten messages, then by the tenth turn you have paid to process the first message ten separate times. The longer the conversation, the more expensive each new turn becomes.

With usage data captured from the stream, you can estimate cost locally:

```python
def estimate_cost(input_tokens, output_tokens, input_price, output_price):
    input_cost = (input_tokens / 1_000_000) * input_price
    output_cost = (output_tokens / 1_000_000) * output_price
    return input_cost + output_cost
```

For a CLI chatbot, control commands such as `/clear`, `/stats`, and `/exit` are practical tools for managing context and session state.

For production systems, context growth management should be observable. Track prompt tokens, completion tokens, total tokens, total latency, and estimated cost per turn. If a chatbot suddenly becomes slow or expensive, message history growth is one of the first places to inspect.


### Context Assembly

Prompt engineering is part of context engineering: deciding what information enters the model's context window. The model sees whatever your application assembles: instructions, user messages, history, retrieved documents, tool definitions, tool results, memory, examples, and output schemas.

Practical rules:

*   Put stable instructions near the top.
*   Put dynamic input and documents in delimited blocks.
*   Include only relevant context.
*   Remove stale conversation history.
*   Summarize long history before inserting it.
*   Retrieve documents instead of dumping everything.
*   Do not include secrets.
*   Repeat non-negotiable output rules near the output request when prompts are long.

For RAG, give every chunk an ID:

<div style="border: 1px solid #93c5fd; background: #eff6ff; border-radius: 8px; padding: 12px; margin: 12px 0;">
<strong>System prompt</strong>
<pre><code>Answer using only the provided context.
If the answer is not supported, set insufficient_evidence=true.
Cite the chunk IDs used.</code></pre>
</div>

<div style="border: 1px solid #86efac; background: #f0fdf4; border-radius: 8px; padding: 12px; margin: 12px 0;">
<strong>User prompt</strong>
<pre><code>&lt;context&gt;
[doc_1_chunk_3] Refunds are available within 30 days of purchase.
[doc_2_chunk_1] Enterprise plans require manual approval.
&lt;/context&gt;

Question:
{question}</code></pre>
</div>

Then require citations in the output schema.
