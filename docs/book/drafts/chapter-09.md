# Chapter 9 — editorial draft

Editorial working material. These excerpts require review and expansion before publication. The source excerpts are linked to their Git history.


Source: [legacy chapter 3](https://github.com/mshojaei77/mshojaei77.github.io/blob/4e7fbd47aca25c33193452db0ea52256c2179add/book/legacy/ch3.md), section Roles and Message History.

## Roles and Message History

A useful mental model is to imagine handing an actor the full script of a scene, asking for the next line, writing that line at the end of the script, and then reading the whole updated script back to them for the next turn.

In practice, your Python app keeps a list of dictionaries called the **message array**. Each dictionary has a `role` and some `content`.

Typical roles are:

*   `system`: The application-level instruction, such as `"You are a helpful assistant."`
*   `user`: The human message.
*   `assistant`: The model's reply.

Some APIs also support roles such as `developer` or tool-related message types. In this chapter, we use `system`, `user`, and `assistant` because they remain broadly compatible across OpenAI-style providers.

Every time the user types something, you append it to the list. Then you send the relevant part of the list to the API. The API returns an assistant message. You append that reply, then repeat the loop.

<img width="300" height="600" alt="CLI prompt enters a message list, goes to the LLM provider API, and returns streamed text" src="/assets/img/books/llm-engineering/ch3-1.png" />

The key point is that the model does not persist memory between requests unless your application explicitly sends earlier messages back.

A minimal in-memory history looks like this:

```python
messages = [
    {"role": "system", "content": "You are a concise assistant."}
]

messages.append({"role": "user", "content": "What is a context window?"})

# Send messages to the API...

messages.append({
    "role": "assistant",
    "content": "A context window is the maximum amount of text..."
})
```

Keep two kinds of context separate:

*   **Persistent instructions:** The system prompt and application policy that should stay at the top of the conversation.
*   **Dynamic history:** The user and assistant turns that grow during the session.

This separation matters when you start trimming history. You usually want to preserve the system instruction while removing, summarizing, or compressing older user and assistant turns.

System instructions are influential, but they are not magic. Later user messages, retrieved context, and tool outputs can still create conflicts. Production systems should use validation, guardrails, and tool permissions instead of relying only on a system prompt.


Source: [legacy chapter 3](https://github.com/mshojaei77/mshojaei77.github.io/blob/4e7fbd47aca25c33193452db0ea52256c2179add/book/legacy/ch3.md), section Context Growth Management.

## Context Growth Management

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


Source: [legacy chapter 4](https://github.com/mshojaei77/mshojaei77.github.io/blob/4e7fbd47aca25c33193452db0ea52256c2179add/book/legacy/ch4.md), section Context Assembly.

## Context Assembly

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
