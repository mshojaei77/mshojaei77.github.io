# V3.1 chapter 1 — migration excerpts

Editorial working material. These excerpts require review and expansion before publication. The original chapters remain available.


Source: [legacy chapter 3](/book/ch3.html), section Chat API Structure.

## Chat API Structure

Before writing any code, we need to clear up a common source of confusion: modern LLM platforms often offer more than one way to generate text. In OpenAI-style ecosystems, two important interfaces are the **Chat Completions API** and the newer **Responses API**.

The **Responses API** is the recommended OpenAI interface for new greenfield applications. It is designed for text generation, multimodal input, structured outputs, built-in tools, function calling, streaming, and more agent-like workflows through one API.

So why does this chapter still teach the **message-array pattern** from Chat Completions?

Because this chapter is not about agents, built-in tools, file search, or multimodal orchestration. It is about learning the core loop behind a basic chatbot:

```text
messages -> model call -> streamed answer -> save assistant reply -> repeat
```

The Chat Completions style makes that loop easy to see. It uses a plain list of messages with roles like `system`, `user`, and `assistant`. Many providers and routing layers also expose OpenAI-compatible chat-completion-style APIs, so this pattern is still useful when you want portability across vendors.

An **OpenAI-compatible provider** is a service that accepts the same general request shape as the OpenAI SDK or REST API, even if another company is actually serving the model. In practice, that often means your code stays mostly the same and only your configuration changes:

```text
OPENAI_BASE_URL=https://openrouter.ai/api/v1
OPENAI_MODEL=openai/gpt-5-nano
```

With a direct REST call, the request usually looks like this:

```text
POST https://openrouter.ai/api/v1/chat/completions
Authorization: Bearer $OPENAI_API_KEY
Content-Type: application/json

{
  "model": "openai/gpt-5-nano",
  "messages": [
    {"role": "system", "content": "You are a concise assistant."},
    {"role": "user", "content": "Explain KV cache in one paragraph."}
  ],
  "temperature": 0.4,
  "max_tokens": 500,
  "stream": true
}
```

In Python, prefer using the official OpenAI SDK with a `base_url` override instead of hand-rolling HTTP requests. The SDK gives you typed objects, cleaner streaming iteration, built-in request handling, and fewer mistakes around request shape.

```python
from openai import OpenAI

client = OpenAI(
    api_key=OPENAI_API_KEY,
    base_url=OPENAI_BASE_URL,
)
```

Some OpenAI-compatible providers support or request extra attribution headers. For example, OpenRouter commonly uses headers such as `HTTP-Referer` and `X-Title` to identify the app. Treat those as provider-specific configuration, not part of the universal chat-completions contract.

For this chapter, the important difference is **state management**. With Chat Completions, you manage the conversation state yourself: your Python app stores the message history and resends the relevant part of that history on every turn. That manual state management is useful because it forces you to see what a chatbot actually is: an application that manages context, controls token growth, streams output, and decides what the model is allowed to see.

> **Practical rule:**
> Use the message-array pattern to learn the fundamentals. Move to a Responses-style API when you need richer built-in tools, provider-managed conversation state, multimodal input, or more complex agent workflows.


Source: [legacy chapter 3](/book/ch3.html), section Roles and Message History.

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


Source: [legacy chapter 3](/book/ch3.html), section Command-Line Chatbot Design.

## Command-Line Chatbot Design

We will build this chatbot in plain **Python** and run it in the terminal. That keeps the architecture simple and makes the chatbot loop impossible to miss before we bring in a web framework.

There are six mechanics you need to understand.

**1. Secure secret loading**\
Load configuration from environment variables at startup rather than scattering credentials through the code.

**2. Conversation state**\
In a CLI chatbot, there is no browser session and no framework-managed state object. We keep the conversation in a Python list and reuse it inside a `while True` loop. As long as the process stays alive, the message history stays in memory.

```python
messages = [
    {"role": "system", "content": "You are a concise assistant."}
]

while True:
    user_input = input("You: ").strip()
    if not user_input:
        continue

    messages.append({"role": "user", "content": user_input})
```

**3. Control commands**\
A CLI chatbot should support a few commands that never go to the model.

```python
if user_input == "/exit":
    break
if user_input == "/clear":
    messages = messages[:1]
    print("Conversation cleared.")
    continue
if user_input == "/stats":
    print(f"Messages in memory: {len(messages)}")
    continue
```

**4. The stateless API call**\
Before each request, build the message list you want the provider to see. Set an output token limit to prevent runaway generations, and enable streaming.

```python
request_messages = trim_messages(messages, max_messages=20)
```

**5. Streaming the reply**\
Print text chunks as they arrive so the interface feels alive rather than blocked.

**6. Appending the final reply back to history**\
The model will not remember what it just said unless you save that answer yourself.

```python
messages.append({"role": "assistant", "content": assistant_reply})
```

The CLI may look simple, but it already includes the core architecture of many production chat systems: state assembly, request dispatch, streaming output, state update, context control, and failure handling.
