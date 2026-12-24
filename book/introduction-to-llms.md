---
layout: book-chapter
lang: en
book_id: llm-engineering
chapter_number: 1
book_order: 1
book_status: published
title: "Introduction to LLMs through Experimentation"
description: "model interaction, stateless APIs, chat loop, nondeterminism, tokens, latency"
permalink: /book/introduction-to-llms/
nav_exclude: true
---
# Introduction to LLMs through Experimentation

Ask an assistant to explain why the Moon shows us roughly the same face. Then ask, “Would that change if it rotated twice as fast?” The follow-up makes sense because you both know what “it” refers to. Start a new conversation and send only the second question. Now the assistant might ask what you mean, or it might guess. A confident answer in the new conversation doesn't mean it remembered the first one.

That difference is a useful place to start. When we build an application around a language model, we need to know what information reaches the model on each request. We also need to know which part of the system keeps the conversation. A chat window can hide that boundary quite well.

## A model call is not a conversation

A model call takes an input and returns an output. A conversation is a sequence of turns that an application presents as one interaction. The model's learned parameters don't change just because someone sent another message. To use an earlier turn, the system must make the relevant information available again.

This doesn't mean that every API requires you to send the full transcript in every HTTP request. Some endpoints accept a list of messages; others can resolve a reference to previously stored state. Either way, the model needs an input assembled from the information available for that turn. A conversation ID is a reference for the service, not a memory inside the model.

For the Moon example, an assistant might first explain that the Moon takes about as long to rotate as it takes to orbit Earth. The follow-up asks about changing that rotation. In a fresh conversation, “it” has no explicit referent. The difference is visible in the requests, even if the two answers happen to sound similar.

Figure 1 separates the application store, the request and the provider. A provider-managed state reference is an alternative path, not an instruction to send the same history twice.

```mermaid
flowchart TD
    U[User] --> A[Application]
    A <--> S[Application conversation store]
    A --> P[Request payload: instructions and selected turns]
    P --> M[Model provider]
    M --> R[Response]
    R --> A
    A --> U
    A -. Optional state reference .-> C[Provider conversation state]
    C -. Resolved by provider .-> M
```

*Figure 1 — The application can send selected messages itself or use a provider-supported state reference. The payload boundary and the storage boundary are separate.*

## What travels with a request?

A **message** has a role and content. The role tells the service how to interpret the message in the interaction. A user message contains the user's request; an assistant message contains a prior response. Application instructions can be supplied separately or as an instruction-role message, depending on the API. Roles do not grant permission to access data or perform actions.

Here are two illustrative transcripts. They're a readable view of the information, not a promise about any provider's wire format. The assistant text is a hypothetical response.

```text
Turn 1 — request
  instruction: Explain in plain language.
  user: Why does the Moon show us roughly the same face?

Turn 1 — response
  assistant: Its rotation and orbit take roughly the same time.
```

```text
Turn 2 — request, with history supplied by the application
  instruction: Explain in plain language.
  user: Why does the Moon show us roughly the same face?
  assistant: Its rotation and orbit take roughly the same time.
  user: Would that change if it rotated twice as fast?

Turn 2 — response
  assistant: The visible face would change over the orbit.
```

Notice that the second request contains both the earlier question and the earlier answer. The assistant's earlier answer is input this time. If we send only the final user line, the model has to interpret it without the Moon example. It may still produce a fluent sentence. Fluency won't tell us whether the missing context was available.

The sequence below makes the difference visible. The application stores the first turn and includes it when building the second request.

```mermaid
sequenceDiagram
    participant U as User
    participant A as Application
    participant M as Model service
    U->>A: Why does the Moon show the same face?
    A->>M: Instructions and first question
    M-->>A: First answer
    A-->>U: First answer
    U->>A: What if it rotated twice as fast?
    A->>M: Instructions, first question, first answer, follow-up
    M-->>A: Follow-up answer
    A-->>U: Follow-up answer
```

*Figure 2 — The second call carries the earlier exchange because the application included it. The model service receives a new request for each turn.*

## Follow the messages in code

The transcripts show what reaches the service. Now look at the small piece of
application code that builds them. Watch when `history` changes. The model
service receives `request_messages`; the next request gets the earlier answer
only because the application saved it.

This example uses the [OpenAI Python SDK](https://github.com/openai/openai-python)
with Chat Completions. Set `OPENAI_API_KEY` and `OPENAI_MODEL` in your environment
before running it. Choose a text model that supports this endpoint and the
`system` role. The two calls can incur charges. The questions are fixed so you
can compare the requests without typing into a chat interface.

```python
import os
from openai import OpenAI

client = OpenAI()
history = [{"role": "system", "content": "Explain in plain language."}]
questions = [
    "Why does the Moon show us roughly the same face?",
    "Would that change if it rotated twice as fast?",
]

for question in questions:
    request_messages = [*history, {"role": "user", "content": question}]
    print(request_messages)  # Synthetic example only
    completion = client.chat.completions.create(
        model=os.environ["OPENAI_MODEL"],
        messages=request_messages,
    )
    choice = completion.choices[0]
    if choice.finish_reason != "stop" or not choice.message.content or choice.message.refusal:
        raise RuntimeError("No complete text answer; history was not updated")
    answer = choice.message.content
    history = [*request_messages, {"role": "assistant", "content": answer}]
    print(answer)
    if completion.usage is not None:
        print("Input tokens:", completion.usage.prompt_tokens)
```

On the first pass, `request_messages` contains the instruction and the first
question. The service returns a completion. After a complete text answer, the
application adds the question and answer to `history`. On the second pass,
unpacking `history` puts both earlier messages before the follow-up. Remove
those two messages and the service no longer receives the Moon context.

This is an in-memory teaching example. It stops on an incomplete or refused
answer and does not save that turn. A request error also stops the loop before
the history update. A real application needs an explicit policy for retries,
session ownership, access control and storage. Printing full messages is
useful here because the questions are synthetic; avoid logging private chats.
The code shows the application-managed path, not provider-managed chaining.

## Who owns the conversation?

In one design the application owns the transcript. It can keep it in memory for a short session or in a store if the product needs to resume later. Before a model call, it reads the relevant turns and builds the request. After a successful response, it decides what to save. A failed or partial response needs an explicit policy so it isn't silently recorded as a completed answer.


Application-managed history gives us a place to enforce session ownership, choose which turns to send and decide when to delete them. It also makes us responsible for storage, access control, recovery and deletion. An in-memory list disappears when the process stops. A database can survive a restart, but only if we actually save the turns and associate them with the right user and session.

A provider may manage some of that state. OpenAI's [conversation state guide](https://developers.openai.com/api/docs/guides/conversation-state) describes manually sending messages and, for the Responses API, chaining with previous_response_id or using a conversation object. The [Chat Completions reference](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create) describes a messages list containing the conversation so far. Saving a Chat Completion for later retrieval is a separate capability; it doesn't turn the next Chat Completions request into an automatically resumed conversation.

With a response chain, the service resolves the referenced context. OpenAI documents that top-level Responses instructions apply to the request that supplies them; they are not automatically carried over through previous_response_id. Supply the instructions needed for the new request. A conversation object is another state mechanism, with its own item lifecycle. Check the [current state guide](https://developers.openai.com/api/docs/guides/conversation-state) before choosing one.

Storage is also a privacy and operations decision. OpenAI's [data controls](https://developers.openai.com/api/docs/guides/your-data) distinguish application state from abuse-monitoring logs. The documented standard Responses retention is 30 days by default or with store set to true, with exceptions; conversation items have a different lifecycle and are not subject to that 30-day limit. Chat Completions storage depends on the project setting and store. Setting store to false does not by itself disable abuse monitoring. Check the current endpoint rules and your organization's settings before relying on a retention period.

Zero Data Retention is an approved control with eligibility and feature limitations. OpenAI documents that store is treated as false for Responses and Chat Completions under that control; some other capabilities can still retain application state. Its data-controls table lists Conversations as ineligible. A design that relies on retrieving a stored response or conversation must therefore be checked against the actual data-control configuration. Do not promise a user that data is never retained just because one request used store=false.

## Why identical requests can differ

A model generates a continuation from the input. Many generation configurations sample among possible next tokens, so two requests with the same visible text may produce different wording or different decisions. Even when a service offers a more deterministic setting, changes in the model revision, serving implementation or numerical execution can matter. A different answer is not automatically a failure; the question is whether it still satisfies the task.

For example, “roughly the same face” and “nearly the same side” could both be acceptable descriptions of the Moon. Claiming that the Moon does not rotate is a different kind of change. Comparing strings alone would flag both. Write down what must remain true before deciding what variation matters.

OpenAI's [archived seed example](https://developers.openai.com/cookbook/examples/reproducible_outputs_with_the_seed_parameter) describes best-effort consistency for the supported Chat Completions configurations it covered. It is not a guarantee of identical outputs. A system_fingerprint, when returned, can help identify changes in the serving configuration; it is not a model-quality score or a universal API field. Check the [current endpoint reference](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create) and model documentation before assuming a seed or sampling parameter is supported.

For a comparison, record the model identifier and revision when available, endpoint, request content or a safe reference to it, supported settings, output limit and response status. Record a fingerprint if the service returns one. Keep the environment and task fixed where possible. If a hosted provider does not expose a revision or a setting, record that limitation rather than pretending the runs were identical.

## What history costs

A longer conversation can send more input on every turn. If the application replays all earlier messages, the first message is included again and again. A provider-managed chain can hide that repetition from the HTTP body without eliminating the input processed for the new response. OpenAI explicitly says previous input tokens in a response chain are billed as input tokens. Check the provider's [state and billing explanation](https://developers.openai.com/api/docs/guides/conversation-state) and pricing for the model you use.

Figure 3 is a worked illustration, not a measurement. Assume 20 instruction tokens, 40 tokens per user turn and 40 per assistant reply. Ignore message-format overhead, caching and any other inputs. Each follow-up adds the previous user and assistant messages to the next request.

```mermaid
flowchart TD
    A[Turn 1: 20 instructions + 40 user = 60 input] --> B[Turn 2: 60 + 40 reply + 40 user = 140 input]
    B --> C[Turn 3: 140 + 40 reply + 40 user = 220 input]
```

*Figure 3 — Worked example: replaying the complete history adds another user/assistant pair each turn. The three requests contain 420 input tokens in total under these assumptions.*

The total is 60 + 140 + 220 = 420 input tokens. The final request contains only 220, but the earlier requests also consumed input. The assistant's first two replies count as output when generated and as input when replayed. Real counts depend on the tokenizer, message formatting and other request content. The example does not predict a bill.

Use the usage fields returned by the endpoint when available. OpenAI Chat Completions reports prompt and completion tokens; Responses uses input and output tokens. Cached-input details may be reported separately. Other providers use different fields and accounting rules, including cache creation or reads. Compare the [OpenAI reference](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create) and [Claude Messages reference](https://platform.claude.com/docs/en/api/messages) before mapping them into one dashboard. Missing usage is unknown, not zero.

For a simple cost estimate, multiply each billed token category by its applicable rate and add the categories. Use the provider's current rate units and avoid counting cached tokens twice. Some models also report reasoning tokens within output usage. Tool charges, cache writes or other service fees may need separate accounting. A local text tokenizer cannot by itself reproduce every provider's billed request, especially when message wrappers, tools or other modalities are involved.

Caching can change the cost and time of repeated input processing. OpenAI's [prompt caching guide](https://developers.openai.com/api/docs/guides/prompt-caching) describes reuse of an eligible matching prefix. Putting stable instructions before changing messages can help preserve a prefix; a match is not guaranteed. A cache is not a conversation archive. The service still needs the correct context, and new content still needs processing. Chapter 9 develops context selection and caching; Chapter 22 explains the execution and memory side.

## Latency is more than output speed

**Time to first token (TTFT)** is the time from sending a request to receiving the first generated token or, in a client measurement, the first visible text event. State which boundary you timed. Network delay, queueing, input processing and any work before visible text can affect that number. A stream event may contain more than one token, or no visible text at all.

**Generation throughput** describes how quickly output is produced, often in tokens per second. It is different from TTFT and from total end-to-end time. A response can start quickly and then stream slowly. Another can start late but finish soon afterward. For a non-streaming request, the client generally cannot measure TTFT from the final response alone.

For a streamed text response, record send time, first nonempty text event and completion time. The difference between the first two is client-observed time to first text. The difference between completion and send time is total client latency. Estimate output speed over the generation interval only when the token count and timing boundaries match; do not treat event count as token count. The [OpenAI latency guide](https://developers.openai.com/api/docs/guides/latency-optimization) distinguishes these measurements and recommends grouping comparable requests.

## Observe before changing

A useful first experiment compares two versions of the follow-up. Keep the question, model configuration and output budget fixed. In one condition include the first exchange. In the other, omit it. Predict what information is missing before looking at the answers. Repeat the comparison because one output can be misleading.

A second experiment repeats the same full request. Record the returned text and usage, then assess whether each answer refers to the right subject and satisfies the task. This separates wording variation from a meaningful error. If both answers are wrong, identical wording wouldn't make the system better.

Keep a small evidence log. The example below is illustrative; it contains no measured latency or model results.

| Field | What to record |
|---|---|
| Case | Moon follow-up, history present or absent |
| Configuration | Endpoint, model identifier and revision if exposed, supported settings, output limit |
| Input | Ordered messages or safe references to them; state ID if used |
| Observation | Response, status or finish reason, usage when returned, timing boundaries |
| Interpretation | Whether the referent was resolved, whether the answer is correct, and what remains uncertain |

If a response is incomplete, check its status or finish reason before scoring it. A timeout may leave you without final usage. Record that absence rather than substituting a zero. Keep sensitive content out of logs; use redacted examples or controlled identifiers where possible. A trace that exposes private conversations creates a new problem.

## What this does not solve

Sending history doesn't guarantee the model will use every message correctly. A long transcript can contain stale facts, conflicting instructions or untrusted text. A response can be well formed and still be factually wrong. The [Lost in the Middle study](https://aclanthology.org/2024.tacl-1.9/) found position effects on the models and tasks it tested; it does not establish a universal rule for every model. Test your own inputs.

Treat user messages and quoted documents as untrusted data. Do not let text in a conversation authorize a tool action or override application access controls. The [OWASP prompt injection guidance](https://genai.owasp.org/llmrisk/llm01-prompt-injection/) explains why instructions embedded in input can influence model behavior. Enforce permissions outside the model. Chapter 9 covers selecting and isolating context; Chapters 5 and 6 develop evaluation and error analysis.

## Choosing who owns state

Prefer application-managed history when you need explicit control over access, deletion, portability or exactly what is sent. That choice costs engineering work: the application must maintain the store and handle recovery. A provider-managed reference can be convenient when its retention, availability and access controls match your requirements. It can also make migration harder if the service cannot export the needed history.

The decision is conditional. If a provider's data controls cannot meet your retention policy, or a switch of provider requires a portable transcript, keep the necessary state under your control. If a managed service meets those constraints and reduces operational work, compare its actual cost and failure behavior with the application-managed alternative. Revisit the choice when requirements or measured workload change.

## Laboratory 1 — inspect the conversation boundary

Use a coding agent, a recorded request viewer or a provider playground to obtain the two request shapes above. You don't need to build a chat interface. Use synthetic questions and a model configuration you are authorized to run. If no API access is available, work from the illustrative transcripts and label the exercise unexecuted.

1. Predict the answer to the follow-up with and without the first turn. Identify the exact message that supplies the referent.
2. Compare the two request payloads and identify who stores the history. If a provider reference is used, record what is sent and what the service resolves.
3. Inspect the messages before the second request in the code. Predict what changes if you send the follow-up with only the instruction and no earlier exchange, then try it. Repeat each condition with the same documented settings. Record returned usage and timing, including missing fields. Compare task correctness as well as wording.
4. Introduce a misleading earlier answer, such as “the Moon never rotates.” Ask a follow-up that depends on it. Distinguish the fact that the text was supplied from the claim that it caused the result. Check the answer against the original question.
5. Write a short decision: who owns state, what is retained, who can delete it, and which observation or requirement would make you change the design.

The deliverable is the evidence log and decision, not a chat application. If a coding agent performs the calls, specify the inputs, permitted endpoint, budget and what it must record. Review the actual requests and results before accepting its summary. Chapter 4 explains tokenization and decoding in detail; Chapter 22 explains the execution costs behind the timing.

## References

- OpenAI, [Conversation state](https://developers.openai.com/api/docs/guides/conversation-state) — manual history, response chaining and conversation state.
- OpenAI, [Chat Completions API reference](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create) — messages, usage and supported request fields.
- OpenAI, [Data controls](https://developers.openai.com/api/docs/guides/your-data) — endpoint-specific storage, abuse monitoring and Zero Data Retention.
- OpenAI, [Prompt caching](https://developers.openai.com/api/docs/guides/prompt-caching) and [Latency optimization](https://developers.openai.com/api/docs/guides/latency-optimization) — prefix reuse and timing boundaries.
- OpenAI, [archived reproducibility example](https://developers.openai.com/cookbook/examples/reproducible_outputs_with_the_seed_parameter) — historical seed and fingerprint behavior; check current model support.
- Anthropic, [Messages API reference](https://platform.claude.com/docs/en/api/messages) — usage fields and cache accounting.
- Liu et al., [Lost in the Middle: How Language Models Use Long Contexts](https://aclanthology.org/2024.tacl-1.9/) — published experiments on context position.
- OWASP, [Prompt Injection](https://genai.owasp.org/llmrisk/llm01-prompt-injection/) — untrusted input and system-level risks.
