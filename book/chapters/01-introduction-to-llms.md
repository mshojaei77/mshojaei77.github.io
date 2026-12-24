---
layout: book-chapter
lang: en
book_id: llm-engineering
chapter_number: 1
book_order: 1
book_status: published
title: "Introduction to LLMs through Experimentation"
description: "model interaction, stateless APIs, chat loop, nondeterminism, tokens, latency"
permalink: /book/v31/introduction-to-llms.html
nav_exclude: true
---
# Chapter 1: Introduction to LLMs through Experimentation

A model call receives the input supplied for that call. In a stateless chat API, the application sends the conversation history again when it needs the model to use it. A provider may offer server-side conversation storage, but its retention and retrieval behavior are a separate contract.

## First interaction

Start with one question and inspect the response before building a chat interface. The example uses an OpenAI-compatible client; set OPENAI_API_KEY and OPENAI_MODEL in your environment. Set OPENAI_BASE_URL only when using a compatible endpoint. Provider support for parameters and usage fields varies.

```python
import os
from openai import OpenAI

client = OpenAI()
model = os.environ["OPENAI_MODEL"]
messages = [{"role": "system", "content": "Answer concisely."}]

while True:
    question = input("You: ").strip()
    if not question or question == "/exit":
        break
    request = messages + [{"role": "user", "content": question}]
    response = client.chat.completions.create(
        model=model, messages=request, max_tokens=256
    )
    reply = response.choices[0].message.content or ""
    print("Assistant:", reply)
    if response.usage:
        print("Input tokens:", response.usage.prompt_tokens,
              "Output tokens:", response.usage.completion_tokens)
    messages = request + [{"role": "assistant", "content": reply}]
```

The history is updated after a successful response. If the call fails, the pending question has not been committed to the history. The example assumes a text response; inspect finish reasons and provider error details before extending it to tools or other modalities.

## Observe the boundary

Ask for a short explanation, then ask what the previous answer omitted. Repeat the second request with only that question in the message list. Compare the answers and record the actual input and output token counts. The model may produce different wording on repeated calls. A plausible answer does not establish that the model used the intended evidence.

For a controlled trial, keep the model revision, prompt and decoding settings fixed. Change only whether the prior turn is included. Record elapsed time and usage for each call. If the provider does not expose usage, label a tokenizer estimate as an estimate. Never include secrets in the saved transcript.

## First laboratory

Keep a small set of questions covering a factual answer, an ambiguous request and a follow-up that depends on history. Record the request, response, settings and a short failure label for each case. The milestone is a working loop and an evidence log. The [generation chapter](/book/v31/tokenization-generation.html) covers decoding in detail.

## Inspect a failure

Try a question that cannot be answered from the supplied information. Check whether the model asks for clarification or invents a detail. Then add the missing information and repeat the request. Keep the two responses and label the difference. A useful observation describes the input and the behavior, without assuming the model's internal cause.

The message list is application state. Removing an earlier turn removes its text from the next request. Long histories also consume input tokens. Track input and output usage separately and keep the system instruction when experimenting with a shorter history. Chapter 9 develops context selection and compression.

For a reproducible record, save the model identifier, request settings, time and usage alongside each case. Avoid saving credentials or sensitive user text in the experiment log. Repeated calls can vary, so use several trials when comparing behavior.
