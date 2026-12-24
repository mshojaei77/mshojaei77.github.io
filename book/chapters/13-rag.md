---
layout: book-chapter
lang: en
book_id: llm-engineering
chapter_number: 13
book_order: 13
book_status: published
title: "Retrieval-Augmented Generation"
description: "parametric knowledge, retrieval, evidence selection, context construction, grounding, citations, sufficiency, abstention, conflicting evidence, ACL filters, tenant scope, authorization, citation access"
permalink: /book/v31/rag.html
nav_exclude: true
---
# Chapter 13: Retrieval-Augmented Generation

## Search Is Not an Answer

Semantic search answers this question:



RAG answers a larger question:



A retrieval result may contain a passage and its source location.



A grounded answer should identify the passages that support its claims.



The second response is more useful because it gives the user an answer and gives the application evidence it can display, log, and inspect.

This is the first practical boundary of RAG: the answer is only as good as the retrieved context. If retrieval misses the right chunk, the model is being asked to answer without evidence. A stronger model may sound more confident, but it cannot cite a chunk it never received.

## The Basic RAG Loop

A basic RAG request has five steps:



The smallest version can be written as plain Python pseudocode:



This is the whole mental model. Everything else in this chapter improves one part of that loop.

The loop also explains what can go wrong:

| Step | What Breaks |
| :--- | :--- |
| Embed query | The query vector does not capture the user's intent. |
| Search | The right chunk is not returned. |
| Build context | Too much, too little, duplicated, or badly labeled evidence is used. |
| Prompt | The model is allowed to guess or ignore sources. |
| Generate | The answer sounds plausible but is not supported. |
| Return evidence | Citations do not map to real document locations. |

Do not start with LangChain. First build the pipeline manually so the framework has something to simplify.

The full flow looks like this:



At this point, you should be able to explain RAG without saying LangChain, Milvus, or OpenRouter. Those tools implement the loop; they are not the loop.

## RAG-Ready Chunks and Metadata

Chapter 12 describes searchable representations. A RAG system also needs stable source locations for citations.

Lazy metadata creates weak citations. If all you store is text, the model may answer correctly but the user cannot verify where the answer came from. Good citation behavior starts during ingestion, not during generation.

A RAG-ready chunk should carry this information:



Each field has a job:

| Field | Why It Matters |
| :--- | :--- |
| `doc_id` | Groups chunks from the same document. |
| `chunk_id` | Gives every evidence block a stable citation target. |
| `source` | Lets the UI show the original file or URL. |
| `page` | Lets users verify PDF evidence. |
| `section` | Gives human-readable location when page numbers are missing. |
| `text` | Provides the evidence shown to the model and user. |
| `token_count` | Helps build context without exceeding a budget. |
| `content_hash` | Supports duplicate detection and reindexing. |
| `created_at` | Helps debug stale indexes. |
| `indexed_at` | Shows when this chunk entered the retrieval system. |
| `source_updated_at` | Helps detect stale embeddings after a source document changes. |
| `parser_version` | Helps explain why chunks changed after parser upgrades. |
| `embedding_model` | Records which embedding model produced the stored vector. |

For HTML and Markdown, page numbers may not exist. Use section titles, heading paths, URLs, or paragraph IDs instead. For PDFs, page numbers are useful but not always perfect. If parsing preserves a page range better than a single page, store the range.

Store tenant and access-control metadata with each chunk. Enforce permissions before constructing model context. Chapter 31 consolidates security controls.

The practical rule is:



## Manual RAG Without a Framework

The manual implementation uses four replaceable components:

| Component | Job |
| :--- | :--- |
| `ChatModel` | Generate the final answer from messages. |
| `Embedder` | Convert documents and questions into vectors. |
| `VectorStore` | Store chunk vectors and search them. |
| `RagPipeline` | Connect retrieval, context building, prompting, and answer formatting. |

Start with small interfaces:



These interfaces are the portability layer. OpenRouter, Groq, Ollama, Milvus, Qdrant, LangChain, and LlamaIndex should not leak across the whole application. An adapter is a small class that hides provider-specific code behind a common interface. Keep provider-specific code behind adapters so the RAG pipeline stays readable.

For embeddings, this chapter uses a local open model by default:



Local embeddings reduce provider cost and keep document text out of hosted embedding APIs. The tradeoff is that your machine now owns model download, CPU or GPU use, batching, and dependency compatibility.

The ingestion flow still follows Chapter 5:



Keep parser output normalized:



This is not a complete document parser. It is a cleanup step after parsing. Real PDFs, spreadsheets, scans, and tables often need stronger tools, but the RAG contract does not change. Better parsing produces better chunks; better chunks produce better retrieval; better retrieval gives the model better evidence.

## Context Construction and Token Budgeting

Retrieved chunks are not automatically good context. They are candidates. The context builder decides which candidates the model actually sees.

A token budget is the maximum number of tokens your application is willing to spend on retrieved context for one model call. It is smaller than the model's full context window because the prompt also needs room for instructions, the user question, and the generated answer.

The context builder has five jobs:

1. Remove duplicate chunks.
2. Keep the most relevant chunks.
3. Stay inside a token budget.
4. Label each chunk with a stable source ID.
5. Produce a context block the model can cite.

The simplest version uses a rough token estimate. For English text, this is good enough for a starter kit:



Then build a context block:



This code is basic, but it teaches the core habit: context is a limited resource. More chunks are not always better. Too much context costs more, slows the response, and can make the answer less focused.

## Source Citations as a Product Contract

Do not treat citations as decoration. Citations define how the user verifies the answer and how engineers debug the system.

Keep the answer, validated citations and diagnostic retrieval records separate.



Resolve validated citation IDs to source metadata in the application.



The model may include inline citations in the prose, but the application should still attach source metadata itself. That gives the UI something reliable to render even if the model formats citations imperfectly.

## Debugging Retrieval and Context

Record a restricted debug trace early:



Record candidate IDs, context IDs, proposed citation IDs and validated citation IDs separately.



When a RAG answer is wrong, debug in this order:

1. Did ingestion extract the relevant text?
2. Did chunking keep the answer in one usable chunk?
3. Did metadata preserve source, page, and section?
4. Did retrieval return the expected chunks?
5. Did the context builder include those chunks?
6. Did the context fit inside the token budget?
7. Did the prompt require grounded answers?
8. Did the answer cite real source labels?
9. Did the model say "I don't know" when evidence was missing?

Most beginner debugging starts too late. Looking only at the final answer hides the real failure. A useful RAG log records the trace:



This is not full observability. It is enough to debug the basic system.

## Smoke Tests and Starter Metrics

Chapter 15 covers RAG evaluation in depth. Start with a smoke test that separates retrieval, context and answer failures.

Start with labeled cases containing a question, expected evidence IDs and an answerability label.



The smoke test should check four things:



That can be implemented without a heavy evaluation framework:



Then aggregate the case results into a small report. The values below are illustrative targets and example output. Run the tests on your own dataset before reporting measurements.



These numbers are not a launch-grade evaluation. They are a learning checkpoint and a portfolio signal. They show that the project is more than a chatbot demo: it has an answer contract, a retrieval expectation, refusal behavior, and basic operational measurements.

## Common Failure Scenarios

Basic RAG fails in predictable ways.

| Failure | Likely Cause | Fix |
| :--- | :--- | :--- |
| The answer is fluent but unsupported. | The prompt allowed model memory or the context did not contain evidence. | Require answer-from-context behavior and show retrieved chunks. |
| The right document exists but was not retrieved. | Chunking, embedding model, or query wording missed the signal. | Inspect chunks and add retrieval smoke tests. |
| The right document was retrieved but the wrong page was cited. | Parser lost page metadata or chunks span page boundaries. | Preserve page or page-range metadata during parsing. |
| The model says "I don't know" too often. | Retrieval is too narrow or chunks are too small. | Increase `top_k`, inspect missing chunks, and adjust chunking. |
| The answer includes too many citations. | The prompt asks for citations but not concise synthesis. | Ask for concise answers and cite only supporting sources. |
| The answer changes after reingestion. | Chunk IDs shifted or the index is stale. | Use content hashes and stable document IDs. |
| A user sees private content. | Retrieval included content the user should not see. | Do not solve this in the prompt. Full access control belongs in production and security chapters. |
| Latency is too high. | Too many chunks, large context, slow local embeddings, or slow model. | Reduce context budget, batch embeddings, cache repeated work, or choose a faster model. |

The most important failure rule is:



## Authorization and evidence validation

Retrieval candidates are not citations. Apply tenant and document ACL filters during retrieval, then recheck authorization before constructing context. Do not send unauthorized text to the model. Recheck access when resolving a citation, since permissions may have changed. Keep candidate IDs, context IDs, model-proposed citation IDs and validated supporting IDs separate in traces.

The following minimal example assumes a trusted authorization service has supplied the allowed IDs. The model cannot change that set. A citation must refer to evidence in the actual context and pass a support check. Membership alone does not establish that the passage supports the claim.

```python
def build_context(candidates, allowed_ids, max_chars):
    context = {}
    remaining = max_chars
    for item in candidates:
        key = item["id"]
        if key not in allowed_ids or key in context:
            continue
        if len(item["text"]) > remaining:
            continue
        context[key] = item["text"]
        remaining -= len(item["text"])
    return context

def validate_citations(proposed_ids, context, allowed_now, supports):
    return [key for key in dict.fromkeys(proposed_ids)
            if key in context and key in allowed_now
            and supports(key, context[key])]
```

This character budget is a teaching approximation. Production budgeting should use the model tokenizer and reserve space for instructions, the question and output. The support predicate must evaluate the answer claim against the passage; use human review or a calibrated verifier for consequential decisions. If no evidence supports the answer, abstain. Never return the raw candidate list as verified citations.

## Test the failure boundaries

Use two tenants with overlapping queries and disjoint document permissions. Verify that neither context nor citations contain the other tenant's IDs or text. Revoke access between retrieval and citation resolution and verify the citation is rejected. Test missing evidence and contradictory passages separately. Compare the retrieved context with an oracle context to distinguish retrieval failures from generation failures.


## Run the manual loop

The retrieval adapter must filter by tenant and ACL at query time. Recheck access against trusted policy before assembling context and again before returning the answer. The generation adapter returns an answer and proposed citation IDs. The support check evaluates the answer against the cited passage.

```python
def build_context(candidates, allowed_ids, max_chars):
    context = {}
    remaining = max_chars
    for item in candidates:
        key = item["id"]
        if key not in allowed_ids or key in context:
            continue
        if len(item["text"]) > remaining:
            continue
        context[key] = item["text"]
        remaining -= len(item["text"])
    return context

def rag(question, tenant, retrieve, authorize, generate, supports, max_chars=4000):
    candidates = retrieve(question, tenant)
    allowed = {c["id"] for c in candidates if authorize(tenant, c["id"])}
    context = build_context(candidates, allowed, max_chars)
    empty = {"answer": "Insufficient evidence", "citations": []}
    if not context:
        return empty
    answer, proposed = generate(question, context)
    allowed_now = {key for key in context if authorize(tenant, key)}
    # Revocation can invalidate the whole answer, even for an uncited passage.
    if len(allowed_now) != len(context):
        return empty
    citations = [key for key in dict.fromkeys(proposed)
                 if key in context and supports(answer, context[key])]
    if not citations:
        return empty
    return {"answer": answer, "citations": citations}
```

The character limit is a teaching approximation. Use the model tokenizer for production budgeting and reserve room for instructions, the question and output. A support check must cover the answer's claims. An ID match alone does not establish support. Test conflicting evidence, revoked permissions and insufficient evidence independently.
