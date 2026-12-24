# Chapter 14 — Advanced Retrieval and RAG Optimization

Writer-agent assignment · English · V3.1 · Unpublished

Chapter identity: `advanced-retrieval` · Part 4 · Difficulty: LLM Engineering

## Assignment

Complete the chapter against the approved scope. Reuse the material below where technically sound. Keep measured results distinct from proposed experiments. Do not mark the chapter published until the acceptance criteria are met.

## Central engineering question

How can an engineer explain and measure advanced retrieval and rag optimization?

## Prerequisites

Chapter identities: 13. Review their published material or record unavailable prerequisites. Define terms before using them.

## Learning objectives

- Explain BM25
- Explain hybrid retrieval
- Explain RRF
- Explain reranking
- Explain cross-encoders
- Explain late interaction
- Explain ColBERT
- Explain query rewriting
- Explain expansion
- Explain HyDE
- Explain hierarchy
- Explain contextual retrieval
- Explain late chunking
- Explain multi-hop
- Explain GraphRAG

## Mandatory coverage

- BM25
- hybrid retrieval
- RRF
- reranking
- cross-encoders
- late interaction
- ColBERT
- query rewriting
- expansion
- HyDE
- hierarchy
- contextual retrieval
- late chunking
- multi-hop
- GraphRAG

## Mathematical requirements

- Measure candidate recall before reranking
- State assumptions, units and limitations where applicable

## Misconceptions

- Reranking cannot recover absent candidates

## Failure modes

- Query expansion drifts

## Out of scope

- Evaluation methodology belongs to 15

## Experiment and laboratory

- **baseline**
  Fixed task set and default configuration
- **independent variables**
  - Ablate hybrid retrieval and reranking
- **controlled variables**
  - task set
  - model revision
  - evaluation protocol
- **metrics**
  - recall at k and latency
- **expected learning outcomes**
  - Explain changes in recall at k and latency with limitations

Laboratory 4. Record actual environment, inputs, outputs and limitations.

## Research questions and sources

- **questions**
  - Which primary evidence supports the assumptions behind advanced retrieval and rag optimization?
- **primary sources**
  - None recorded in the approved specification.
- **claims requiring verification**
  - Reranking cannot recover absent candidates
  - Check version-specific behavior against primary documentation

Further reading
- None recorded in the approved specification.

## Chapter boundaries

- Evaluation methodology belongs to 15

Ownership
- **primary**
  - BM25
  - hybrid retrieval
  - RRF
  - reranking
  - cross-encoders
  - late interaction
  - ColBERT
  - query rewriting
  - expansion
  - HyDE
  - hierarchy
  - contextual retrieval
  - late chunking
  - multi-hop
  - GraphRAG
- **deferred**
  - Evaluation methodology belongs to 15

## Reusable material

- None recorded in the approved specification.

Companion projects
- None recorded in the approved specification.

## Acceptance criteria

- Cover the mandatory concepts with accurate definitions and scoped examples.
- Provide a reproducible baseline, one controlled variation and a measurable outcome.
- Explain failure cases and limitations; verify claims against cited primary sources.
- Respect chapter ownership and omit generic infrastructure tutorials.
- Check links, code, diagrams and equations; distinguish measured results from proposed work.
- Provide English front matter and canonical path per integration instructions. Leave Persian unavailable until an approved translation exists.

## Existing editorial draft

No consolidated draft is recorded. Use the source sections listed above where applicable; otherwise author the missing material from the approved specification.
