# Chapter 15 — RAG Evaluation and Failure Analysis

Writer-agent assignment · English · V3.1 · Unpublished

Chapter identity: `rag-evaluation` · Part 4 · Difficulty: LLM Engineering

## Assignment

Complete the chapter against the approved scope. Reuse the material below where technically sound. Keep measured results distinct from proposed experiments. Do not mark the chapter published until the acceptance criteria are met.

## Central engineering question

How can an engineer explain and measure rag evaluation and failure analysis?

## Prerequisites

Chapter identities: 14. Review their published material or record unavailable prerequisites. Define terms before using them.

## Learning objectives

- Explain extraction evaluation
- Explain candidate retrieval
- Explain reranking
- Explain evidence coverage
- Explain context quality
- Explain correctness
- Explain faithfulness
- Explain citations
- Explain answerability
- Explain abstention
- Explain oracle retrieval
- Explain oracle context

## Mandatory coverage

- extraction evaluation
- candidate retrieval
- reranking
- evidence coverage
- context quality
- correctness
- faithfulness
- citations
- answerability
- abstention
- oracle retrieval
- oracle context

## Mathematical requirements

- Compare oracle and actual retrieval
- State assumptions, units and limitations where applicable

## Misconceptions

- Answer quality alone cannot locate a retrieval failure

## Failure modes

- Oracle context masks retrieval defects

## Out of scope

- General metrics belong to 5

## Experiment and laboratory

- **baseline**
  Fixed task set and default configuration
- **independent variables**
  - Replace retrieval or context with an oracle
- **controlled variables**
  - task set
  - model revision
  - evaluation protocol
- **metrics**
  - component failure rates
- **expected learning outcomes**
  - Explain changes in component failure rates with limitations

Laboratory 4. Record actual environment, inputs, outputs and limitations.

## Research questions and sources

- **questions**
  - Which primary evidence supports the assumptions behind rag evaluation and failure analysis?
- **primary sources**
  - None recorded in the approved specification.
- **claims requiring verification**
  - Answer quality alone cannot locate a retrieval failure
  - Check version-specific behavior against primary documentation

Further reading
- None recorded in the approved specification.

## Chapter boundaries

- General metrics belong to 5

Ownership
- **primary**
  - extraction evaluation
  - candidate retrieval
  - reranking
  - evidence coverage
  - context quality
  - correctness
  - faithfulness
  - citations
  - answerability
  - abstention
  - oracle retrieval
  - oracle context
- **deferred**
  - General metrics belong to 5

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
