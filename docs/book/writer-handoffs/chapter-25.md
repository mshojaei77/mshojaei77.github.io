# Chapter 25 — Supervised Fine-Tuning and Parameter-Efficient Adaptation

Writer-agent assignment · English · V3.1 · Unpublished

Chapter identity: `supervised-adaptation` · Part 7 · Difficulty: Model Specialization

## Assignment

Complete the chapter against the approved scope. Reuse the material below where technically sound. Keep measured results distinct from proposed experiments. Do not mark the chapter published until the acceptance criteria are met.

## Central engineering question

How can an engineer explain and measure supervised fine-tuning and parameter-efficient adaptation?

## Prerequisites

Chapter identities: 24. Review their published material or record unavailable prerequisites. Define terms before using them.

## Learning objectives

- Explain justification
- Explain prompting versus RAG
- Explain SFT
- Explain formatting
- Explain full tuning
- Explain LoRA
- Explain QLoRA
- Explain PEFT
- Explain memory
- Explain hyperparameters
- Explain overfitting
- Explain forgetting
- Explain merging
- Explain evaluation

## Mandatory coverage

- justification
- prompting versus RAG
- SFT
- formatting
- full tuning
- LoRA
- QLoRA
- PEFT
- memory
- hyperparameters
- overfitting
- forgetting
- merging
- evaluation

## Mathematical requirements

- Evaluate base and adapter on held-out slices
- State assumptions, units and limitations where applicable

## Misconceptions

- Fine-tuning does not guarantee new factual knowledge

## Failure modes

- Catastrophic forgetting

## Out of scope

- Preference optimization belongs to 26

## Experiment and laboratory

- **baseline**
  Fixed task set and default configuration
- **independent variables**
  - Compare an adapter with the base model on held-out tasks
- **controlled variables**
  - task set
  - model revision
  - evaluation protocol
- **metrics**
  - task quality and memory
- **expected learning outcomes**
  - Explain changes in task quality and memory with limitations

Laboratory 7. Record actual environment, inputs, outputs and limitations.

## Research questions and sources

- **questions**
  - Which primary evidence supports the assumptions behind supervised fine-tuning and parameter-efficient adaptation?
- **primary sources**
  - {"title": "LoRA", "url": "https://arxiv.org/abs/2106.09685", "role": "Foundational reading; verify applicability to the model and workload"}
- **claims requiring verification**
  - Fine-tuning does not guarantee new factual knowledge
  - Check version-specific behavior against primary documentation

Further reading
- None recorded in the approved specification.

## Chapter boundaries

- Preference optimization belongs to 26

Ownership
- **primary**
  - justification
  - prompting versus RAG
  - SFT
  - formatting
  - full tuning
  - LoRA
  - QLoRA
  - PEFT
  - memory
  - hyperparameters
  - overfitting
  - forgetting
  - merging
  - evaluation
- **deferred**
  - Preference optimization belongs to 26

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
