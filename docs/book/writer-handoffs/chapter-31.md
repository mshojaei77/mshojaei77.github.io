# Chapter 31 — LLM Security, Safety and Behavioral Control

Writer-agent assignment · English · V3.1 · Unpublished

Chapter identity: `llm-security` · Part 9 · Difficulty: Engineering Synthesis

## Assignment

Complete the chapter against the approved scope. Reuse the material below where technically sound. Keep measured results distinct from proposed experiments. Do not mark the chapter published until the acceptance criteria are met.

## Central engineering question

How can an engineer explain and measure llm security, safety and behavioral control?

## Prerequisites

Chapter identities: 30. Review their published material or record unavailable prerequisites. Define terms before using them.

## Learning objectives

- Explain threat models
- Explain direct injection
- Explain indirect injection
- Explain jailbreaks
- Explain instruction-data boundaries
- Explain disclosure
- Explain memorization
- Explain retrieval poisoning
- Explain memory poisoning
- Explain excessive agency
- Explain authorization
- Explain guardrails
- Explain red teaming
- Explain defense-in-depth

## Mandatory coverage

- threat models
- direct injection
- indirect injection
- jailbreaks
- instruction-data boundaries
- disclosure
- memorization
- retrieval poisoning
- memory poisoning
- excessive agency
- authorization
- guardrails
- red teaming
- defense-in-depth

## Mathematical requirements

- Test authorization and false positives
- State assumptions, units and limitations where applicable

## Misconceptions

- Untrusted retrieved text cannot authorize tools

## Failure modes

- Indirect instruction injection

## Out of scope

- Consolidate controls introduced in 8, 9, 13, 16, 18 and 19

## Experiment and laboratory

- **baseline**
  Fixed task set and default configuration
- **independent variables**
  - Evaluate authorized defensive controls on adversarial fixtures
- **controlled variables**
  - task set
  - model revision
  - evaluation protocol
- **metrics**
  - attack success and false positives
- **expected learning outcomes**
  - Explain changes in attack success and false positives with limitations

Laboratory 9. Record actual environment, inputs, outputs and limitations.

## Research questions and sources

- **questions**
  - Which primary evidence supports the assumptions behind llm security, safety and behavioral control?
- **primary sources**
  - None recorded in the approved specification.
- **claims requiring verification**
  - Untrusted retrieved text cannot authorize tools
  - Check version-specific behavior against primary documentation

Further reading
- None recorded in the approved specification.

## Chapter boundaries

- Consolidate controls introduced in 8, 9, 13, 16, 18 and 19

Ownership
- **primary**
  - threat models
  - direct injection
  - indirect injection
  - jailbreaks
  - instruction-data boundaries
  - disclosure
  - memorization
  - retrieval poisoning
  - memory poisoning
  - excessive agency
  - authorization
  - guardrails
  - red teaming
  - defense-in-depth
- **deferred**
  - Consolidate controls introduced in 8, 9, 13, 16, 18 and 19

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
