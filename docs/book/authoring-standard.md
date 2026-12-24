# Book authoring standard

The authoritative chapter identities, ordering, localized titles, parts and
publication states live in `_data/books.json`. Chapter specifications live in
`_data/book_specs.json`. Topic ownership, labs and publication
sequence live in `_data/book_planning.json`.

Preserve published URLs with redirects and keep source provenance in Git history. A partial draft does not make a chapter publication-ready. Mark a
chapter published only after its manuscript satisfies its scope and has a
working canonical page. Record each language independently. Content coverage
remains unassessed until the specifications have been checked against the text.

For each chapter, state the central question, prerequisites, assumptions and
measurable learning outcomes. Explain the mechanism with a small experiment,
record its baseline and controlled variables, and discuss failure cases and
limitations. Refer to the owning chapter for theory and introduce terminology
before using it. Cite primary sources for claims and identify the tested model
and runtime versions.

Consider deterministic computation, prompting, context engineering, RAG, tool
calling, agentic execution and model adaptation. Choose the simplest adequate
intervention using measured quality, reliability, latency, cost and safety.
This list is a decision heuristic, not a required escalation sequence.

Labs accumulate evidence from earlier artifacts. Lab 2 uses only techniques
introduced through Part II. Lab 9 concludes with a comparative technical
report graded using the rubric in the lab specification. Generic infrastructure
and career coaching are outside the book's scope.

## Code and engineering judgment

Teach engineering through code, not coding for its own sake. Encourage focused
snippets that reveal algorithms, tensor transformations, execution flow, state
changes, retrieval, agents, evaluation or failure behavior. Minimal API calls,
chat loops and framework examples are welcome when they make the mechanism clear.

Introduce the problem and mental model first. Tell readers what to notice and
walk through inputs, outputs and important decisions. Keep unrelated scaffolding
out; explain consequential omissions and production constraints. Verify expected
behavior and distinguish executed examples from illustrations.

Choose prose, diagrams, mathematics and code for their teaching value. No code
quota applies. Exercises may ask readers to predict, inspect, modify and evaluate
behavior. When delegating implementation, specify constraints and acceptance
criteria and review the resulting evidence.
