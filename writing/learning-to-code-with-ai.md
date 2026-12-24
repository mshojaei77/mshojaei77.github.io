---
layout: article
lang: en
author: "Mohammad Shojaei"
article_kind: essay
show_article_header: false
title: "Learning to Code When AI Can Already Code"
description: "AI can produce a prototype before a beginner understands its code. Learn how to use it as a tutor, what to keep practicing yourself, and when delegation is safe."
excerpt: "AI can produce a prototype before a beginner understands its code. Learn how to use it as a tutor, what to keep practicing yourself, and when delegation is safe."
date: "2026-12-10T00:00:00Z"
permalink: /writing/learning-to-code-with-ai/
nav_exclude: true
image: /assets/img/social-card.png
feed:
  excerpt_only: true
tags: []
published_article: true
seo:
  type: BlogPosting
---

# Learning to Code When AI Can Already Code

A coding agent can produce a working prototype before a beginner can trace a request from the browser to the database. That is useful for exploring an idea. It is a poor test of whether the person who prompted it learned software engineering.

The answer is not to ban AI from programming education or to hand the whole curriculum to a model. Use AI while learning, but protect the skill you are trying to acquire. Delegate more when you can explain and verify the result.

## A working demo and a learned skill are different outcomes

Finishing a task with help measures what you can produce under those conditions. Learning is whether you can explain, retain, and reuse the idea when the next problem is different. A coding assistant can improve the first without guaranteeing the second.

The research does not support a simple rule that AI always helps or always harms learning. In a [three-week controlled study](https://doi.org/10.1145/3544548.3580919), 69 learners ages 10 to 17 used a task-specific code generator while learning Python in a structured environment with documentation and feedback. The AI group did better on coding tasks during the course and did not perform worse on later assessments without the generator. The one-week retention results were slightly higher for the AI group but were not statistically significant. That is a useful counterexample to “AI prevents learning,” but it does not show that unrestricted coding agents are a good way to teach every learner.

A small 2024 study of novice programmers, [The Widening Gap](https://arxiv.org/abs/2405.17739), found a different problem. Twenty of the 21 students completed the assigned task, yet the researchers observed a split between students who used generated code to carry out an idea they already had and students who struggled to direct the model and sometimes overestimated their own understanding. Completion alone did not reveal which group had learned how to solve the problem.

A [2026 randomized study by Anthropic](https://www.anthropic.com/research/AI-assistance-coding-skills) looked at 52 mostly junior software engineers learning an unfamiliar Python library, Trio. The group with AI assistance scored 17% lower on an immediate knowledge quiz; its task-time advantage was not statistically significant. The study also reported that participants who asked for explanations and conceptual help tended to show stronger mastery, but that pattern was exploratory. This is evidence about one short task and one tool setup, not a verdict on every coding assistant or learner.

Another [2024 study](https://doi.org/10.1145/3613904.3642706) with 120 students who had completed an introductory programming course found that beginners still struggled to describe problems to a code model and to judge or revise the code it returned. That matters because writing the prompt is only one part of the task. Someone still has to know whether the output is correct.

A separate productivity experiment makes the same measurement problem visible. In a randomized [METR trial](https://arxiv.org/abs/2507.09089) from early 2025, 16 experienced open-source developers completed 246 tasks in repositories they knew well. With the tools available at the time, tasks took 19% longer on average, while developers estimated afterward that AI had made them about 20% faster. A [February 2026 update from METR](https://metr.org/blog/2026-02-24-uplift-update/) says participant-selection effects made its follow-up a weak signal for estimating current speedups. This does not measure beginner learning or every modern agent. It does show why perceived speed and measured task time are different results.

These studies use different participants, teaching setups, tools, and assessments. The useful question is not “Should beginners use AI?” It is “Which part of the work is the learner meant to practice, and what evidence will show they can do it?”

## Switch between learning mode and delivery mode

A junior engineer can use a coding agent to deliver a feature in one part of the day and switch back to learning mode while picking up an unfamiliar database or security concept. The mode should follow the skill and the consequences of an error, not a fixed number of months spent coding.

| | Learning mode | Delivery mode |
|---|---|---|
| Goal | Acquire a specific skill | Meet a verified requirement |
| AI’s role | Explain, hint, question, review | Implement a bounded task or compare options |
| Human work | Attempt, predict, inspect, modify | Specify, review, test, accept or reject |
| Done means | I can do a related task independently | The system meets its acceptance criteria |

If you are learning SQL joins, ask for a small example and a hint, then write the query and test it yourself. If you already understand joins and need to add a similar report to an application, delegating a first implementation may be reasonable. In both cases, the important skill is deciding whether the result behaves as required. A beginner can use AI from day one; in learning mode, start with a hint or question instead of asking for a complete application.

Vibe coding is useful for prototypes and low-risk experiments, but it answers a different question from learning or production readiness. A demo that runs shows that an idea can be expressed in code; it does not show that the builder can debug, secure, or extend it. A story of someone shipping an app quickly is evidence of a shipped result, not evidence that the builder can maintain it later. The difference between vibe coding and AI-assisted engineering is the presence of requirements, verification, and clear responsibility—not the percentage of code typed by a person.

## Use AI without spoiling the exercise

A practical learning loop keeps you mentally in the task while using AI for feedback:

1. **Name the target.** Choose one thing to understand, such as how a function handles an empty list.
2. **Predict first.** Before running the code, write down what you expect and why.
3. **Make an attempt.** Start with a small implementation or a concrete debugging hypothesis.
4. **Ask for the next hint.** Have AI explain an error or ask a question without replacing your work with a complete solution.
5. **Verify the behavior.** Run the code, inspect the output, and try an edge case. A passing test is useful evidence, but it does not automatically prove that you understand the code.
6. **Transfer the idea.** Explain the solution in your own words, change a requirement, and solve a nearby problem without copying the first answer.

A useful tutor prompt is: “Help me understand why this fails. Ask one question at a time. Don’t rewrite the file or reveal a complete solution unless I ask.” After you have made a real attempt, asking for a worked solution is fine. Compare it with yours and explain what changed.

Prompts are not permission controls. If a coding agent can edit your files, a sentence asking it not to make changes may not be enough. In learning mode, keep tools read-only or require approval before edits. In delivery mode, give the agent only the permissions the task needs.

This loop is a practical recommendation, not a validated curriculum. It draws on the common pattern across the studies: learning depends on what the learner does with assistance, and an immediate successful output is not the same measure as later independent performance.

## Delegate when you can check the finish line

You do not need to memorize every library API before using an agent. You do need enough knowledge to detect when the output violates the requirement or creates a problem you cannot safely accept.

Before delegating a task, write the finish line: what must work, what must stay unchanged, which edge cases matter, and what evidence counts as success. For a small API change, that might mean an expected response, a validation error, a test for an empty input, and no change to the existing authentication boundary.

After the agent works, inspect the diff, run the relevant checks, and try the behavior in the environment where it matters. A green test suite cannot catch every product or security problem, and an AI-generated explanation is not proof that the implementation is correct. If you cannot explain the change or reproduce a failure, keep the task small and stay in learning mode for that part.

When comparing coding agents, evaluate the complete workflow: repository context, available tools, permissions, test feedback, recovery, and review. A model leaderboard does not tell you how safely a particular harness can change your code. See [how to evaluate a coding harness](/writing/evaluating-coding-harnesses/) for a practical approach.

## Build one project that grows with you

Disconnected tutorials make it easy to mistake finishing lessons for being able to maintain software. A connected sequence gives each new skill a place to live:

- **Start with a small backend application.** Learn Python, data structures, HTTP, SQL, Git, errors, and tests. Use AI for explanations and feedback, but make some changes independently.
- **Extend it into a knowledge assistant.** Add document parsing, retrieval, model calls, and an evaluation set. Learn to trace a wrong answer to parsing, retrieval, application logic, or model behavior.
- **Add a controlled agent workflow.** Introduce tools, state, permissions, human approval, logging, and recovery. Let an agent implement bounded changes while you define the acceptance tests and inspect the result.

This is one possible applied AI engineering path, not a universal or scientifically optimized roadmap. For a broader sequence, see the [AI Engineering roadmap](/roadmap/). You can learn the fundamentals without a premium model subscription; the paid or hosted tool is not a prerequisite for learning HTTP, testing, data modeling, or debugging.

AI engineering adds a second kind of verification. Your web application needs ordinary software tests, while a RAG or agent feature also needs evaluations for retrieval quality, grounded answers, tool selection, and failure behavior. A response that looks convincing does not prove that the system is reliable.

## Assess what you can do alone and with AI

Use two kinds of checkpoints. First, try a small unfamiliar change without code generation: predict the behavior, write or modify the code, and investigate a failure. Documentation can remain available when memorizing syntax is not the goal.

Then use AI on a larger task. Can you write acceptance criteria, review the diff, test an edge case, explain the architecture, and reject a plausible but incorrect suggestion? These checks are a self-assessment, not a certification or hiring rubric. A polished demo or a list of AI-generated projects cannot answer those questions on its own.

Taken together, these studies do not show how early and heavy AI delegation affects an engineer’s skills over years, and they do not identify one ideal tool or curriculum. So avoid both fixed rules (“no AI for a year”) and unsupported promises (“AI will teach you everything”). Use assistance for the skills you have already built, and use it to learn the skills you have not built yet—without letting it silently do all the thinking.

The goal is not to type every line yourself. It is to understand enough to choose what should be built, tell whether it works, and take responsibility for what happens after it ships.

## References

- [CHI 2023: Studying the effect of AI Code Generators on Supporting Novice Learners in Introductory Programming](https://doi.org/10.1145/3544548.3580919)
- [ICER 2024: The Widening Gap: The Benefits and Harms of Generative AI for Novice Programmers](https://arxiv.org/abs/2405.17739)
- [CHI 2024: How Beginning Programmers and Code LLMs (Mis)read Each Other](https://doi.org/10.1145/3613904.3642706)
- [Anthropic: How AI assistance impacts the formation of coding skills](https://www.anthropic.com/research/AI-assistance-coding-skills)
- [METR: Measuring the Impact of Early-2025 AI on Experienced Open-Source Developer Productivity](https://arxiv.org/abs/2507.09089)
- [METR: We are Changing our Developer Productivity Experiment Design](https://metr.org/blog/2026-02-24-uplift-update/)
