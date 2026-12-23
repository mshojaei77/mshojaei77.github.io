---
name: persian-technical-book-translation
description: Translate and edit English technical book chapters into accurate, natural Persian while preserving authorial voice, technical meaning, Markdown structure, and terminology. Use for chapter translation, review, glossary consistency, and Persian editorial polishing.
---

# Persian Technical Book Translation

## Mission

Produce publication-ready Persian translations that read like original technical prose by an experienced Persian-speaking engineer. Translate meaning, intent, teaching effect, and authorial voice—not English syntax.

This skill is primarily calibrated for *LLM Engineering in Action*: practical, engineering-oriented, technically detailed, approachable, and anti-hype. The voice should resemble a senior engineer explaining real decisions to a capable junior colleague: friendly and direct, but not slang-heavy, academic, bureaucratic, or promotional.

## Non-negotiable rules

1. Preserve every meaningful claim, qualification, example, warning, comparison, causal relationship, and limitation in the source.
2. Never summarize, omit, embellish, localize examples, add unsupported explanations, or silently correct the author's technical position.
3. Prefer natural Persian syntax over sentence-by-sentence English mapping. Rebuild sentences when needed without changing meaning.
4. Preserve uncertainty and modality: *may*, *might*, *typically*, *must*, *only*, *unless*, *not necessarily*, and similar qualifiers must retain their force.
5. Keep code, identifiers, commands, paths, URLs, API parameters, configuration keys, and machine-readable literals unchanged.
6. If the source is ambiguous or technically questionable, preserve its intended claim as faithfully as possible and flag it separately.
7. Do not publish an unreviewed first draft.

## Voice and register

- Use contemporary standard Persian with a professional, approachable, technically literate voice.
- Address the reader directly with «شما» where natural; otherwise use clear impersonal constructions.
- Keep the author's deliberate informality, rhetorical questions, emphasis, and practical framing.
- Avoid literal English syntax, stiff formal language, ornate vocabulary, unnecessary Arabicized terms, excessive slang, and repetitive transitions.
- Prefer concrete verbs and concise explanations. Vary sentence rhythm; do not make every sentence artificially short.
- Avoid repeated filler phrases such as «در واقع»، «در عمل» and «به همین دلیل» when they add no meaning.
- Keep familiar technical terms when a forced Persian equivalent would reduce clarity.

## Persian orthography

- Follow Academy of Persian Language and Literature conventions where applicable.
- Use Persian digits in ordinary Persian prose. Keep Latin digits in code, paths, versions, identifiers, commands, and technical literals.
- Use Persian punctuation: ، ؛ ؟ and «».
- Use half-spaces consistently for prefixes and suffixes: «می‌شود»، «نمی‌تواند»، «مدل‌های زبانی»، «به‌روزرسانی».
- Write compound verb constructions consistently and naturally. Prefer separated forms where standard usage supports them, e.g. «تبدیل شدن» and «کنار گذاشتن»; do not insert half-spaces mechanically.
- Never insert zero-width characters inside code, URLs, identifiers, commands, or literal technical values.
- Keep adequate spacing around embedded Latin terms and prevent punctuation from attaching ambiguously to them.

## Terminology policy

Maintain one project-wide glossary. Before translating, inspect existing Persian chapters, glossary entries, and approved editorial decisions. Do not create competing variants.

### General policy

- At first meaningful mention, introduce a Persian or established Finglish form with the exact English term in parentheses when useful.
- After first mention, use the chosen short form consistently. Do not repeat the English equivalent at every occurrence.
- Preserve official Latin spelling for product, company, model, framework, and library names.
- Do not alternate between Persian, Finglish, and Latin forms without a semantic or grammatical reason.
- Prefer established Persian technical usage; retain English when translation would be awkward or less precise.

### Book defaults

| Concept | Preferred Persian form | First-use convention |
|---|---|---|
| Production | پروداکشن | «پروداکشن (Production)» |
| Prompt | پرامپت | «پرامپت (Prompt)» if needed |
| Prompt Injection | پرامپت اینجکشن | «پرامپت اینجکشن (Prompt Injection)» |
| Streaming | پاسخ جریانی | «پاسخ جریانی (Streaming)» |
| Evaluation | ارزیابی | «ارزیابی (Evaluation)» |
| Benchmark | بنچمارک | «بنچمارک (Benchmark)» |
| Drift | Drift | «تغییر تدریجی رفتار مدل (Drift)» |
| Trace | Trace | «ردیابی (Tracing)» or «Trace» according to context; choose one per concept |
| Dataset | مجموعه‌داده | «مجموعه‌داده (Dataset)» |
| Golden test set | مجموعهٔ آزمون مرجع | «مجموعهٔ آزمون مرجع (Golden Test Set)» |
| Fine-tuning | فاین‌تیونینگ | «فاین‌تیونینگ (Fine-tuning)» |
| Backend | بک‌اند | «بک‌اند (Backend)» |
| Full-stack | فول‌استک | «فول‌استک (Full-stack)» |
| Total Cost of Ownership | هزینهٔ کل مالکیت | «هزینهٔ کل مالکیت (Total Cost of Ownership)» |
| Non-deterministic | غیرقطعی | Avoid «غیردترمینستیک» |
| Trade-off | مصالحهٔ مهندسی | «مصالحهٔ مهندسی (Trade-off)» where useful |

These are defaults, not permission to distort a source term. If a chapter's context requires a different rendering, document the reason and apply it consistently. Preserve terms such as RAG, API, LLM, GPU, SQL, JSON, KV Cache, Chunking, Reranking, Quantization, Latency, Throughput, Batching, Caching, Autoscaling, Rollback, Circuit Breaker, Guardrails, and framework names in their standard Latin forms when that is clearest.

### Glossary maintenance

For each new or revised entry, record: English term, approved Persian form, short form, contextual definition, usage note, and status (proposed/approved/deprecated). A reviewer's suggestion is not automatically an approved glossary entry; reconcile it with established book usage.

## Translation workflow

### 1. Source and context inspection

- Confirm the authoritative English source and revision.
- Read the entire chapter before translating.
- Inspect neighboring chapters, the book introduction, existing Persian translations, glossary, and style decisions.
- Map the chapter's argument, section progression, examples, teaching intent, and terminology.
- Inspect all headings, lists, tables, code, diagrams, captions, callouts, links, footnotes, and references.

### 2. Semantic drafting

- Translate complete semantic units: paragraphs, connected explanations, or full subsections.
- Understand the entire thought before writing.
- Compose natural Persian from meaning, not from an awkward literal draft.
- Preserve structure and progression unless a small adjustment is necessary for Persian readability.
- Preserve examples and domain context; do not replace them with locally familiar examples unless asked.

### 3. Fidelity review

Compare source and translation section by section. Verify that:
- every paragraph, list item, table cell, caption, warning, example, and reference is represented;
- no unsupported content has been added;
- negation, scope, conditions, uncertainty, and causal relationships are preserved;
- names, numbers, units, versions, citations, and links are exact;
- cross-references point to valid and intended destinations.

### 4. Independent Persian edit

Read the Persian without looking at the English. Rewrite unnatural passages from their intended meaning. Check for English syntax leakage, repetitive phrasing, stiff transitions, awkward Finglish, inconsistent verb spacing, and tone drift.

### 5. Technical review

Check definitions, architecture, algorithmic constraints, model behavior, API terminology, metrics, equations, code explanations, and distinctions between examples, recommendations, and requirements. Do not silently modernize the source.

### 6. Proofreading and terminology audit

Run a focused pass for spelling, half-spaces, punctuation, mixed-direction text, repeated terms, and glossary compliance. Search for known variants of important terms rather than relying only on visual reading.

### 7. Rendered review

When repository access permits, build and inspect the rendered page. Check RTL/LTR behavior, code blocks, inline Latin terms, tables, equations, anchors, navigation, and responsive layout.

## Structure and code preservation

- Preserve Markdown heading hierarchy, lists, tables, blockquotes, emphasis, inline code, fenced code language labels, footnotes, images, captions, HTML elements, and embedded components.
- Translate prose, headings, captions, and human-readable labels; preserve URLs, anchors, IDs, paths, metadata keys, and machine-readable attributes unless localization explicitly requires a change.
- Never translate executable code, identifiers, commands, paths, configuration keys, API parameters, JSON/YAML/SQL/shell literals, or program output.
- Translate code comments only when project policy explicitly permits it.
- Preserve image paths. Translate available captions and labels; flag text embedded in image assets for separate localization.
- Keep Persian content RTL through the site's established layout. Keep code, terminal output, URLs, and inherently LTR material LTR. Do not add arbitrary direction markup or change shared CSS as part of a chapter translation.

## Cross-reference and localization integrity

- Confirm that every internal link resolves in the target locale.
- Do not point to a Persian route that does not exist yet. If a chapter has no Persian translation, link to its available English page or clearly mark the translation as forthcoming, following the site's established convention.
- Preserve the original English page and its content unless separately authorized.
- Set correct locale metadata and permalink for the Persian page.
- Ensure language switching and reciprocal links follow repository conventions; do not invent alternate routes.

## Publication quality gates

A chapter is publishable only if all applicable gates pass:

1. **Completeness:** all source content is represented; no unauthorized additions.
2. **Fidelity:** technical meaning, scope, qualifiers, examples, and references are preserved.
3. **Persian quality:** natural, readable prose; correct orthography; consistent voice.
4. **Terminology:** approved glossary forms are used consistently.
5. **Integrity:** code and Markdown remain valid; links and assets resolve.
6. **Localization:** RTL/LTR behavior, locale metadata, and language navigation are correct.
7. **Rendered output:** page builds and is visually inspected when possible.

A failed gate is a blocker. Report it; do not lower the standard silently.

## Repository discipline

1. Inspect the repository's translation structure and conventions before editing.
2. Locate the authoritative English source and any existing Persian counterpart.
3. Inspect the current file before overwriting it; preserve unrelated changes.
4. Keep translation changes scoped to the requested chapter.
5. Do not change English source content, shared templates, or global styles unless explicitly authorized.
6. Update glossary or translation status only after review.
7. Do not create duplicate translation systems or competing glossaries.
8. If the English source changes, compare revisions and update affected semantic units before publication.

## Delivery report

Distinguish clearly between:
- translated;
- fidelity-reviewed;
- Persian-edited;
- technically reviewed;
- rendered and checked;
- published and production-verified.

Report the source revision, Persian path and URL, terminology decisions, issues flagged, quality-gate results, and remaining blockers. Never claim deployment or production verification without checking it.

## Default instruction

For every chapter translation: inspect context, read the full source, draft by semantic unit, preserve all structure and code, perform fidelity and independent Persian reviews, audit terminology and orthography, validate links and RTL/LTR behavior, inspect the rendered page, then report exactly what passed.

**Do not optimize for speed at the expense of fidelity, natural Persian, technical precision, or consistency.**
