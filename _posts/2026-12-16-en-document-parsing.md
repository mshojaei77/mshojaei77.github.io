---
layout: article
lang: en
author: "Mohammad Shojaei"
article_kind: essay
show_article_header: true
title: "Beyond PDF Parsing: What Building a Document Ingestion Engine Taught Me About RAG"
description: "A practical engineering guide to source fidelity, complex document parsing, multimodal retrieval, validation and revision-safe RAG ingestion."
excerpt: "A practical engineering guide to source fidelity, complex document parsing, multimodal retrieval, validation and revision-safe RAG ingestion."
date: 2026-12-16 00:00:00 +0000
permalink: /writing/document-parsing/
nav_exclude: true
image: /assets/img/social-card.png
feed:
  excerpt_only: true
tags: []
---
*Fonts, broken tables, invisible characters, unreliable parsers, and the surprisingly difficult business of getting a document into a knowledge base without changing what it says.*


Imagine an AI assistant answering a question about the operating limits of an industrial cooling system. It finds the right document, retrieves the right page, gives a perfectly reasonable explanation, and even includes a citation.

There's just one problem: the answer is wrong.

The embedding model did its job. The retriever did its job. Even the LLM interpreted the text it received correctly. Somewhere much earlier, during PDF extraction, a table value got associated with the wrong column.

By the time the LLM saw the information, the damage was already done.

I've spent time building a native-first ingestion engine for complex enterprise documents. The project had two particularly interesting constraints: no OCR and no external document-processing services. That meant spending considerably more time thinking about embedded fonts, glyphs, table geometry, Unicode, and document revisions than about prompts or model selection.

It also changed how I think about building RAG systems.

The familiar architecture looks something like this:

```text
PDF → Parser → Chunks → Embeddings → Vector DB → LLM
```

It's a perfectly reasonable diagram for getting started. But that little `Parser` box hides an enormous amount of engineering. And the arrow between extraction and indexing hides a decision that deserves much more attention: **how do we know the extracted information is actually correct?**

A question in an engineering community recently brought all of this back to mind: how would you build a production system for long, messy PDFs and Word documents containing nested sections, multi-page tables, charts, diagrams, photographs, captions and cross-references? What would you actually run locally, and how would you know it worked?

That's the system I want to design here. I'll use a fictional equipment manual and engineering reports as running examples, but the same architecture applies to scientific papers, healthcare records, legal documents, public archives and enterprise knowledge bases. The goal is not to build a parser for one language or industry. It's to build an ingestion system that knows what it has preserved, what it has lost, and what it still needs to check.

If you're here for a particular engineering decision, here's where to find it:

| If you're trying to decide… | Start here |
|---|---|
| Native extraction, OCR, layout models or VLMs? | [4. Choosing a parsing route](#4-how-id-choose-between-native-extraction-ocr-and-vlms) |
| Markdown, JSON or a document graph? | [5. The intermediate representation](#5-treat-the-ingestion-pipeline-like-a-compiler) |
| Semantic, hierarchical or layout-aware chunking? | [8. Chunking and RAG](#8-now-we-can-talk-about-chunking-and-rag) |
| Multi-page tables, charts and diagrams? | [6. Tables and visual content](#6-tables-are-data-structures-with-a-visual-representation) |
| Multimodal embeddings and parent-child retrieval? | [8. Chunking and RAG](#8-now-we-can-talk-about-chunking-and-rag) |
| How to preserve context across pages? | [5. DocumentIR](#5-treat-the-ingestion-pipeline-like-a-compiler) and [8. Context assembly](#8-now-we-can-talk-about-chunking-and-rag) |
| What would a fully local stack look like? | [11. The stack I'd start with](#11-the-stack-id-start-with-if-i-were-building-this-today) |
| How to evaluate the whole thing? | [7. Validation](#7-the-part-that-kept-bothering-me-how-do-we-know-the-parser-is-right) and [10. Evaluation](#10-what-id-actually-measure) |

The worked examples are synthetic unless attributed. My experience informs the design, but the proposed stack is not a claim that I deployed every component together. The local font experiment is described within its actual scope.

I've also been collecting engineering write-ups from teams dealing with these problems at very different scales. What interests me isn't which company has the highest parser score, but the decisions they made when a particular abstraction stopped working. The article follows sixteen such cases, including deployed systems, practitioner experiments, research prototypes and open-source tools. Their reported numbers measure different things and aren't a leaderboard.

### Apparently, I'm not the only one debugging this stuff

Reading through RAG engineering discussions in late 2026 feels a little like reading the same bug report with different attachments. In [one r/LangChain thread](https://www.reddit.com/r/LangChain/comments/1syu7vg/pdf_parsing_for_rag_is_still_a_mess_in_2026_whats/), an engineer describes switching among PDF loaders only to encounter broken tables, scrambled columns, scans that need a separate OCR path, and recurring headers and footers. An [r/Rag discussion about moving beyond demo PDFs](https://www.reddit.com/r/Rag/comments/1vejp3f/what_breaks_first_when_rag_moves_from_demo_pdfs/) raises the same reading-order problem. Another [practitioner working with government documents](https://www.reddit.com/r/Rag/comments/1xgjuo7/government_pdfs_broke_rag_ingestion_in_5_quiet/) describes tables coming back as columns of numbers without their labels.

These are anecdotal reports, not a representative survey of production incidents. But they're useful because they describe recognizable failure mechanisms rather than just complaining that a model is bad.

Here's my debugging map for those problems. The order is a practical reading guide, not a measured ranking of how often they occur.

| What comes out of the parser | What I'd investigate first |
|---|---|
| A pile of numbers instead of a table | Cell spans, header associations, logical table identity ([section 6](#6-tables-are-data-structures-with-a-visual-representation)) |
| Sentences assembled from different columns | Region detection and reading order ([section 2](#2-you-can-extract-every-word-and-still-lose-the-answer)) |
| Missing or incorrect text on scanned pages | Image quality, OCR settings and existing text layers ([section 4](#4-how-id-choose-between-native-extraction-ocr-and-vlms)) |
| Repeated titles and page numbers everywhere | Page furniture classification, not blanket deletion ([section 2](#2-you-can-extract-every-word-and-still-lose-the-answer)) |
| A lost heading, caption or exception | Structural relationships and context assembly ([sections 5](#5-treat-the-ingestion-pipeline-like-a-compiler) and [8](#8-now-we-can-talk-about-chunking-and-rag)) |
| Clean-looking output with missing evidence | Source accounting and acceptance tests ([sections 7](#7-the-part-that-kept-bothering-me-how-do-we-know-the-parser-is-right) and [10](#10-what-id-actually-measure)) |
| One tool works on a file and breaks on the next | Corpus-specific routing and regression tests ([sections 4](#4-how-id-choose-between-native-extraction-ocr-and-vlms) and [11](#11-the-stack-id-start-with-if-i-were-building-this-today)) |

The common thread is that a successful parse is not the same thing as a correct parse. Let's start with a particularly small failure that makes that distinction painfully clear.

## 1. The PDF that looks right but reads wrong

Here's a tiny bug with a surprisingly large blast radius. Imagine a quality-control report specifying a maximum tolerance of `12.5%`. The PDF renders perfectly. But the machine-readable representation contains an invisible character instead of the decimal separator. A cleanup function removes it, and the final value becomes `125%`.

A tenfold difference. No exception, no failed request, no warning from the embedding model.

This is the failure reproduced by the international synthetic fixture `F02-0002`. It uses ordinary ASCII digits and an ordinary full stop. No particular language, writing system or document domain is required to trigger the bug.

### What's actually inside a PDF?

A PDF isn't necessarily a document in the sense that a Word file is. It can be a set of instructions describing how to draw pages. Depending on how it was generated, you might find real text, tagged document structure, images, vector paths, custom font encodings, or an invisible OCR layer behind a scanned page.

What looks like a character on screen may involve several different identities:

```text
Encoded character code
        ├── Font encoding / CMap → glyph → rendered appearance
        └── ToUnicode mapping ───────────→ extracted Unicode text
```

The exact path depends on the type of font. Composite fonts can introduce CIDs and further mappings before reaching a glyph. The important part is that the rendering path and the Unicode extraction path can disagree.

A PDF renderer can draw the right glyph while a text extractor returns the wrong Unicode character. Two different PDFs can even look identical on screen while exposing different machine-readable text.

That's why a screenshot of a page and a successful `get_text()` call aren't interchangeable pieces of evidence.

If you want to get nerd-sniped by this properly, start with the [PDF specification, ISO 32000-2](https://pdfa.org/resource/iso-32000-2/), particularly its treatment of fonts and text extraction. [PyMuPDF's troubleshooting documentation](https://pymupdf.readthedocs.io/en/latest/faq/index.html) is a more approachable starting point for investigating broken encodings.

### A tiny experiment: changing one mapping

In the synthetic fixture, the clean PDF maps encoded byte `2E` to U+002E, the ordinary full stop. The deliberately broken PDF maps the same byte to U+200B, a zero-width space. Nothing changes in the page content stream or the displayed glyph.

Here's what the recorded local experiment found:

| Stage | Result |
|---|---|
| Clean Unicode extraction | `U+0031 U+0032 U+002E U+0035 U+0025` |
| Broken Unicode extraction | `U+0031 U+0032 U+200B U+0035 U+0025` |
| After explicitly stripping the zero-width space | 125% |
| Recovered candidate | `U+002E` |
| Recovered literal | 12.5% |
| Rendering comparison | Identical within both PyMuPDF and Poppler |

Notice the distinction between the raw extraction and the final corrupted number. The parser didn't directly return a literal without the decimal separator: it returned a zero-width space where the decimal separator should have been. A subsequent destructive cleanup removed the space. Both stages matter when diagnosing the bug.

And here's the fun part: PyMuPDF and Poppler agreed on the broken Unicode sequence. Switching between them wouldn't fix this particular problem. They were reading the same defective mapping.

For this controlled fixture, the recovery code used the embedded glyph outline and a compatible reference font. It looked for Unicode characters in the reference font that produced the same outline:

```python
fingerprint = outline(embedded, name)
assert 'moveTo' in fingerprint, 'empty glyph is not sufficient evidence'

candidates = sorted(
    cp for cp, g in ref.getBestCmap().items()
    if outline(ref, g) == fingerprint
)

if len(candidates) != 1:
    raise RuntimeError('Ambiguous or missing candidate')

encoded = chr(candidates[0]).encode('utf-16-be').hex().upper().encode()
```

This is an excerpt, not a standalone recovery script. The fixture's preceding code resolves the suspect byte to its glyph; `outline()` records the decomposed glyph path and units per em. The candidate was generated without consulting the clean PDF or its expected literal. The regression tests then checked the result against the synthetic ground truth, rejected a mismatched reference font, and confirmed that a strict numeric parser refused the anomalous raw input.

There are important limits here. This was a simple TrueType subset with a known compatible font, not a general solution for arbitrary embedded fonts, CID fonts, or arbitrary multi-character glyph runs. The experiment record reports three passing regression tests, byte-identical page content streams and identical rendering hashes within each rendering engine. The original lab archive is not available with this article, so these results are reported rather than independently reproduced.

### Unicode is not just an internationalization checkbox

Even a document written entirely in English can contain Greek symbols, mathematical notation, accented names, custom fonts, ligatures and non-ASCII punctuation. Once your corpus spans multiple scripts, you also have to deal with bidirectional text, context-dependent shaping, combining marks, vertical writing and different reading conventions.

A few cases I'd turn into regression fixtures (these are illustrative, not additional executed experiments):

| Input | What must survive |
|---|---|
| `12.5%` and `12,5%` | Locale-aware decimal meaning; retain the original notation |
| `−5 °C` and `5 °C` | Sign, magnitude and unit |
| `µm` and `mm` | Distinct units and scale |
| `ﬁ` and `fi` | Ligatures and their intended textual meaning |
| `é` and `e` + U+0301 | Combining marks and canonical equivalence |
| `AB-01` and `AB-1` | Exact identifier identity, including leading zeroes |
| Mixed left-to-right and right-to-left text | Logical order, punctuation and embedded identifiers |
| Multi-column and vertical writing | Reading order and region relationships |

The [Unicode Bidirectional Algorithm](https://unicode.org/reports/tr9/) explains how logical text is displayed. It isn't a universal reverse algorithm for recovering incorrectly encoded PDF text. [Unicode normalization](https://www.unicode.org/reports/tr15/) defines particular equivalences; it doesn't justify stripping every invisible character or replacing arbitrary font codes.

I keep the raw transcription and the search-normalized representation separate:

```text
Raw extraction
    ↓
Candidate Unicode reconstruction
    ↓
Validated transcription
    ├── Search-normalized text
    ├── Display text
    └── Typed values for computation
```

For more complicated glyph recovery, one interesting approach is to propose plausible Unicode sequences and run them through [HarfBuzz](https://harfbuzz.github.io/shaping-concepts.html), comparing glyphs, clusters and positions against the source. That's a candidate filter, not an inverse shaping function. If multiple sequences produce indistinguishable glyphs, keep the ambiguity. Scope recovered mappings to the actual font program and encoding, never a global private-use-character dictionary.

For multilingual corpora I'd also select OCR language/script configurations by region, test mixed-script pages and choose tokenizers and embedding models against the actual languages in the workload. Keep original-language evidence even if you create translations for discovery. A translation is a derived representation, not a replacement for the source. The architecture can be language-neutral; the recognition models and acceptance tests still need language-specific evaluation.

### My PDF debugging toolbox

When extraction looks suspicious, I prefer to inspect the source before downloading another model. A handful of tools get you surprisingly far:

| Tool | Why I'd reach for it |
|---|---|
| [qpdf](https://github.com/qpdf/qpdf) | Inspect objects, streams and file structure |
| [PyMuPDF](https://pymupdf.readthedocs.io/) / [PDFium](https://pdfium.googlesource.com/pdfium/) | Compare rendered pages, glyphs and text geometry |
| [Poppler](https://poppler.freedesktop.org/) / [pdfminer.six](https://github.com/pdfminer/pdfminer.six) | Compare alternative extraction paths |
| [fontTools](https://fonttools.readthedocs.io/) | Investigate embedded fonts, glyphs and mappings |
| [HarfBuzz](https://harfbuzz.github.io/) | Investigate shaping and candidate glyph sequences |

A typical investigation starts with the original file and content streams, moves through the font and character mapping, compares rendered output with extracted Unicode, and ends with a small regression fixture. Agreement between tools is a clue; it isn't a proof of correctness.

## 2. You can extract every word and still lose the answer

The font bug is relatively easy to understand because a particular character is wrong. Tables introduce a more subtle problem: every character can be right, and the document can still say something entirely different.

Imagine extracting this fictional equipment specification:

| Configuration | Maximum temperature (°C) | Maximum load (kg) |
|---|---:|---:|
| A | 60 | 250 |
| B | 80 | 500 |

A bad parser might return:

| Configuration | Maximum temperature (°C) | Maximum load (kg) |
|---|---:|---:|
| A | 80 | 500 |
| B | 60 | 250 |


All the words are there. All the numbers are there. Both tables have the same dimensions. A token-inventory metric would see no missing information.

But the relationships changed, and that's where the meaning lived.

I think of this as the **extraction ceiling**. If two documents that should give different answers are converted into the same representation, a downstream system receiving only that representation can't reliably tell them apart. More retrieval candidates, a larger context window, or a more expensive LLM won't restore the missing distinction.

There is a way around it, of course: give the system another information path, such as the original page image or a richer native representation. The ceiling applies to what the system can actually access, not to every possible architecture.

The research behind [OHRBench — OCR Hinders RAG](https://github.com/opendatalab/OHR-Bench) is worth reading here. It investigates how recognition and formatting defects propagate through retrieval and generation. Its experiments show that the effect depends on the type of corruption, representation, question and downstream components. A misspelled word might be harmless for topic discovery and disastrous for an exact identifier lookup.

There's a particularly unsettling reported result in the 2026 paper [Silent Structured-Content Corruption in Document Parsing](https://aclanthology.org/2026.docinsights-1.19/): in the evaluated setting, 96.5% of questions whose supporting spans were corrupted, while the documents still returned text, received confident incorrect values instead of abstentions. That's a result for the study's conditions, not a production-wide failure rate. What makes it interesting is the mismatch between apparent extraction success and actual evidence quality.

### Tables aren't the only victims

Imagine a regulatory document whose legend says yellow highlighting identifies new obligations, red text denotes mandatory restrictions, and strikethrough marks superseded clauses. Convert it to plain text and the words may survive while the distinction between new, current and obsolete rules disappears.

The 2026 preprint [What the Author Wrote, What the Agent Reads](https://arxiv.org/abs/2610.30026) studies this problem on policy documents. Its reported cue-preserving method reached 0.690 micro-F1 on the evaluated task, versus 0.150 for its Docling path and 0.075 for plain text. Those numbers belong to a specific cue-recovery task, not a general document-parser ranking.

I wouldn't infer that all red text means a restriction. I'd preserve the observed color first and associate it with the document's own legend or other evidence before assigning a semantic role.

The same principle applies to indentation, superscripts, list numbering, footnotes, and the relationship between a figure and its caption. Formatting sometimes is the data.

### Two columns, one very confused chunker

Consider a two-column scientific paper. On the left, the author describes an experiment. On the right, they discuss the results. A simple coordinate sort can turn the page into something like this (a synthetic example):

```text
LEFT COLUMN                     RIGHT COLUMN
The samples were heated         The measured error increased
at a constant rate of 2 °C/min.  when the sensor was displaced.

Naive line-by-line output:
The samples were heated The measured error increased
at a constant rate of 2 °C/min. when the sensor was displaced.
```

Nothing is missing. Nothing is misspelled. The text is still nonsense. As the [PyMuPDF text extraction documentation](https://pymupdf.readthedocs.io/en/latest/app1.html) explains, the order in which the creator stored the text need not match natural reading order. Coordinate sorting helps on simple pages, but a full-width heading, a sidebar, a footnote and two columns make this a region-level problem.

I'd identify regions first, reconstruct the reading order within each region, then infer which regions precede or qualify others. Keep the original boxes and direction metadata. Don't require a single global order when independent sidebars or panels have no unambiguous relative order. Test the order using annotated pairs of elements rather than judging whether the resulting Markdown looks fluent.

### The boring problem of page furniture

Imagine a 200-page product manual whose header repeats the product name and whose footer contains a page number. Embedding the same header in hundreds of chunks is rarely what I want. But what if page 83 also has a footnote in its lower margin stating that the temperature limit applies only to configuration A? Dropping everything below a fixed y-coordinate would solve the repetition problem by introducing a much worse one.

I'd separate repeated furniture from substantive content using normalized positions, recurring text patterns, layout labels and document context. Retain the original observations, even when excluding them from ordinary prose chunks. [Docling's document model](https://docling-project.github.io/docling/concepts/docling_document/) and its [schema reference](https://docling-project.github.io/docling/reference/docling_document/) provide useful starting points for representing page headers, footers and footnotes distinctly.

The important distinction is between *not indexing* an element and *throwing it away*. A document identifier, revision notice, legal restriction or footnote may be valuable evidence even if it lives outside the main body. I would test both sides of the filter: did boilerplate stop polluting the index, and did every meaningful note survive?

## 3. Sometimes the best PDF parser is not a PDF parser

One of my favorite examples from industry is [Uber's Genie agentic RAG system](https://www.uber.com/us/en/blog/enhanced-agentic-rag/).

Its security and privacy policy assistant had difficulty with complex tables spanning multiple pages. The team evaluated more than 100 expert-curated questions across over 40 policy documents and marked table-bearing chunks to avoid destructive splitting. Conventional document loaders lost associations between rows and columns. Rather than keep trying different PDF loaders, the team built a recursive extraction path on top of the Google Docs API, where more of the original structure was already available.

Uber reported a 27% relative increase in acceptable answers and a 60% relative reduction in incorrect advice across the broader redesign. It would be misleading to attribute those improvements entirely to the parser. The decision I find useful is the change in source interface.

If a document was originally a Google Doc, an Excel workbook, a Word document or a Confluence page, why throw away its native relationships and then pay a model to reconstruct them from a rendered export?

That question becomes especially relevant with DOCX.

### DOCX is a different kind of headache

A `.docx` is an Office Open XML package. You can inspect its internal parts with a ZIP utility, although a production parser should resolve package relationships properly instead of assuming every part lives at a hardcoded filename.

You can find paragraph and run markup, styles, numbering definitions, tables, drawing objects, chart data, hyperlinks, footnotes, and revision markup. The [OOXML standard](https://ecma-international.org/publications-and-standards/standards/ecma-376/) and [Microsoft's WordprocessingML guide](https://learn.microsoft.com/en-us/office/open-xml/word/structure-of-a-wordprocessingml-document) are good starting points.

Consider this tempting Python pattern:

```python
for paragraph in document.paragraphs:
    emit(paragraph.text)

for table in document.tables:
    emit_table(table)
```

It's easy to write, but it no longer preserves the original interleaving of paragraphs and tables. It also doesn't address nested tables, floating shapes, tracked changes, inherited styles or relationships. The [python-docx documentation on tables](https://python-docx.readthedocs.io/en/latest/user/tables.html) is particularly helpful for understanding merged and omitted grid cells.

For complex Word files I'd maintain two coordinated views:

```text
DOCX package
    ├── Native OOXML traversal
    │   └── Sections, tables, links, notes, chart data
    │
    └── Controlled rendering
        └── Pages, visual order, crops, floating objects
                    ↓
              DocumentIR
```

The native view supplies logical relationships. The rendered view helps with pagination, visible placement and citations. Pin the renderer, fonts, locale, and field-update behavior if page-level provenance matters.

There's another wrinkle: the richest source may not be the authoritative source. A published PDF can be the approved version, while the editable Word file contains newer, unapproved changes. Hidden spreadsheet data and deleted Word text may be available to the parser but outside the application's authorized scope.

So my rule is to use the **richest authorized source that represents the right revision**, not simply the file format with the most metadata.

For tracked changes, choose an explicit approved/current, original or comparison view. Keep editorial metadata in restricted artifacts; don't index deleted passages, comments or hidden notes simply because OOXML exposes them. Record cached field values separately from field instructions, especially when rendering could update them.

### Ricoh: a file isn't necessarily a document

A particularly useful counterexample to assuming that one file equals one logical document comes from [Ricoh's engineering account, co-authored with AWS](https://aws.amazon.com/blogs/machine-learning/how-ricoh-built-a-scalable-intelligent-document-processing-solution-on-aws/). Its healthcare inputs can be packets of 15–50 pages containing different kinds of forms. The team classified sections before extracting them with contextual prompts and reported a 15–20% extraction-accuracy improvement over static prompting. The account doesn't give enough detail to transfer that figure to another corpus.

I would adopt the decomposition without necessarily adopting the cloud services: classify the packet, detect logical boundaries, assign a schema to each constituent and retain its page range and relationship to the original packet. Otherwise, a model can accurately extract a field from the wrong form. The same issue appears in technical manuals that bundle certificates, parts catalogs and installation instructions.

## 4. How I'd choose between native extraction, OCR and VLMs

When I was working under the no-OCR/no-cloud constraint, this wasn't much of a choice. Native extraction, font diagnostics and spatial recovery had to carry the workload. If the permitted evidence couldn't establish a value, the system needed an explicit unresolved or unsupported outcome.

For a different project, such as a self-hosted assistant over research papers, technical manuals and other complex reports, I would absolutely consider OCR and local vision-language models. No-cloud and no-OCR are two different policies.

What I wouldn't do is pick one model and send every page to it without first inspecting the corpus.

A digital PDF might contain hundreds of perfectly extractable paragraphs, two scanned pages, a few complicated tables, and one chart that actually benefits from a VLM. Those aren't the same extraction problem.

Here's the routing policy I'd start experimenting with:

| What the source contains | Candidate route |
|---|---|
| Simple born-digital text | Native text and geometry |
| Complex reading order or tables | Docling or another structured layout pipeline |
| Scanned text | Local OCR plus layout analysis, when permitted |
| Broken character mappings | Font diagnostics; permitted visual fallback if needed |
| Charts or diagrams | Native data where available, targeted visual interpretation otherwise |
| Ambiguous critical content | Independent source inspection, review or abstention |

In terms of tools, I'd use [Docling](https://github.com/docling-project/docling) as a structured PDF baseline and [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) as another candidate. Tesseract provides a classical OCR baseline. Specialized document models such as Granite Docling V2 and PaddleOCR-VL are worth comparing on difficult pages. A general VLM such as Qwen2.5-VL can be useful for localized interpretation of figures. These are candidates from the reference stack, not a claim about the best current model or a tested compatibility matrix.

My preference is a hybrid architecture: native extraction when the source supports it, layout analysis and specialized recognition where structure is difficult, and VLMs where visual interpretation genuinely adds evidence. I'd reserve a fully VLM-based pipeline as a comparison baseline or a fallback for document families where it demonstrably wins. A valid JSON response from a VLM doesn't establish that it read a page correctly.

For very long documents, process bounded batches of pages or regions in parallel, then reconcile the document as a whole. Preserve neighboring pages for table continuations, section hierarchy and captions. Layout detection tells you where something is; reading-order and relationship reconstruction tell you how to interpret it. Don't confuse the two.

### A searchable PDF can still need OCR

I wouldn't classify an entire file as digital or scanned based on whether `get_text()` returns something. A single page can have real text, a rasterized table, and an inaccurate invisible text layer. The fast route must establish that the text it is using is fit for the intended task.

When OCR is permitted, my starting workflow is:

```text
Inspect page and existing text layer
    → detect rotation, skew, image regions and script
    → render difficult regions at an appropriate resolution
    → run OCR and preserve words, boxes and available scores
    → reconstruct layout and compare critical values with the source
    → accept, recover or review
```

[OCRmyPDF's documentation](https://ocrmypdf.readthedocs.io/en/stable/errors.html) distinguishes skipping pages that already have text from replacing a defective OCR layer. Its [advanced documentation](https://ocrmypdf.readthedocs.io/en/latest/advanced.html) also explains why rewriting the text layer can invalidate existing structural tags. I'd keep the original file and treat the OCR-enhanced PDF as a derived artifact, not as the authoritative source.

Test separately on low-resolution scans, tilted pages, handwriting, faint annotations, tiny labels, mixed scripts and degraded copies. A language pack suitable for one region may fail on an adjacent region. Deskewing or thresholding can help recognition, but an aggressive image-cleanup step may also remove meaningful marks. Keep the original crops so a reviewer can check what disappeared.

For an equipment serial number, confusing `O` with `0` can be a material error even when the rest of the page is perfect. For an inspection form, an unchecked box, a missing checkbox and an unreadable mark should not collapse into the same empty string. These are reasons to preserve region-level evidence and typed states, not simply increase the OCR confidence threshold.

### The fast path needs a gate

[DevRev's hybrid PDF extraction pipeline](https://devrev.ai/blog/pdf-extraction) is a nice example of a practical optimization. The team used layout detection and a VLM-based recognition route, then added native word extraction for sufficiently simple pages.

The interesting part was how conservative the admission policy was. Complex regions, unusable text layers and full-page images were exclusion signals. Its reported gate required at least eight extractable characters, at most 50 unassigned words **and** at most 10% unassigned words. Exceeding either limit disqualified the fast path. The baseline ran PP-DocLayoutV3 on CPU and GLM-OCR on GPU; LiteParse supplied the native word-extraction route. These thresholds are DevRev’s, not defaults for every language or corpus. It avoided finer region-level routing when the layout detector's geometry wasn't sufficiently reliable.

In an earlier evaluation of 101,134 pages, 27% took the native route, before an additional full-page-image safeguard was introduced. The reported mean latency for fast-only requests was 100 ms versus 24,351 ms for VLM-only requests. Those are different request populations, not a 243× speedup measured on identical pages.

I'd reproduce the idea, not blindly copy the thresholds. For instance:

```python
def choose_route(page, diagnostics, policy):
    if page.is_unreadable:
        return 'review'
    if diagnostics.text_layer_unusable or diagnostics.has_full_page_scan:
        return 'ocr_or_visual' if policy.permits_visual else 'review'
    if diagnostics.has_encoding_anomaly:
        return 'font_diagnostics'
    if diagnostics.has_complex_regions or diagnostics.layout_conflict:
        return 'structured' if policy.permits_structured else 'review'
    if not diagnostics.coverage_passes(policy):
        return 'structured'
    return 'native_candidate'
```

This is deliberately simplified pseudocode. The route names must correspond to methods the application is authorized to use. And `native_candidate` doesn't mean accepted. It means this route is worth trying, followed by validation.

I would compare all-native, all-visual and selective processing on matched pages, including diagnostic overhead, accepted-information quality and latency. Otherwise, a fast pipeline can look successful simply because it skipped the hard work.

The harder question is whether a gate trained on familiar documents still works on unfamiliar ones. The [ConfRoute study](https://link.springer.com/article/10.1007/s10032-026-00620-7) reported roughly 78.1% lower estimated latency on its 116-document internal scene-text/receipt test, with almost unchanged clipped macro-CER. On a frozen external evaluation of 900 CC-OCR images, the reduction was 32.3%, with an absolute Eval-Trans decline of 0.0637. The populations and metrics differ, and the authors disclose source overlap in their internal resources. This is not a matched comparison of workloads, but it is a useful reason to test a frozen routing policy on genuinely unseen source families before optimizing its thresholds again.

Another interesting case is [Myriad Genetics' evaluation with AWS](https://aws.amazon.com/blogs/machine-learning/how-myriad-genetics-achieved-fast-accurate-and-cost-efficient-document-processing-using-the-aws-open-source-generative-ai-intelligent-document-processing-accelerator/). Overlapping and ambiguous checkbox marks were difficult; the best reported configuration combined layout/form recognition and a VLM with examples. The team reported 90% extraction accuracy on 32 sample documents, comparable to its stated human baseline, and about 1.3 minutes per document. That's a small, phased evaluation, not a clinical automation guarantee. It motivates keeping native field identity, displayed mark and inferred selection separate: an ambiguous checkbox is not an unchecked checkbox.

### Recover a cell, not a hundred pages

Initial routing and recovery are different problems. A timeout may justify retrying the same parser. A broken font mapping probably calls for a different method.

If one table cell is disputed, I'd rather recover that cell or its relevant region than run an entire report through a more expensive model. Sometimes a larger scope is necessary because the cell depends on a header on a previous page. The smallest *sufficient* recovery unit is what matters.

Here's a made-up cost example: processing 10,000 pages at $0.02 per page costs $200. Running a $0.001 native pass first and escalating 20% of pages to the $0.02 path costs $50. That's a hypothetical 75% reduction in direct processing expense, before verification, retries, storage or review, and assuming comparable acceptance quality.

The cost worth optimizing is the cost of obtaining trustworthy evidence, not the cost of emitting text.

And recovery needs an exit condition. I'd give each document a maximum number of semantic recovery attempts, a wall-clock deadline, a compute or monetary budget, and a review-capacity allocation. Retry transient infrastructure failures with bounded backoff; for semantic failures, change the evidence path or stop. Every recovery must revalidate the affected dependencies. If the required evidence is unavailable, the terminal outcome is review, unsupported or rejected, not a fabricated completion.

```text
Failed validation
  ├─ transient → bounded retry
  ├─ semantic  → different evidence path → revalidate
  └─ unsupported / exhausted budget → review or abstain
```

A VLM retry that produces a different answer without adding evidence is not progress. Make that distinction visible in the job state and metrics.

## 5. Treat the ingestion pipeline like a compiler

The mental model I find most useful comes from compilers.

A compiler doesn't go straight from a source file to the final executable with a few string replacements. It has intermediate representations, passes, validation rules and target-specific outputs. Why should a complex document pipeline be any different?

There is one important difference: when recovering information from a document, the intended structure isn't always unambiguous. Sometimes we need competing interpretations and an explicit decision about which ones are safe to use.

Here's the architecture I have in mind:

```mermaid
flowchart TD
    A[Authorized source revision] --> B[Source diagnostics]
    B --> C[Native extraction]
    B --> D[Layout / OCR / vision when permitted]
    C --> E[Candidate DocumentIR]
    D --> E
    E --> F{Evidence checks}
    F -->|Unresolved| G[Localized recovery or review]
    G --> E
    G -->|Cannot establish correctness| H[Quarantine or abstain]
    F -->|Accepted| I[Accepted DocumentIR]
    I --> J[Text chunks and embeddings]
    I --> K[Typed table and chart facts]
    I --> L[Visual retrieval assets]
    J --> M[Stage and verify indexes]
    K --> M
    L --> M
    M --> N[Revision-safe publication]
    N --> O[RAG / search / agents]
```

The two important boundaries are the acceptance decision and the publication decision. Passing the first doesn't imply that the second has happened.

### Markdown is an output format, not my database

I like Markdown. It's readable, easy to inspect, and convenient for LLM context. But I don't want a Markdown conversion to be the only surviving copy of a document's logical representation.

Suppose a parser finds a table cell containing `12.5%`. For the value to be useful, I also need to know which row and column it belongs to, which unit it uses, whether a footnote changes its meaning, where it came from and whether its reconstruction has been accepted.

A simplified application-owned representation might look like this:

```json
{
  "revision_id": "rev-004",
  "element_id": "cell-02-04",
  "type": "table_cell",
  "source": {
    "page_index": 8,
    "bbox": [120, 310, 260, 340],
    "coordinate_space": "page-top-left-points"
  },
  "observations": [
    {"channel": "native_text", "text": "12\u200b5%"},
    {"channel": "source_region", "ref": "region-09-04.png"}
  ],
  "accepted_transcription": "12.5%",
  "typed_value": {"value": "12.5", "unit": "percent"},
  "relationships": {
    "row_headers": ["configuration-b"],
    "column_headers": ["maximum-tolerance"]
  },
  "validation": {
    "status": "accepted",
    "method": "independent_source_review",
    "review_ref": "review-084"
  }
}
```

This is illustrative JSON, not the schema of a particular library or a dump from the font experiment. In a real implementation I'd retain the full candidate list, source and artifact digests, validator lineage, policy version and explicit acceptance scope. The central idea is that correcting the transcription doesn't erase the original faulty observation.

I would start with an existing representation rather than write a universal document schema from scratch. [DoclingDocument](https://docling-project.github.io/docling/concepts/docling_document/) is a reasonable baseline. PAGE XML, ALTO, TEI, JATS and [W3C PROV](https://www.w3.org/TR/prov-dm/) offer useful ideas for specialized document structure and provenance. [DocLang](https://doclang.ai/) is another relevant interchange effort. I'd compare their capabilities before adding an application-specific evidence and lifecycle envelope.

### Trees are useful. Relationships make them much more useful.

A section tree captures what belongs inside what. But real documents also refer to things elsewhere in the document.

```text
Section: Operating limits
├── Paragraph P17
├── Table T4
│   ├── Fragment T4a (page 18)
│   └── Fragment T4b (page 19)
├── Note N5
└── Figure F7
    └── Caption C7

P17 → references → T4
T4  → qualified_by → N5
F7  → captioned_by → C7
T4b → continues → T4a
```

Those extra edges are exactly the relationships I want to preserve through retrieval. A qualification on another page may be necessary to interpret a fact correctly. A section heading isn't enough.

Keep element IDs stable within a source revision, and treat cross-revision matching as a separate task. Keep page-local coordinates, their units and rotation convention, and the particular rendition they refer to. And don't give an inferred relationship the same status as a native relationship without checking it.

## 6. Tables are data structures with a visual representation

If you've ever opened a complex technical PDF, copied a table and pasted it into a text editor, you already have some intuition for this problem.

Consider a two-level header:

```text
                     2025         2026
                    Q1   Q2      Q1   Q2
Throughput          10   12      14   15
Downtime             2    3       4    5
```

The token `15` isn't a meaningful measurement on its own. Its identity comes from a set of relationships:

```text
metric = Throughput
period = 2026 / Q2
value  = 15
unit   = inherited from the table
```

A table detector can find the correct rectangle and a structure recognizer can find the correct grid, while the pipeline still assigns a value to the wrong header. Detection, structure recognition, transcription, header binding and operational query correctness are different tests. [PubTables-1M](https://arxiv.org/abs/2110.00061), [TableFormer](https://arxiv.org/abs/2203.01017) and [GriTS](https://arxiv.org/abs/2203.12555) are useful starting points for the underlying tasks.

[LlamaIndex's evaluation discussion](https://www.llamaindex.ai/blog/evaluation-how-good-is-a-parse) shows a particularly instructive example: a shifted-header table scores 0.996 on TEDS and 0.995 on GriTS despite incorrect associations. Their Table Record Match metric tackles some of that weakness by comparing header-keyed records. I'd still test nested headers, duplicate labels, order-sensitive semantics and source evidence separately.

### Snowflake: getting the grid right isn't getting the table right

[Snowflake's engineering evaluation](https://www.snowflake.com/en/blog/engineering/enterprise-scale-document-ai/) makes the distinction unusually tangible. Its team annotated 50 financial documents and evaluated table equivalence, dimensions and aligned cell similarity separately. Its layout-mode system matched dimensions in over 70% of cases but reconstructed nearly 40% of evaluated tables exactly. Those are vendor-reported results under a specific equivalence policy, not an independent ranking of parsers.

This is the kind of evaluation I'd want for equipment specifications: first check the grid, then check the full set of header-to-value relationships, then execute a few deterministic questions over the typed records. A score averaged across cells can obscure one displaced operating limit. Conversely, insist on order only where it carries meaning; a harmless row permutation should not be mistaken for an incorrect fact.

### The multi-page table trap

Imagine a table starts on page 18 and continues on page 19. Page 19 repeats the column headers, or perhaps doesn't repeat them at all. The final row has a footnote on page 20.

If I parse each page separately and embed its Markdown, I've created three retrieval objects that may no longer carry enough context to be interpreted independently.

But simply merging everything into a giant table has a different downside: I can destroy the mapping between the logical table and the physical source pages.

There's a useful pattern in [AWS's multi-page Textract table reference implementation](https://aws.amazon.com/blogs/machine-learning/postprocessing-with-amazon-textract-multi-page-table-handling/): it distinguishes linking table fragments from merging them. Linking retains the original geometry. A merged representation may lose meaningful page coordinates.

I'd use a similar approach locally:

1. Extract and persist each physical table fragment, including its grid, cell geometry and text.
2. Propose a continuation using page adjacency, column geometry, header paths, captions, units and surrounding context.
3. Build a logical table view without overwriting its original fragments. Reconcile repeated headers and interrupted rows explicitly.
4. Check row identity, header associations, units, qualifiers and totals when appropriate. Keep uncertain continuation edges unresolved.
5. Generate whatever retrieval and computation views the application needs from the accepted logical table.

Repeated headers are evidence, not proof: adjacent but independent tables can use the same template. For DOCX, prefer the native logical grid and use rendered page fragments for citation; page breaks don't necessarily mean separate logical tables.

Once the table is accepted, I'd expose it in multiple ways. A Markdown or HTML view is useful for humans and LLMs. Contextualized rows work for semantic retrieval. Typed decimal records are useful for deterministic calculations. The source crops are useful for verification. None needs to replace the others.

If somebody asks which production line had the largest throughput improvement, I'd rather let retrieval find the relevant table and application code calculate the result over validated records than ask a language model to do arithmetic over an unreliable text grid.

One more trap: merged cells aren't necessarily empty cells waiting to be filled. A spanning header may apply to several columns, a row-group label to several rows, and a nested table may have a completely different schema from its parent. I'd preserve cell spans, hierarchy, and nested-table identity, then derive explicit header paths for each typed fact. When an irregular grid cannot be faithfully represented in Markdown, use structured JSON or HTML for the logical view and keep the original fragment. A nicer-looking Markdown table is not worth losing the evidence.

This also explains why [community discussions about hybrid vector and SQL retrieval](https://www.reddit.com/r/LangChain/comments/1xlxmlp/how_are_you_handling_rag_for_complex_pdfs/) often end up separating table discovery from access to the full table. That is a useful candidate architecture, not proof that one representation wins on every corpus.

There is also a surprisingly practical non-AI option. [Tabula](https://tabula.technology/), developed with support from journalism organizations including ProPublica and La Nación DATA, lets a person select a table region in a text-based PDF and inspect/export the result. For a small number of particularly valuable tables, I'd rather ship a source-located correction interface like that than spend weeks perfecting an autonomous recovery model. It doesn't solve arbitrary scanned-table recognition, and selected geometry still needs validation. The point is to make the difficult case reviewable instead of demanding that every case be autonomous.

### Charts, diagrams and photographs deserve their own objects

The same idea extends beyond tables.

For an editable Word chart, inspect the chart XML, embedded workbook or referenced data, categories, series and axis configuration before asking a VLM to estimate points from pixels. The displayed chart and the underlying workbook might disagree, so preserve the visible series and check which representation is authoritative. [Microsoft's DrawingML documentation](https://learn.microsoft.com/en-us/dotnet/api/documentformat.openxml.drawing.charts.externaldata?view=openxml-3.0.1) describes the external and embedded data mechanisms.

For raster charts, I'd keep the source crop, distinguish printed values from estimated values, and account for logarithmic scales, secondary axes and units. [DePlot](https://arxiv.org/abs/2212.10505) is an interesting example of chart-to-table research. A generated CSV is a candidate transcription, not automatically a verified numerical dataset.

Here's the validation procedure I'd implement. Compare native workbook series and chart caches to the displayed categories, filters, legend and printed labels; don't silently choose whichever source is easiest to read. For a raster chart, recognize axis ticks, fit the pixel-to-value transform (linear or log-space), check residuals against other ticks, associate each mark with its legend and axis, and compare the resulting geometry-derived estimate with the VLM candidate. Use predefined tolerances based on resolution and source precision. Stacked bars require segment differences, not cumulative endpoints.

| Evidence | Numerical acceptance |
|---|---|
| Authoritative native data | Exact value, after series and scope checks |
| Independently verified printed label | Exact transcribed value |
| Reconstructed scale and geometry | Approximate value with justified uncertainty |
| Missing scale or ambiguous series | Qualitative evidence or review only |

For diagrams, score directed edges and branch labels independently of node recognition. A graph with all the right boxes but one reversed arrow can prescribe a completely different procedure.

For flowcharts, I'd store nodes and directed edges rather than only a generated description:

```text
Validate input → Valid?
                  ├── Yes → Publish
                  └── No  → Review
```

If the question is what happens on the failure branch, the arrow label matters more than a beautifully written summary of the diagram. A VLM might propose the graph; native connectors, geometry, labels and source review can help establish it. [FlowVQA](https://arxiv.org/abs/2406.19237) and [ChartQA](https://arxiv.org/abs/2203.10244) are useful downstream evaluation references.

For photographs and technical illustrations, I'd persist the original image or crop, its page/region locator, original caption, panel labels, references from the text and optional generated discovery description. For example, a question about the component labeled B in Figure 7 should be able to retrieve the image and the paragraph referencing that label together. Use native drawing relationships when available; otherwise propose and verify associations. Generated captions should never overwrite the author's captions.

For charts I'd store each accepted point as `(figure_id, series, category, value, unit, axis, evidence_ref, value_origin)`, with justified uncertainty for visual estimates. For diagrams, store `(source_node, target_node, edge_label, evidence_ref)` along with the node labels. For tables, keep the typed header path, row key, cell identity, units and qualifiers. These are searchable objects as well as potential computation inputs. Unknown values stay unknown, not zero.

I wouldn't necessarily precompute graph and chart data for every figure. If the workload rarely asks quantitative questions about them, retrieving source images and inspecting them on demand may be enough. Measure before building another expensive enrichment pipeline.

## 7. The part that kept bothering me: how do we know the parser is right?

This is where document ingestion gets particularly interesting to me as a software engineer.

When I write an ordinary unit test, I can often tell the test framework what the correct output should be. But if I feed a parser a hundred-page PDF, where do I get the expected result for every character, table cell, caption and relationship?

This is an instance of the [Oracle Problem in Software Testing](https://ieeexplore.ieee.org/document/6963470). An oracle is a mechanism for deciding whether a result is correct. For arbitrary documents, a complete, reliable oracle is often expensive or unavailable.

The obvious modern solution is to send the result to another LLM and ask, "Is this correct?"

That can help, but think back to the font-mapping example. Two extractors agreed on the wrong sequence because they consumed the same defective Unicode mapping. A language model validating their output might not know anything about the original glyph.

```text
Broken ToUnicode mapping
       ├── Parser A ──→ wrong Unicode
       └── Parser B ──→ wrong Unicode
                         ↓
                     Agreement!
```

Agreement isn't very useful when the failure is shared.

The [MIKA source-reconstructibility study](https://www.sciencedirect.com/science/article/pii/S0306457326006473) (online publication, assigned to a February 2027 journal issue) explicitly recognizes a version of this limitation: checking an LLM extraction against its OCR input doesn't establish that the OCR itself is right. Derivation consistency and source fidelity are different properties. Even perfect source fidelity doesn't establish the truth or current applicability of a document's claims.

I'd combine checks that can expose different failure mechanisms:

| Check | What it can tell me |
|---|---|
| Native source inspection | Whether a field or glyph mapping matches the encoded source |
| Rendered-region comparison | Whether the visible source supports a candidate |
| Structural validation | Whether a grid, hierarchy or relationship is internally consistent |
| Domain constraints | Whether types, signs, units and totals are plausible |
| Differential extraction | Where two extraction paths disagree |
| Metamorphic tests | Whether meaning survives justified input transformations |
| Human review | Whether an independently inspected source supports the reconstruction |

Every check has blind spots. A valid schema says nothing about whether a particular amount is correct. Totals can balance when values are swapped. A correct page citation doesn't prove that the claimed number belongs to the right product.

[Nyle's financial OCR engineering report](https://note.com/nyle_engineer/n/nfcf320570785?hl=en) offers a concrete version of this last problem. An OCR error could produce a different contract identifier that also existed in the database. The lookup succeeded, and the amount might reconcile, yet the payment was assigned to the wrong contract. The team required source comparison of every row before confirmation at launch. That is a reported design decision, not a measured post-launch error rate.

These are four different questions:

```python
schema_valid(candidate)
identifier_exists(candidate.identifier)
amounts_reconcile(candidate)
identifier_matches_source_row(candidate, source)
```

The first three don't imply the fourth. And even the fourth doesn't authorize an agent to execute a transaction.

The rest of Nyle's implementation is instructive too: the source was a roughly 19-page fax-quality notification with around 250 records. The team retained coordinate-based row ordering, moved processing to a queue after hitting an infrastructure timeout and used a conditional database update to prevent duplicate starts. That is a nice example of a semantic defect turning into a workflow design decision. If I were implementing the same safeguards for maintenance logs, I'd verify the equipment identifier against the source row before letting an agent associate the reading with a machine.

### I don't want a green checkmark to hide a critical error

Imagine an extraction with 99.9% character accuracy, 99% layout accuracy, 98% table structure accuracy and one incorrect equipment operating limit.

Is it a good extraction?

For a broad topic search, perhaps. For a decision about whether equipment is safe to operate, absolutely not.

This is why I'd distinguish quality scores from acceptance requirements. Minor whitespace differences might be advisory. An unresolved amount, missing exception, unsupported critical relationship, wrong revision or access violation might block use entirely.

```python
def evaluate(candidate, policy):
    findings = validate(candidate, policy)

    if findings.security_violation:
        return 'REJECT'
    if findings.unresolved_critical_error:
        return 'RECOVERY_OR_REVIEW_REQUIRED'
    if not findings.required_coverage_satisfied:
        return 'INCOMPLETE'
    if not findings.provenance_satisfied:
        return 'REVIEW_REQUIRED'
    if not findings.risk_within_policy:
        return 'REVIEW_REQUIRED'
    return 'ACCEPTED'
```

This is an application policy sketch, not a complete verifier. In particular, the risk predicate needs justified validation and calibration. An LLM saying it's 99% confident doesn't implement that predicate.

### Octus CreditAI: evaluate consequences, not just transcription

[Octus's August 2026 engineering write-up](https://octus.com/resources/blog/inside-the-document-extraction-pipeline-behind-credit-ai/) describes converting heterogeneous inputs to PDF, GPU-batching self-hosted OCR, retaining word geometry in JSON and running preparation, extraction and indexing as restartable per-document jobs. The team compared outputs on real credit documents, using an LLM judge to classify discrepancies by type and severity. Serious errors appeared across the evaluated engines, including its own. Octus also estimated managed OCR would cost 100–200 times more per page at its scale.

There are two independent lessons here. The first is to evaluate a wrong amount or entity relationship differently from a typo in ordinary prose. The second is to persist the expensive stage's artifacts so an indexing failure cannot force another recognition job. The cost estimate is specific to its workload and the discrepancy judgments are not independently adjudicated ground truth. I'd use a similar severity taxonomy but verify a representative sample against the source, particularly where the judge and parser can share blind spots. I would also preserve native DOCX structure rather than automatically adopt the team's common PDF normalization route.

### Confidence is not the same thing as correctness

[Spotify's invoice-parsing experiments](https://engineering.atspotify.com/2024/12/building-confidence-a-case-study-in-how-to-create-confidence-scores-for-genai-applications) are worth reading. They compared several ways to estimate confidence and found weighted model agreement effective in their evaluated workload, followed by calibration. One of the interesting difficulties was comparing long strings like addresses: embedding similarity can hide differences such as `0` versus `O` that matter for identity.

For exact identifiers I want exact comparisons under a carefully defined normalization policy. For free-form descriptions, semantic equivalence may be appropriate. For amounts, I need a decimal value, unit and sign. Those are different comparison functions.

The 2026 paper [Perception, Layout, and Validation](https://aclanthology.org/2026.docinsights-1.17/) reports a complementary experiment. At a target field error rate of 10%, native VLM confidence alone approved 0.1–7.0% of fields; combined signals with conformal risk control approved 49–72%, with accepted-field error at or below the target in that evaluation. This doesn't make 10% an acceptable error budget for a safety-critical field. It does motivate combining recognition, layout and validation signals instead of trusting an arbitrary confidence threshold.

Track two quantities together:

- **Coverage:** how much information the system accepts automatically.
- **Residual risk:** how much of that accepted information is actually defective, estimated against independently checked data.

Rejecting everything is safe in one narrow sense and completely useless in another. Accepting everything gives you great coverage and potentially terrible risk. The interesting work is choosing a defensible policy for your corpus and reviewing what lies outside it.

There is a subtler trap: a validator can become more conservative without becoming more knowledgeable. If a systematic header-association defect is invisible to its signals, tightening the cutoff may discard correct documents without separating them from defective ones. This creates a residual-risk floor among useful acceptance policies based on those signals. The way out is better evidence, not necessarily a higher threshold. I would explicitly test errors that every member of an ensemble agrees on.

With only 100 independent accepted cases and zero observed errors, a one-sided 95% binomial upper bound is still roughly 2.95%. Small pilots are useful for discovering defects, but I wouldn't use one to claim sub-1% critical-field error without much stronger evidence. Clustered errors and source-family drift make the problem harder still.

For a small corpus, group by source family and template, use a simple predeclared policy rather than an elaborate learned calibrator, and keep an untouched source-disjoint evaluation set where feasible. If the evidence cannot justify a critical-field risk target, keep that class of fields in review. Never tune on the final test set.

I'd make those signals inspectable at the element or chunk level: recognition scores, source coverage, unresolved relationships, critical-field checks, and the evidence IDs the checks actually used. A chunk should inherit relevant uncertainty from its source elements. It should not get a fresh, reassuring `0.98` simply because an LLM judged its prose coherent.

One particularly important denominator: 95% character accuracy does **not** mean 5% of documents fail. If 95% of independently reviewed documents satisfy a defined correctness policy, then 5% fail that policy in the evaluated sample. Whether those failures are critical is yet another question. Always ask what was measured, what counted as a failure, and how the evaluation was sampled.

## 8. Now we can talk about chunking and RAG

Notice how far we've come before getting to embeddings.

Once I have an accepted document representation, chunking becomes a much nicer problem. I can try different strategies without reprocessing fonts, rerunning OCR or asking a model to reconstruct every table again.

My starting point would be hierarchy-aware chunks, but I'd keep a simple fixed-token baseline. A paragraph in a technical manual may inherit a section heading, product configuration, unit or condition. A table row inherits its header paths. A figure inherits its caption and perhaps a reference from another section.

```text
Accepted DocumentIR
    ├── Prose chunks + heading ancestry
    ├── Contextualized table rows
    ├── Full logical tables + typed records
    ├── Figures + original captions
    ├── Visual page embeddings
    └── Parent and cross-reference links
```

[Docling's HybridChunker](https://docling-project.github.io/docling/concepts/chunking/) provides a practical baseline for tokenizer-aware structure and contextualization. For a first experiment I might try 400–700 embedding-model tokens for ordinary prose and bounded parent expansion of around 1,200–2,000 tokens per evidence group. These are starting parameters to tune, not magic numbers.

I wouldn't split a small table, formula or figure-caption pair simply because a generic splitter hit a token limit. For a large table, pack whole rows with their verified headers and units. If a single row is too large, split it by meaningful column groups, retaining its row identity. Measure the actual serialized input with the embedding tokenizer, including metadata and any task prefixes. Reject or resplit oversized records rather than silently truncating them.

The original accepted document stays intact throughout.

In practice I'd combine hierarchy-aware splitting as the default, layout-aware boundaries for identifying elements, and semantic splitting inside oversized prose sections. A semantic splitter shouldn't cut a warning away from its exception just because their embeddings look different. Each child chunk carries a revision ID, heading path, source element IDs, parent ID and typed links to tables, figures, captions and notes. Large parents live separately so retrieval can expand them within a budget.

```text
child = {
    text: "Continuous operation: 80 °C",
    heading_path: ["Configuration B", "Operating limits"],
    parent: "section-3.2",
    source_elements: ["table-4-row-b"],
    related_elements: ["table-4-header", "note-5", "figure-7"],
    revision: "r17"
}
```

The identifiers are illustrative. This is how I'd keep the relationships intact without duplicating an entire chapter in every embedding.

Every embedding projection needs its own contract: model and weight revision, tokenizer, dimension, task prefix, input limit, truncation policy and projection fingerprint. Count the actual serialized tokens, including inherited context. If a required qualifier would be truncated, resplit or reject the projection instead of marking it complete. A human correction creates a new accepted artifact with an audit trail; invalidate its dependent chunks, typed facts and embeddings rather than silently editing a vector payload.

### The best index may not be the richest index

A particularly enjoyable engineering write-up is [Ilya Rice's Enterprise RAG Challenge account](https://abdullin.com/ilya/how-to-build-best-rag/). He compared roughly two dozen PDF parsers, used Docling with customizations, and indexed relatively small chunks linked to their source pages. His reported configuration used 300-token chunks with 50-token overlap and parent-page references. He also experimented with an LLM-generated serialization of HTML tables; the [released implementation](https://github.com/IlyaRice/RAG-Challenge-2) gives readers a concrete starting point for inspecting the approach.

That extra representation slightly hurt effectiveness, so he disabled it in the winning configuration.

I like this result because it challenges the assumption that adding richer descriptions and more vectors automatically makes RAG better. Preserving information in a canonical representation is one decision. Which representations should go into a search index is another.

Test the original text, contextualized chunks, typed rows, and generated descriptions separately. [Contextual retrieval](https://www.anthropic.com/research/contextual-retrieval) may help discovery, but a generated prefix is not a new source fact.

### Give the retriever more than one way to find things

For complex documents, I'd combine several information paths:

```mermaid
flowchart LR
    Q[Question] --> S[Sparse / exact terms]
    Q --> D[Dense text retrieval]
    Q --> V[Visual page retrieval]
    Q --> T[Typed fact discovery]
    S --> F[Fuse and rerank]
    D --> F
    V --> F
    T --> F
    F --> E[Expand parents and relevant links]
    E --> A[Authorized evidence assembly]
    A --> G[Generate or compute answer]
```

Dense embeddings are good candidates for semantic discovery, sparse search is useful for exact terms and identifiers, visual retrieval can find layout-dependent evidence, and typed data supports deterministic computations. [ColPali](https://arxiv.org/abs/2407.01449), [VisRAG](https://arxiv.org/abs/2410.10594) and [M3DocRAG](https://arxiv.org/abs/2411.04952) are interesting visual-document retrieval research directions.

A practical text baseline would be BGE-M3 with dense and sparse retrieval. For visual retrieval, ColQwen2 is one candidate. [Qdrant's hybrid query API](https://qdrant.tech/documentation/hybrid-queries/) provides rank fusion and multi-stage retrieval capabilities. Use separate model-appropriate vector spaces and scoring policies; don't average arbitrary cosine, sparse and visual scores as though they mean the same thing. Reciprocal Rank Fusion is a reasonable first experiment.

Visual late interaction is particularly neat: rather than represent an entire page with one vector, systems such as ColPali use multiple patch representations. A MaxSim-style scoring function matches each query vector against its best document vector. That's a different technique from storing title and body embeddings or retrieving a small chunk and expanding to its parent. It has a real storage and computation cost, so I'd enable it where the query workload justifies it.

### Retrieve the condition as well as the value

Suppose a table says the operating limit for configuration B is 80 °C. A footnote on another page says the continuous limit is reduced by 10 °C above a specified altitude. A flowchart says an exceeded limit requires inspection.

If the retriever finds the row but not the note, the answer can be confidently wrong even though the row is perfectly extracted.

I call the required set of related evidence the *context closure*. You don't have to physically duplicate all of it in every chunk. You do need to recover it before answering a question that depends on it.

For this synthetic manual, the context closure includes the relevant row, its inherited column header, the altitude condition, and the verified flowchart branch. Once the condition is established, `80 − 10 = 70 °C` is a deterministic calculation. The model can explain the result and cite the source elements. If the condition or branch is unresolved, it should say so instead of filling the gap with a plausible answer.

That's the difference between retrieving relevant text and retrieving sufficient evidence.

## 9. The document is correct. Is the knowledge base correct?

Here's another failure mode that has nothing to do with OCR or LLMs:

```text
Worker A starts processing revision 10.
Worker B starts processing revision 11.
Worker B finishes and publishes revision 11.
Worker A finishes and publishes revision 10.
```

Everything succeeded. We're serving outdated information.

The moment ingestion becomes asynchronous and documents can change, you're building a distributed data system. A parser fix alone won't help you here.

I'd give a source revision, processing run, reconstruction configuration, projection configuration and published generation separate identities. A source hash isn't enough: identical files may belong to different tenants with different permissions, and the same file processed by a new parser can produce different artifacts.

That separation also prevents a lot of unnecessary work:

| What changed? | What normally needs rebuilding? |
|---|---|
| Source content | Affected reconstruction and dependent artifacts |
| Parser or normalization policy | Affected DocumentIR and downstream projections |
| Chunking policy | Chunks and associated indexes |
| Embedding model | Relevant vector projections |
| Permissions | Access eligibility and applicable authorization state |
| Source deletion | Visibility revocation, then cleanup |

A failed Qdrant upsert shouldn't force me to rerun an expensive OCR job. A changed access policy shouldn't cause a thousand pages to be parsed again.

[StackAI's account of its Temporal migration](https://temporal.io/blog/how-stackai-used-temporal-cut-indexing-failures-from-20-percent-to-below-1-percent) describes restartable stages, per-file fan-out and caching of parsing results. Its CTO reports indexing errors declining from approximately 20% to below 0.1%. That's a provider-hosted case study about indexing reliability, not a measured improvement in extraction correctness. [LlamaIndex's document orchestration write-up](https://www.llamaindex.ai/blog/temporal-scale-document-orchestration) goes further into durable resource admission and fairness between jobs.

For a small deployment, a transactional PostgreSQL-backed job queue might be enough. I wouldn't introduce Temporal just because an enterprise vendor did. But I would make expensive stage artifacts reusable, classify retryable failures, and design external writes to be idempotent from the beginning.

### Publish a complete generation, not a pile of successful writes

I want the previous eligible generation to remain active while the replacement is being built, except where a revocation policy requires immediate removal.

```text
Acquire revision N+1
    ↓
Extract and validate privately
    ↓
Build and verify retrieval projections
    ↓
Check revision fence and authorization
    ↓
Activate N+1
    ↓
Reconcile and retire N
```

The activation should verify that the candidate is still eligible and the expected active generation hasn't changed. Use a compare-and-swap or transactional metadata pointer where appropriate. Readers should pin a consistent generation or equivalent snapshot across retrieval and expansion.

Keep the lifecycle explicit: `EXTRACTED` means a candidate exists; `VALIDATED` means checks have run, not necessarily passed; `ACCEPTED` means a defined policy permits use; `STAGED` means projections are prepared but not visible; `PUBLISHED` means the visibility protocol has committed. Review and rejection are separate dispositions. Test these distinctions with fault injection: a stale worker must fail activation, a partial index write must stay invisible, duplicate delivery must not duplicate publication, deletion must not be undone by an old job, and revocation must deny access even before cleanup finishes.

[Qdrant's collection alias operations](https://qdrant.tech/documentation/manage-data/collections/) are one mechanism for atomic collection switching. But an atomic alias isn't a distributed transaction across a relational database, artifact store, vector index and authorization service. The application still needs an explicit visibility and reconciliation protocol.

I also like the idea of a publication receipt containing the source revision, accepted DocumentIR digest, parser and projection fingerprints, expected and observed records, authorization policy version and active generation. It makes the publication contract inspectable rather than leaving correctness hidden in worker logs.

There is a surprisingly nerdy detail here: how do you compare structured payloads after they have gone through different storage engines? Tiny floating-point representation differences in geometry should not necessarily invalidate an entire publication. Critical numeric values, on the other hand, shouldn't be rounded away.

One possible contract is a versioned geometry profile with decimal-string coordinates rounded to 0.001 PDF point using round-half-even, normalized negative zero and explicit coordinate units and orientation. Preserve raw coordinates separately. Use separate exact decimal representations for exact numeric facts. A canonical JSON scheme such as [RFC 8785](https://www.rfc-editor.org/rfc/rfc8785) can then support deterministic hashing after schema-level normalization. The precision is illustrative; it needs to be tested against meaningful region changes in the actual corpus.

Never sort the four coordinates of a bounding box to canonicalize it. You'd be throwing away axis identity in the name of consistency.

### Two current documents can disagree

Revision fencing solves one class of stale-data bugs, but it doesn't resolve contradictions between two separate approved documents.

Imagine three fictional maintenance bulletins for the same equipment configuration:

| Bulletin | Maximum operating temperature | Effective scope |
|---|---:|---|
| A | 80 °C | January–June |
| B | 75 °C | From July; explicitly supersedes A |
| C | 70 °C | From July; no precedence established |

An April question can use A. An August question has a conflict between B and C that the system cannot necessarily resolve. Picking the highest-scoring embedding or most recently uploaded file is not a precedence policy.

For policy-heavy systems, I'd maintain an explicit claim representation with subject, value, unit, applicable population, effective interval, issuing authority and source evidence. Relationships such as `supersedes`, `amends`, `exception_to` and `conflicts_with` let trusted application rules or authorized reviewers distinguish source fidelity from current applicability. An ordinary relational database can implement these links; a graph database isn't mandatory.

Research such as [DRAGged into Conflicts](https://arxiv.org/abs/2506.08500) and [EnterpriseRAG-Bench](https://arxiv.org/abs/2605.05253) makes conflict-aware retrieval a useful evaluation direction. The actual authority rules remain institution-specific.

One more production detail: a permission revocation is not an ordinary document update. Deny newly unauthorized access independently of physical index cleanup, including cached chunks, parent expansions, images and typed records. Treat documents as untrusted input, isolate conversion workers, bound archive expansion and rendering resources, disable external XML entities and unapproved network requests, and never let a document's contents grant an agent new tool permissions. The [OWASP RAG Security Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/RAG_Security_Cheat_Sheet.html) is a useful companion here.

## 10. What I'd actually measure

Most of the interesting bugs in this article are hard to see in a dashboard showing average extraction accuracy.

Here's a synthetic example I like. Suppose a document contains 100,000 characters, including 200 critical numeric literals. Five substitutions each damage a different critical literal.

```text
Character accuracy:       99.995%
Critical-literal accuracy: 97.5%
```

Both numbers are correct. One is considerably less reassuring than the other.

The same problem appears when we aggregate element accuracy to document accuracy. Under a deliberately simplified assumption of independent errors, 99.9% accuracy on each of 1,000 critical elements gives a probability of about 36.8% that all 1,000 are correct. Real errors are correlated, so that isn't a production estimate. It's a reminder that excellent element-level results don't automatically establish whole-document correctness.

For an actual project, I'd track a few different classes of metrics instead of trying to invent one universal score:

| Metric | What I want to learn |
|---|---|
| Source accounting | Did every required page or region get an explicit disposition? |
| Extraction coverage | Correctly represented required source elements / all required source elements |
| Critical-literal exact match | Did the amounts, identifiers, dates, signs and units survive? |
| Relationship accuracy | Are values attached to the right headers, notes and entities? |
| Silent omission rate | What disappeared without a warning? |
| False acceptance rate | Defective candidates accepted / all defective candidates assessed |
| False rejection rate | Correct candidates rejected / all correct candidates assessed |
| Residual defect rate | Defective accepted candidates / all accepted candidates |
| Unsupported addition rate | Unsupported extracted elements / all extracted elements in scope |
| Recovery effectiveness | Independently verified resolutions / all attempted recoveries |
| Correct automation coverage | Correct automatic completions / all eligible incoming documents |
| Complete-evidence recall | Did the final context include everything required to answer? |
| Cost per correct acceptance | What did it cost, including recovery and review, to produce a correct accepted result? |
| Publication and revocation lag | How long until new evidence or access changes are reflected safely? |

An explicitly rejected page is accounted for, but isn't necessarily correctly extracted. A workflow with 80% straight-through processing may still have a serious residual defect rate. Define the denominator and the endpoint before optimizing a number.

Take a hypothetical 1,000-document workload. Of 800 automatic completions, 767 are correct and 33 defective. The remaining 200 need another disposition. At the specified workflow endpoint:

| Metric | Calculation | Result |
|---|---|---:|
| Straight-through coverage | 800 / 1,000 | 80% |
| Correct automatic coverage | 767 / 1,000 | 76.7% |
| Residual defect rate | 33 / 800 | 4.125% |

A weak validator can improve the first number while making the third worse. Audit accepted documents independently, including those that raised no alarms. Review minutes, corrections and error severity belong next to the automation rate.

For retrieval, I particularly like complete-evidence recall. If a question requires three supporting elements and the final context contains only two, counting that as a successful hit is overly generous. Define alternative valid evidence sets where appropriate and check whether at least one complete set survives reranking, parent expansion and token-budget truncation.

### My testing strategy: break one thing at a time

Rather than swap an entire RAG stack and try to guess which component caused an improvement, I'd run interventions.

Start with the actual pipeline and a set of independently reviewed questions. Then replace only extraction with a verified representation. In a separate experiment replace only the table structure. In another, give the generator the correct evidence that is actually available in the index. Finally, give it verified complete evidence.

If the answer improves when extraction is replaced, investigate source reconstruction. If it improves when retrieval is replaced, investigate ranking or context assembly. If it still fails with verified evidence, investigate reasoning, instructions or answer formatting. Effects can interact, so don't treat the improvements as additive percentages of blame.

Next, take a known-good document and deliberately corrupt something:

```text
Known-good table
    ├── swap two headers
    ├── remove one row
    ├── change a decimal separator
    ├── drop the unit
    ├── detach a footnote
    └── break a continuation link
```

Does the validator notice? Does the retrieval layer lose essential evidence? Does the assistant abstain or produce a confident wrong answer? Can recovery fix the affected scope without disturbing everything else?

This is the beginning of a failure atlas: a collection of minimized source fixtures with the symptom, evidenced mechanism, expected behavior, and regression tests. The synthetic decimal-separator case is one example. I'd add fixtures for interleaved columns, merged table cells, lost formatting cues, missing figures, stale workers and revoked permissions.

Metamorphic testing is useful when producing complete expected outputs is expensive. For example, lossless PDF stream recompression should preserve required semantics; changing the embedding configuration should preserve the accepted source transcription; replaying the same ingestion job should not produce duplicate logical publications. Each test needs explicit preconditions and allowed differences. The [survey on metamorphic testing](https://eprints.whiterose.ac.uk/id/eprint/110335/) is a good starting point.

### What the ground truth and end-to-end tests look like

I would build an independently reviewed gold corpus of PDF and DOCX documents, including born-digital files, scans, multi-column layouts, long tables, charts, diagrams, mixed scripts and revisions. Use native XML, original workbooks and authoring sources as reference evidence where trustworthy; compare them with the rendered document. For ambiguous material, record independent annotations and adjudication instead of treating another parser as ground truth.

| Stage | What I'd measure against the gold corpus |
|---|---|
| Text | CER/WER and exact match for critical literals |
| Layout and hierarchy | Region IoU / detection F1, reading-order precedence and heading-path accuracy |
| Tables | TEDS, GriTS, exact cell text, header-value binding, continuation-edge F1 |
| Charts | Series/axis binding, exact labels, numeric error within predefined tolerances |
| Diagrams and figures | Node/edge F1, caption/reference association, region grounding |
| Chunking | Required element and relationship retention, truncation rate, duplication overhead |
| Retrieval | Recall@k, MRR, nDCG, complete-evidence recall after context assembly |
| Answering | Exact or tolerance-aware answer accuracy, claim support, citation precision/recall, abstention |
| Production | p95/p99 latency, throughput, memory, review cost, residual defects and publication consistency |

Then freeze a set of independently answered questions. Include simple lookups, cross-page table questions, chart comparisons, diagram traversal, questions that require an exception or caption, and questions the source cannot answer. Check the final answer **and** the actual evidence delivered to the generator. Run the same queries with fixed chunks, hierarchy-aware chunks, sparse+dense retrieval, parent expansion, visual retrieval and structured computations added in controlled comparisons. Keep the answer model and context budget comparable. Include tests for unauthorized sources and stale revisions.

These are the tests I would implement for this reference architecture, not a claim that the entire suite has already been executed in one deployment.

### Ai2: turn a parser bug into a training signal

The [Allen Institute for AI's olmOCR 2](https://allenai.org/blog/olmocr-2) project takes an idea familiar to software engineers and applies it to model training. Its team used a corpus of 270,000 pages and pass/fail extraction tests as reinforcement-learning rewards. Rather than relying entirely on similarity to a reference transcript, the pipeline can learn from assertions about particular required strings, order and other properties. The released model, data and training code make this a useful research precedent, not a guarantee of multilingual or application-specific correctness.

I'd start much smaller: preserve one failing page, write the narrowest assertion that exposes the failure, add similar negative and positive examples, and use that fixture to evaluate every parser upgrade. If the same failures remain common, the fixtures can eventually guide model adaptation. A passing test suite establishes the properties it tests, not complete fidelity.

### Public benchmarks are useful, but they aren't your acceptance test

I'd start with [OmniDocBench](https://github.com/opendatalab/OmniDocBench) for broad parsing, [OHRBench](https://github.com/opendatalab/OHR-Bench) for downstream error propagation, [PureDocBench](https://github.com/zhihengli-casia/puredocbench/) for degradation, [PubTables-v2](https://arxiv.org/abs/2512.10888) for multi-page tables, and [ParseBench-2](https://arxiv.org/abs/2611.17400) for severity-sensitive evaluation. For downstream tasks, add [DocVQA](https://www.docvqa.org/), [ChartQA](https://arxiv.org/abs/2203.10244), [FlowVQA](https://arxiv.org/abs/2406.19237) and [ViDoRe](https://huggingface.co/vidore). The [olmOCR project](https://github.com/allenai/olmocr) is especially interesting for test-based document recognition.

But I'd keep two private datasets: a representative sample of actual incoming documents and a challenge corpus containing difficult, known failure cases. Include interleaved columns, legitimate footer notes, repeated headers, rotated and mixed text/image pages, nested tables, formulas, redlined contracts and unusual document families such as illustrated assembly instructions or rulebooks. For each fixture, record the expected source elements and relationships, the failure mechanism and the acceptance outcome. The representative sample estimates operating quality; the challenge corpus finds defects and prevents regressions. Split by source document or template family, not random chunks, and separate calibration from the final test set. Preserve annotation disagreements and version the ground truth itself.

Finally, sample accepted outputs for independent review. Inspecting only documents that the validator already flagged tells you little about silent false acceptance.

Even benchmark annotations deserve this treatment. [PureDocBench's annotation correction log](https://github.com/zhihengli-casia/PureDocBench/blob/main/docs/ANNOTATION_CORRECTIONS.md) records source-verified corrections to formula annotations and bounding boxes. Pin the ground-truth version as well as predictions, and rerun affected assertions after a correction. A structured native source is useful for annotation but isn't automatically the approved or correct version.

## 11. The stack I'd start with if I were building this today

I wouldn't begin with the full architecture in section 5. I'd build a narrow vertical slice that accepts one class of documents, preserves evidence, and answers a handful of independently reviewed questions correctly.

For a general self-hosted document system where OCR and local visual models are permitted, here's my proposed baseline. These are candidate components, not a benchmark winner or a proven integrated deployment.

| Layer | Starting point |
|---|---|
| API and acquisition | Python, FastAPI |
| Native PDF | PDFium / pypdfium2; qpdf and pdfminer.six for diagnostics |
| Native DOCX | python-docx, lxml, relationship-aware OOXML traversal |
| Controlled rendering | LibreOffice with pinned fonts and configuration |
| Structured parsing | Docling; compare PaddleOCR where justified |
| OCR | [Tesseract](https://github.com/tesseract-ocr/tesseract) or [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR), with evaluated language packs |
| Specialized document VLM | [Granite Docling V2](https://arxiv.org/abs/2611.37727) or PaddleOCR-VL |
| General visual model | Qwen2.5-VL-7B-Instruct as an evaluation candidate |
| Charts and diagrams | Native OOXML data, DePlot-style chart recognition, native shape graphs or targeted VLM extraction |
| Intermediate representation | DoclingDocument JSON + application evidence envelope |
| Authoritative storage | PostgreSQL, exact decimal records, immutable artifact store |
| Text retrieval | BGE-M3, Qdrant, optional BGE reranker |
| Visual retrieval | [ColQwen2](https://huggingface.co/vidore/colqwen2-v1.0) if visual questions justify the cost |
| Local model serving | Transformers / PyTorch; vLLM for compatible models |
| Artifact storage | Local files with backup; S3-compatible self-hosted storage when needed |
| Orchestration | Transactional job queue; Temporal if complexity warrants it |
| Testing and monitoring | pytest, property-based tests, OpenTelemetry, Prometheus |

For a privacy-constrained workload like the one I worked on, the stack would look different: no OCR or unauthorized visual inference, more source-level font and geometry recovery, and explicit review or unsupported outcomes. The evidence requirements don't become less important just because fewer recovery methods are permitted.

Here's a tiny Docling integration sketch, following its [converter API](https://docling-project.github.io/docling/reference/document_converter/) and [document reference](https://docling-project.github.io/docling/reference/docling_document/):

```python
import json
from pathlib import Path
from docling.document_converter import DocumentConverter

source = Path('technical-manual.pdf')
out = Path('candidate-artifacts')
out.mkdir(exist_ok=True)

result = DocumentConverter().convert(source)
document = result.document

(out / 'document.json').write_text(
    json.dumps(document.export_to_dict(), ensure_ascii=False, indent=2),
    encoding='utf-8',
)
(out / 'preview.md').write_text(
    document.export_to_markdown(),
    encoding='utf-8',
)
```

Notice the output directory name: `candidate-artifacts`. Nothing in this example establishes semantic acceptance. A real integration needs diagnostics, conversion-status checks, source preservation, asset references, validation and explicit handling of incomplete results. Pin the selected library version and test the API rather than assuming this snippet works unchanged in every release.

For a local deployment, prefetch approved model assets, check code and model-weight licenses separately, and test cold startup without network access. [Docling's offline setup](https://docling-project.github.io/docling/usage/advanced_options/) is useful here. Local execution isn't automatically air-gapped operation, and a permissively licensed framework doesn't mean all its optional models have the same license. This is a local-first stack of open-source software and candidate open-weight models, not a blanket claim that every optional weight or dependency meets a strict open-source definition. Check the selected model cards, code licenses and commercial-use terms, and replace any incompatible component before deployment. For example, [BGE-M3](https://huggingface.co/BAAI/bge-m3) and [Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) have model cards; the exact revisions must be pinned.

### What the deployment actually looks like

A list of libraries isn't a deployment. I'd separate resource admission from the logical workflow, even if the first version runs on one machine.

```text
FastAPI / source acquisition / authorization
                   │
       Immutable source artifact store
                   │
     Durable job queue / workflow state
           ┌───────┴────────┐
           ▼                ▼
      CPU workers       GPU workers
   native, rendering   OCR, VLM, layout*
           └───────┬────────┘
                   ▼
         Reconcile DocumentIR
         Validate / review / accept
                   │
       ┌───────────┼───────────┐
       ▼           ▼           ▼
   PostgreSQL    Qdrant    Artifact store
   typed facts   search    source assets
       └───────────┼───────────┘
                   ▼
       Publication and retrieval API

*Run layout on CPU or GPU according to the chosen model.
```

On CPU only, start with native extraction, supported CPU layout/OCR and manual review for unresolved visual regions. On one GPU, keep model concurrency within measured memory limits and batch pages by actual pixel and token workload. At higher volume, split CPU and GPU queues, isolate oversized jobs and apply tenant-aware quotas, backpressure and durable checkpoints. Cache artifacts by source and processing fingerprints within the appropriate authorization scope. Limit rendering resolution and decoded image size; raise resolution only when the evidence warrants it. Track queue age, peak RAM/VRAM, GPU-seconds per page, p95 stage latency, review backlog and cost per correct acceptance. There is no universal GPU requirement without a model, document distribution and throughput target.

### What I'd borrow from IBM, LlamaIndex and StackAI

[IBM's distributed document conversion research](https://research.ibm.com/publications/delivering-document-conversion-as-a-cloud-service-with-high-throughput-and-responsiveness) reported over one million PDF pages an hour on 3,072 CPU cores across 192 nodes. Its later [Docling toolkit research](https://research.ibm.com/publications/docling-an-efficient-open-source-toolkit-for-ai-driven-document-conversion) addresses a different problem: reconstructing structure with specialized models. Don't confuse conversion throughput with semantic correctness, or use the earlier result as a hardware forecast for modern VLMs.

LlamaIndex's orchestration design uses resource-keyed durable coordinators to grant permits, signal waiting workflows and reclaim expired leases. StackAI's migration isolates large files (over 50 MB in its described policy), fans out per-file work, caches parser results and waits durably for external processing. I would borrow their resource separation and checkpointing before their choice of workflow engine. Pass artifact references through the queue, not full documents, and make writes idempotent even when the workflow runner redelivers an activity.

### Uber TextSense: the review screen is part of the architecture

[Uber's TextSense engineering account](https://www.uber.com/us/en/blog/advancing-invoice-document-processing-using-genai/) is a good reminder that model output is not the end of a business workflow. A fine-tuned T5 experiment exceeded 90% on header fields but struggled with later line items and introduced unsupported patterns. The team chose GPT-4 for the evaluated extraction task and built a configurable pipeline around OCR, workflow coordination with Cadence, post-processing, a side-by-side review interface and approved ERP handoff. Uber reported a 70% decrease in average handling time for its deployment, not a 70% improvement in parsing accuracy.

For a local ingestion engine, I'd borrow the replaceable model interface and the review workflow rather than its specific model choice. Let reviewers jump directly to the disputed region, compare candidates, correct a header or value, and see which dependent artifacts must be regenerated. Measure correction time and repeat defects. An excellent extraction model with a terrible correction workflow can still produce a poor system.

### The order I'd build things in

1. **Start with the documents.** Inspect the actual source families, agree on critical facts, and create a small gold corpus and regression fixtures. Establish basic authorization and revision handling immediately.
2. **Get one extraction path working.** Preserve source bytes and structured output, validate critical values, and expose explicit unresolved cases. Add alternate parsing routes only when the failure evidence justifies them.
3. **Preserve relationships.** Introduce canonical tables, logical continuation links, hierarchy and source-bound figures. Build a review UI that shows the source beside disputed candidates.
4. **Build retrieval on top of accepted evidence.** Start with dense and sparse text retrieval. Add hierarchy expansion, typed computations and visual search based on measured question types.
5. **Harden the lifecycle.** Test worker death, duplicate delivery, stale revisions, partial index writes, deletion and revocation. Measure latency, memory, review time and cost per correct acceptance.

That's already quite a lot of engineering. You don't need a new model-serving cluster, an agent framework, a graph database and a complicated workflow platform on day one. You do need a way to tell whether the result of your small pipeline is correct enough for its intended use.

### Put it all together: a manual arrives on Monday

Imagine a 120-page equipment manual, supplied as PDF and DOCX. It contains the operating-limits table, a derating note, a chart and the inspection flowchart we've been using. Here's what I'd want the system to do:

```text
Acquire and fingerprint the authorized revision
  → Parse native DOCX and render a pinned review copy
  → For PDF: classify pages, extract native/layout evidence,
    use OCR or vision only where needed and permitted
  → Reconcile headings, tables, figure/caption links and references
  → Validate critical values, units and relationships
  → Store accepted DocumentIR + original assets
  → Build text, table and visual projections
  → Stage indexes, check manifests, activate the revision
```

If a user asks whether configuration B can run continuously at 75 °C above the specified altitude, the system retrieves the row with 80 °C, the 10 °C derating note and the flowchart branch. It calculates the applicable 70 °C limit, returns the answer with source references, and identifies the inspection step if the exceeded-limit condition is established. If the note is missing or the flowchart edge is uncertain, it does not pretend the evidence is complete. These are fictional specifications, not real equipment safety instructions.

If a new manual changes a threshold, only its affected artifacts and projections need rebuilding. If I change the chunking strategy, I reuse the accepted DocumentIR. If the VLM fails on one chart, I recover that region and its dependent relationships rather than reprocess all 120 pages. That's the practical benefit of the architecture: every stage has a defined output, a failure disposition and a way to test it.

## 12. Where I'd like to go deeper

The area I find most interesting isn't another general-purpose PDF parser or another leaderboard. It's understanding the specific ways information gets silently corrupted and finding ways to detect those failures before they become accepted knowledge.

I'd like to see more mechanism-level fixtures for legacy fonts, mixed-direction documents, multi-page tables and visual relationships; more experiments comparing genuinely independent evidence channels; and more practical evaluations of localized recovery versus whole-document reprocessing.

There's also a whole systems side of this that deserves attention: reproducible parser upgrades, cross-document policy conflicts, risk-calibrated acceptance, incremental publication and permission changes. A parser upgrade is effectively a knowledge migration if it changes text, structure, chunks and citations. I'd treat it that way, compare old and new artifacts against the source, and publish the new generation only when the required tests pass.

Some of these questions already have substantial research precedents. I wouldn't claim that evidence-aware representations, selective routing or severity-aware evaluation are new inventions. The interesting work is to test where existing methods break, especially when source-level defects, semantic acceptance and production lifecycle constraints meet.

A small document-ingestion lab built around reproducible failures could be a useful way to investigate them. Not just "Parser A scores better than Parser B," but "Here is the precise source mutation, here is the corrupted representation, here is what caught it, and here is the regression test that prevents it from happening again."

## Final thoughts

Working on document ingestion has made me much less inclined to blame the LLM first when a RAG application gives a wrong answer.

I want to know what source it received, which revision was active, what the parser actually extracted, whether the table relationships survived, whether a normalization function changed a number, which pieces of evidence the retriever returned, and whether the system had any independent reason to trust them.

Sometimes the problem really is the model. Sometimes it's a missing decimal separator inside a PDF font mapping. Sometimes it's an ordinary race condition between two workers. And sometimes the source itself is ambiguous, in which case a dependable system needs to be able to say that it doesn't know.

That's why I think document ingestion deserves to be treated as its own engineering specialization within Applied AI. It brings together file-format internals, typography, computer vision, information retrieval, software testing, data engineering and distributed systems. You don't have to be an expert in all of them to get started, but the more complex the documents become, the more those boundaries matter.

The next time a RAG pipeline tells you it successfully indexed a document, ask what that success actually means.

Did it turn the document into tokens, or did it preserve evidence you can trust?

---

*Scope note: The font fixture is a reported local experiment; its archive is not attached and its tests have not been independently rerun. Industry measurements are attributed to their original reports and are not directly comparable. The proposed architecture, thresholds and illustrative code require corpus-specific validation.*