---
layout: article
lang: en
author: "Mohammad Shojaei"
article_kind: essay
show_article_header: true
title: "Engineering Guide to Document Parsing"
description: "From source fidelity to production-ready RAG"
excerpt: "A practical system design guide to document parsing, multimodal extraction, evidence validation, and production RAG."
date: "2026-12-16T00:00:00Z"
permalink: /writing/document-parsing/
nav_exclude: true
image: /assets/img/social-card.png
feed:
  excerpt_only: true
tags: []
published_article: true
seo:
  type: BlogPosting
---
<style>
.document-guide{--sub:var(--muted);--soft:#f4f8fc;--green:#14734e;--red:#a33838;--amber:#9a6516;--guide-card:#fafcfe;line-height:1.76}
.document-guide .article-toc ol{columns:2;column-gap:28px;list-style:none;padding:0;margin:0;font-size:.88rem}
.document-guide .article-toc h2{margin:0 0 .75rem;font-size:1.1rem}
.document-guide .article-toc li{break-inside:avoid;margin:0 0 .5rem}
.document-guide h2[id]{scroll-margin-top:5rem;border-top:1px solid var(--line);padding-top:.6em}
.document-guide .table-scroll{overflow-x:auto;margin:1.2em 0;border:1px solid var(--line);border-radius:9px}
.document-guide table{width:100%;border-collapse:collapse;font-size:.88rem;line-height:1.5;text-align:left}
.document-guide th,.document-guide td{padding:10px 13px;border-bottom:1px solid var(--line);vertical-align:top}
.document-guide th{background:#eaf1f7;font-weight:700}
.document-guide tbody tr:last-child td{border-bottom:0}
.document-guide tbody tr:nth-child(even){background:#f9fbfd}
.document-guide blockquote{margin:1.5em 0;border-left:4px solid var(--accent);padding:10px 20px;font-size:1.25rem;font-weight:650;background:var(--soft)}
.document-guide blockquote p{margin:0}
.document-guide hr{border:0;border-top:1px solid var(--line);margin:2em 0}
.document-guide .pipeline,.document-guide .diagram{border:1px solid var(--line);border-radius:12px;background:var(--soft);padding:20px;margin:1.5em 0}
.document-guide .pipeline{display:flex;align-items:center;justify-content:center;flex-wrap:wrap;gap:7px}
.document-guide .pipeline span{font-size:13px;font-weight:650;border:1px solid #c5d6e5;background:#fff;border-radius:6px;padding:9px 10px}
.document-guide .pipeline i{font-style:normal;color:var(--sub)}
.document-guide .pipeline .focus{background:#fff2db;border-color:#e4bd7e;color:#784c0f}
.document-guide .diagram{text-align:center;line-height:1.45}
.document-guide .node{background:#e8f1fb;border:1px solid #bfd4e8;padding:11px 15px;border-radius:8px;font-size:14px;font-weight:650;max-width:400px;margin:0 auto;width:100%;color:#214867}
.document-guide .node.neutral{background:#fff;border-color:#cddae6;color:var(--ink)}
.document-guide .node.good{background:#e8f6ef;border-color:#a9d8bd;color:var(--green)}
.document-guide .node.bad{background:#fff0ed;border-color:#efb9b3;color:var(--red)}
.document-guide .node.gate{background:#fff4df;border-color:#e5c28a;color:#80520e}
.document-guide .down{font-size:20px;color:#71869b;line-height:1.5}
.document-guide .fork{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;align-items:start;max-width:720px;margin:0 auto}
.document-guide .fork.three{grid-template-columns:repeat(3,minmax(0,1fr))}
.document-guide .fork.four{grid-template-columns:repeat(4,minmax(0,1fr))}
.document-guide .fork p,.document-guide .diagram-note{font-size:13px;color:var(--sub);margin:7px 0}
.document-guide .branch-label{font-weight:750}
.document-guide .compare{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:15px;margin:1.5em 0}
.document-guide .compare h4{color:var(--sub)}
.document-guide .compare .table-scroll{margin:0}
.document-guide .compare th,.document-guide .compare td{padding:8px;font-size:.8rem}
.document-guide .wrong{color:var(--red);font-weight:700;background:#fff0ed}
.document-guide .selected{background:#e1f1ff;font-weight:800;color:var(--accent)}
.document-guide .multi th,.document-guide .multi td{text-align:center}
.document-guide .multi th:first-child,.document-guide .multi td:first-child{text-align:left}
.document-guide .evidence-grid,.document-guide .metric-pair,.document-guide .tier-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin:1.4em 0}
.document-guide .evidence-grid,.document-guide .metric-pair.triple,.document-guide .tier-grid{grid-template-columns:repeat(3,minmax(0,1fr))}
.document-guide .evidence-grid>div,.document-guide .metric-pair>div,.document-guide .tier-grid>div{border:1px solid var(--line);border-radius:10px;padding:17px;background:#fafcfe}
.document-guide .evidence-grid small,.document-guide .metric-pair small{display:block;color:var(--sub);font-size:12px;font-weight:650;line-height:1.4}
.document-guide .evidence-grid strong,.document-guide .metric-pair strong{font-size:clamp(1.3rem,3vw,2rem);display:block;letter-spacing:-.04em;line-height:1.25;margin:8px 0;color:var(--accent)}
.document-guide .evidence-grid p,.document-guide .metric-pair span{font-size:13px;color:var(--sub);margin:0}
.document-guide .timeline{margin:1.2em 0;padding:15px 20px;background:var(--soft);border-radius:10px;border:1px solid var(--line)}
.document-guide .timeline>div,.document-guide .build-order>div{display:flex;gap:12px;align-items:baseline;margin:8px 0}
.document-guide .timeline b,.document-guide .build-order b{display:flex;align-items:center;justify-content:center;background:#e2edf7;color:#23577c;width:30px;height:30px;flex-shrink:0;border-radius:50%;font-size:14px}
.document-guide .timeline .failure{color:var(--red);font-weight:650}
.document-guide .tier{font-size:12px;font-weight:750;color:var(--accent);text-transform:uppercase;letter-spacing:.08em}
.document-guide .tier-grid h3{margin:.4em 0;font-size:1.05rem}
.document-guide .tier-grid p,.document-guide .tier-grid li{font-size:13px;line-height:1.55}
.document-guide .tier-grid ul{padding-left:17px}
.document-guide .build-order{border:1px solid var(--line);border-radius:10px;padding:12px 20px;margin:1.4em 0}
.document-guide .build-order>div{padding:13px 0;border-bottom:1px solid var(--line)}
.document-guide .build-order>div:last-child{border:0}
.document-guide .build-order section{flex:1}
.document-guide .build-order p{font-size:15px;margin:.45em 0}
.document-guide .worked{border:1px solid #c6d9eb;border-radius:12px;background:var(--soft);padding:20px 24px;margin:1.5em 0}
.document-guide .worked-label{font-size:12px;font-weight:750;letter-spacing:.08em;text-transform:uppercase;color:var(--accent)}
.document-guide .equation{font-size:1.8rem;font-weight:750;color:var(--accent);margin:10px 0}
.document-guide .muted{color:var(--sub);font-size:14px}

.document-guide .table-scroll{max-width:100%}.document-guide .compare>div,.document-guide .fork>div,.document-guide .tier-grid>div{min-width:0}.document-guide .node{box-sizing:border-box;overflow-wrap:anywhere}.document-guide .build-order section{min-width:0}.document-guide .table-scroll table{display:table}.document-guide .table-scroll th,.document-guide .table-scroll td{overflow-wrap:anywhere}.document-guide .diagram,.document-guide .pipeline{box-sizing:border-box}.document-guide .table-scroll:focus-visible{outline:2px solid var(--accent)}
html[data-theme="dark"] .document-guide{--soft:#182633;--sub:#b6c4d2;--green:#a4e7c2;--red:#ffb5ad;--amber:#f6cb83}
html[data-theme="dark"] .document-guide .node,html[data-theme="dark"] .document-guide .pipeline span,html[data-theme="dark"] .document-guide .evidence-grid>div,html[data-theme="dark"] .document-guide .metric-pair>div,html[data-theme="dark"] .document-guide .tier-grid>div{background:#202f40;border-color:#485c70;color:#e3edf6}
html[data-theme="dark"] .document-guide .node.good{background:#16382d;color:#a4e7c2}html[data-theme="dark"] .document-guide .node.bad,html[data-theme="dark"] .document-guide .wrong{background:#492b2b;color:#ffb5ad}html[data-theme="dark"] .document-guide .node.gate,html[data-theme="dark"] .document-guide .pipeline .focus{background:#49381e;color:#f6cb83}html[data-theme="dark"] .document-guide th,html[data-theme="dark"] .document-guide tbody tr:nth-child(even){background:#243344}html[data-theme="dark"] .document-guide .selected{background:#244661;color:#d4eaff}html[data-theme="dark"] .document-guide .evidence-grid strong,html[data-theme="dark"] .document-guide .metric-pair strong,html[data-theme="dark"] .document-guide .equation,html[data-theme="dark"] .document-guide .tier,html[data-theme="dark"] .document-guide .worked-label{color:#a7d7ff}
@media(max-width:700px){.document-guide .article-toc ol{columns:1}.document-guide .compare,.document-guide .tier-grid,.document-guide .fork.three,.document-guide .evidence-grid,.document-guide .metric-pair.triple{grid-template-columns:1fr}.document-guide .fork.four{grid-template-columns:repeat(2,minmax(0,1fr))}.document-guide .diagram{padding:14px 10px}.document-guide .fork{gap:7px}.document-guide .node{padding:9px 6px;font-size:12px}.document-guide .metric-pair{gap:8px}.document-guide .metric-pair>div{padding:12px}.document-guide .worked{padding:15px}.document-guide .build-order{padding:10px}.document-guide .table-scroll th,.document-guide .table-scroll td{padding:9px 10px}}
</style>
<div class="document-guide" markdown="0">
<nav class="article-toc" aria-label="Table of contents"><h2>In this guide</h2><ol><li><a href="#1-understand-the-failure-before-choosing-a-parser">1. Understand the failure before choosing a parser</a></li><li><a href="#2-understand-the-source-format">2. Understand the source format</a></li><li><a href="#3-design-a-hybrid-extraction-pipeline">3. Design a hybrid extraction pipeline</a></li><li><a href="#4-treat-ingestion-like-a-compiler">4. Treat ingestion like a compiler</a></li><li><a href="#5-design-for-tables-charts-and-diagrams">5. Design for tables, charts, and diagrams</a></li><li><a href="#6-solve-the-oracle-problem-how-do-we-know-the-parser-is-right">6. Solve the oracle problem: how do we know the parser is right?</a></li><li><a href="#7-build-retrieval-on-top-of-accepted-evidence">7. Build retrieval on top of accepted evidence</a></li><li><a href="#8-keep-the-knowledge-base-correct-after-ingestion">8. Keep the knowledge base correct after ingestion</a></li><li><a href="#9-evaluate-the-pipeline-at-the-right-level">9. Evaluate the pipeline at the right level</a></li><li><a href="#10-choose-a-practical-stack-and-deployment-architecture">10. Choose a practical stack and deployment architecture</a></li><li><a href="#11-decide-how-much-architecture-you-actually-need">11. Decide how much architecture you actually need</a></li><li><a href="#12-put-it-all-together-a-manual-arrives-on-monday">12. Put it all together: a manual arrives on Monday</a></li><li><a href="#final-thoughts">Final thoughts</a></li></ol></nav>
<p><em>How to design reliable ingestion systems for complex documents, multimodal information, and production RAG applications.</em></p>
<p>Imagine an AI assistant answering a question about the operating limits of an industrial cooling system. It finds the right document, retrieves the right page, gives a reasonable explanation, and even includes a citation.</p>
<p>There's just one problem: the answer is wrong.</p>
<p>The embedding model did its job. The retriever did its job. Even the LLM interpreted the information it received correctly. Somewhere much earlier, during PDF extraction, a table value was associated with the wrong column.</p>
<p>By the time the LLM saw the information, the damage was already done.</p>
<p>I've spent time building a native-first ingestion engine for complex enterprise documents. The project had two particularly interesting constraints: no OCR and no external document-processing services. That meant spending considerably more time thinking about embedded fonts, glyphs, table geometry, Unicode, and document revisions than about prompts or model selection.</p>
<p>It also changed how I think about building RAG systems.</p>
<div aria-label="Conventional RAG pipeline: document, parser, chunks, embeddings, vector database, LLM" class="pipeline simple" role="img"><span>Document</span><i>→</i><span class="focus">Parser</span><i>→</i><span>Chunks</span><i>→</i><span>Embeddings</span><i>→</i><span>Vector DB</span><i>→</i><span>LLM</span></div>
<p>It's a reasonable architecture for getting started. But that little <em>Parser</em> box hides an enormous amount of engineering. And the arrow between extraction and indexing hides a decision that deserves more attention: <strong>how do we know the extracted information is actually correct?</strong></p>
<p>A question in an engineering community recently brought this back to mind: how would you design a production system for long, complex PDF and Word documents containing nested headings, multi-page tables, charts, diagrams, photographs, captions, and cross-references? Which tools would you run locally, and how would you know they worked?</p>
<p>In this guide, we'll design that system from the ground up. We'll use fictional equipment manuals and engineering reports as running examples, but the principles apply to scientific papers, healthcare records, legal documents, public archives, and enterprise knowledge bases in any language. This is a system design guide, not a walkthrough of a particular library's API.</p>
<h2 id="1-understand-the-failure-before-choosing-a-parser">1. Understand the failure before choosing a parser</h2>
<p>Start with a simple equipment specification:</p>
<div class="compare"><div><h4>Original table</h4><div class="table-scroll" tabindex="0" role="region" aria-label="Scrollable table"><table><thead><tr><th>Configuration</th><th>Max. temperature</th><th>Max. load</th></tr></thead><tbody><tr><td>A</td><td>60 °C</td><td>250 kg</td></tr><tr><td>B</td><td>80 °C</td><td>500 kg</td></tr></tbody></table></div></div><div><h4>Incorrect extraction</h4><div class="table-scroll" tabindex="0" role="region" aria-label="Scrollable table"><table><thead><tr><th>Configuration</th><th>Max. temperature</th><th>Max. load</th></tr></thead><tbody><tr><td>A</td><td class="wrong">80 °C</td><td class="wrong">500 kg</td></tr><tr><td>B</td><td class="wrong">60 °C</td><td class="wrong">250 kg</td></tr></tbody></table></div></div></div>
<p>Every word and number survived. Both tables have the same dimensions. Yet the meaning changed because the relationships between values and their headers changed.</p>
<p>I think of this limitation as the <strong>extraction ceiling</strong>. If two documents that should give different answers are converted into identical representations, a downstream system receiving only those representations cannot reliably tell them apart. More retrieval candidates, a larger context window, or a more expensive LLM won't restore the missing distinction.</p>
<p>There is a way around it: give the system another information path, such as a source page image or richer native structure. The ceiling applies to what the system can actually access.</p>
<p><a href="https://github.com/opendatalab/OHR-Bench">OHRBench — OCR Hinders RAG</a> investigates how recognition and formatting defects propagate into retrieval and generation. A misspelled word might be harmless for topic discovery and disastrous for an exact identifier lookup.</p>
<h3>Build a debugging map</h3>
<p>Before replacing a parser, identify what kind of information has been lost. The following is an investigation guide, not a ranking of failure frequency.</p>
<div class="table-scroll" tabindex="0" role="region" aria-label="Scrollable table"><table>
<thead>
<tr>
<th>Symptom</th>
<th>Investigate first</th>
</tr>
</thead>
<tbody>
<tr>
<td>Numbers without labels</td>
<td>Cell spans, header associations, logical table identity</td>
</tr>
<tr>
<td>Interleaved sentences</td>
<td>Layout regions and reading order</td>
</tr>
<tr>
<td>Missing scanned content</td>
<td>Image quality, OCR settings, existing text layers</td>
</tr>
<tr>
<td>Repeated titles and page numbers</td>
<td>Header/footer classification</td>
</tr>
<tr>
<td>Incorrect decimals or identifiers</td>
<td>Fonts, Unicode, destructive normalization</td>
</tr>
<tr>
<td>Missing captions or exceptions</td>
<td>Structural relationships and context assembly</td>
</tr>
<tr>
<td>Fluent output with absent evidence</td>
<td>Source accounting and acceptance tests</td>
</tr>
<tr>
<td>Correct extraction from an outdated file</td>
<td>Revision identity and publication fencing</td>
</tr>
</tbody>
</table></div>
<p>The goal is not merely to extract text. It is to preserve the information and relationships needed by the application.</p>
<h2 id="2-understand-the-source-format">2. Understand the source format</h2>
<h3>Why a PDF can look right but read wrong</h3>
<p>A PDF may contain drawing instructions, embedded fonts, text fragments, images, vector paths, tagged structure, or an invisible OCR layer. It does not necessarily expose the same logical structure that you see on the page.</p>
<p>A character's rendering path and Unicode extraction path can disagree. The precise mappings depend on the font type; composite fonts can introduce additional character and glyph identifiers.</p>
<div aria-label="An encoded character maps through a font to its rendered glyph and independently through ToUnicode to extracted Unicode" class="diagram" role="img"><div class="node neutral">Encoded character</div><div class="down">↓</div><div class="fork"><div><div class="node">Font encoding / glyph mapping</div><div class="down">↓</div><div class="node good">Rendered glyph: 12.5%</div></div><div><div class="node">ToUnicode mapping</div><div class="down">↓</div><div class="node bad">Extracted: 12[ZWSP]5%</div></div></div><p class="diagram-note">The page can render correctly while its machine-readable text is wrong.</p></div>
<p>In a reported local experiment, the synthetic fixture <strong>F02-0002</strong> deliberately changed the mapping of encoded byte 2E from U+002E (ordinary full stop) to U+200B (zero-width space). The page content stream and visible glyph were unchanged.</p>
<div class="table-scroll" tabindex="0" role="region" aria-label="Scrollable table"><table>
<thead>
<tr>
<th>Processing stage</th>
<th>Result</th>
</tr>
</thead>
<tbody>
<tr>
<td>Displayed value</td>
<td>12.5%</td>
</tr>
<tr>
<td>Clean Unicode mapping</td>
<td>U+0031 U+0032 U+002E U+0035 U+0025</td>
</tr>
<tr>
<td>Broken Unicode mapping</td>
<td>U+0031 U+0032 U+200B U+0035 U+0025</td>
</tr>
<tr>
<td>After explicitly stripping the zero-width space</td>
<td>125%</td>
</tr>
<tr>
<td>Recovered candidate</td>
<td>12.5%</td>
</tr>
</tbody>
</table></div>
<p>Both PyMuPDF and Poppler agreed on the broken Unicode. In this controlled case, comparing the embedded glyph outline against a compatible reference font produced a unique recovery candidate without consulting the expected literal. The reported tests checked that recovery against synthetic ground truth, rejected a mismatched font, and verified that strict numeric parsing refused the anomalous raw input.</p>
<p>This was a simple TrueType subset experiment, not a general recovery algorithm for arbitrary fonts or multi-character glyph runs. The original archive is unavailable for independent reproduction. Its importance is the mechanism: <strong>two parsers can agree because they share the same defective evidence.</strong></p>
<p>For investigations like this, start with the <a href="https://pdfa.org/resource/iso-32000-2/">PDF specification</a>, <a href="https://pymupdf.readthedocs.io/">PyMuPDF</a>, <a href="https://github.com/qpdf/qpdf">qpdf</a>, <a href="https://pdfium.googlesource.com/pdfium/">PDFium</a>, <a href="https://poppler.freedesktop.org/">Poppler</a>, <a href="https://github.com/pdfminer/pdfminer.six">pdfminer.six</a>, <a href="https://fonttools.readthedocs.io/">fontTools</a>, and <a href="https://harfbuzz.github.io/">HarfBuzz</a>. These give you different ways to inspect source objects, rendering, text geometry, and fonts. They are diagnostic tools, not interchangeable correctness oracles.</p>
<h3>Keep normalization separate from transcription</h3>
<p>Even English documents contain mathematical notation, accented names, custom fonts, ligatures, and scientific units. Multilingual documents add bidirectional text, combining marks, contextual shaping, and different reading conventions.</p>
<div class="table-scroll" tabindex="0" role="region" aria-label="Scrollable table"><table>
<thead>
<tr>
<th>Source information</th>
<th>What must survive</th>
</tr>
</thead>
<tbody>
<tr>
<td>12.5 and 12,5</td>
<td>Locale-dependent decimal meaning and original notation</td>
</tr>
<tr>
<td>−5 °C and 5 °C</td>
<td>Sign and magnitude</td>
</tr>
<tr>
<td>µm and mm</td>
<td>Unit and scale</td>
</tr>
<tr>
<td>AB-01 and AB-1</td>
<td>Exact identifier identity</td>
</tr>
<tr>
<td>ﬁ and fi</td>
<td>Intended character sequence</td>
</tr>
<tr>
<td>Mixed RTL/LTR text</td>
<td>Logical order, punctuation, embedded identifiers</td>
</tr>
</tbody>
</table></div>
<p>Design separate raw observations, validated transcription, search-normalized text, display text, and typed numerical values. A search transformation should not silently rewrite the authoritative transcription. Preserve original-language evidence even if you create translations for discovery.</p>
<p>The <a href="https://unicode.org/reports/tr9/">Unicode Bidirectional Algorithm</a> and <a href="https://unicode.org/reports/tr15/">Unicode Normalization specification</a> are useful references, but neither supplies a universal reverse algorithm for broken PDF encodings. Keep uncertain mappings unresolved rather than guessing.</p>
<h3>DOCX: don't reconstruct structure you already have</h3>
<p>A Word document exposes paragraphs, styles, numbering, tables, drawings, chart data, hyperlinks, notes, and revision markup through Office Open XML. Converting everything into PDF first can discard relationships the native file already contains.</p>
<p>For complex DOCX inputs, maintain two coordinated views:</p>
<div aria-label="DOCX native traversal and controlled rendering feed a common document representation" class="diagram" role="img"><div class="node neutral">Authorized DOCX revision</div><div class="down">↓</div><div class="fork"><div><div class="node">Native OOXML traversal</div><p>Logical structure, tables, links, notes, chart data</p></div><div><div class="node">Controlled rendering</div><p>Page geometry, floating objects, visible placement</p></div></div><div class="down">↓</div><div class="node good">Shared document representation</div></div>
<p>Preserve the interleaving of paragraphs and tables, nested tables, styles, and package relationships. Pin the renderer, fonts, locale, and field-update behavior where page citations matter. Choose an explicit policy for tracked changes: approved/current, original, or comparison. Hidden comments and deleted text should not enter the ordinary index simply because the package exposes them.</p>
<p>The richest source is not always authoritative. A published PDF may be the approved revision while an editable Word document contains unapproved changes. Use the <strong>richest authorized source representing the correct revision</strong>.</p>
<p>See the <a href="https://ecma-international.org/publications-and-standards/standards/ecma-376/">OOXML standard</a>, <a href="https://learn.microsoft.com/en-us/office/open-xml/word/structure-of-a-wordprocessingml-document">Microsoft's WordprocessingML guide</a>, and <a href="https://python-docx.readthedocs.io/en/latest/user/tables.html">python-docx's table documentation</a>.</p>
<p><strong>Industry example — Uber Genie.</strong> <a href="https://www.uber.com/us/en/blog/enhanced-agentic-rag/">Uber's policy assistant</a> struggled with complex multi-page tables. Rather than keep changing PDF loaders, the team built a recursive extraction path using the Google Docs API and protected table-bearing chunks from destructive splitting. Across the broader redesign, Uber reported a 27% relative increase in acceptable answers and a 60% relative reduction in incorrect advice. Those gains cannot be attributed to parsing alone. The transferable lesson is to reconsider the source interface before adding another reconstruction model.</p>
<p>Also distinguish a file from a logical document. <a href="https://aws.amazon.com/blogs/machine-learning/how-ricoh-built-a-scalable-intelligent-document-processing-solution-on-aws/">Ricoh's document-processing account</a> describes healthcare packets containing multiple kinds of forms. Classifying sections before extraction helps avoid accurately extracting a field from the wrong form. Apply the same idea to bundled certificates, manuals, and parts catalogs.</p>
<h2 id="3-design-a-hybrid-extraction-pipeline">3. Design a hybrid extraction pipeline</h2>
<p>Should you use a traditional parser, OCR, or a vision-language model? For heterogeneous documents, that's the wrong level at which to make the decision.</p>
<p>A single page may contain reliable digital text, a rasterized table, and an inaccurate invisible text layer. Route according to document, page, or region characteristics rather than assuming a single tool is suitable for the entire corpus.</p>
<div class="table-scroll" tabindex="0" role="region" aria-label="Scrollable table"><table>
<thead>
<tr>
<th>Source characteristics</th>
<th>Candidate processing route</th>
</tr>
</thead>
<tbody>
<tr>
<td>Simple born-digital text</td>
<td>Native text and geometry</td>
</tr>
<tr>
<td>Multi-column layouts</td>
<td>Native extraction plus layout reconstruction</td>
</tr>
<tr>
<td>Scanned pages</td>
<td>Local OCR plus layout analysis, when permitted</td>
</tr>
<tr>
<td>Broken character mappings</td>
<td>Font diagnostics; permitted visual recovery if necessary</td>
</tr>
<tr>
<td>Complex tables</td>
<td>Structured table recognition and relationship reconstruction</td>
</tr>
<tr>
<td>Charts or diagrams</td>
<td>Native data where available; targeted visual interpretation otherwise</td>
</tr>
<tr>
<td>Ambiguous critical content</td>
<td>Independent source inspection, review, or abstention</td>
</tr>
</tbody>
</table></div>
<p>Start with <a href="https://github.com/docling-project/docling">Docling</a> as a structured baseline. Compare <a href="https://github.com/PaddlePaddle/PaddleOCR">PaddleOCR</a>, <a href="https://github.com/tesseract-ocr/tesseract">Tesseract</a>, specialized document models, and general-purpose VLMs on the parts of your corpus that need them. These are candidates, not a claim that one model wins on every document family.</p>
<h3>Give the native fast path an admission gate</h3>
<p>Native extraction is attractive because it avoids unnecessary recognition work. But the mere presence of extractable text doesn't establish that the text layer is reliable. Check source coverage, encoding anomalies, unassigned words, complex regions, and whether images carry meaningful content. If layout geometry is unreliable, start with page-level rather than fine-grained region routing.</p>
<p><strong>Industry example — DevRev.</strong> <a href="https://devrev.ai/blog/pdf-extraction">DevRev's hybrid extraction system</a> combines layout detection, native extraction, and visual recognition. Its reported gate required at least eight extractable characters and rejected pages with more than 50 unassigned words or more than 10% unassigned words. Complex regions and full-page images were additional exclusion signals. An earlier evaluation sent 27% of 101,134 pages through the native route before the full-page-image safeguard was added. These are corpus-specific policy decisions, not universal defaults.</p>
<p>Compare all-native, all-visual, and selective routes on matched pages. Include gate overhead, latency, coverage, and residual defects. Otherwise, a faster system may simply be skipping difficult information.</p>
<h3>Use OCR and vision for evidence, not fluent output</h3>
<p>For OCR, inspect image quality, orientation, skew, script, and existing text layers. Render difficult regions at suitable resolution. Retain words, boxes, original crops, and available recognition signals. Image preprocessing can remove meaningful marks, so keep unmodified evidence. <a href="https://ocrmypdf.readthedocs.io/en/latest/advanced.html">OCRmyPDF's documentation</a> explains why rewriting text layers can also affect structural tags.</p>
<p>VLMs are useful where visual interpretation genuinely adds information. But a valid JSON response does not establish that a model read the page correctly. Distinguish extraction from verification. A VLM proposal for a table cell, a chart value, or a diagram edge is a candidate until the relevant evidence supports it.</p>
<p>Test exact identifiers, small labels, degraded scans, rotated content, mixed scripts, and ambiguous checkboxes separately. An unchecked mark, a missing checkbox, and an unreadable mark should not collapse into the same empty field.</p>
<h3>Recover the smallest sufficient region</h3>
<p>Initial routing and recovery solve different problems. A timeout may justify retrying the same method. A broken font mapping or wrong header association probably requires a different evidence path.</p>
<div aria-label="Failed validation routes transient errors to retry, semantic errors to alternate evidence, and exhausted budgets to review" class="diagram" role="img"><div class="node neutral">Failed validation</div><div class="down">↓</div><div class="fork three"><div><div class="node">Transient error</div><p>Bounded retry</p></div><div><div class="node">Semantic error</div><p>Different evidence path → revalidate</p></div><div><div class="node bad">Unsupported or exhausted</div><p>Review or abstain</p></div></div></div>
<p>If one table cell is disputed, recover the cell and the header or neighboring page required to interpret it, rather than automatically reprocessing a hundred-page document. For long files, process bounded batches and reconcile their structure at document level.</p>
<p>A hypothetical cost example makes the trade-off concrete: 10,000 pages at $0.02 per page cost $200. A $0.001 native pass followed by escalation of 20% of pages costs $50 before verification, retries, storage, and review. That is a 75% direct processing reduction only if acceptance quality is comparable.</p>
<p>Set a maximum number of semantic recovery attempts, a deadline, compute budget, and review capacity. Another model response that changes the answer without adding evidence is not progress. If a method is prohibited, as in my no-OCR project, the system must explicitly report unsupported or unresolved information rather than quietly inventing it.</p>
<h2 id="4-treat-ingestion-like-a-compiler">4. Treat ingestion like a compiler</h2>
<p>The mental model I find most useful comes from compilers. They transform source material through intermediate representations, passes, and validation before generating target-specific outputs.</p>
<p>Document ingestion can follow the same pattern, with one important difference: the intended structure of a document is not always unambiguous. Sometimes we need competing interpretations and an explicit acceptance decision.</p>
<div aria-label="Source diagnostics, extraction, candidate DocumentIR, validation, accepted DocumentIR, projections and publication" class="diagram architecture" role="img"><div class="node neutral">Authorized source revision</div><div class="down">↓</div><div class="node">Source diagnostics &amp; routing</div><div class="down">↓</div><div class="fork"><div class="node">Native extraction</div><div class="node">Layout / OCR / vision when permitted</div></div><div class="down">↓</div><div class="node">Candidate DocumentIR</div><div class="down">↓</div><div class="node gate">Evidence checks &amp; acceptance decision</div><div class="fork"><div><p class="branch-label">Unresolved</p><div class="node bad">Localized recovery / review / quarantine</div><p>Revalidate affected dependencies</p></div><div><p class="branch-label">Accepted</p><div class="node good">Accepted DocumentIR</div><div class="down">↓</div><div class="node">Text, typed facts, visual projections</div><div class="down">↓</div><div class="node gate">Stage, verify &amp; publish</div><div class="down">↓</div><div class="node good">RAG / search / agents</div></div></div></div>
<p>The two critical boundaries are <strong>semantic acceptance</strong> and <strong>publication</strong>. Passing the first doesn't imply that the second has happened.</p>
<h3>Introduce a document intermediate representation</h3>
<p>I'll call the canonical representation DocumentIR. Its purpose is to preserve recovered information independently of any particular retrieval strategy. Start from an existing document model such as <a href="https://docling-project.github.io/docling/concepts/docling_document/">DoclingDocument</a> and add an application-owned evidence and lifecycle envelope. PAGE XML, ALTO, TEI, JATS, and <a href="https://www.w3.org/TR/prov-dm/">W3C PROV</a> provide other useful design ideas.</p>
<div class="table-scroll" tabindex="0" role="region" aria-label="Scrollable table"><table>
<thead>
<tr>
<th>Component</th>
<th>What to preserve</th>
</tr>
</thead>
<tbody>
<tr>
<td>Identity</td>
<td>Source, tenant, revision, content fingerprint</td>
</tr>
<tr>
<td>Elements</td>
<td>Headings, paragraphs, cells, figures, notes</td>
</tr>
<tr>
<td>Observations</td>
<td>Raw parser outputs and alternative candidates</td>
</tr>
<tr>
<td>Geometry</td>
<td>Page, bounding box, units, rotation, rendition</td>
</tr>
<tr>
<td>Accepted transcription</td>
<td>Validated text and typed values</td>
</tr>
<tr>
<td>Relationships</td>
<td>Hierarchy, captions, headers, references, continuations</td>
</tr>
<tr>
<td>Provenance</td>
<td>Source locations, artifact digests, processing lineage</td>
</tr>
<tr>
<td>Validation</td>
<td>Findings, evidence channels, policy version, acceptance scope</td>
</tr>
</tbody>
</table></div>
<p>Imagine a cell whose native extraction is 12[ZWSP]5%, but whose accepted transcription is 12.5%. Store both. Record the row header, column header, unit, source region, and how the correction was established. Correcting a candidate should not erase the original faulty observation.</p>
<p><strong>Markdown is an output format, not the canonical database.</strong> Generate Markdown for inspection and LLM context, structured records for computation, and source references for verification from the same accepted representation.</p>
<p>Don't implement a universal schema on day one. A small corpus may need only source IDs, headings, paragraphs, table cells, and review status. Add typed relationships and richer lineage when they solve real failure modes. Maintain stable element IDs within a revision; cross-revision matching is a separate task.</p>
<h3>Preserve relationships and reading order</h3>
<p>A document tree captures what belongs inside what, but documents also refer to elements elsewhere. A paragraph may reference a table; a note may qualify a row; a caption may belong to a figure on the next page.</p>
<p>For a two-column paper, detect regions before reconstructing reading order. Coordinate sorting can interleave unrelated sentences. Preserve original boxes and direction metadata, and evaluate reading order through annotated precedence relationships. Don't force a single order on independent sidebars if the source leaves it ambiguous. See <a href="https://pymupdf.readthedocs.io/en/latest/app1.html">PyMuPDF's extraction guide</a>.</p>
<p>Repeated headers and footers should be classified, not indiscriminately deleted. A bottom-margin note may qualify an operating limit. Likewise, highlighting, strikethrough, indentation, and superscripts can carry meaning. Preserve the observed formatting and use document-specific evidence before assigning semantic roles. Not indexing an element is different from throwing it away.</p>
<h2 id="5-design-for-tables-charts-and-diagrams">5. Design for tables, charts, and diagrams</h2>
<p>These objects deserve their own representations. Flattening them into prose is often the point at which meaningful information disappears.</p>
<h3>Tables: reconstruct facts, not grids alone</h3>
<p>Consider a two-level table header:</p>
<div class="table-scroll" tabindex="0" role="region" aria-label="Scrollable table"><table class="multi"><thead><tr><th rowspan="2">Metric</th><th colspan="2">2025</th><th colspan="2">2026</th></tr><tr><th>Q1</th><th>Q2</th><th>Q1</th><th>Q2</th></tr></thead><tbody><tr><td>Throughput</td><td>10</td><td>12</td><td>14</td><td class="selected">15</td></tr><tr><td>Downtime</td><td>2</td><td>3</td><td>4</td><td>5</td></tr></tbody></table></div>
<p>The highlighted value 15 is meaningful only with its metric (Throughput), period (2026 / Q2), and inherited unit. The table detector may locate the correct rectangle and the recognizer may reconstruct the grid while the pipeline still assigns the value to the wrong header.</p>
<p>Evaluate table detection, cell structure, transcription, header binding, and operational query correctness separately. <a href="https://arxiv.org/abs/2110.00061">PubTables-1M</a>, <a href="https://arxiv.org/abs/2203.01017">TableFormer</a>, and <a href="https://arxiv.org/abs/2203.12555">GriTS</a> are starting points. <a href="https://www.llamaindex.ai/blog/evaluation-how-good-is-a-parse">LlamaIndex's evaluation discussion</a> illustrates why even high structural scores can hide a shifted header.</p>
<p><strong>Industry example — Snowflake.</strong> In its <a href="https://www.snowflake.com/en/blog/engineering/enterprise-scale-document-ai/">enterprise document AI evaluation</a>, the team annotated 50 financial documents. Its layout-mode system matched table dimensions in over 70% of cases but exactly reconstructed nearly 40% of evaluated tables under its equivalence policy. The distinction matters more than the scores: a correct grid is not necessarily a correct table.</p>
<h3>Multi-page and irregular tables</h3>
<p>A table may start on page 18, continue on page 19, and have a footnote on page 20. Parsing each page independently loses context. Merging all fragments into a single artifact can lose their physical source coordinates.</p>
<p>Preserve the physical fragments and build a separate logical view:</p>
<ol>
<li>Extract each fragment with cell geometry, spans, and text.</li>
<li>Propose continuations using adjacency, column geometry, header paths, captions, units, and surrounding context.</li>
<li>Reconcile repeated headers and interrupted rows without overwriting original fragments.</li>
<li>Check row identity, qualifiers, units, and header binding. Leave uncertain links unresolved.</li>
<li>Generate contextualized rows, full logical tables, typed records, and source crops from accepted relationships.</li>
</ol>
<p>Repeated headers are evidence, not proof: adjacent independent tables can share a template. Merged cells are not simply empty cells to fill, and nested tables may have a different schema. Use structured data or HTML when Markdown cannot represent a grid faithfully. <a href="https://aws.amazon.com/blogs/machine-learning/postprocessing-with-amazon-textract-multi-page-table-handling/">AWS's multi-page table handling reference</a> makes the useful distinction between linking and merging physical fragments.</p>
<p>For a small number of particularly important tables, a source-located correction workflow may be a better investment than autonomous recovery. <a href="https://tabula.technology/">Tabula</a> illustrates how region selection and export can make difficult text-based PDF tables reviewable.</p>
<h3>Charts: distinguish exact values from estimates</h3>
<p>For editable charts, inspect native series, categories, axis definitions, chart caches, and embedded workbooks before asking a visual model to estimate points from pixels. The displayed chart and the underlying workbook can disagree; establish the authoritative scope before accepting values.</p>
<p>For raster charts, preserve the original crop and identify the axis scale, legend, units, and marks. Fit the pixel-to-value mapping using axis ticks, check remaining ticks, and compare geometry-derived values with the VLM candidate. Account for logarithmic scales, secondary axes, and stacked bars. Use predeclared tolerances based on resolution and source precision.</p>
<div class="table-scroll" tabindex="0" role="region" aria-label="Scrollable table"><table>
<thead>
<tr>
<th>Evidence type</th>
<th>Numerical acceptance</th>
</tr>
</thead>
<tbody>
<tr>
<td>Authoritative native data</td>
<td>Exact after scope and series checks</td>
</tr>
<tr>
<td>Independently verified printed label</td>
<td>Exact transcription</td>
</tr>
<tr>
<td>Reconstructed scale and geometry</td>
<td>Approximate with justified uncertainty</td>
</tr>
<tr>
<td>Missing scale or ambiguous series</td>
<td>Qualitative evidence or review only</td>
</tr>
</tbody>
</table></div>
<p><a href="https://arxiv.org/abs/2212.10505">DePlot</a> is a useful research example of chart-to-table conversion. Generated tabular data should remain a candidate, not an automatically verified numerical dataset.</p>
<h3>Diagrams and photographs</h3>
<p>For diagrams, preserve nodes, directed edges, and branch labels. A diagram with all the right boxes and one reversed arrow can prescribe a completely different procedure.</p>
<div aria-label="Validate input, then if valid publish, otherwise review" class="diagram" role="img"><div class="node neutral">Validate input</div><div class="down">↓</div><div class="node gate">Valid?</div><div class="fork"><div><p class="branch-label">Yes</p><div class="node good">Publish</div></div><div><p class="branch-label">No</p><div class="node bad">Review</div></div></div></div>
<p>A VLM can propose this graph; native connectors, visible geometry, and independent source review can verify the directed edges. Evaluate node and edge recognition independently. <a href="https://arxiv.org/abs/2406.19237">FlowVQA</a> and <a href="https://arxiv.org/abs/2203.10244">ChartQA</a> offer downstream evaluation directions.</p>
<p>For photographs and technical illustrations, retain original assets, page/region locations, author captions, panel labels, and textual references. Generated descriptions may help discovery, but should never overwrite original captions. If visual questions are rare, retrieving original crops on demand may be enough; precomputing a graph for every figure is unnecessary.</p>
<h2 id="6-solve-the-oracle-problem-how-do-we-know-the-parser-is-right">6. Solve the oracle problem: how do we know the parser is right?</h2>
<p>This is the part of document ingestion I find most interesting as a software engineer. For a conventional unit test, I can often specify the expected output. For a hundred-page PDF, where do I obtain the correct result for every character, table cell, and relationship?</p>
<p>This is an instance of the <a href="https://ieeexplore.ieee.org/document/6963470">Oracle Problem in Software Testing</a>. A complete, reliable oracle for arbitrary documents is often expensive or unavailable.</p>
<p>Asking another LLM to validate the extracted text can help, but remember the font-mapping example. If both extractors consume the same broken mapping, agreement doesn't reveal the defect. Likewise, verifying an extraction against an OCR transcript doesn't establish that the transcript itself matches the visible source.</p>
<p>Build a validation strategy around evidence channels that expose different failure mechanisms:</p>
<div class="table-scroll" tabindex="0" role="region" aria-label="Scrollable table"><table>
<thead>
<tr>
<th>Validation method</th>
<th>What it establishes or reveals</th>
</tr>
</thead>
<tbody>
<tr>
<td>Native source inspection</td>
<td>Encoded values, glyph mappings, native relationships</td>
</tr>
<tr>
<td>Rendered-region comparison</td>
<td>Support from the visible source</td>
</tr>
<tr>
<td>Structural validation</td>
<td>Internal consistency of grids and hierarchies</td>
</tr>
<tr>
<td>Domain constraints</td>
<td>Plausibility of types, units, signs, totals</td>
</tr>
<tr>
<td>Differential extraction</td>
<td>Disagreements between methods</td>
</tr>
<tr>
<td>Metamorphic tests</td>
<td>Preservation of meaning under justified transformations</td>
</tr>
<tr>
<td>Independent human review</td>
<td>Source-grounded resolution of ambiguous cases</td>
</tr>
</tbody>
</table></div>
<p>Every method has blind spots. Totals can balance when values are swapped. A correct page citation does not prove a number belongs to the right entity.</p>
<p><strong>Industry example — Nyle.</strong> <a href="https://note.com/nyle_engineer/n/nfcf320570785?hl=en">Nyle's financial OCR report</a> describes a contract identifier misread as another valid database identifier. The lookup could succeed and the amount reconcile while the payment was assigned to the wrong contract. The team required source comparison of every row before confirmation at launch. Schema validity, database existence, arithmetic consistency, and source-row identity are four distinct checks.</p>
<h3>Separate scores from acceptance requirements</h3>
<p>Imagine a document with 99.9% character accuracy, 99% layout accuracy, and one incorrect equipment operating limit. Is it a successful extraction? It might be sufficient for topic discovery, but not for a decision depending on that limit.</p>
<p>Define which errors are advisory, which require recovery or review, and which prevent publication entirely. An unresolved amount, missing exception, unsupported critical relationship, wrong revision, or access violation may be more consequential than thousands of harmless whitespace differences.</p>
<p><a href="https://octus.com/resources/blog/inside-the-document-extraction-pipeline-behind-credit-ai/">Octus's CreditAI engineering report</a> describes geometry-preserving extraction, restartable document jobs, and a severity taxonomy for discrepancies. Borrow the distinction between harmless and consequential errors, while independently checking cases where a judge and parser can share blind spots. Persist expensive recognition artifacts so indexing failures don't force another extraction.</p>
<h3>Calibrate acceptance, not just model confidence</h3>
<p><a href="https://engineering.atspotify.com/2024/12/building-confidence-a-case-study-in-how-to-create-confidence-scores-for-genai-applications">Spotify's invoice-parsing experiments</a> found weighted model agreement useful in their evaluated workload, followed by calibration. Similarity scores can hide an important 0-versus-O identity error. Match exact identifiers under an explicit normalization policy, compare typed decimals with units, and use semantic equivalence only where appropriate.</p>
<p>Track automatic acceptance coverage and residual defect rate together. A stricter validator is not necessarily a more knowledgeable one: if it cannot detect a systematic header-association error, tightening its confidence cutoff may reject good results without distinguishing the bad ones. Improve the evidence, not just the threshold.</p>
<p>Even with 100 independent accepted cases and zero observed errors, a one-sided 95% binomial upper bound is about 2.95%. Small pilots are useful for discovering defects, but insufficient to establish extremely low critical-field error rates. Clustered errors and unfamiliar document families make estimation harder. Use source-disjoint evaluation and keep critical classes in review when the evidence cannot justify automatic acceptance.</p>
<p>Finally, distinguish <strong>source fidelity</strong> from truth and current applicability. An extraction may faithfully reproduce an obsolete or incorrect statement. Parsing alone cannot authorize a transaction or establish that a claim is currently valid.</p>
<h2 id="7-build-retrieval-on-top-of-accepted-evidence">7. Build retrieval on top of accepted evidence</h2>
<p>Notice how far we've come before discussing embeddings. Once the source representation is accepted, we can experiment with retrieval strategies without rerunning OCR or reconstructing tables again.</p>
<h3>Chunk according to information boundaries</h3>
<p>Start with hierarchy-aware chunks and keep a fixed-token baseline for comparison. A paragraph inherits its heading path. A table row inherits its column headers and units. A figure inherits its caption and relevant references. A warning may require an exception on a different page.</p>
<p><a href="https://docling-project.github.io/docling/concepts/chunking/">Docling's HybridChunker</a> offers a structure-aware, tokenizer-aware baseline. As an initial experiment, try 400–700 embedding-model tokens for ordinary prose and a bounded parent expansion of 1,200–2,000 tokens per evidence group. These are starting parameters, not universal targets.</p>
<p>Avoid splitting small tables, formulas, or figure-caption pairs at arbitrary token boundaries. For large tables, pack whole rows with verified headers and units; if a row is too large, split meaningful column groups while retaining row identity. Count the actual serialized tokens, including prefixes and inherited context, using the embedding tokenizer. If required information would be truncated, resplit or reject the projection rather than silently losing it.</p>
<p>Each retrieval record should retain its source element IDs, revision, heading path, parent, and relevant relationships. Keep large parents separately for bounded expansion rather than duplicating an entire chapter in every chunk. Version the embedding model, tokenizer, dimension, input limit, task prefix, and projection configuration.</p>
<p><strong>Industry example — Enterprise RAG Challenge.</strong> <a href="https://abdullin.com/ilya/how-to-build-best-rag/">Ilya Rice's engineering account</a> describes comparing roughly two dozen PDF parsers and using relatively small chunks linked to source pages. An additional LLM-generated serialization of HTML tables slightly hurt effectiveness, so it was disabled in the reported winning configuration. The lesson: preserving richer canonical evidence and indexing additional representations are separate decisions. Evaluate each projection instead of assuming more vectors will improve answers.</p>
<h3>Give the retriever several ways to find information</h3>
<div aria-label="Query branches to sparse, dense, visual, and typed retrieval, then fusion, evidence expansion and generation" class="diagram" role="img"><div class="node neutral">User question</div><div class="down">↓</div><div class="fork four"><div class="node">Sparse / exact search</div><div class="node">Dense text search</div><div class="node">Visual retrieval</div><div class="node">Typed facts</div></div><div class="down">↓</div><div class="node">Fuse &amp; rerank candidates</div><div class="down">↓</div><div class="node">Expand parents, notes &amp; related elements</div><div class="down">↓</div><div class="node gate">Authorized, sufficient evidence</div><div class="down">↓</div><div class="node good">Generate or compute answer</div></div>
<div class="table-scroll" tabindex="0" role="region" aria-label="Scrollable table"><table>
<thead>
<tr>
<th>Retrieval path</th>
<th>Use it for</th>
</tr>
</thead>
<tbody>
<tr>
<td>Dense text embeddings</td>
<td>Semantic discovery and paraphrased questions</td>
</tr>
<tr>
<td>Sparse or exact search</td>
<td>Identifiers, technical terms, exact literals</td>
</tr>
<tr>
<td>Parent and relationship expansion</td>
<td>Conditions, headings, exceptions, full tables</td>
</tr>
<tr>
<td>Visual page retrieval</td>
<td>Layout-dependent questions and figure discovery</td>
</tr>
<tr>
<td>Typed table/chart records</td>
<td>Filtering, comparisons, aggregation, arithmetic</td>
</tr>
</tbody>
</table></div>
<p>A practical text baseline is <a href="https://huggingface.co/BAAI/bge-m3">BGE-M3</a> with dense and sparse retrieval and <a href="https://qdrant.tech/documentation/hybrid-queries/">Qdrant's hybrid query API</a>. Reciprocal Rank Fusion is a reasonable starting experiment; do not directly average unrelated sparse, dense, and visual scores. For visual retrieval, <a href="https://arxiv.org/abs/2407.01449">ColPali</a>, <a href="https://arxiv.org/abs/2410.10594">VisRAG</a>, and <a href="https://arxiv.org/abs/2411.04952">M3DocRAG</a> are useful research directions.</p>
<p>Visual late-interaction systems such as ColPali represent pages with multiple patch-level vectors and match query representations against the most relevant patches. This differs from a single-vector page embedding and has additional storage and computation costs. Add visual retrieval when actual question types justify it.</p>
<h3>Retrieve the condition as well as the value</h3>
<p>Suppose our fictional equipment manual contains three pieces of information:</p>
<div class="evidence-grid"><div><small>Table · operating limits</small><strong>80 °C</strong><p>Configuration B, continuous operation</p></div><div><small>Note · altitude condition</small><strong>−10 °C</strong><p>Derating above the specified altitude</p></div><div><small>Flowchart · exceeded limit</small><strong>Inspection</strong><p>Verified branch for exceeded operating limit</p></div></div>
<p>If the retriever finds the table but misses the note, it can return a wrong answer even when extraction was perfect. I call the complete set of necessary related evidence the <strong>context closure</strong>. You don't need to duplicate all of it in every vector record, but you need to retrieve it before answering a question that depends on it.</p>
<p>Once the altitude condition is established, 80 − 10 = 70 °C is a deterministic calculation. Let application code compute from validated records, and let the LLM explain the result with source references. If the note or flowchart branch is unresolved, disclose the missing evidence rather than inventing the answer.</p>
<p>This is the difference between retrieving relevant text and retrieving sufficient evidence.</p>
<h2 id="8-keep-the-knowledge-base-correct-after-ingestion">8. Keep the knowledge base correct after ingestion</h2>
<p>A perfectly parsed document can still produce wrong answers when the knowledge base serves outdated or unauthorized information.</p>
<p>Imagine two workers processing different revisions:</p>
<div class="timeline"><div><b>1</b><span>Worker A starts revision 10.</span></div><div><b>2</b><span>Worker B starts revision 11.</span></div><div><b>3</b><span>Worker B completes and publishes revision 11.</span></div><div class="failure"><b>4</b><span>Worker A finishes later and overwrites it with revision 10.</span></div></div>
<p>All processing jobs succeeded. The knowledge base is now stale. Once ingestion is asynchronous and documents can change, you are building a distributed data system.</p>
<p>Give source revisions, processing runs, reconstruction configurations, projection configurations, and published generations distinct identities. A source hash alone is insufficient: identical files may have different permissions, and a new parser can produce different artifacts from the same bytes.</p>
<div class="table-scroll" tabindex="0" role="region" aria-label="Scrollable table"><table>
<thead>
<tr>
<th>Change</th>
<th>Normally rebuild</th>
</tr>
</thead>
<tbody>
<tr>
<td>Source content</td>
<td>Affected reconstruction and dependent artifacts</td>
</tr>
<tr>
<td>Parser or normalization</td>
<td>Affected DocumentIR and downstream projections</td>
</tr>
<tr>
<td>Chunking policy</td>
<td>Chunks and associated indexes</td>
</tr>
<tr>
<td>Embedding model</td>
<td>Relevant vector projections</td>
</tr>
<tr>
<td>Permissions</td>
<td>Access eligibility and authorization state</td>
</tr>
<tr>
<td>Deletion</td>
<td>Revoke visibility, then clean up artifacts</td>
</tr>
</tbody>
</table></div>
<p>A failed vector upsert should not force another expensive recognition job. Make stages restartable, store artifacts durably, and make external writes idempotent. <a href="https://temporal.io/blog/how-stackai-used-temporal-cut-indexing-failures-from-20-percent-to-below-1-percent">StackAI's Temporal migration</a> describes per-file fan-out and cached parsing results; its reported indexing reliability gains do not establish better extraction accuracy. A transactional PostgreSQL-backed job queue may be enough for a small deployment.</p>
<h3>Publish a complete generation</h3>
<div aria-label="A new revision is extracted and validated, projections are staged and verified, revision and authorization are checked, then generation is activated" class="diagram" role="img"><div class="node neutral">Acquire revision N+1</div><div class="down">↓</div><div class="node">Extract &amp; validate privately</div><div class="down">↓</div><div class="node">Stage &amp; verify retrieval projections</div><div class="down">↓</div><div class="node gate">Check revision fence &amp; authorization</div><div class="down">↓</div><div class="node good">Activate N+1</div><div class="down">↓</div><div class="node">Reconcile &amp; retire N</div><p class="diagram-note">Keep the previous eligible generation visible until activation, except when revocation requires immediate removal.</p></div>
<p>Activation should verify that the candidate is still eligible and the expected active generation hasn't changed. Use a compare-and-swap or transactional metadata pointer where appropriate. Readers should pin a consistent generation across retrieval and parent expansion.</p>
<p>Keep lifecycle states precise:</p>
<div class="table-scroll" tabindex="0" role="region" aria-label="Scrollable table"><table>
<thead>
<tr>
<th>State</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td>Extracted</td>
<td>A candidate artifact exists</td>
</tr>
<tr>
<td>Validated</td>
<td>Checks ran; they may have failed</td>
</tr>
<tr>
<td>Accepted</td>
<td>Defined policy permits use</td>
</tr>
<tr>
<td>Staged</td>
<td>Projections are prepared but not visible</td>
</tr>
<tr>
<td>Published</td>
<td>Visibility protocol has committed</td>
</tr>
<tr>
<td>Review / rejected</td>
<td>Required evidence or policy was not satisfied</td>
</tr>
</tbody>
</table></div>
<p><a href="https://qdrant.tech/documentation/manage-data/collections/">Qdrant's collection alias operations</a> can switch collections atomically, but an alias is not a distributed transaction across the vector index, relational database, artifact store, and authorization service. Define an application-level visibility and reconciliation protocol.</p>
<p>Record publication receipts with the source revision, accepted-artifact digest, parser and projection fingerprints, expected and observed records, authorization policy version, and active generation. Normalize geometry under an explicit precision contract if storage round-trips introduce insignificant differences, while retaining exact decimals for critical values and raw coordinates separately. <a href="https://www.rfc-editor.org/rfc/rfc8785">RFC 8785</a> provides a JSON canonicalization mechanism after schema-level normalization.</p>
<p>Test stale workers, duplicate delivery, partial writes, interrupted activation, deletion, and revocation. A failed stage must not make a partial generation visible, and an old worker must never resurrect deleted knowledge.</p>
<h3>Current documents can still contradict each other</h3>
<div class="table-scroll" tabindex="0" role="region" aria-label="Scrollable table"><table>
<thead>
<tr>
<th>Bulletin</th>
<th style="text-align:right">Maximum operating temperature</th>
<th>Effective scope</th>
</tr>
</thead>
<tbody>
<tr>
<td>A</td>
<td style="text-align:right">80 °C</td>
<td>January–June</td>
</tr>
<tr>
<td>B</td>
<td style="text-align:right">75 °C</td>
<td>From July; supersedes A</td>
</tr>
<tr>
<td>C</td>
<td style="text-align:right">70 °C</td>
<td>From July; no precedence established</td>
</tr>
</tbody>
</table></div>
<p>An April question can use A. An August question encounters a conflict between B and C that the system may not be able to resolve. The most recently uploaded file or highest-scoring vector does not establish authority.</p>
<p>For policy-heavy systems, preserve claim scope, effective intervals, issuing authority, and explicit supersession, amendment, exception, and conflict relationships. A relational database is enough to start; a graph database isn't mandatory. Have trusted rules or authorized reviewers resolve precedence, and expose unresolved contradictions.</p>
<p>Permissions deserve separate handling. Revoke newly unauthorized access independently of index cleanup, including cached chunks, images, typed records, and parent expansions. Treat documents as untrusted input: isolate conversion workers, bound archive expansion and rendering resources, disable external XML entities and unapproved network requests, and never let document contents grant agents tool permissions. See the <a href="https://cheatsheetseries.owasp.org/cheatsheets/RAG_Security_Cheat_Sheet.html">OWASP RAG Security Cheat Sheet</a>.</p>
<h2 id="9-evaluate-the-pipeline-at-the-right-level">9. Evaluate the pipeline at the right level</h2>
<p>Imagine a document containing 100,000 characters, including 200 critical numeric literals. Five substitutions each damage a different critical literal.</p>
<div class="metric-pair"><div><small>Character accuracy</small><strong>99.995%</strong><span>5 incorrect characters</span></div><div><small>Critical-literal accuracy</small><strong>97.5%</strong><span>5 incorrect critical values</span></div></div>
<p>Both metrics are correct. One is considerably less reassuring than the other. Under a simplified independent-error assumption, 99.9% accuracy on each of 1,000 critical elements would yield only about a 36.8% chance that all 1,000 are correct. Real errors are correlated, so that is not a production estimate; it illustrates why element accuracy and document correctness are different quantities.</p>
<h3>Measure coverage, risk, and correctness together</h3>
<div class="table-scroll" tabindex="0" role="region" aria-label="Scrollable table"><table>
<thead>
<tr>
<th>Metric</th>
<th>What to measure</th>
</tr>
</thead>
<tbody>
<tr>
<td>Source accounting</td>
<td>Required regions with an explicit disposition</td>
</tr>
<tr>
<td>Extraction coverage</td>
<td>Correctly represented required elements / all required elements</td>
</tr>
<tr>
<td>Critical-literal exact match</td>
<td>Correct amounts, signs, units, dates, and identifiers</td>
</tr>
<tr>
<td>Relationship accuracy</td>
<td>Correct header, note, caption, and entity associations</td>
</tr>
<tr>
<td>Silent omission rate</td>
<td>Required information missing without warning</td>
</tr>
<tr>
<td>Unsupported addition rate</td>
<td>Unsupported extracted elements / all extracted elements in scope</td>
</tr>
<tr>
<td>False acceptance rate</td>
<td>Defective candidates accepted / defective candidates assessed</td>
</tr>
<tr>
<td>False rejection rate</td>
<td>Correct candidates rejected / correct candidates assessed</td>
</tr>
<tr>
<td>Residual defect rate</td>
<td>Defective accepted candidates / accepted candidates</td>
</tr>
<tr>
<td>Recovery effectiveness</td>
<td>Independently verified resolutions / attempted recoveries</td>
</tr>
<tr>
<td>Correct automatic coverage</td>
<td>Correct automatic completions / eligible incoming documents</td>
</tr>
<tr>
<td>Complete-evidence recall</td>
<td>Questions with sufficient evidence in the assembled context</td>
</tr>
<tr>
<td>Cost per correct acceptance</td>
<td>Processing, recovery, and review cost per correct accepted result</td>
</tr>
<tr>
<td>Publication and revocation lag</td>
<td>Delay before source and access changes are safely reflected</td>
</tr>
</tbody>
</table></div>
<p>Suppose 1,000 documents arrive and 800 are accepted automatically. Independent review establishes that 767 of those are correct and 33 defective. The remaining 200 require another disposition.</p>
<div class="metric-pair triple"><div><small>Straight-through coverage</small><strong>80%</strong><span>800 / 1,000</span></div><div><small>Correct automatic coverage</small><strong>76.7%</strong><span>767 / 1,000</span></div><div><small>Residual defect rate</small><strong>4.125%</strong><span>33 / 800</span></div></div>
<p>A weak validator can improve automation coverage while making accepted output less reliable. Review accepted results independently, including those that raised no alarms. An explicitly rejected page is accounted for, but isn't necessarily correctly extracted.</p>
<h3>Build two evaluation corpora</h3>
<p>Use a representative sample of real incoming documents to estimate operating quality and a separate challenge corpus to expose difficult failure mechanisms. Include born-digital PDFs, scanned pages, mixed scripts, long tables, formulas, charts, diagrams, unusual layouts, and revisions. Use native authoring sources as reference evidence where trustworthy, compare with the visible source, and retain annotation disagreements and adjudication. Split by source family or template, not random chunks. Freeze the final evaluation set separately from tuning data.</p>
<div class="table-scroll" tabindex="0" role="region" aria-label="Scrollable table"><table>
<thead>
<tr>
<th>Stage</th>
<th>Evaluation criteria</th>
</tr>
</thead>
<tbody>
<tr>
<td>Text</td>
<td>CER/WER and exact critical literals</td>
</tr>
<tr>
<td>Layout</td>
<td>Region detection F1 / IoU, reading-order precedence, heading paths</td>
</tr>
<tr>
<td>Tables</td>
<td>TEDS, GriTS, exact cell text, header binding, continuation-edge accuracy</td>
</tr>
<tr>
<td>Charts</td>
<td>Series and axis binding, exact labels, tolerance-aware numeric error</td>
</tr>
<tr>
<td>Diagrams</td>
<td>Node/edge F1, directed edges, captions and region grounding</td>
</tr>
<tr>
<td>Chunking</td>
<td>Required element retention, truncation, duplication</td>
</tr>
<tr>
<td>Retrieval</td>
<td>Recall@k, MRR, nDCG, complete-evidence recall after assembly</td>
</tr>
<tr>
<td>Answering</td>
<td>Exact or tolerance-aware correctness, supported claims, citations, abstention</td>
</tr>
<tr>
<td>Production</td>
<td>Tail latency, throughput, memory, review cost, residual defects, consistency</td>
</tr>
</tbody>
</table></div>
<p>For complete-evidence recall, a question requiring three supporting elements is not a success if only two survive context assembly. Define alternative valid evidence sets where appropriate and inspect the actual final context, not just first-stage retrieval results.</p>
<h3>Turn failures into regression tests</h3>
<p>Start with independently reviewed questions and the actual pipeline. Replace only extraction with verified data. In separate experiments, replace table reconstruction, retrieval, or the final evidence context. If generation still fails with verified complete evidence, investigate reasoning or instructions rather than the parser. Interventions can interact, so their effects are not additive percentages of blame.</p>
<p>Then deliberately corrupt known-good documents: swap table headers, remove a row, change a decimal separator, drop a unit, detach a footnote, or break a continuation link. Check whether validation detects the defect, whether recovery resolves it, and whether retrieval and generation abstain when evidence is missing.</p>
<p>Metamorphic testing helps when a complete expected output is expensive. Lossless PDF stream recompression should preserve required semantics; changing embedding configuration should preserve the accepted source transcription; replaying the same ingestion job should not duplicate publication. Define explicit preconditions and permitted differences for each transformation. See this <a href="https://eprints.whiterose.ac.uk/id/eprint/110335/">survey on metamorphic testing</a>.</p>
<p><a href="https://allenai.org/blog/olmocr-2">Ai2's olmOCR 2 project</a> applies a related idea to model training, using pass/fail extraction tests as rewards. Start much smaller: preserve one failing page, create a narrow assertion that exposes the failure, add positive and negative variants, and run it against every parser upgrade. A passing test establishes the tested property, not complete fidelity.</p>
<h3>Use public benchmarks without outsourcing acceptance</h3>
<div class="table-scroll" tabindex="0" role="region" aria-label="Scrollable table"><table>
<thead>
<tr>
<th>Benchmark</th>
<th>Useful focus</th>
</tr>
</thead>
<tbody>
<tr>
<td><a href="https://github.com/opendatalab/OmniDocBench">OmniDocBench</a></td>
<td>Broad document parsing</td>
</tr>
<tr>
<td><a href="https://github.com/opendatalab/OHR-Bench">OHRBench</a></td>
<td>Downstream effects of OCR defects</td>
</tr>
<tr>
<td><a href="https://github.com/zhihengli-casia/puredocbench/">PureDocBench</a></td>
<td>Degraded document recognition</td>
</tr>
<tr>
<td><a href="https://arxiv.org/abs/2110.00061">PubTables-1M</a></td>
<td>Table structure and detection</td>
</tr>
<tr>
<td><a href="https://www.docvqa.org/">DocVQA</a> / <a href="https://arxiv.org/abs/2203.10244">ChartQA</a> / <a href="https://arxiv.org/abs/2406.19237">FlowVQA</a></td>
<td>Downstream multimodal questions</td>
</tr>
<tr>
<td><a href="https://huggingface.co/vidore">ViDoRe</a></td>
<td>Visual document retrieval</td>
</tr>
</tbody>
</table></div>
<p>Even reference annotations can be wrong: <a href="https://github.com/zhihengli-casia/PureDocBench/blob/main/docs/ANNOTATION_CORRECTIONS.md">PureDocBench's correction log</a> records source-verified corrections. Pin annotation versions as well as predictions. Public scores are useful for shortlisting candidates; your own document families, critical facts, and risk policy determine acceptance.</p>
<h2 id="10-choose-a-practical-stack-and-deployment-architecture">10. Choose a practical stack and deployment architecture</h2>
<p>I would start with a narrow vertical slice that preserves source evidence and correctly answers independently reviewed questions. The following is a candidate local-first stack, not a proven integrated deployment or a claim that every optional dependency is open source.</p>
<div class="table-scroll" tabindex="0" role="region" aria-label="Scrollable table"><table>
<thead>
<tr>
<th>Layer</th>
<th>Candidate components</th>
</tr>
</thead>
<tbody>
<tr>
<td>API and acquisition</td>
<td>Python, FastAPI</td>
</tr>
<tr>
<td>Native PDF</td>
<td>PDFium / pypdfium2; qpdf and pdfminer.six for diagnostics</td>
</tr>
<tr>
<td>Native DOCX</td>
<td>python-docx, lxml, relationship-aware OOXML traversal</td>
</tr>
<tr>
<td>Controlled rendering</td>
<td>LibreOffice with pinned fonts and configuration</td>
</tr>
<tr>
<td>Structured parsing</td>
<td>Docling; compare PaddleOCR where justified</td>
</tr>
<tr>
<td>OCR</td>
<td>Tesseract or PaddleOCR, with evaluated language packs</td>
</tr>
<tr>
<td>Specialized document VLM</td>
<td>Granite Docling V2 or PaddleOCR-VL as evaluation candidates</td>
</tr>
<tr>
<td>General visual model</td>
<td>Qwen2.5-VL-7B-Instruct as an evaluation candidate</td>
</tr>
<tr>
<td>Chart and diagram interpretation</td>
<td>Native data and connectors; targeted visual models where needed</td>
</tr>
<tr>
<td>Canonical representation</td>
<td>DoclingDocument JSON plus application evidence envelope</td>
</tr>
<tr>
<td>Authoritative storage</td>
<td>PostgreSQL, exact decimal records, immutable source artifacts</td>
</tr>
<tr>
<td>Text retrieval</td>
<td>BGE-M3, Qdrant, optional reranker</td>
</tr>
<tr>
<td>Visual retrieval</td>
<td>ColQwen2 if justified by visual question types</td>
</tr>
<tr>
<td>Model serving</td>
<td>Transformers / PyTorch; vLLM for compatible models</td>
</tr>
<tr>
<td>Orchestration</td>
<td>Transactional job queue; Temporal where complexity warrants it</td>
</tr>
<tr>
<td>Testing and monitoring</td>
<td>pytest, property-based tests, OpenTelemetry, Prometheus</td>
</tr>
</tbody>
</table></div>
<p>Pin selected model weights and library revisions, verify licensing separately for code and models, and test cold startup without network access if local or offline operation is required. <a href="https://docling-project.github.io/docling/usage/advanced_options/">Docling's offline setup</a> is useful here. Local execution is not automatically air-gapped operation. For a no-OCR or no-visual-inference workload, use permitted native diagnostics, recovery, and explicit review instead.</p>
<h3>Separate workflow from resource allocation</h3>
<div aria-label="API and immutable source store feed durable jobs, CPU and GPU workers, validation, PostgreSQL, Qdrant and artifacts, then publication and retrieval" class="diagram architecture" role="img"><div class="node neutral">FastAPI · acquisition &amp; authorization</div><div class="down">↓</div><div class="node">Immutable source store</div><div class="down">↓</div><div class="node">Durable queue / workflow state</div><div class="down">↓</div><div class="fork"><div><div class="node">CPU workers</div><p>Native parsing, rendering, diagnostics</p></div><div><div class="node">GPU workers</div><p>OCR, VLM, supported layout models</p></div></div><div class="down">↓</div><div class="node gate">Reconcile · validate · review · accept</div><div class="down">↓</div><div class="fork three"><div class="node">PostgreSQL<br/><small>Typed facts &amp; state</small></div><div class="node">Qdrant<br/><small>Search indexes</small></div><div class="node">Artifact store<br/><small>Source &amp; assets</small></div></div><div class="down">↓</div><div class="node good">Publication &amp; retrieval API</div></div>
<p>On CPU only, start with native extraction, supported CPU layout/OCR, and review for unresolved visual regions. With one GPU, control concurrency within measured memory limits and batch according to pixel and token workload. At higher volume, isolate oversized jobs, split resource queues, enforce tenant-aware quotas, and apply backpressure. Store intermediate artifacts so workers can resume from durable checkpoints. Pass artifact references through the queue, not full documents.</p>
<p>Track queue age, stage latency, peak RAM/VRAM, GPU-seconds per page, review backlog, and cost per correct acceptance. There is no universal GPU requirement without a model, document distribution, and throughput target.</p>
<p><a href="https://research.ibm.com/publications/delivering-document-conversion-as-a-cloud-service-with-high-throughput-and-responsiveness">IBM's distributed document conversion research</a> and <a href="https://research.ibm.com/publications/docling-an-efficient-open-source-toolkit-for-ai-driven-document-conversion">Docling toolkit research</a> illustrate different engineering objectives: conversion throughput and semantic reconstruction. Don't confuse one with the other. <a href="https://www.llamaindex.ai/blog/temporal-scale-document-orchestration">LlamaIndex's document orchestration design</a> and StackAI's migration provide useful patterns for resource admission, leases, checkpoints, and restartable jobs. Adopt the patterns before adding a workflow platform.</p>
<h3>Make human review part of the system</h3>
<p><a href="https://www.uber.com/us/en/blog/advancing-invoice-document-processing-using-genai/">Uber's TextSense engineering account</a> describes a pipeline that includes OCR, model extraction, post-processing, a side-by-side review interface, and approved ERP handoff. Its reported 70% reduction in average handling time is a workflow result, not a parsing-accuracy improvement.</p>
<p>A practical review interface should let reviewers jump to the disputed region, compare source and candidate, correct a header or value, and see which dependent artifacts must be regenerated. Preserve correction history and reviewer decisions. A correction produces a new accepted artifact and invalidates affected projections; don't silently patch a vector payload. Measure review time and repeated defects alongside automated processing performance.</p>
<h2 id="11-decide-how-much-architecture-you-actually-need">11. Decide how much architecture you actually need</h2>
<p>The full architecture is not a day-one requirement. A rich intermediate representation, independent validation paths, a review UI, and revision-safe publication all introduce implementation and operational cost. The right depth depends on the consequences of errors, document diversity, query workload, and frequency of updates.</p>
<div class="tier-grid"><div><span class="tier">Tier 1</span><h3>Discovery-oriented RAG</h3><p>Internal research, document discovery, low-consequence summaries.</p><ul><li>Structured extraction and original sources</li><li>Heading-aware chunks and hybrid search</li><li>Representative evaluation and visible citations</li><li>Basic revision identity and access enforcement</li></ul></div><div><span class="tier">Tier 2</span><h3>Operational knowledge</h3><p>Technical support, complex manuals, recurring enterprise questions.</p><ul><li>Hybrid routing and typed critical facts</li><li>Table continuity and contextual relationships</li><li>Targeted recovery and review</li><li>Durable jobs and consistent publication</li></ul></div><div><span class="tier">Tier 3</span><h3>High-consequence decisions</h3><p>Workflows where incorrect values or applicability may cause material harm.</p><ul><li>Independent evidence and severity-aware acceptance</li><li>Explicit uncertainty, conflict and precedence policies</li><li>Risk evaluation and audit of accepted results</li><li>Human approval for unresolved or consequential actions</li></ul></div></div>
<p>These tiers are illustrative, not a compliance standard. Authorization, secure handling, and honest uncertainty matter at every tier. A low-risk application may not need typed graph edges for every diagram. A high-risk application may need manual review when independent evidence is unavailable, even if its model is generally accurate.</p>
<h3>Build in five increments</h3>
<div class="build-order"><div><b>1</b><section><h4>Start with the documents</h4><p>Inspect source families, identify critical facts, establish authorization and revision identity, and create independently reviewed questions and regression fixtures.</p><p><strong>Exit criterion:</strong> you can define what success and failure mean for a small representative corpus.</p></section></div><div><b>2</b><section><h4>Get one extraction path working</h4><p>Preserve immutable originals, raw observations, structured output, and unresolved cases. Introduce alternate routes only for demonstrated failures.</p><p><strong>Exit criterion:</strong> the pipeline exposes missing and incorrect critical values rather than silently accepting them.</p></section></div><div><b>3</b><section><h4>Preserve relationships and add review</h4><p>Introduce table fragments, logical continuations, heading ancestry, source-bound figures, and a source-located correction workflow.</p><p><strong>Exit criterion:</strong> independently checked header bindings, exceptions, and source references survive extraction.</p></section></div><div><b>4</b><section><h4>Build retrieval on accepted evidence</h4><p>Start with sparse and dense search. Add parent expansion, typed computations, and visual retrieval based on actual question types.</p><p><strong>Exit criterion:</strong> the final context contains sufficient evidence for reviewed queries, and unsupported questions trigger abstention.</p></section></div><div><b>5</b><section><h4>Harden the production lifecycle</h4><p>Test worker death, duplicates, partial writes, stale revisions, deletion, and revocation. Measure latency, memory, residual risk, and review cost.</p><p><strong>Exit criterion:</strong> failure and replay tests preserve visibility and authorization invariants.</p></section></div></div>
<p>You don't need a new model-serving cluster, an agent framework, a graph database, and a workflow platform on day one. You do need a way to establish whether your small pipeline is correct enough for its intended use.</p>
<h2 id="12-put-it-all-together-a-manual-arrives-on-monday">12. Put it all together: a manual arrives on Monday</h2>
<p>Imagine a 120-page equipment manual supplied as PDF and DOCX. It contains the operating-limits table, a cross-page derating note, a chart, and an inspection flowchart we've been using.</p>
<p>The ingestion service first establishes the authorized revision and fingerprints the source. It traverses native DOCX relationships and produces a controlled review rendition when that DOCX represents the approved content. For PDF inputs, it classifies pages and extracts native and layout evidence, using OCR or vision only where necessary and permitted.</p>
<p>It then reconciles headings, tables, figure-caption associations, and cross-references. Critical values and relationships are checked against the source. Accepted DocumentIR and original assets are stored; unresolved critical elements go to recovery or review. Text, table, and visual projections are built from accepted evidence, staged, verified, and activated under a revision fence.</p>
<p>Now a user asks: <em>Can configuration B run continuously at 75 °C above the specified altitude?</em></p>
<div class="worked"><div class="worked-label">Illustrative evidence assembly</div><p>Operating limit: <strong>80 °C</strong></p><p>Applicable altitude derating: <strong>10 °C</strong></p><div class="equation">80 − 10 = 70 °C</div><p><strong>Answer:</strong> No, under the stated fictional conditions, 75 °C exceeds the applicable 70 °C limit. The verified flowchart branch identifies the inspection step.</p><p class="muted">The answer should cite the table row, qualifying note, and relevant diagram branch. If a necessary element is unresolved, report incomplete evidence.</p></div>
<p>These are fictional specifications, not real equipment safety instructions. The point is to see the entire information path from source to answer.</p>
<p>If a newer manual changes the threshold, rebuild affected artifacts and projections. If the chunking policy changes, reuse accepted DocumentIR. If the VLM fails on one chart, recover the relevant region and its dependent relationships rather than reprocess all 120 pages. Each stage has a defined output, an explicit failure disposition, and a way to test it.</p>
<h2 id="final-thoughts">Final thoughts</h2>
<p>Working on document ingestion has made me much less inclined to blame the LLM first when a RAG application gives a wrong answer.</p>
<p>I want to know what source it received, which revision was active, what the parser actually extracted, whether the table relationships survived, whether a normalization function changed a number, and whether the retrieved evidence was sufficient.</p>
<p>Sometimes the problem is the model. Sometimes it's a missing decimal separator inside a PDF font mapping. Sometimes it's an ordinary race condition between two workers. And sometimes the source itself is ambiguous, in which case a dependable system needs to be able to say that it doesn't know.</p>
<p>Document ingestion deserves to be treated as its own engineering specialization within Applied AI. It brings together file-format internals, typography, computer vision, information retrieval, software testing, data engineering, and distributed systems. You don't have to be an expert in all of them to get started. But as documents become more complex, those boundaries matter.</p>
<p>I'd like to see more mechanism-level failure fixtures, genuinely independent evidence checks, evaluations of localized recovery, and reproducible parser upgrades. A parser upgrade that changes text, structure, chunks, or citations is effectively a knowledge migration. Treat it accordingly.</p>
<p>The next time a RAG pipeline tells you it successfully indexed a document, ask what that success actually means.</p>
<blockquote>
<p>Did it turn the document into tokens, or did it preserve evidence you can trust?</p>
</blockquote>
<hr/>
<p><em>Scope: The worked examples are synthetic unless attributed. The font experiment is a reported local result whose original archive is unavailable for independent reproduction. Industry measurements are attributed to their original reports and are not directly comparable. The proposed stack, thresholds, and architecture require corpus-specific validation. The cited external results have not been independently reverified for this edition.</em></p>

</div>
