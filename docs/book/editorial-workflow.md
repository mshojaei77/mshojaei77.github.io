# Book editorial workflow

## Voice and teaching

Use the installed llm-engineering-book-writer v2 guidance for authoring.
Calibrate against representative published English and Persian blog posts
and available author-approved Persian Telegram samples. Use their direct
verbs, varied rhythm and practical explanations. Do not invent personal
experiences or force hooks. Book structure adds continuity and depth.

Prefaces orient readers to the book, its scope and progression. Numbered
chapters teach. Start with familiar examples, explain before naming a
technique and introduce professional scenarios after the foundations.
Assume no AI engineering experience in foundational material. Keep advanced
content rigorous and readable. Review each paragraph for vague abstractions
and unexplained prerequisites.

For Persian, follow the grammar and rhythm of the Persian samples. Keep
established English technical terms when natural and explain unfamiliar ones
in plain Persian. Avoid repeated glosses and literal English syntax. Preserve
technical claims and references across editions.

## Find and edit

Run `python scripts/book/book_editorial.py show 22 --lang en` to resolve the
canonical source, URL and status. A title or stable ID also works. For a
surgical edit, read the matching heading and change only that passage.
Preserve equations, code, citations and surrounding formatting. If several
passages match, ask which one the owner means.

Studio's Book Chapters workspace lists both languages and opens existing
sources or creates local drafts. Use Source or Split for Markdown. Use the
heading selector, Find / replace, Review diff and History for focused work.
History restoration replaces the local body after confirmation and preserves
the current metadata. Save locally to keep a draft. Publishing commits the
selected edition through the existing GitHub integration. A stale base is
rejected; reconcile the local draft with the current source before retrying.

## Import and publish

```powershell
python scripts/book/book_editorial.py integrate 3 --lang en --file C:/path/chapter.md
python scripts/book/book_editorial.py validate 3 --lang en --file C:/path/chapter.md
```

The first command writes an unpublished draft under `.local/drafts/book`.
After review and an explicit publication request:

```powershell
python scripts/book/book_editorial.py integrate 3 --lang en --file C:/path/chapter.md --publish
python scripts/book/book_editorial.py validate 3 --lang en
python scripts/book/book_editorial.py tracker
```

Use `--replace` only after reviewing an existing destination. The import
preserves the body and applies canonical front matter. Review the diff, commit
and push the source and manifest together on main, then verify the existing Pages
workflow. CI rebuilds PDF and EPUB. Check the actual chapter and downloads
after deployment. Persian requires an independently reviewed translation and
never replaces the English source.

## Figures and diagrams

Register an image with
`python scripts/book/book_editorial.py asset 22 --file C:/path/figure.png`. The
command prints a stable path under `assets/img/books/llm-engineering/<slug>/`.
Use Markdown `![Meaningful alt text](/assets/.../figure.png "Caption")`.
Relative paths from the manuscript are supported. Share the asset across
translations with localized captions. Studio supports uploads, chapter asset
selection and Figure details for alt text and captions. PNG, JPEG, WebP, SVG
and GIF are supported. SVG uploads must contain no active or external content.

Use fenced Mermaid blocks for editable diagrams. Flowcharts, sequence,
state, architecture, class and timeline diagrams use the local renderer.
Configuration directives and HTML labels are rejected. Preview errors leave
source intact. The website renders diagrams in the reader; PDF and EPUB use
generated PNGs. GIFs animate on the web and use a static frame in exports.

Use KaTeX notation for equations and fenced code with language labels.
Tables use Markdown. Fix export failures in the source; retain the editable
diagram rather than replacing it with a generated image.

## Focused validation

```powershell
python scripts/book/book_editorial.py validate 22 --lang en
```

Validate the affected chapter while editing. For visual exports, the book
build needs Node, Playwright and Chromium. CI installs these when book sources
contain Mermaid or GIFs. Use the pinned book tools and
`python scripts/book/build_book.py` for a release check. Preview locally with
`bundle exec jekyll serve`. Avoid rebuilding editions for a sentence edit.
For a release, run the existing book checks and inspect the changed page and
download. No GPU execution is required.
