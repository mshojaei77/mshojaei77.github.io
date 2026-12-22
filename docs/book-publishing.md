# Book publishing ledger

## Scope and source

The book is **LLM Engineering in Action**, formerly *LLMs: From Foundation to Production*. The English introduction and chapters 1–6 are restored from commit 8fa1df56cc04507f5e787f22165e7f7c8369bb23. Chapters 7–20 are planned. The Persian page is an overview. The complete historical index, Persian overview and curriculum are in docs/book for editorial reference.

## Implementation ledger

- [x] Recover the published manuscript and preserve its URLs.
- [x] Restore the reader, navigation, search, progress and accessible local diagrams.
- [x] Generate PDF and EPUB from the same published chapter sources.
- [x] Reconcile the companion projects and preserve the existing chatbot project.
- [x] Integrate chapter editing and publication with Studio.
- [x] Run full publication validation and production smoke checks.
- [x] Verify the Pages deployment, book downloads and IndexNow notification.
- [x] Recheck the production SEO audit with the corrected roadmap companion classification. The strict local audit passed across 105 sitemap URLs and 164 crawled URLs.

The book was restored in [PR 110](https://github.com/mshojaei77/mshojaei77.github.io/pull/110). [PR 111](https://github.com/mshojaei77/mshojaei77.github.io/pull/111) corrected sitemap handling and model sampling guidance. The [site deployment](https://github.com/mshojaei77/mshojaei77.github.io/actions/runs/51112044221), [production smoke](https://github.com/mshojaei77/mshojaei77.github.io/actions/runs/51112458049) and [IndexNow notification](https://github.com/mshojaei77/mshojaei77.github.io/actions/runs/51112571690) succeeded. The notification succeeded on its second attempt after a GitHub API 503.

## Source and publication

_data/books.json is the chapter manifest. Each published chapter has a source file and permanent URL. Planned entries have neither. Chapter numbers identify permanent routes. The optional order field controls display order and must be unique.

Edit chapters in Publication Studio or edit the Markdown directly. In Studio, choose a planned chapter, save its draft locally, then select Published in the chapter settings when it is ready. Publishing updates the chapter and manifest in one GitHub commit. The Studio keeps existing chapter URLs fixed. The Persian overview can be edited separately.

Run the export and validation from the repository root with Pandoc 3.15, Typst 0.15.1 and pdftotext installed.

    python scripts/build_book.py
    python scripts/check_book.py --exports book/downloads
    bundle exec jekyll build
    python scripts/check_book.py --site _site --exports _site/book/downloads

The generated files are ignored locally. The Jekyll landing page exposes the download links only when both files exist. The Publish site workflow builds and validates the editions before deploying the Pages artifact. The production smoke workflow checks the deployed routes and downloads. IndexNow runs after production verification.

The companion projects live in the public [book repository](https://github.com/mshojaei77/llm-engineering-in-action). The offline tests for Chapter 6 use test doubles. Live provider calls, embedding downloads and the Milvus deployment require their own configuration and resources.
