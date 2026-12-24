# Integrating a V3.1 manuscript

1. Read the chapter specification in `_data/book_specs.json` and its identity in
   `_data/books.json`. Check the writer's scope, prerequisites, examples and
   acceptance criteria. Keep Chapters 22 and 23 with their assigned writer.
2. Place the reviewed English manuscript at `book/chapters/<NN>-<canonical_slug>.md`.
   Use `layout: book-chapter`, `lang: en`, `book_id: llm-engineering`,
   `chapter_number` and `book_order` equal to the approved number,
   `book_status: published`, title, description, `nav_exclude: true`, and
   `permalink: /book/v31/<canonical_slug>.html`. Preserve the legacy URLs.
3. Keep diagrams under the existing book asset conventions with meaningful alt
   text and local paths. Use the existing Markdown, fenced code and KaTeX
   notation. Check equations, source links, licenses and example behavior.
   Cite primary sources and distinguish proposed experiments from measurements.
4. Update the matching entry in `_data/books.json` with `status: published`,
   `status_en: published`, the canonical URL and source path. Update the
   corresponding readiness in `_data/book_specs.json`. Keep `status_fa`
   planned until a reviewed Persian manuscript exists. For an approved
   translation, use the same chapter number, `lang: fa`, a distinct
   `/fa/book/v31/<canonical_slug>.html` permalink and `url_fa` in the
   manifest. Confirm the reader and language switch point to actual pages.
5. The existing book layout, search index and progress indicator consume the
   manifest and page metadata. Check previous/next links, canonical metadata,
   sitemap and the English/Persian index. The Studio can create the English
   source and update the manifest atomically; review the resulting diff.
6. Run `python scripts/validation/check_book.py`, `node tests/test_book_studio.mjs`,
   and the Jekyll build. Use `python scripts/book/build_book.py` and
   `python scripts/validation/check_book.py --exports book/downloads` when the pinned
   Pandoc/Typst tools are available. CI generates and validates the editions
   during the existing Pages workflow. Planned chapters do not enter exports.
7. Commit the reviewed source and manifest on main and push to origin/main
   without force. Verify the Pages deployment, production smoke, canonical
   page and download links. Do not mark an incomplete draft published to make a test pass.

For visual content, Studio editing and focused commands, see [Editorial workflow](editorial-workflow.md).
