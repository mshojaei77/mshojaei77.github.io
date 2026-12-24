# Publishing instructions for ChatGPT and coding agents

## Default: fast article publication

When the owner asks to publish a blog post, use the existing Jekyll publication, not a website redesign. Read this file and the latest relevant post's front matter. Read docs/PUBLICATION_POLICY.md for migrations or external distribution. Do not re-audit the entire repository.

1. Prepare the requested language edition(s) in Markdown. Keep the author's voice, facts, citations and dates accurate. English and Persian are separate publications; translate naturally and only advertise a genuine counterpart. Never invent results or add an unsolicited translation.
2. Use `_posts/YYYY-MM-DD-en-slug.md` and/or `_posts/YYYY-MM-DD-fa-slug.md`. Use a stable lowercase ASCII slug and canonical routes `/writing/slug/` and `/fa/writing/slug/`. For edits preserve filename, date, permalink and language. Set last_modified_at only for a meaningful edit.
3. Front matter: layout: article; lang: en or fa; author: "Mohammad Shojaei" or "محمد شجاعی"; article_kind: essay (or an existing appropriate kind); title, description, excerpt, date (UTC, not future), permalink, nav_exclude: true, image: /assets/img/social-card.png (or existing real image), feed: { excerpt_only: true }, tags: []. Use show_article_header: false only when the body has its own single H1. Use the existing shared layout and Markdown; no new CSS/JS or custom HTML for ordinary posts. Use meaningful alt text and repository-local images when available.
4. Check for duplicate slugs/routes and existing paired records. For a genuine new bilingual pair append one hidden record to _data/languages.yml with en, fa, en_label, fa_label and hidden: true. For single-language posts no new pair. Topic/keyword research inventories are advisory; do not fabricate or expand them to publish. Archives, feeds, sitemap, SEO and author metadata are generated automatically.
5. Assemble ALL final changes before writing. With GitHub connector, read main's commit and tree, create_tree with base_tree_sha and all text entries (mode 100644, type blob, content); for binary assets use supported blob upload and reference its SHA. create_commit with the tree and main parent, then create_branch at that commit. Open ONE PR. No per-file commits, no force push, no credentials. For an existing branch use a non-force ref update with expected head. If base moves, reconcile, do not overwrite. Review exact changed paths and contents.
6. Wait for the PR's Validate publication result for the exact head. Plain Markdown changes use the focused article lane when eligible; shared code, rich HTML/Liquid, deletions and ambiguous changes use full validation. Fix a real failure in one batch, never weaken checks to get green. Do not repeatedly poll; inspect run status at sensible intervals and retrieve logs only on failure. Do not merge on a pending or failed required check.
7. If the owner explicitly requested publication, merge the validated PR with expected head SHA. Verify GitHub Pages deployment and production smoke for the merge SHA, then open the actual new/updated public URLs and confirm titles/content, locale, and counterpart if applicable. If waiting or blocked, report exact state and run link. Do not claim indexing, deployment, or visual acceptance without evidence.

## Keep the scope small

Do not change roadmap, layouts, CSS, JS, navigation, home cards, SEO infrastructure, redirects, Studio, workflows or unrelated posts for routine publishing. Do not create a new CMS or require the owner to supply a token. If an unrelated failure blocks a post, diagnose it and report separately; do not silently remove regression tests. For layout/interactive/tutorial changes, use the full engineering lane and relevant tests. No benchmark or full-site research audit unless requested. Final report: article URL(s), commit/PR, checks, deployment status, any blocker. No long progress narration.


## Book editing

Resolve a chapter with `python scripts/book_editorial.py show <chapter> --lang en`.
Consult `docs/book/EDITORIAL_WORKFLOW.md` for manuscript imports, visual assets,
Mermaid, publication or recovery. For a sentence or paragraph edit, read only
the matching passage and preserve the surrounding source. Validate the affected
chapter and regenerate the tracker after publication. Keep English and Persian
independent. Saving a draft never publishes it. Publish only on explicit
request using the existing Studio or Pages workflow. Avoid unrelated rewrites,
full-book audits and repeated export builds during editing.
