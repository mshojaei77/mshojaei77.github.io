# Publishing instructions for ChatGPT and coding agents

### Repository Workflow — Mandatory

- Single canonical local checkout: `mshojaei77.github.io`.
- Work directly on `main`; synchronize before editing.
- Commit and push completed, authorized changes to `origin/main`.
- No additional clones, worktrees, branches or PRs unless explicitly requested.
- Preserve user changes and unpublished drafts.
- Never force-push or destructively reset.
- Use focused validation and the existing deployment pipeline.
- Finish implementation tasks with local and remote `main` synchronized, unless a genuine blocker prevents it.

## Default: fast article publication

When the owner asks to publish a blog post, use the existing Jekyll publication, not a website redesign. Read this file and the latest relevant post's front matter. Read docs/PUBLICATION_POLICY.md for migrations or external distribution. Do not re-audit the entire repository.

1. Prepare the requested language edition(s) in Markdown. Keep the author's voice, facts, citations and dates accurate. English and Persian are separate publications; translate naturally and only advertise a genuine counterpart. Never invent results or add an unsolicited translation.
2. Use `_posts/YYYY-MM-DD-en-slug.md` and/or `_posts/YYYY-MM-DD-fa-slug.md`. Use a stable lowercase ASCII slug and canonical routes `/writing/slug/` and `/fa/writing/slug/`. For edits preserve filename, date, permalink and language. Set last_modified_at only for a meaningful edit.
3. Front matter: layout: article; lang: en or fa; author: "Mohammad Shojaei" or "محمد شجاعی"; article_kind: essay (or an existing appropriate kind); title, description, excerpt, date (UTC, not future), permalink, nav_exclude: true, image: /assets/img/social-card.png (or existing real image), feed: { excerpt_only: true }, tags: []. Use show_article_header: false only when the body has its own single H1. Use the existing shared layout and Markdown; no new CSS/JS or custom HTML for ordinary posts. Use meaningful alt text and repository-local images when available.
4. Check for duplicate slugs/routes and existing paired records. For a genuine new bilingual pair append one hidden record to _data/languages.yml with en, fa, en_label, fa_label and hidden: true. For single-language posts no new pair. Topic/keyword research inventories are advisory; do not fabricate or expand them to publish. Archives, feeds, sitemap, SEO and author metadata are generated automatically.
5. Assemble all final changes in the canonical checkout on main. Preserve unrelated work and review the exact diff. Stage only task-owned paths and commit them together.
6. Run focused validation for the changed content. Fix failures without weakening checks. Use the existing full validation for shared code or rich interactive changes.
7. For an explicit publication request, push the authorized commit to origin/main without force. Verify the Pages deployment, production smoke and actual public URLs. Report any protection or deployment blocker. Do not claim indexing or visual acceptance without evidence.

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
