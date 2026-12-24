# Repository instructions

## Mandatory Delivery Contract

- For implementation, content editing, translation, UI improvements, fixes and
  maintenance, delivery is authorized by default. Work in the canonical checkout
  on main, synchronized with origin/main before editing. No branches, worktrees,
  clones, PRs, force pushes or destructive resets.
- Preserve unrelated user changes. Respect explicit local-only, draft-only or
  unpublished requests. Saving a draft never promotes it to published.
- Save the changes, run targeted validation, review the actual diff, then commit
  only task-owned changes directly to main and push to origin/main. No separate
  publication confirmation is needed for ordinary requested changes.
- For published content or website behavior, wait for the existing deployment
  pipeline to succeed and verify the affected live content or functionality.
  Documentation-only changes need no deployment unless they affect published output.
- Verify that the new commit contains the requested changes, that deployment
  corresponds to that commit, and that local main matches origin/main. Never reuse
  earlier SHAs or deployment evidence. Diagnose and fix deployment failures;
  report genuine blockers accurately. Finish delivery before reporting completion.

## Publication

Preserve canonical URLs, publication dates, language independence and author voice.
Read [Publication policy](docs/publishing/publication-policy.md) for article metadata, rights
and distribution. For book edits, resolve the chapter with
`python scripts/book/book_editorial.py show <chapter> --lang en`. Consult
[Editorial workflow](docs/book/editorial-workflow.md) for imports, visuals,
publication and recovery. Use the existing Studio and Pages workflow.
Use ./publish.ps1 for eligible manuscript publication. Keep draft status unchanged unless publication is requested.

## Book authoring

Read the installed llm-engineering-book-writer skill for substantive edits.
Inspect the chapter specification, introduction and relevant adjacent chapters.
For Persian, also apply .agents/skills/persian-technical-book-translation/SKILL.md.
Preserve chapter identity, permalink and publication status.

Teach mechanisms, architecture, state and data flow, trade-offs, evaluation
and failure reasoning. Build from familiar examples and define prerequisites.
Teach engineering through code, not coding for its own sake. Encourage focused
snippets, including API calls and chat loops, when they clarify mechanisms,
state, flow or failures. Explain the problem first, walk through behavior and
identify production limitations. Choose prose, diagrams, math and code for
learning value. Readers may delegate implementation and review its evidence.
Preserve primary-source research, technical rigor and chapter ownership.

Use natural Persian with selective first-use glosses. Avoid repeated
parentheticals and check readability in the final pass.

## Engineering

Inspect the affected code and existing guidance. Preserve security boundaries,
user data, verification files, public routes and licenses. Prefer existing
implementations. Validate changed behavior and its consumers without unnecessary
repository-wide audits. Keep generated artifacts out of source control unless
required by the deployment contract. Follow the existing security boundaries for
credentials, browser access and private reporting. Report verified outcomes and
genuine limitations.

## Repository structure

- Mirror public URLs in source paths where practical. Keep standalone pages
  at the root and their Persian counterparts under fa/. Keep Jekyll-required
  directories such as _layouts and _includes.
- Use stable semantic filenames. Keep book manuscripts directly in book/ and
  fa/book/, with one source per chapter and language. Never create parallel
  versioned manuscript trees. Git provides version history.
- Use the existing redirect layout and redirects/ for historical URLs. Reuse
  current metadata and tooling. Add intermediate directories only for a real
  technical requirement. Simplicity is a permanent engineering requirement.

## Public source and URL conventions

- Mirror public paths with semantic filenames. Canonical human-facing URLs
  end in a slash; use native Jekyll permalinks. Files such as assets and feeds
  retain their extensions.
- Keep one manuscript per language in book/ or fa/book/ and articles in
  writing/ or fa/writing/. Store dates in front matter. Do not add chapter
  numbers, dates or version namespaces to source paths.
- Keep historical URLs in the shared redirects/ mechanism, pointing directly
  to the canonical destination. Git handles version history.
- Reuse Jekyll and existing tooling. Justify intermediate directories with a
  concrete technical need and validate new routes and language pairs.
