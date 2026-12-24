# Repository instructions

### Repository Workflow — Mandatory

- Work in the single canonical checkout mshojaei77.github.io on main.
- Synchronize with origin/main before editing. Commit and push authorized work directly to main.
- Do not create clones, worktrees, branches or PRs unless explicitly requested.
- Preserve user changes and unpublished drafts. Never force-push or destructively reset.
- Use focused validation and the existing deployment pipeline. Verify remote delivery when requested.
- Finish with local and remote main synchronized unless a genuine blocker prevents it.

## Publication

Preserve canonical URLs, publication dates, language independence and author voice.
Read [Publication policy](docs/publishing/publication-policy.md) for article metadata, rights
and distribution. For book edits, resolve the chapter with
`python scripts/book/book_editorial.py show <chapter> --lang en`. Consult
[Editorial workflow](docs/book/editorial-workflow.md) for imports, visuals,
publication and recovery. Use the existing Studio and Pages workflow.
Use ./publish.ps1 for explicitly requested local publication. Saving a draft never publishes it. Publish only on explicit request.

For every Persian book translation or editorial task, read and apply
.agents/skills/persian-technical-book-translation/SKILL.md. Use natural Persian
headings without translations. English glosses are optional for unfamiliar concepts
at first meaningful use only. Never gloss familiar terms; remove unnecessary
parentheses in the final readability pass.

## Engineering

Inspect the affected code and existing guidance. Preserve security boundaries,
user data, verification files, public routes and licenses. Prefer existing
implementations. Validate changed behavior and its consumers without unnecessary
repository-wide audits. Keep generated artifacts out of source control unless
required by the deployment contract. Follow the existing security boundaries for
credentials, browser access and private reporting. Report verified outcomes and
genuine limitations.
