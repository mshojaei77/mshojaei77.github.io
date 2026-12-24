# Mohammad Shojaei — AI Engineering

A bilingual Jekyll publication hosted at [mshojaei77.github.io](https://mshojaei77.github.io/).

## Repository map

| Location | Responsibility |
|---|---|
| `writing/`, `fa/writing/` | English and Persian article sources |
| `book/`, `fa/book/` | Flat book manuscripts and landing pages |
| `about.md`, `roadmap.md`, `privacy.md`, `fa/` | Standalone pages and Persian counterparts |
| `redirects/` | Compatibility routes using the shared redirect layout |
| `_data/` | Curriculum, language pairs, topics and site metadata |
| `_layouts/`, `_includes/` | Shared Jekyll rendering |
| `admin/` | Git-backed Publication Studio |
| `assets/` | Images, fonts, styles, scripts and local vendor assets |
| `roadmap.md`, `knowledge/`, `learn/`, `playground/`, `work/` | Learning and project pages |
| `scripts/` | Validation, exports and operational tools |
| `docs/` | Policies, book handoffs and operational guidance |
| `.github/workflows/` | Validation, Pages deployment, discovery and smoke checks |

## Workflows

- [Architecture](docs/architecture/README.md) describes source ownership and rendering.
- [Publication policy](docs/publishing/publication-policy.md) covers articles, languages and distribution.
- [Book authoring standard](docs/book/authoring-standard.md) covers scope and evidence.
- [Book editorial workflow](docs/book/editorial-workflow.md) covers focused edits, figures and Studio.
- [Private reporting](docs/publishing/private-reporting.md) covers local analytics inputs and handling.
- [Agent instructions](AGENTS.md) define the canonical main-only Git workflow.

## Publish selected manuscripts

```powershell
.\publish.ps1 book/intro.md
.\publish.ps1 fa/book/intro.md book/introduction-to-llms.md
.\publish.ps1 book/intro.md -CheckOnly
```

The command validates already published book editions, commits only the
selected files and pushes main. It stops if main is out of sync or the index
contains staged changes. Drafts remain drafts. Pages builds exports after push.

## Local preview

Install Ruby and Bundler, then run

```sh
bundle install
bundle exec jekyll serve
```

Use the relevant scripts for targeted validation. Pages builds and validates
book downloads through the existing GitHub Actions workflow. Requested publication uses the existing Pages workflow. Studio drafts remain local until explicitly published through the owner-authenticated Git integration.

## Operations

Public verification files, crawler policy, analytics opt-out and IndexNow state
are part of the deployment contract. Keep private analytics and credentials
outside the repository. Verify the deployed revision and public URLs after
publication. An accepted IndexNow notification does not establish indexing.
