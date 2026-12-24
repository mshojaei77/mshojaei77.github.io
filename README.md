# Mohammad Shojaei — AI Engineering

A bilingual Jekyll publication hosted at [mshojaei77.github.io](https://mshojaei77.github.io/).

## Repository map

| Location | Responsibility |
|---|---|
| `_posts/` | English and Persian articles |
| `book/`, `fa/book/` | Book manuscripts and landing pages |
| `_data/` | Curriculum, language pairs, topics and site metadata |
| `_layouts/`, `_includes/` | Shared Jekyll rendering |
| `admin/` | Git-backed Publication Studio |
| `assets/` | Images, fonts, styles, scripts and local vendor assets |
| `roadmap.md`, `knowledge/`, `learn/`, `playground/`, `work/` | Learning and project pages |
| `scripts/` | Validation, exports and operational tools |
| `docs/` | Policies, book handoffs and operational guidance |
| `.github/workflows/` | Validation, Pages deployment, discovery and smoke checks |

## Workflows

- [Publication policy](docs/PUBLICATION_POLICY.md) covers articles, languages and distribution.
- [Book publishing](docs/book-publishing.md) links to the curriculum and export workflow.
- [Book editorial workflow](docs/book/EDITORIAL_WORKFLOW.md) covers focused edits, figures and Studio.
- [Private reporting](docs/PRIVATE_REPORTING.md) covers local analytics inputs and handling.
- [Agent instructions](AGENTS.md) define the canonical main-only Git workflow.

## Local preview

Install Ruby and Bundler, then run

```sh
bundle install
bundle exec jekyll serve
```

Use the relevant scripts for targeted validation. Pages builds and validates
book downloads through the existing GitHub Actions workflow. Publishing requires
explicit authorization. Studio drafts remain local until published through the
owner-authenticated Git integration.

## Operations

Public verification files, crawler policy, analytics opt-out and IndexNow state
are part of the deployment contract. Keep private analytics and credentials
outside the repository. Verify the deployed revision and public URLs after
publication. An accepted IndexNow notification does not establish indexing.
