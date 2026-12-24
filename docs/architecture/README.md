# Publication architecture

Jekyll renders the site from the repository root. Shared layouts and includes
own presentation. Explicit permalinks in source front matter preserve public
routes independently of file locations.

The book manifest in _data/books.json owns chapter identity, language status,
source paths and URLs. Book exports use the same published sources. Studio
uses the manifest and GitHub's authenticated Git integration; local drafts
stay in the browser until explicitly published.

Operational tools live in scripts/book, scripts/publishing, scripts/seo and
scripts/validation. Tests live in tests. Maintained input data lives in data.
The ignored .local workspace holds private drafts, analytics and generated
reports. Pages and validation use the existing GitHub Actions workflows.

Public source paths mirror routes where practical. Standalone pages live at
the root or under fa/; book chapters live directly in book/ or fa/book/.
Jekyll uses _layouts, _includes and _data. Article pages live in writing/ and fa/writing/. Explicit permalinks
use trailing slashes for human-facing pages. Historical URLs redirect directly
to the canonical route. Historical routes use the shared
redirect layout in redirects/. Git retains prior source revisions.
