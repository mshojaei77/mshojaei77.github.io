# Book publishing

The authoritative chapter identities, language statuses, URLs and sources live
in `_data/books.json`. Chapter specifications live in `_data/book_specs.json`.
Published manuscripts live in `book/` and `fa/book/`. Preserve legacy routes.

- [Editorial workflow](book/editorial-workflow.md) covers Studio, figures and focused commands.
- [Integration procedure](book/integration-v31.md) covers reviewed manuscripts and publication.
- [Authoring tracker](book/authoring-tracker.md) and [writer handoffs](book/writer-handoffs/README.md) track unfinished work.
- [Authoring standard](book/authoring-v31.md) defines scope and evidence requirements.

Build locally with the pinned book tools

```sh
python scripts/book/build_book.py
python scripts/validation/check_book.py --exports book/downloads
bundle exec jekyll build
python scripts/validation/check_book.py --site _site --exports _site/book/downloads
```

The existing Pages workflow builds and validates downloads. Generated editions
are ignored locally. Publish only reviewed manuscripts and verify the live
chapter and downloads after deployment. English and Persian statuses are independent.
