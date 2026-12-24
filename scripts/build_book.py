"""Export the published book sources to PDF and EPUB with Pandoc."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FRONT = re.compile(r"\A---\r?\n(.*?)\r?\n---(?:\r?\n|$)", re.S)


def published_chapters(book: dict) -> list[dict]:
    return [chapter for chapter in book["chapters"] if chapter["status"] == "published"]


def manuscript(book: dict) -> tuple[str, str]:
    chapters = published_chapters(book)
    routes = {chapter["url"]: f"chapter-{chapter['number']}" for chapter in chapters}
    parts = []
    digest = hashlib.sha256(json.dumps(book, sort_keys=True, ensure_ascii=False).encode())
    for chapter in chapters:
        path = (ROOT / chapter["source"]).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise ValueError(f"Invalid source for chapter {chapter['number']}")
        source = path.read_text(encoding="utf-8-sig")
        digest.update(source.encode())
        front = FRONT.match(source)
        if not front:
            raise ValueError(f"Missing front matter in {path.name}")
        body = source[front.end():].lstrip()
        body = re.sub(r"\A# [^\n]+\n", "", body, count=1).lstrip()
        body = re.sub(r"(?m)^\[Previous chapter\].*$|^\[Book contents\].*$", "", body)
        for route, anchor in routes.items():
            body = body.replace(f"]({route})", f"](#{anchor})")
        body = body.replace("](/book/)", "](https://mshojaei77.github.io/book/)")
        body = re.sub(r"\]\((/(?:fa/)?book/[^)]+)\)", r"](https://mshojaei77.github.io\1)", body)

        def image(match: re.Match) -> str:
            tag = match[0]
            src = re.search(r'src="([^"]+)"', tag)
            alt = re.search(r'alt="([^"]*)"', tag)
            if not src or not alt or not src[1].startswith("/assets/"):
                raise ValueError("Book images must have local sources and alt text")
            asset = (ROOT / src[1].lstrip("/")).resolve()
            if not asset.is_relative_to(ROOT) or not asset.is_file():
                raise ValueError("Missing book image")
            digest.update(asset.read_bytes())
            return f"\n\n![{alt[1]}]({src[1].lstrip('/')})\n\n"

        body = re.sub(r"<img\b[^>]*>", image, body)
        title = chapter["title"] if chapter["number"] == 0 else f"Chapter {chapter['number']}: {chapter['title']}"
        parts.append(f"# {title} {{#{routes[chapter['url']]}}}\n\n{body.strip()}\n")
    return "\n\n".join(parts), digest.hexdigest()


def build(book_id: str, output: Path, engine: str, pandoc: str) -> None:
    books = json.loads((ROOT / "_data/books.json").read_text(encoding="utf-8"))
    book = books[book_id]
    content, fingerprint = manuscript(book)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="book-export-") as directory:
        temp = Path(directory)
        source = temp / "manuscript.md"
        source.write_text(content, encoding="utf-8")
        metadata = temp / "metadata.json"
        metadata.write_text(json.dumps({
            "title": book["title"], "subtitle": book["edition"] + " · Published chapters",
            "author": book["author"], "lang": book["language"],
            "description": f"Published chapters of {book['title']}. Planned chapters are excluded.",
        }, ensure_ascii=False), encoding="utf-8")
        common = [pandoc, str(source), "--from=markdown", "--standalone",
                  "--toc", "--toc-depth=2", "--metadata-file", str(metadata),
                  "--resource-path", str(ROOT)]
        title_break = temp / "title-break.typ"
        title_break.write_text("#pagebreak()\n", encoding="utf-8")
        pdf_options = [f"--pdf-engine={engine}"]
        if engine == "typst":
            pdf_options += ["--include-before-body", str(title_break), "-V", "papersize=a4", "-V", "page-numbering=1"]
        for suffix, options in (
            ("epub", ["--to=epub3"]),
            ("pdf", pdf_options),
        ):
            dest = temp / f"{book_id}.{suffix}"
            subprocess.run([*common, *options, "-o", str(dest)], cwd=ROOT, check=True)
        for suffix in ("epub", "pdf"):
            shutil.copyfile(temp / f"{book_id}.{suffix}", output / f"{book_id}.{suffix}")
    (output / "source.json").write_text(json.dumps({"book": book_id, "sha256": fingerprint}) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--book", default="llm-engineering")
    parser.add_argument("--output", type=Path, default=ROOT / "book/downloads")
    parser.add_argument("--pdf-engine", default="typst")
    parser.add_argument("--pandoc", default="pandoc")
    args = parser.parse_args()
    build(args.book, args.output, args.pdf_engine, args.pandoc)


if __name__ == "__main__":
    main()
