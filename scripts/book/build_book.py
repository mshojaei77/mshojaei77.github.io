"""Export the published book sources to PDF and EPUB with Pandoc."""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from scripts.book.book_visuals import prepare, render_jobs, IMAGE, local_asset

ROOT = Path(__file__).resolve().parents[2]
FRONT = re.compile(r"\A---\r?\n(.*?)\r?\n---(?:\r?\n|$)", re.S)


def normalize_inline_math(body: str) -> str:
    """Translate Kramdown's inline double dollars to Pandoc inline math."""
    lines = []
    fence = None
    display = False
    for line in body.splitlines(keepends=True):
        marker = re.match(r"^\s*(```|~~~)", line)
        if marker and not display:
            if fence is None:
                fence = marker[1]
            elif marker[1] == fence:
                fence = None
            lines.append(line)
            continue
        if fence:
            lines.append(line)
            continue
        if line.strip() == "$$":
            display = not display
            lines.append(line)
            continue
        if display or re.fullmatch(r"\s*\$\$[^\n]+?\$\$\s*", line):
            lines.append(line)
            continue
        lines.append(re.sub(r"(?<!\\)\$\$([^$\n]+?)\$\$", r"$\1$", line))
    return "".join(lines)


def published_chapters(book: dict) -> list[dict]:
    return [chapter for chapter in book["chapters"] if chapter["status"] == "published"]


def edition_book(book: dict, language: str) -> dict:
    if language == "en":
        return book
    if language != "fa":
        raise ValueError("Unsupported book language")
    chapters = []
    for chapter in book["chapters"]:
        item = dict(chapter, title=chapter["title_fa"],
                    status=chapter.get("status_fa", "planned"))
        if item["status"] == "published":
            item["url"] = chapter["url_fa"]
            item["source"] = chapter.get("source_fa") or item["url"].strip("/") + ".md"
        chapters.append(item)
    return dict(book, title="مهندسی مدل‌های زبانی در عمل", language="fa", chapters=chapters)


def manuscript(book: dict, jobs=None) -> tuple[str, str]:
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
            if not src or not alt or not alt[1].strip():
                raise ValueError("Book images must have a source and alt text")
            asset = local_asset(src[1], path)
            if asset is None:
                raise ValueError("Book images must have local sources")
            digest.update(asset.read_bytes())
            return f"\n\n![{alt[1]}]({asset.relative_to(ROOT).as_posix()})\n\n"


        def figure(match):
            block = match[0]
            img = re.search(r"<img\b[^>]*>", block, re.I)
            caption = re.search(r"<figcaption[^>]*>([\s\S]*?)</figcaption>", block, re.I)
            if not img or not caption:
                return block
            rendered = image(img)
            caption_text = re.sub(r"<[^>]+>", "", caption[1]).replace('"', "'").strip()
            return rendered.strip()[:-1] + ' "' + caption_text + '")'

        body = re.sub(r"<figure\b[^>]*>[\s\S]*?</figure>", figure, body, flags=re.I)
        body = re.sub(r"<img\b[^>]*>", image, body)
        for match in IMAGE.finditer(body):
            asset = local_asset(match[2], path)
            if asset:
                digest.update(asset.read_bytes())
        body = normalize_inline_math(prepare(body, path, jobs))
        title = chapter["title"] if chapter["number"] == 0 else f"Chapter {chapter['number']}: {chapter['title']}"
        parts.append(f"# {title} {{#{routes[chapter['url']]}}}\n\n{body.strip()}\n")
    return "\n\n".join(parts), digest.hexdigest()


def build(book_id: str, output: Path, engine: str, pandoc: str, language: str = "en") -> None:
    books = json.loads((ROOT / "_data/books.json").read_text(encoding="utf-8"))
    book = edition_book(books[book_id], language)
    jobs = {}
    content, fingerprint = manuscript(book, jobs)
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="book-export-") as directory:
        temp = Path(directory)
        render_jobs(jobs, temp)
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
                  "--resource-path", os.pathsep.join([str(ROOT), str(temp)])]
        title_break = temp / "title-break.typ"
        title_break.write_text("#pagebreak()\n", encoding="utf-8")
        pdf_options = [f"--pdf-engine={engine}"]
        if engine == "typst":
            pdf_options += ["--include-before-body", str(title_break), "-V", "papersize=a4", "-V", "page-numbering=1"]
        if language == "fa" and engine == "typst":
            pdf_options += ["-V", "mainfont=DejaVu Sans"]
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
    parser.add_argument("--language", choices=("en", "fa"), default="en")
    parser.add_argument("--output", type=Path, default=ROOT / "book/downloads")
    parser.add_argument("--pdf-engine", default="typst")
    parser.add_argument("--pandoc", default="pandoc")
    args = parser.parse_args()
    build(args.book, args.output, args.pdf_engine, args.pandoc, args.language)


if __name__ == "__main__":
    main()
