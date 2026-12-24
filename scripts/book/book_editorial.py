
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
"""Focused book operations. Publication and replacement require explicit flags."""
import argparse
import json
import re
import shutil
from pathlib import Path
from scripts.book.book_visuals import ROOT, prepare

BOOKS = ROOT / "_data/books.json"


def resolve(key):
    data = json.loads(BOOKS.read_text(encoding="utf-8"))
    book = data["llm-engineering"]
    matches = [c for c in book["chapters"] if str(c["number"]) == key or
               c["id"] == key or c["title"].casefold() == key.casefold()]
    if len(matches) != 1:
        raise ValueError("Chapter identity is missing or ambiguous")
    return data, matches[0]


def paths(chapter, lang):
    prefix = "fa/" if lang == "fa" else ""
    number = chapter["number"]
    slug = chapter.get("canonical_slug", "")
    source = "book/intro.md" if number == 0 else f"book/chapters/{number:02}-{slug}.md"
    url = "/book/intro.html" if number == 0 else f"/book/v31/{slug}.html"
    if lang == "en" and chapter.get("source"):
        source, url = chapter["source"], chapter["url"]
    elif lang == "fa" and chapter.get("source_fa"):
        return chapter["source_fa"], chapter["url_fa"]
    return prefix + source, "/" + prefix + url.lstrip("/")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["show", "validate", "integrate", "asset", "tracker"])
    parser.add_argument("chapter", nargs="?")
    parser.add_argument("--lang", choices=["en", "fa"], default="en")
    parser.add_argument("--file", type=Path)
    parser.add_argument("--publish", action="store_true")
    parser.add_argument("--replace", action="store_true")
    args = parser.parse_args()
    if args.action == "tracker":
        from scripts.book import book_tracker
        book_tracker.OUT.write_text(book_tracker.render(), encoding="utf-8")
        return
    if not args.chapter:
        parser.error("chapter is required")
    data, chapter = resolve(args.chapter)
    path, url = paths(chapter, args.lang)
    dest = ROOT / path
    if args.action == "show":
        print(json.dumps({"chapter": chapter["number"], "title": chapter["title"],
                          "language": args.lang, "source": path, "url": url,
                          "status": chapter.get("status_fa", "planned") if args.lang == "fa"
                          else chapter["status"]}, ensure_ascii=False, indent=2))
    elif args.action == "asset":
        if not args.file or not args.file.is_file():
            parser.error("--file must point to an image")
        ext = args.file.suffix.lower()
        if ext not in {".png", ".jpg", ".jpeg", ".webp", ".svg", ".gif"}:
            parser.error("unsupported image format")
        import hashlib
        slug = chapter.get("canonical_slug", "introduction")
        name = hashlib.sha256(args.file.read_bytes()).hexdigest()[:32] + ext
        target = ROOT / "assets/img/books/llm-engineering" / slug / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(args.file, target)
        print("/" + target.relative_to(ROOT).as_posix())
    else:
        source = args.file or dest
        text = source.read_text(encoding="utf-8-sig")
        front = re.match(r"\A---\r?\n([\s\S]*?)\r?\n---(?:\r?\n|$)", text)
        body = text[front.end():] if front else text
        if not body.strip():
            raise ValueError("Empty manuscript")
        prepare(body, dest)  # checks local visual paths and Mermaid restrictions
        if args.action == "validate":
            print("Chapter source and visual references valid")
            return
        if args.publish and dest.exists() and not args.replace:
            raise ValueError("Canonical source exists; use --replace after reviewing changes")
        if not args.publish:
            slug = chapter.get("canonical_slug", "introduction")
            dest = ROOT / ".local/drafts/book" / (slug + "." + args.lang + ".md")
            if dest.exists() and not args.replace:
                raise ValueError("Draft exists; use --replace to replace it")
        title = chapter["title_fa"] if args.lang == "fa" else chapter["title"]
        description = chapter.get("description_fa" if args.lang == "fa" else "description", title)
        front = ["---", "layout: book-chapter", "lang: " + args.lang, "book_id: llm-engineering",
                 "chapter_number: " + str(chapter["number"]), "book_order: " + str(chapter["number"]),
                 "book_status: " + ("published" if args.publish else "draft"),
                 "title: " + json.dumps(title, ensure_ascii=False),
                 "description: " + json.dumps(description, ensure_ascii=False),
                 "permalink: " + url, "nav_exclude: true", "---"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text("\n".join(front) + "\n" + body, encoding="utf-8")
        if args.publish:
            if args.lang == "fa":
                chapter.update(status_fa="published", url_fa=url, source_fa=path)
            else:
                chapter.update(status="published", status_en="published", url=url, source=path)
            BOOKS.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            from scripts.book import book_tracker
            book_tracker.OUT.write_text(book_tracker.render(), encoding="utf-8")
        print(dest.relative_to(ROOT))


if __name__ == "__main__":
    main()
