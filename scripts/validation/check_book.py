"""Check book source, generated pages and optional PDF/EPUB editions."""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import argparse
import json
import posixpath
import re
import subprocess
import xml.etree.ElementTree as ET
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

from scripts.book.build_book import ROOT, FRONT, manuscript, published_chapters, edition_book


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.canonicals = []
        self.links = []
        self.lang = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "html":
            self.lang = attrs.get("lang")
        if tag == "link" and attrs.get("rel") == "canonical":
            self.canonicals.append(attrs.get("href"))
        if tag in {"a", "img"}:
            self.links.append(attrs.get("href") or attrs.get("src") or "")


def check_sources() -> dict:
    books = json.loads((ROOT / "_data/books.json").read_text(encoding="utf-8"))
    for book in books.values():
        chapters = book["chapters"]
        if book["home"] == "/book/":
            assert [c["number"] for c in chapters] == list(range(33))
            assert len(book["parts"]) == 10 and book["parts"][0]["first"] == 0
            specs = json.loads((ROOT / "_data/book_specs.json").read_text(encoding="utf-8"))
            assert [s["number"] for s in specs] == list(range(1, 33))
            assert len({c["id"] for c in chapters}) == 33
            for c in chapters:
                assert all(0 <= n < c["number"] for n in c.get("prerequisites", []))
                assert c["title_fa"] and c["status_fa"] in {"published", "planned"}
        numbers = [c["number"] for c in chapters]
        assert len(numbers) == len(set(numbers)), "Chapter numbers must be unique"
        orders = [c.get("order", c["number"]) for c in chapters]
        assert orders == sorted(set(orders)), "Chapter order must be unique and sorted"
        urls = set()
        for chapter in chapters:
            assert chapter["status"] in {"published", "planned"}
            if chapter["status"] == "planned":
                assert "url" not in chapter and "source" not in chapter
                continue
            url = chapter["url"]
            assert url not in urls and url.startswith(book["home"]), url
            urls.add(url)
            expected = "book/intro" if chapter["number"] == 0 else "book/" + chapter["canonical_slug"]
            assert chapter["source"] == expected + ".md", chapter["source"]
            assert url == "/" + expected + "/", url
            source = (ROOT / chapter["source"]).resolve()
            assert source.is_relative_to(ROOT) and source.is_file(), source
            text = source.read_text(encoding="utf-8-sig")
            front = FRONT.match(text)
            assert front and re.search(rf"(?m)^chapter_number: {chapter['number']}\s*$", front[1])
            assert re.search(r"""(?m)^book_status:\s*["']?published["']?\s*$""", front[1])
            assert re.search(r"(?m)^permalink: " + re.escape(url) + r"\s*$", front[1])
            for asset in re.findall(r'(?:src="|!\[[^\]]*\]\()(/assets/[^")]+)', text):
                assert (ROOT / asset.lstrip("/")).is_file(), asset
        manuscript(book)
    return books


def check_site(site: Path, books: dict) -> None:
    sitemap = (site / "sitemap.xml").read_text(encoding="utf-8")
    assert "/book/downloads/" not in sitemap, "Download files must stay out of the HTML sitemap"
    for book in books.values():
        persian = [c for c in book["chapters"] if c.get("status_fa") == "published"]
        routes = [book["home"], book["overview_fa"], *[c["url"] for c in published_chapters(book)],
                  *[c["url_fa"] for c in persian]]
        # Check registered historical aliases. Newly published chapters need
        # not have a historical URL or a versioned redirect.
        by_number = {c["number"]: c for c in book["chapters"]}
        redirects = {}
        for source in (ROOT / "redirects").glob("*.md"):
            front = FRONT.match(source.read_text(encoding="utf-8-sig"))
            if not front:
                continue
            old = re.search(r"(?m)^permalink:\s*(\S+)", front[1])
            target = re.search(r"(?m)^redirect_to:\s*(\S+)", front[1])
            if old and target and old[1].startswith(("/book/", "/fa/book/")):
                redirects[old[1]] = target[1]
        redirects.update({f"/book/ch{n}.html": by_number[target]["url"]
                          for n, target in {1: 4, 2: 7, 3: 1, 4: 8, 5: 12, 6: 13}.items()})
        for old_url, target in redirects.items():
            html = (site / old_url.lstrip("/")).read_text(encoding="utf-8")
            assert f'content="0;url={target}"' in html and 'noindex,nofollow' in html, old_url
        for route in routes:
            file = site / route.lstrip("/")
            if route.endswith("/"):
                file /= "index.html"
            page = Page()
            page.feed(file.read_text(encoding="utf-8"))
            assert page.canonicals == ["https://mshojaei77.github.io" + route], (route, page.canonicals)
            assert page.lang == ("fa" if route.startswith("/fa/") else "en")
            assert "https://mshojaei77.github.io" + route in sitemap, route
            for link in page.links:
                parsed = urlsplit(link)
                if parsed.scheme or parsed.netloc or not parsed.path.startswith("/"):
                    continue
                target = site / unquote(parsed.path).lstrip("/")
                if parsed.path.endswith("/"):
                    target /= "index.html"
                assert target.is_file(), (route, link)
        search = json.loads((site / book["home"].lstrip("/") / "search.json").read_text(encoding="utf-8"))
        assert {item["url"] for item in search} == {c["url"] for c in published_chapters(book)}
        assert all(item["text"].strip() for item in search)
        fa_search = json.loads((site / book["overview_fa"].lstrip("/") / "search.json").read_text(encoding="utf-8"))
        assert {item["url"] for item in fa_search} == {c["url_fa"] for c in persian}
        assert all(item["text"].strip() for item in fa_search)


def check_epub(path: Path, book: dict) -> None:
    with zipfile.ZipFile(path) as epub:
        names = set(epub.namelist())
        assert epub.infolist()[0].filename == "mimetype"
        assert epub.read("mimetype") == b"application/epub+zip"
        for name in names:
            if name.endswith((".xml", ".opf", ".xhtml")):
                ET.fromstring(epub.read(name))
        documents = {name: ET.fromstring(epub.read(name)) for name in names if name.endswith(".xhtml")}
        anchors = {name: {node.attrib["id"] for node in doc.iter() if "id" in node.attrib}
                   for name, doc in documents.items()}
        for name, doc in documents.items():
            for node in doc.iter():
                for attribute in ("href", "src"):
                    value = node.attrib.get(attribute, "")
                    link = urlsplit(value)
                    if not value or link.scheme or link.netloc:
                        continue
                    target = posixpath.normpath(posixpath.join(posixpath.dirname(name), unquote(link.path))) if link.path else name
                    assert target in names, (name, value)
                    if link.fragment and target in anchors:
                        assert unquote(link.fragment) in anchors[target], (name, value)
        container = ET.fromstring(epub.read("META-INF/container.xml"))
        opf = next(node.attrib["full-path"] for node in container.iter() if "full-path" in node.attrib)
        package = ET.fromstring(epub.read(opf))
        assert package.attrib.get("version") == "3.0"
        manifest = {n.attrib["id"]: n.attrib for n in package.iter() if n.tag.endswith("}item")}
        assert any("nav" in item.get("properties", "").split() for item in manifest.values())
        for node in package.iter():
            if node.tag.endswith("}itemref"):
                assert node.attrib["idref"] in manifest
        base = posixpath.dirname(opf)
        for item in manifest.values():
            name = posixpath.normpath(posixpath.join(base, unquote(item["href"])))
            assert name in names, name
        text = " ".join(epub.read(n).decode("utf-8") for n in names if n.endswith(".xhtml"))
        for chapter in published_chapters(book):
            assert chapter["title"] in text, chapter["title"]


def check_exports(directory: Path, books: dict, pdftext: str, language: str = "en") -> None:
    for book_id, book in books.items():
        book = edition_book(book, language)
        _, fingerprint = manuscript(book)
        stamp = json.loads((directory / "source.json").read_text(encoding="utf-8"))
        assert stamp == {"book": book_id, "sha256": fingerprint}, "Stale export"
        check_epub(directory / f"{book_id}.epub", book)
        pdf = directory / f"{book_id}.pdf"
        assert pdf.read_bytes().startswith(b"%PDF-")
        result = subprocess.run([pdftext, str(pdf), "-"], check=True, capture_output=True, text=True, encoding="utf-8")
        if language == "en":
            for chapter in published_chapters(book):
                assert chapter["title"] in result.stdout, chapter["title"]
        else:
            assert result.stdout.strip(), "Persian PDF has no extractable text"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path)
    parser.add_argument("--exports", type=Path)
    parser.add_argument("--pdftext", default="pdftotext")
    parser.add_argument("--language", choices=("en", "fa"), default="en")
    args = parser.parse_args()
    books = check_sources()
    if args.site:
        check_site(args.site, books)
    if args.exports:
        check_exports(args.exports, books, args.pdftext, args.language)
    print("Book checks passed.")
