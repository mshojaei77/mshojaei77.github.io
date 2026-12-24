"""Bounded post-deployment smoke check for public discovery endpoints."""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urlsplit

BASE = "https://mshojaei77.github.io"
REPO = "mshojaei77/mshojaei77.github.io"
NS = {"s": "http://www.sitemaps.org/schemas/sitemap/0.9"}
ATOM = "{http://www.w3.org/2005/Atom}"


def get(path: str, attempts: int = 8) -> tuple[bytes, dict[str, str], int]:
    error: Exception | None = None
    for attempt in range(attempts):
        request = urllib.request.Request(BASE + path, headers={"Cache-Control": "no-cache", "Pragma": "no-cache", "User-Agent": "Publication-Production-Smoke/1.0"})
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                return response.read(), {k.lower(): v for k, v in response.headers.items()}, response.status
        except urllib.error.HTTPError as exc:
            error = exc
        except (urllib.error.URLError, TimeoutError) as exc:
            error = exc
        if attempt + 1 < attempts:
            time.sleep(min(5 * (attempt + 1), 20))
    raise RuntimeError(f"GET {path} failed after bounded retries: {error}")


def get_without_redirects(path: str, attempts: int = 4) -> tuple[bytes, dict[str, str], int]:
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None

    request = urllib.request.Request(BASE + path, headers={"Cache-Control": "no-cache", "Pragma": "no-cache", "User-Agent": "Publication-Production-Smoke/1.0"})
    opener = urllib.request.build_opener(NoRedirect())
    error: Exception | None = None
    for attempt in range(attempts):
        try:
            with opener.open(request, timeout=20) as response:
                return response.read(), {k.lower(): v for k, v in response.headers.items()}, response.status
        except urllib.error.HTTPError as exc:
            if exc.code not in {429, 500, 502, 503, 504} or attempt + 1 == attempts:
                return exc.read(), {k.lower(): v for k, v in exc.headers.items()}, exc.code
            error = exc
        except (urllib.error.URLError, TimeoutError) as exc:
            error = exc
            if attempt + 1 == attempts:
                raise RuntimeError(f"GET {path} without redirects failed after bounded retries: {error}") from exc
        if attempt + 1 < attempts:
            time.sleep(min(2 * (attempt + 1), 6))
    raise RuntimeError(f"GET {path} without redirects failed after bounded retries: {error}")


def assert_200(path: str) -> tuple[bytes, dict[str, str]]:
    body, headers, status = get(path)
    assert status == 200, f"{path}: HTTP {status}"
    print(f"PASS {path} HTTP {status} {headers.get('content-type', '')}")
    return body, headers


def robots_group(text: str, user_agent: str) -> list[str]:
    groups: dict[str, list[str]] = {}
    current: list[str] = []
    agents: list[str] = []
    def save() -> None:
        nonlocal agents, current
        for agent in agents:
            groups.setdefault(agent, []).extend(current)
        agents, current = [], []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or ":" not in line:
            continue
        name, value = (part.strip() for part in line.split(":", 1))
        if name.lower() == "user-agent":
            if current:
                save()
            agents.append(value.lower())
        elif agents:
            current.append(f"{name.lower()}:{value}")
    save()
    return groups.get(user_agent.lower(), groups.get("*", []))


class IndexablePage(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.lang = ""
        self.in_title = False
        self.title = ""
        self.canonicals: list[str] = []
        self.robots: list[str] = []
        self.links: list[str] = []
        self.icons: list[dict[str, str]] = []
        self.schemas: list[dict] = []
        self.in_jsonld = False
        self.jsonld = ""
        self.in_article_content = False
        self.article_text = ""
        self.in_byline = False
        self.active_time: dict[str, str] | None = None
        self.byline_times: list[dict[str, str]] = []
        self.byline_text = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        if tag == "a":
            self.links.append(values.get("href", "") or "")
        if tag == "article" and "article-content" in (values.get("class", "").split()):
            self.in_article_content = True
        if tag == "html":
            self.lang = values.get("lang", "") or ""
        elif tag == "title":
            self.in_title = True
        elif tag == "meta" and (values.get("name", "").lower() in {"robots", "googlebot", "bingbot"}):
            self.robots.append((values.get("content", "") or "").lower())
        elif tag == "link" and "canonical" in (values.get("rel", "").lower().split()):
            self.canonicals.append(values.get("href", "") or "")
        if tag == "link" and "icon" in (values.get("rel", "").lower().split()):
            self.icons.append({key: value or "" for key, value in values.items() if key in {"rel", "type", "sizes", "href"}})
        if tag == "p" and "article-byline" in (values.get("class", "").split()):
            self.in_byline = True
        elif self.in_byline and tag == "time":
            self.active_time = {"datetime": values.get("datetime", "") or "", "text": ""}
            self.byline_times.append(self.active_time)
        if tag == "script" and (values.get("type", "").lower() == "application/ld+json"):
            self.in_jsonld = True
            self.jsonld = ""

    def handle_data(self, data: str) -> None:
        if self.in_article_content:
            self.article_text += data
        if self.in_title:
            self.title += data
        if self.in_byline:
            self.byline_text += data
            if self.active_time is not None:
                self.active_time["text"] += data
        if self.in_jsonld:
            self.jsonld += data

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self.in_title = False
        elif tag == "time":
            self.active_time = None
        elif tag == "p" and self.in_byline:
            self.in_byline = False
        elif tag == "article" and self.in_article_content:
            self.in_article_content = False
        elif tag == "script" and self.in_jsonld:
            parsed = json.loads(self.jsonld)
            if isinstance(parsed, dict):
                self.schemas.append(parsed)
            elif isinstance(parsed, list):
                self.schemas.extend(item for item in parsed if isinstance(item, dict))
            self.in_jsonld = False


def schema_nodes(page: IndexablePage) -> list[dict]:
    nodes = []
    for schema in page.schemas:
        nodes.append(schema)
        if isinstance(schema.get("@graph"), list):
            nodes.extend(node for node in schema["@graph"] if isinstance(node, dict))
    return nodes


def main() -> None:
    sha = os.environ.get("DEPLOYMENT_SHA", "")
    created_at = os.environ.get("DEPLOYMENT_CREATED_AT", "")
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise RuntimeError("DEPLOYMENT_SHA must be the deployed 40-character commit SHA.")

    from scripts.seo.pages_deployment import successful_runs
    token = os.environ.get("GITHUB_TOKEN", "")
    if not token:
        raise RuntimeError("GITHUB_TOKEN with Actions read permission is required.")
    runs = successful_runs(REPO, token)
    if not runs:
        raise RuntimeError("No successful site deployment from main exists.")
    if runs[0]["head_sha"] != sha:
        print(f"SKIP superseded deployment {sha[:12]}; latest site commit is {runs[0]['head_sha'][:12]}.")
        return
    print(f"PASS deployed revision {sha}")

    required = ["/", "/fa/", "/writing/", "/fa/writing/", "/about", "/about/", "/fa/about/", "/about.html", "/roadmap.html", "/fa/roadmap/", "/admin/", "/fa/writing/document-parsing/"]
    pages = {}
    page_headers = {}
    for path in required:
        body, headers = assert_200(path)
        pages[path] = body
        page_headers[path] = headers

    # Accept both roadmap editions at the actual deployed GitHub Pages commit.
    for path, lang in (("/roadmap.html", "en"), ("/fa/roadmap/", "fa")):
        markup = pages[path].decode("utf-8")
        assert f'lang="{lang}"' in markup, f"{path}: wrong document language"
        assert all(f'class="{name}"' not in markup for name in ('roadmap-start', 'roadmap-stats', 'roadmap-updated')), f"{path}: removed introductory elements returned"
        assert '/assets/js/roadmap.js?v=3' in markup, f"{path}: missing updated roadmap navigation bundle"
        assert '/assets/css/roadmap.css?v=4' in markup, f"{path}: missing updated roadmap styling"
        assert 'roadmap-map__flow--sequential' in markup and 'roadmap-map__branch' not in markup, f"{path}: not a sequential learning map"
        assert 'id="roadmap-progress"' not in markup and all(f'class="{name}"' not in markup for name in ('roadmap-pager', 'roadmap-checkpoint', 'roadmap-defer')), f"{path}: removed controls returned"
        assert markup.count('class="roadmap-resource-list"') == 9, f"{path}: missing resource lists"
        for number in range(1, 11):
            assert f'id="{number}-' in markup, f"{path}: missing category {number}"
        assert markup.count('class="roadmap-map__node') == 10, f"{path}: not all roadmap stages are linked"
        assert 'hreflang="en"' in markup and 'hreflang="fa"' in markup, f"{path}: missing bilingual alternate links"
        print(f"PASS deployed {lang} roadmap: ten stages, start action, language alternates")

    _, _, about_direct_status = get_without_redirects("/about")
    assert about_direct_status == 200, f"/about must return HTTP 200 without a redirect, got {about_direct_status}"
    print("PASS /about returns HTTP 200 without a redirect")

    profile_expectations = {
        "/about/": {
            "lang": "en",
            "markers": ["2.5+ years", "Forward-Deployed AI Engineer", "LLM systems, agents and RAG", "I’m based in Iran", "These are calendar date ranges; some roles overlapped", "Nova Ventures and Alborz R&D are both current", "No Limits Market Ltd", "Applied AI Engineer - Financial Intelligence", "contract role", "Alpha Neuroscience", "Applied ML Engineer - Neuroscience", "145 GitHub stars and 29 forks on December 8, 2026", "30 judge-scored fluency cases across ten everyday domains", "14.7 million rows", "IELTS Academic, overall band score 7.0 (June 2026)", "B.Sc. Computer Engineering", "July 2026–present", "April 2025–present", "multichannel EEG", "authorization-aware data gateways"],
            "links": ["mailto:shojaei.dev@gmail.com", "https://www.linkedin.com/in/mshojaei77/", "https://github.com/mshojaei77", "https://huggingface.co/mshojaei77", "https://huggingface.co/mshojaei77/gemma-3n-E4B-persian", "https://huggingface.co/datasets/mshojaei77/PersianCorpus_merged", "https://huggingface.co/datasets/mshojaei77/persian-ocr-bench", "https://github.com/mshojaei77/open-notebook", "https://github.com/mshojaei77/invoice-to-pay-agent", "https://github.com/mshojaei77/ReActMCP", "https://github.com/mshojaei77/ParsiEval", "/work/invoice-to-pay-agent/", "/work/reactmcp/", "/work/parsieval/", "/work/", "/writing/", "/reading/", "/roadmap.html", "/lab/"],
        },
        "/fa/about/": {
            "lang": "fa",
            "markers": ["بیش از دو سال‌ونیم", "همکاری فنی در کنار تیم مشتری", "سامانه‌های LLM، عامل‌ها و RAG", "در ایران هستم", "تاریخ‌ها بازهٔ تقویمی هر موقعیت را نشان می‌دهند", "Nova Ventures و Alborz R&D هم‌اکنون هم‌زمان ادامه دارند", "همکاری قراردادی‌ام با No Limits Market Ltd", "Alpha Neuroscience", "در ۸ دسامبر ۲۰۲۶", "۳۰ نمونهٔ داوری‌شده در ده حوزه", "۱۴٫۷ میلیون ردیف", "IELTS Academic", "کارشناسی مهندسی کامپیوتر", "تحلیل گفتار و رسانه", "مجوز کار"],
            "links": ["mailto:shojaei.dev@gmail.com", "https://www.linkedin.com/in/mshojaei77/", "https://github.com/mshojaei77", "https://huggingface.co/mshojaei77", "https://huggingface.co/mshojaei77/gemma-3n-E4B-persian", "https://huggingface.co/datasets/mshojaei77/PersianCorpus_merged", "https://huggingface.co/datasets/mshojaei77/persian-ocr-bench", "https://github.com/mshojaei77/open-notebook", "https://github.com/mshojaei77/invoice-to-pay-agent", "https://github.com/mshojaei77/ReActMCP", "https://github.com/mshojaei77/ParsiEval", "/fa/work/invoice-to-pay-agent/", "/fa/work/reactmcp/", "/fa/work/parsieval/", "/fa/work/", "/fa/writing/", "/fa/reading/", "/fa/roadmap/", "/fa/lab/"],
        },
    }
    for path, expected in profile_expectations.items():
        source = pages[path].decode("utf-8")
        profile = IndexablePage()
        profile.feed(source)
        assert profile.lang == expected["lang"], f"{path}: language mismatch {profile.lang}"
        assert profile.canonicals == [BASE + path], f"{path}: canonical mismatch {profile.canonicals}"
        assert not profile.byline_text.strip(), f"{path}: profile unexpectedly has an article byline"
        profile_schema_types = {node.get("@type") for node in schema_nodes(profile)}
        assert {"WebPage", "ProfilePage"}.issubset(profile_schema_types), f"{path}: missing WebPage or ProfilePage schema"
        assert all(marker in profile.article_text for marker in expected["markers"]), f"{path}: missing profile content"
        assert all(link in profile.links for link in expected["links"]), f"{path}: missing profile link"
        assert "Building Production AI" not in profile.article_text, f"{path}: cancelled newsletter still advertised"
        assert "LLM Engineering in Action" not in profile.article_text, f"{path}: cancelled book still advertised"
        assert not any("linkedin.com/newsletters/" in link for link in profile.links), f"{path}: cancelled newsletter link remains"
        assert f'hreflang="en" href="{BASE}/about/"' in source
        assert f'hreflang="fa" href="{BASE}/fa/about/"' in source
        assert f'hreflang="x-default" href="{BASE}/about/"' in source
        assert "785" not in profile.article_text and "11-model" not in profile.article_text and "sub-250" not in profile.article_text
    print("PASS bilingual About profiles: canonical, language, content, and contact links")

    about_alias = IndexablePage()
    about_alias.feed(pages["/about"].decode("utf-8"))
    assert "text/html" in page_headers["/about"].get("content-type", "").lower()
    assert about_alias.lang == "en"
    assert about_alias.title.startswith("About Mohammad Shojaei")
    assert about_alias.canonicals == [BASE + "/about/"]
    assert not about_alias.byline_text.strip()
    assert not any("noindex" in directive for directive in about_alias.robots)
    assert b"Article moved" not in pages["/about"] and b'http-equiv="refresh"' not in pages["/about"].lower()
    assert "2.5+ years of professional experience" in about_alias.article_text
    assert "These are calendar date ranges; some roles overlapped" in about_alias.article_text
    assert "Nova Ventures and Alborz R&D are both current" in about_alias.article_text
    assert "Forward-Deployed AI Engineer" in about_alias.article_text
    assert "Applied AI Engineer - Financial Intelligence" in about_alias.article_text
    assert "Applied ML Engineer - Neuroscience" in about_alias.article_text
    assert "14.7 million rows" in about_alias.article_text
    assert "WebPage" in {node.get("@type") for node in schema_nodes(about_alias)}
    assert f'hreflang="en" href="{BASE}/about/"' in pages["/about"].decode("utf-8")
    assert f'hreflang="fa" href="{BASE}/fa/about/"' in pages["/about"].decode("utf-8")
    assert f'hreflang="x-default" href="{BASE}/about/"' in pages["/about"].decode("utf-8")

    legacy_about = IndexablePage()
    legacy_about.feed(pages["/about.html"].decode("utf-8"))
    assert legacy_about.lang == "en"
    assert legacy_about.canonicals == [BASE + "/about/"]
    assert not any("noindex" in directive for directive in legacy_about.robots)
    assert "About Mohammad Shojaei" in legacy_about.title
    assert "2.5+ years of professional experience" in legacy_about.article_text
    assert pages["/about"] == pages["/about.html"]
    assert b"window.location.pathname === '/about'" in pages["/about.html"]
    assert b"window.location.pathname === '/about.html'" in pages["/about.html"]
    assert b"window.location.replace('/about/'" in pages["/about.html"]

    sitemap, _ = assert_200("/sitemap.xml")
    sitemap_root = ET.fromstring(sitemap)
    sitemap_urls = {element.text for element in sitemap_root.findall("s:url/s:loc", NS) if element.text}
    sitemap_lastmod = {
        element.findtext("s:loc", namespaces=NS): element.findtext("s:lastmod", namespaces=NS) or ""
        for element in sitemap_root.findall("s:url", NS)
    }
    assert BASE + "/fa/writing/document-parsing/" in sitemap_urls
    assert BASE + "/fa/writing/document-parsing-fa-review-v7/" not in sitemap_urls
    assert not any("/admin/" in url for url in sitemap_urls)
    assert BASE + "/about/" in sitemap_urls and BASE + "/about" not in sitemap_urls and BASE + "/about.html" not in sitemap_urls
    print(f"PASS sitemap XML: {len(sitemap_urls)} canonical URLs")

    for canonical in sorted(sitemap_urls):
        parts = urlsplit(canonical)
        assert parts.scheme == "https" and parts.netloc == "mshojaei77.github.io" and not parts.query and not parts.fragment, canonical
        path = parts.path or "/"
        body = pages.get(path)
        headers = page_headers.get(path, {})
        if body is None:
            body, headers, status = get(path, attempts=4)
            assert status == 200, f"Sitemap URL {path}: HTTP {status}"
            pages[path] = body
            page_headers[path] = headers
        page = IndexablePage()
        page.feed(body.decode("utf-8"))
        assert page.canonicals == [canonical], f"{path}: canonical mismatch {page.canonicals}"
        assert page.title.strip(), f"{path}: missing title"
        expected_lang = "fa" if path == "/fa/" or path.startswith("/fa/") else "en"
        assert page.lang == expected_lang, f"{path}: expected lang={expected_lang}, got {page.lang!r}"
        assert not any("noindex" in directive for directive in page.robots), f"{path}: sitemap includes a noindex page"
        assert "noindex" not in headers.get("x-robots-tag", "").lower(), f"{path}: sitemap includes an X-Robots-Tag noindex page"
        assert page.icons == [{"rel": "icon", "type": "image/x-icon", "href": "/favicon.ico"}], f"{path}: invalid favicon declaration {page.icons}"
        websites = [node for node in schema_nodes(page) if node.get("@type") == "WebSite"]
        if path == "/":
            assert len(websites) == 1 and websites[0].get("name") == "Mohammad Shojaei" and websites[0].get("url") == BASE + "/", f"Root WebSite schema missing or inaccurate: {websites}"
        else:
            assert not websites, f"WebSite site-name markup should be declared at the domain root only: {path}"
        if re.fullmatch(r"/(?:fa/)?writing/(?:applied-ai|agent-engineering|model-engineering|ai-systems)-roadmap/", path):
            nodes = schema_nodes(page)
            companions = [node for node in nodes if node.get("@type") == "WebPage"]
            assert len(companions) == 1, f"{path}: expected one WebPage schema for a roadmap companion"
            assert not any(node.get("@type") == "BlogPosting" for node in nodes), f"{path}: roadmap companion must not advertise BlogPosting"
            assert companions[0].get("url") == canonical, f"{path}: wrong companion schema URL"
            modified = companions[0].get("dateModified", "")
            lastmod = sitemap_lastmod.get(canonical, "")
            assert modified and lastmod and lastmod[:10] == modified[:10], f"{path}: companion lastmod mismatch"
            other_path = path.removeprefix("/fa/") if path.startswith("/fa/") else "fa/" + path.lstrip("/")
            other_path = "/" + other_path.lstrip("/")
            assert f'href="{other_path}"' in body.decode("utf-8"), f"{path}: missing bilingual companion switch"
        elif re.fullmatch(r"/(?:fa/)?writing/[^/]+/", path):
            posts = [node for node in schema_nodes(page) if node.get("@type") == "BlogPosting"]
            assert len(posts) == 1, f"{path}: expected one BlogPosting schema"
            post = posts[0]
            published = post.get("datePublished", "")
            modified = post.get("dateModified", "")
            assert published and any(item["datetime"].startswith(published[:10]) for item in page.byline_times), f"{path}: visible publication date does not match BlogPosting"
            if path.startswith("/fa/"):
                assert "تاریخ انتشار" in page.byline_text, f"{path}: missing Persian publication-date label"
            else:
                assert "Published" in page.byline_text, f"{path}: missing publication-date label"
            if modified and modified[:10] != published[:10]:
                assert any(item["datetime"].startswith(modified[:10]) for item in page.byline_times), f"{path}: visible modification date does not match BlogPosting"
                if path.startswith("/fa/"):
                    assert "آخرین به‌روزرسانی" in page.byline_text, f"{path}: missing Persian modification-date label"
                else:
                    assert "Last updated" in page.byline_text, f"{path}: missing modification-date label"
            lastmod = sitemap_lastmod.get(canonical, "")
            assert lastmod and lastmod[:10] == (modified or published)[:10], f"{path}: sitemap lastmod does not match article dates"
    print(f"PASS production sitemap crawlability/indexability: {len(sitemap_urls)} URLs return canonical, titled, indexable HTML")

    feed, _ = assert_200("/feed.xml")
    ET.fromstring(feed)
    robots, _ = assert_200("/robots.txt")
    robots_text = robots.decode("utf-8")
    assert "Disallow: /admin/" in robots_text and BASE + "/sitemap.xml" in robots_text
    for agent in ("Googlebot", "Google-Extended", "bingbot", "DuckDuckBot", "DuckAssistBot", "OAI-SearchBot", "GPTBot", "ChatGPT-User", "PerplexityBot", "Perplexity-User", "ClaudeBot"):
        rules = robots_group(robots_text, agent)
        assert "disallow:/admin/" in rules, f"{agent} must inherit the Studio exclusion"
        assert "disallow:/" not in rules, f"{agent} must be allowed to crawl public content"
    print("PASS robots policy keeps the public site crawlable and Studio excluded")

    google, _ = assert_200("/google483b45b4cf9637cf.html")
    assert google == b"google-site-verification: google483b45b4cf9637cf.html"
    bing, _ = assert_200("/BingSiteAuth.xml")
    assert bing == b'<?xml version="1.0"?>\n<users>\n\t<user>2AA6B158D3D26282FB332CC19F0505F7</user>\n</users>'
    ET.fromstring(bing)
    print("PASS preserved Google and Bing verification bytes")

    discovery = json.loads(Path("_data/discovery.json").read_text(encoding="utf-8"))
    key = discovery["indexnow_key"]
    key_body, _ = assert_200(f"/{key}.txt")
    assert key_body == key.encode("ascii")
    assert BASE + f"/{key}.txt" not in sitemap_urls

    favicon, _ = assert_200("/assets/img/favicon.png")
    expected_favicon = Path("assets/img/favicon.png").read_bytes()
    assert favicon == expected_favicon
    assert favicon[:8] == bytes.fromhex("89504e470d0a1a0a") and int.from_bytes(favicon[16:20], "big") == 512 and int.from_bytes(favicon[20:24], "big") == 512
    print("PASS production PNG favicon bytes and dimensions")

    favicon_ico, _ = assert_200("/favicon.ico")
    expected_ico = Path("favicon.ico").read_bytes()
    assert favicon_ico == expected_ico, "Root favicon.ico differs from the deployed source"
    assert len(favicon_ico) >= 22 and favicon_ico[:4] == b"\x00\x00\x01\x00" and favicon_ico[4] >= 1
    sizes = {favicon_ico[6 + index * 16] or 256 for index in range(favicon_ico[4])}
    assert {16, 32, 48}.issubset(sizes), f"ICO should include 16, 32 and 48px images, got {sizes}"
    print("PASS production root ICO favicon bytes and dimensions")

    home = pages["/"].decode("utf-8")
    fa_home = pages["/fa/"].decode("utf-8")
    assert '<meta property="og:site_name" content="Mohammad Shojaei">' in home and '<meta property="og:site_name" content="Mohammad Shojaei">' in fa_home
    assert '/assets/js/analytics.js?v=1' in home
    assert 'data-goatcounter-site="mshojaei77"' in home
    analytics, _ = assert_200("/assets/js/analytics.js?v=1")
    assert b"count.v5.js" in analytics and b"script.integrity" in analytics and b"sha384-atnOLvQb9t+jTSipvd75X2yginT4PjVbqDdlJAmxMm+wYElFmeR6EmLP5bYeoRVQ" in analytics
    admin = pages["/admin/"].decode("utf-8")
    assert "/assets/js/analytics.js" not in admin and "noindex,nofollow,noarchive" in admin
    # Compare shipped code with the exact source checked out for this deployment.
    # HTML and asset URLs can be cached independently; a green Jekyll build is not enough.
    for source_path in ("admin/studio.js", "admin/studio-core.js"):
        expected = Path(source_path).read_bytes()
        live, _ = assert_200("/" + source_path + "?deployment=" + sha[:12])
        assert live == expected, f"Production Studio asset differs from deployed revision: {source_path}"
    source_html = Path("admin/index.html").read_text(encoding="utf-8")
    entry = re.search(r'<script type="module" src="(/admin/studio\.js\?v=\d+)"', source_html)
    assert entry and entry.group(1) in admin, "Production Studio HTML is not on the deployed release"
    print("PASS production Studio source and entrypoint match deployed revision")
    print("PASS analytics loader, official SRI pin and Studio tracking isolation")

    book = json.loads(Path("_data/books.json").read_text(encoding="utf-8"))["llm-engineering"]
    published = [c for c in book["chapters"] if c["status"] == "published"]
    paths = [book["home"], book["overview_fa"], *[c["url"] for c in published],
             *[c["url_fa"] for c in book["chapters"] if c.get("status_fa") == "published"]]
    for path in paths:
        body, _ = assert_200(path)
        markup = body.decode("utf-8")
        assert f'href="{BASE}{path}"' in markup, f"{path}: missing self canonical"
        if path.startswith("/book/"):
            assert "LLM Engineering in Action" in markup, f"{path}: missing book identity"
    by_number = {c["number"]: c for c in book["chapters"]}
    redirects = {f'/book/v31/{c["canonical_slug"]}.html': c["url"] for c in published if c["number"]}
    redirects.update({f"/book/ch{n}.html": by_number[target]["url"]
                      for n, target in {1: 4, 2: 7, 3: 1, 4: 8, 5: 12, 6: 13}.items()})
    for path, target in redirects.items():
        body, _ = assert_200(path)
        markup = body.decode("utf-8")
        assert f'content="0;url={target}"' in markup and f'href="{BASE}{target}"' in markup, path
        assert "noindex,nofollow" in markup, path
    for suffix, signature in (("pdf", b"%PDF-"), ("epub", b"PK")):
        body, _ = assert_200(f"/book/downloads/llm-engineering.{suffix}")
        assert body.startswith(signature), f"Invalid {suffix} download"
    print("PASS published book routes and PDF/EPUB downloads")

    if created_at:
        expected = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
        _, headers, _ = get("/")
        modified = parsedate_to_datetime(headers["last-modified"]).astimezone(timezone.utc)
        assert modified >= expected, f"Root Last-Modified {modified.isoformat()} predates deployment start {expected.isoformat()}"
        print(f"PASS production Last-Modified {modified.isoformat()} follows deployment start")


if __name__ == "__main__":
    main()
