"""Select the focused article lane conservatively; unknown changes run full CI."""
import json
import os
import re
import subprocess
from pathlib import Path

POST = re.compile(r"(?:(fa)/)?writing/(?!index\.md$)([a-z0-9]+(?:-[a-z0-9]+)*)\.md")
IMAGE = re.compile(r"assets/img/[^\\\n]+\.(?:png|jpe?g|webp|gif)", re.I)
FRONT = re.compile(r"\A---\r?\n(.*?)\r?\n---(?:\r?\n|$)", re.S)
RICH = re.compile(r"\{\{|\{%|<!--|<[A-Za-z][\w-]*(?:\s|/?>)|</[A-Za-z]", re.I)
KEYS = {"layout", "lang", "author", "article_kind", "show_article_header", "title",
        "description", "excerpt", "date", "last_modified_at", "permalink",
        "nav_exclude", "image", "feed", "tags", "published_article", "seo"}

def git(*args):
    return subprocess.check_output(["git", *args], text=True, encoding="utf-8")

def metadata(source):
    front = FRONT.match(source)
    if not front:
        return None
    fields = dict(re.findall(r"^([a-z_]+):[ \t]*(.*)$", front[1], re.M))
    return fields, source[front.end():]

def plain_post(path, source, old=None):
    match = POST.fullmatch(path)
    parsed = metadata(source)
    if not match or not parsed:
        return None
    fields, body = parsed
    lang, slug = ("fa" if match[1] else "en"), match[2]
    route = ("/fa" if lang == "fa" else "") + "/writing/" + slug + "/"
    if (set(fields) - KEYS or fields.get("layout") != "article"
            or fields.get("lang") != lang or fields.get("permalink") != route
            or not fields.get("title") or not fields.get("description")
            or RICH.search(body) or RICH.search(source[:len(source)-len(body)])):
        return None
    if old is not None:
        previous = metadata(old)
        if not previous or RICH.search(previous[1]):
            return None
        if any(previous[0].get(k) != fields.get(k) for k in ("layout", "lang", "permalink", "date")):
            return None
    return {"route": route, "lang": lang}

def classify(base):
    if not re.fullmatch(r"[0-9a-f]{40}", base or "") or base == "0"*40:
        return []
    entries = git("diff", "--name-status", "--no-renames", base, "HEAD").splitlines()
    routes, language_changed = [], False
    for entry in entries:
        status, path = entry.split("\t", 1)
        if status not in ("A", "M"):
            return []
        if POST.fullmatch(path):
            result = plain_post(path, Path(path).read_text(encoding="utf-8"),
                                git("show", f"{base}:{path}") if status == "M" else None)
            if not result:
                return []
            routes.append(result)
        elif path == "_data/languages.yml" and status == "M":
            language_changed = True
        elif status == "A" and IMAGE.fullmatch(path):
            continue
        else:
            return []
    if not routes:
        return []
    if language_changed:
        old = git("show", f"{base}:_data/languages.yml").rstrip()
        new = Path("_data/languages.yml").read_text(encoding="utf-8").rstrip()
        if not new.startswith(old + "\n"):
            return []
        addition = new[len(old):].strip()
        # Only append a single pair for the two changed articles. Other
        # translation migrations and mapping edits need full validation.
        pair = re.fullmatch(r'- en: "([^"]+)"\n  fa: "([^"]+)"\n  en_label: "[^"\n]+"\n  fa_label: "[^"\n]+"\n  hidden: true', addition)
        if not pair or {r["route"] for r in routes} != set(pair.groups()):
            return []
    return routes

def main():
    try:
        routes = classify(os.environ.get("BASE_SHA", ""))
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        print(f"Scope uncertain: {exc}; using full CI")
        routes = []
    mode = "article" if routes else "full"
    Path("/tmp/publication-article-routes.json").write_text(json.dumps(routes), encoding="utf-8")
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as out:
        out.write(f"mode={mode}\n")
    print(f"Publication validation lane: {mode}; changed article routes: {routes}")

if __name__ == "__main__":
    main()
