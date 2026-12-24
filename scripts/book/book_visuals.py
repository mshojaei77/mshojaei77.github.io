"""Portable static representations for book visuals. No network access."""
import hashlib
import json
import re
import subprocess
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[2]
FENCE = re.compile(r"(?m)^\x60\x60\x60mermaid[ \t]*\r?\n([\s\S]*?)^\x60\x60\x60[ \t]*$", re.I)
IMAGE = re.compile(r'!\[([^\]]*)\]\(([^)\s]+)(\s+"[^"]*")?\)')

def local_asset(url, source):
    parsed = urlsplit(url)
    if parsed.scheme or parsed.netloc:
        return None
    path = (ROOT / unquote(parsed.path).lstrip("/") if parsed.path.startswith(("/", "assets/"))
            else source.parent / unquote(parsed.path)).resolve()
    if not path.is_relative_to(ROOT / "assets"):
        raise ValueError(f"Book image must resolve under assets/: {url}")
    if not path.is_file():
        raise ValueError(f"Missing book image: {url}")
    return path

def prepare(body, source, jobs=None):
    """Normalize image paths; optionally collect deterministic static-render jobs."""
    def diagram(m):
        text = m[1].strip()
        if len(text) > 25000 or re.search(r"%%\s*\{|^\s*---|<\s*/?[a-z]", text, re.I | re.M):
            raise ValueError("Mermaid configuration directives and HTML labels are disabled")
        name = "book-diagrams/" + hashlib.sha256(text.encode()).hexdigest() + ".png"
        if jobs is not None:
            jobs[name] = {"kind": "mermaid", "source": text}
        return f"![Mermaid diagram]({name})"
    def image(m):
        asset = local_asset(m[2], source)
        if asset is None:
            raise ValueError(f"Book exports require a local image: {m[2]}")
        if asset.suffix.lower() == ".gif":
            name = "book-diagrams/" + hashlib.sha256(asset.read_bytes()).hexdigest() + ".png"
            if jobs is not None:
                jobs[name] = {"kind": "gif", "source": str(asset)}
        else:
            name = asset.relative_to(ROOT).as_posix()
        return f"![{m[1]}]({name}{m[3] or ''})"
    return FENCE.sub(diagram, IMAGE.sub(image, body))

def render_jobs(jobs, directory):
    if not jobs:
        return
    manifest = directory / "visual-jobs.json"
    manifest.write_text(json.dumps(jobs), encoding="utf-8")
    subprocess.run(["node", str(ROOT / "scripts/book/render_book_visuals.cjs"),
                    str(manifest), str(directory)], cwd=ROOT, check=True)

if __name__ == "__main__":
    import sys
    found = any(FENCE.search(p.read_text(encoding="utf-8")) or
                re.search(r"\.gif(?:[)\x22'])", p.read_text(encoding="utf-8"), re.I)
                for p in (ROOT / "book").rglob("*.md"))
    if "--needs-browser" in sys.argv:
        print("true" if found else "false")
