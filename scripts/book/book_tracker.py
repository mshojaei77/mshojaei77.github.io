"""Render the authoring tracker from the V3.1 curriculum and existing handoffs."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs/book/authoring-tracker.md"
BATCHES = ({3, 5, 6, 9}, {2, 10}, {11, 14, 15})


def render():
    book = json.loads((ROOT / "_data/books.json").read_text(encoding="utf-8"))["llm-engineering"]
    specs = {s["number"]: s for s in json.loads(
        (ROOT / "_data/book_specs.json").read_text(encoding="utf-8"))}
    lines = [
        "# V3.1 authoring tracker",
        "",
        "Generated view of the existing curriculum and chapter specifications. "
        "Edit the source metadata for status, prerequisites and remaining work. "
        "Regenerate with `python scripts/book/book_tracker.py --write`.",
        "",
        "Batch 1 completes the foundational drafts. Batch 2 completes foundational "
        "coverage. Batch 3 completes retrieval engineering. Other unpublished "
        "chapters remain planned. Chapters 22 and 23 have been published.",
        "",
        "| Chapter | English | Persian | Handoff | Reusable material | Remaining work | Priority | Prerequisites |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for chapter in book["chapters"]:
        n = chapter["number"]
        spec = specs.get(n, {})
        label = f"{n} Â· {chapter['title']}" if n else "Introduction"
        en = chapter.get("status_en", chapter["status"])
        fa = chapter.get("status_fa", "planned")
        handoff = ROOT / f"docs/book/writer-handoffs/chapter-{n:02}.md"
        link = f"[Package](writer-handoffs/chapter-{n:02}.md)" if handoff.is_file() else "â€”"
        material = chapter.get("source") or spec.get("migration_excerpt") or "â€”"
        if material != "â€”":
            material = f"[Source](../../{material})"
        work = "; ".join(spec.get("missing_sections", []))
        if en == "published":
            work = "Persian translation pending" if fa != "published" else "â€”"
        elif not work:
            work = "Author and review against specification"
        priority = next((f"Batch {i}" for i, batch in enumerate(BATCHES, 1) if n in batch),
                        "Published" if en == "published" else "Planned")
        deps = ", ".join(map(str, chapter.get("prerequisites", []))) or "â€”"
        lines.append(f"| {label} | {en} | {fa} | {link} | {material} | {work} | {priority} | {deps} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = render()
    if args.write:
        OUT.write_text(result, encoding="utf-8")
    else:
        print(result, end="")
