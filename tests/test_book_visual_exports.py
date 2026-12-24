
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
"""Exercise portable book visuals using disposable, non-published fixtures."""
import base64
import os
import subprocess
import tempfile
import zipfile
from pathlib import Path
from scripts.book.book_visuals import ROOT, prepare, render_jobs

GIF = base64.b64decode("R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7")


def main():
    with tempfile.TemporaryDirectory(dir=ROOT / "assets", prefix="visual-test-") as assets:
        gif = Path(assets) / "animation.gif"
        gif.write_bytes(GIF)
        source = ROOT / "book/chapters/00-fixture.md"
        fence = chr(96) * 3
        body = (f"{fence}mermaid\nflowchart LR\n A[Input] --> B[Output]\n{fence}\n\n"
                f"![Animation](/{gif.relative_to(ROOT).as_posix()} \"Example\")\n")
        jobs = {}
        content = prepare(body, source, jobs)
        assert len(jobs) == 2 and "mermaid" not in content
        with tempfile.TemporaryDirectory(prefix="book-export-test-") as temp:
            directory = Path(temp)
            render_jobs(jobs, directory)
            for name in jobs:
                assert (directory / name).read_bytes().startswith(b"\x89PNG")
            manuscript = directory / "fixture.md"
            manuscript.write_text("# Visual fixture\n\n" + content, encoding="utf-8")
            for ext, options in (("epub", ["--to=epub3"]), ("pdf", ["--pdf-engine=typst"])):
                output = directory / ("fixture." + ext)
                subprocess.run(["pandoc", str(manuscript), "--standalone",
                                "--resource-path", str(directory), *options, "-o", str(output)],
                               check=True)
                if ext == "pdf":
                    assert output.read_bytes().startswith(b"%PDF")
                else:
                    with zipfile.ZipFile(output) as epub:
                        assert any(n.endswith(".png") for n in epub.namelist())
    print("Visual PDF and EPUB fixture exports passed.")


if __name__ == "__main__":
    main()
