"""Identify successful deployments from the site publishing workflow."""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request


def api_json(url: str, token: str) -> dict:
    request = urllib.request.Request(url, headers={
        "Accept": "application/vnd.github+json",
        "Authorization": f"Bearer {token}",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "Publication-Pages/1.0",
    })
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            if error.code not in {429, 500, 502, 503, 504} or attempt == 2:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == 2:
                raise
        time.sleep(2 ** attempt)
    raise RuntimeError("GitHub API request did not complete.")


def successful_runs(repo: str, token: str, fetch=api_json) -> list[dict]:
    url = f"https://api.github.com/repos/{repo}/actions/workflows/publish-site.yml/runs?branch=main&status=success&per_page=100"
    runs = fetch(url, token).get("workflow_runs", [])
    return sorted(
        (r for r in runs if r.get("head_branch") == "main" and r.get("conclusion") == "success"
         and r.get("status") == "completed" and re.fullmatch(r"[0-9a-f]{40}", r.get("head_sha", ""))),
        key=lambda r: r["run_number"], reverse=True,
    )


if __name__ == "__main__":
    import os
    runs = successful_runs(os.environ["GITHUB_REPOSITORY"], os.environ["GITHUB_TOKEN"])
    if not runs:
        raise SystemExit("No successful site deployment exists.")
    print(runs[0]["head_sha"])
