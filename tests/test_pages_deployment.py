
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import io
import unittest
import urllib.error
from unittest.mock import patch

from scripts.seo.pages_deployment import api_json, successful_runs


class PagesDeploymentTest(unittest.TestCase):
    def test_retries_transient_github_failure(self):
        error = urllib.error.HTTPError("https://example.invalid", 503, "Unavailable", {}, None)
        with patch("scripts.seo.pages_deployment.urllib.request.urlopen", side_effect=[error, io.BytesIO(b'{"ok":true}')]) as request:
            with patch("scripts.seo.pages_deployment.time.sleep") as sleep:
                self.assertEqual(api_json("https://example.invalid", "test"), {"ok": True})
        self.assertEqual(request.call_count, 2)
        sleep.assert_called_once_with(1)

    def test_does_not_retry_forbidden(self):
        error = urllib.error.HTTPError("https://example.invalid", 403, "Forbidden", {}, None)
        with patch("scripts.seo.pages_deployment.urllib.request.urlopen", side_effect=error) as request:
            with self.assertRaises(urllib.error.HTTPError):
                api_json("https://example.invalid", "test")
        self.assertEqual(request.call_count, 1)

    def test_only_successful_main_deployments_are_selected(self):
        runs = [
            {"id": 1, "run_number": 1, "head_branch": "main", "status": "completed", "conclusion": "success", "head_sha": "a" * 40},
            {"id": 2, "run_number": 2, "head_branch": "other", "status": "completed", "conclusion": "success", "head_sha": "b" * 40},
            {"id": 3, "run_number": 3, "head_branch": "main", "status": "completed", "conclusion": "failure", "head_sha": "c" * 40},
        ]
        self.assertEqual([r["id"] for r in successful_runs("owner/repo", "test", lambda *_: {"workflow_runs": runs})], [1])


if __name__ == "__main__":
    unittest.main()
