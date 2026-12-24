import math
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1] / "book/chapters"

def load_example(file, name):
    text = next(ROOT.glob("*-" + file)).read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)\n```", text, re.S)
    code = next(b for b in blocks if "def " + name + "(" in b)
    namespace = {}
    exec(compile(code, file, "exec"), namespace)
    return namespace

class RetrievalExamples(unittest.TestCase):
    def test_ideal_includes_missed_documents(self):
        metric = load_example("embeddings-search.md", "ndcg_at_k")["ndcg_at_k"]
        self.assertAlmostEqual(metric(["b"], {"a": 3, "b": 1}, 1), 1 / 7)
        self.assertEqual(metric([], {"a": 3}, 2), 0)

    def test_authorization_and_revocation(self):
        rag = load_example("rag.md", "rag")["rag"]
        candidates = [{"id": "a", "text": "allowed"}, {"id": "b", "text": "private"}]
        seen = []
        def generate(question, context):
            seen.append(dict(context))
            return "answer", ["a", "b"]
        result = rag("q", "tenant", lambda q, t: candidates,
                     lambda t, key: key == "a", generate, lambda a, text: True)
        self.assertEqual(seen, [{"a": "allowed"}])
        self.assertEqual(result["citations"], ["a"])
        calls = iter([True, False])
        result = rag("q", "tenant", lambda q, t: candidates[:1],
                     lambda t, key: next(calls), generate, lambda a, text: True)
        self.assertEqual(result["citations"], [])

if __name__ == "__main__":
    unittest.main()
