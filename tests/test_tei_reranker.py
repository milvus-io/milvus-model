import importlib.util
import os
import sys
import types
import unittest
from unittest import mock

# Load tei.py directly, bypassing the pymilvus.model package __init__
# (which imports heavy deps like onnxruntime).
_HERE = os.path.dirname(os.path.abspath(__file__))
_PATH = os.path.join(_HERE, "..", "src", "pymilvus", "model", "reranker", "tei.py")


def _load_module():
    fake_base = types.ModuleType("pymilvus.model.base")
    fake_base.BaseRerankFunction = object
    fake_base.RerankResult = lambda text, score, index: types.SimpleNamespace(
        text=text, score=score, index=index
    )
    with mock.patch.dict(sys.modules, {"pymilvus.model.base": fake_base}):
        spec = importlib.util.spec_from_file_location("tei_module_under_test", _PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


class TestTEIRerankFunction(unittest.TestCase):
    def setUp(self):
        module = _load_module()
        self.fn = module.TEIRerankFunction("http://localhost:8080")
        self.fn._session = mock.Mock()
        self.fn._session.post.return_value.json.return_value = [
            {"index": i, "text": f"doc {i}", "score": 1 - i / 10} for i in range(10)
        ]
        self.documents = [f"doc {i}" for i in range(10)]

    def test_returns_top_k_results(self):
        self.assertEqual(len(self.fn("query", self.documents, top_k=8)), 8)
        self.assertEqual(len(self.fn("query", self.documents, top_k=2)), 2)

    def test_default_top_k_is_five(self):
        results = self.fn("query", self.documents)
        self.assertEqual([r.index for r in results], [0, 1, 2, 3, 4])


if __name__ == "__main__":
    unittest.main()
