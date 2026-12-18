import importlib.util
import os
import sys
import types
import unittest
from unittest import mock

import numpy  # noqa: F401  (import before sys.modules is patched)

# Load nomic.py directly, bypassing the pymilvus.model package __init__
# (which imports heavy deps like onnxruntime).
_HERE = os.path.dirname(os.path.abspath(__file__))
_PATH = os.path.join(_HERE, "..", "src", "pymilvus", "model", "dense", "nomic.py")


def _load_module():
    fake_base = mock.MagicMock()
    fake_base.BaseEmbeddingFunction = object
    fake_utils = mock.MagicMock()
    with mock.patch.dict(sys.modules, {"pymilvus.model.base": fake_base, "pymilvus.model.utils": fake_utils}):
        spec = importlib.util.spec_from_file_location("nomic_module_under_test", _PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


class TestNomicEmbeddingFunction(unittest.TestCase):
    def setUp(self):
        self.calls = []

        def fake_text(**kwargs):
            self.calls.append(kwargs)
            return {"embeddings": [[0.0] * 768 for _ in kwargs["texts"]]}

        fake_nomic = types.ModuleType("nomic")
        fake_nomic.embed = types.SimpleNamespace(text=fake_text)
        patcher = mock.patch.dict(sys.modules, {"nomic": fake_nomic})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.fn = _load_module().NomicEmbeddingFunction()

    def test_encode_queries_uses_search_query(self):
        self.fn.encode_queries(["what is milvus"])
        self.assertEqual(self.calls[-1]["task_type"], "search_query")

    def test_encode_documents_uses_search_document(self):
        self.fn.encode_documents(["milvus is a vector database"])
        self.assertEqual(self.calls[-1]["task_type"], "search_document")

    def test_call_uses_configured_task_type(self):
        fn = _load_module().NomicEmbeddingFunction(task_type="clustering")
        fn(["text"])
        self.assertEqual(self.calls[-1]["task_type"], "clustering")


if __name__ == "__main__":
    unittest.main()
