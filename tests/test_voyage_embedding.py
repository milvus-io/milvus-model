import importlib.util
import os
import sys
import types
import unittest
from unittest import mock

import numpy  # noqa: F401  (import before sys.modules is patched)

# Load voyageai.py directly, bypassing the pymilvus.model package __init__
# (which imports heavy deps like onnxruntime).
_HERE = os.path.dirname(os.path.abspath(__file__))
_PATH = os.path.join(_HERE, "..", "src", "pymilvus", "model", "dense", "voyageai.py")


class _FakeClient:
    def __init__(self, api_key=None, **kwargs):
        self.calls = []

    def embed(self, **kwargs):
        self.calls.append(kwargs)
        return types.SimpleNamespace(embeddings=[[0.1] * 1024])


def _load_module():
    fake_base = mock.MagicMock()
    fake_base.BaseEmbeddingFunction = object
    fake_utils = mock.MagicMock()
    fake_voyageai = types.ModuleType("voyageai")
    fake_voyageai.Client = _FakeClient
    patches = {
        "pymilvus.model.base": fake_base,
        "pymilvus.model.utils": fake_utils,
        "voyageai": fake_voyageai,
    }
    with mock.patch.dict(sys.modules, patches):
        spec = importlib.util.spec_from_file_location("voyage_module_under_test", _PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        # The constructor imports voyageai at call time, so keep the fake around.
        module._fake_voyageai = fake_voyageai
    return module


class TestVoyageEmbeddingFunction(unittest.TestCase):
    def setUp(self):
        self.module = _load_module()
        patcher = mock.patch.dict(sys.modules, {"voyageai": self.module._fake_voyageai})
        patcher.start()
        self.addCleanup(patcher.stop)

    def _make(self, **kwargs):
        return self.module.VoyageEmbeddingFunction(api_key="k", **kwargs)

    def test_new_models_encode_documents(self):
        for name in ["voyage-3.5", "voyage-3.5-lite", "voyage-4", "voyage-4-lite", "voyage-4-large"]:
            fn = self._make(model_name=name)
            result = fn.encode_documents(["hello"])
            self.assertEqual(len(result), 1)
            self.assertEqual(len(result[0]), 1024)
            self.assertEqual(fn.dim, 1024)

    def test_new_model_custom_dimension(self):
        fn = self._make(model_name="voyage-4", dimension=512)
        fn.encode_queries(["hello"])
        self.assertEqual(fn.client.calls[0]["output_dimension"], 512)
        self.assertEqual(fn.dim, 512)

    def test_new_model_binary_embedding_type(self):
        fn = self._make(model_name="voyage-4", embedding_type="ubinary")
        self.assertEqual(fn.embedding_type, "ubinary")

    def test_existing_model_unchanged(self):
        fn = self._make(model_name="voyage-3-large")
        result = fn.encode_documents(["hello"])
        self.assertEqual(len(result[0]), 1024)
        self.assertEqual(fn.client.calls[0]["output_dimension"], 1024)
        with self.assertRaises(ValueError):
            self._make(model_name="voyage-3-large", dimension=300)

    def test_unknown_model_does_not_raise(self):
        fn = self._make(model_name="voyage-future-9")
        fn.encode_documents(["hello"])
        self.assertIsNone(fn.client.calls[0]["output_dimension"])


if __name__ == "__main__":
    unittest.main()
