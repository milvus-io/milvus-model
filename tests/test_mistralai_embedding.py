import importlib.util
import os
import sys
import types
import unittest
from unittest import mock

import numpy  # noqa: F401  (import before sys.modules is patched)

# Load mistralai.py directly, bypassing the pymilvus.model package __init__
# (which imports heavy deps like onnxruntime).
_HERE = os.path.dirname(os.path.abspath(__file__))
_PATH = os.path.join(_HERE, "..", "src", "pymilvus", "model", "dense", "mistralai.py")


def _load_module():
    fake_base = mock.MagicMock()
    fake_base.BaseEmbeddingFunction = object
    fake_utils = mock.MagicMock()
    with mock.patch.dict(sys.modules, {"pymilvus.model.base": fake_base, "pymilvus.model.utils": fake_utils}):
        spec = importlib.util.spec_from_file_location("mistralai_module_under_test", _PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


class TestMistralAIEmbeddingFunction(unittest.TestCase):
    def setUp(self):
        self.client_cls = mock.Mock()
        fake_mistralai = types.ModuleType("mistralai")
        fake_mistralai.Mistral = self.client_cls
        patcher = mock.patch.dict(sys.modules, {"mistralai": fake_mistralai})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.module = _load_module()

    def test_api_key_from_environment_reaches_client(self):
        with mock.patch.dict(os.environ, {"MISTRALAI_API_KEY": "env-key"}):
            fn = self.module.MistralAIEmbeddingFunction()
        self.assertEqual(fn.api_key, "env-key")
        self.client_cls.assert_called_once_with(api_key="env-key")

    def test_explicit_api_key_reaches_client(self):
        self.module.MistralAIEmbeddingFunction(api_key="explicit-key")
        self.client_cls.assert_called_once_with(api_key="explicit-key")

    def test_missing_api_key_raises(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ValueError):
                self.module.MistralAIEmbeddingFunction()


if __name__ == "__main__":
    unittest.main()
