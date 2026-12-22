import importlib.util
import os
import sys
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_PATH = os.path.join(_HERE, "..", "src", "pymilvus", "model", "reranker", "cross_encoder.py")


class _NewCrossEncoder:
    """sentence-transformers >= 4 signature: no `model_name`, no `default_activation_function`."""

    def __init__(self, model_name_or_path=None, *, device=None, activation_fn=None):
        self.model_name_or_path = model_name_or_path
        self.device = device
        self.activation_fn = activation_fn

    def predict(self, pairs, batch_size=32):
        return [float(len(doc)) for _, doc in pairs]


class _OldCrossEncoder:
    """sentence-transformers < 4 signature."""

    def __init__(self, model_name, device=None, default_activation_function=None):
        self.model_name_or_path = model_name
        self.device = device
        self.activation_fn = default_activation_function

    def predict(self, pairs, batch_size=32):
        return [float(len(doc)) for _, doc in pairs]


def _load_module(cross_encoder_cls):
    fake_base = mock.MagicMock()
    fake_base.BaseRerankFunction = object
    fake_base.RerankResult = lambda text, score, index: (text, score, index)
    fake_st = types.ModuleType("sentence_transformers")
    fake_st.cross_encoder = types.SimpleNamespace(CrossEncoder=cross_encoder_cls)
    patches = {
        "pymilvus.model.base": fake_base,
        "pymilvus.model.utils": mock.MagicMock(),
        "sentence_transformers": fake_st,
    }
    with mock.patch.dict(sys.modules, patches):
        spec = importlib.util.spec_from_file_location("cross_encoder_module_under_test", _PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module._fake_st = fake_st
    return module


class TestCrossEncoderRerankFunction(unittest.TestCase):
    def _make(self, cross_encoder_cls, **kwargs):
        module = _load_module(cross_encoder_cls)
        with mock.patch.dict(sys.modules, {"sentence_transformers": module._fake_st}):
            return module.CrossEncoderRerankFunction(model_name="some/model", **kwargs)

    def test_constructs_with_current_sentence_transformers_signature(self):
        fn = self._make(_NewCrossEncoder)
        self.assertEqual(fn.model.model_name_or_path, "some/model")
        # The default device="" must not reach torch as an invalid device string.
        self.assertIsNone(fn.model.device)

    def test_activation_fct_uses_activation_fn_on_new_versions(self):
        act = object()
        fn = self._make(_NewCrossEncoder, device="cpu", activation_fct=act)
        self.assertIs(fn.model.activation_fn, act)
        self.assertEqual(fn.model.device, "cpu")

    def test_activation_fct_uses_legacy_keyword_on_old_versions(self):
        act = object()
        fn = self._make(_OldCrossEncoder, activation_fct=act)
        self.assertEqual(fn.model.model_name_or_path, "some/model")
        self.assertIs(fn.model.activation_fn, act)

    def test_rerank_orders_by_score_and_honors_top_k(self):
        fn = self._make(_NewCrossEncoder)
        results = fn("q", ["a", "ccc", "bb"], top_k=2)
        self.assertEqual(results, [("ccc", 3.0, 1), ("bb", 2.0, 2)])


if __name__ == "__main__":
    unittest.main()
