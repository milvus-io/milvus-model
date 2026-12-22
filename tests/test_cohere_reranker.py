import importlib.util
import os
import sys
import types
import unittest
from unittest import mock

_HERE = os.path.dirname(os.path.abspath(__file__))
_PATH = os.path.join(_HERE, "..", "src", "pymilvus", "model", "reranker", "cohere.py")


class _FakeClientV2:
    """Mimics cohere.ClientV2.rerank: no `return_documents`, results carry no document."""

    def __init__(self, api_key=None):
        self.calls = []

    def rerank(self, *, model, query, documents, top_n=None, max_tokens_per_doc=None):
        self.calls.append(
            {"model": model, "query": query, "documents": documents, "top_n": top_n}
        )
        order = [1, 0][:top_n]
        scores = {1: 0.9, 0: 0.4}
        return types.SimpleNamespace(
            results=[types.SimpleNamespace(index=i, relevance_score=scores[i]) for i in order]
        )


def _load_module():
    fake_base = mock.MagicMock()
    fake_base.BaseRerankFunction = object
    fake_base.RerankResult = lambda text, score, index: (text, score, index)
    fake_cohere = types.ModuleType("cohere")
    fake_cohere.ClientV2 = _FakeClientV2
    patches = {
        "pymilvus.model.base": fake_base,
        "pymilvus.model.utils": mock.MagicMock(),
        "cohere": fake_cohere,
    }
    with mock.patch.dict(sys.modules, patches):
        spec = importlib.util.spec_from_file_location("cohere_rerank_module_under_test", _PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module._fake_cohere = fake_cohere
    return module


class TestCohereRerankFunction(unittest.TestCase):
    def setUp(self):
        self.module = _load_module()
        patcher = mock.patch.dict(sys.modules, {"cohere": self.module._fake_cohere})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.docs = ["first doc", "second doc"]

    def test_return_documents_true_fills_text_from_input(self):
        fn = self.module.CohereRerankFunction(api_key="k")
        results = fn("q", self.docs, top_k=2)
        self.assertEqual(results, [("second doc", 0.9, 1), ("first doc", 0.4, 0)])

    def test_return_documents_false_leaves_text_empty(self):
        fn = self.module.CohereRerankFunction(api_key="k", return_documents=False)
        results = fn("q", self.docs, top_k=1)
        self.assertEqual(results, [("", 0.9, 1)])

    def test_return_documents_not_forwarded_to_client(self):
        fn = self.module.CohereRerankFunction(api_key="k")
        fn("q", self.docs, top_k=1)
        self.assertEqual(fn.client.calls[0]["top_n"], 1)


if __name__ == "__main__":
    unittest.main()
