import math
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pymilvus.model.sparse import BM25EmbeddingFunction


class TestBM25Fit(unittest.TestCase):
    def setUp(self):
        self.model = BM25EmbeddingFunction(analyzer=str.split, corpus=["red red", "blue", "green"])

    def assert_original_embeddings(self):
        self.assertEqual(self.model.corpus_size, 3)
        self.assertEqual(self.model.avgdl, 4 / 3)
        self.assertEqual(self.model.dim, 3)
        idf = math.log(2.5 / 1.5)
        np.testing.assert_allclose(
            self.model.encode_queries(["green red"]).toarray(), [[idf, 0, idf]]
        )
        weight = 2 * 2.5 / (2 + 1.5 * (0.25 + 0.75 * 2 / (4 / 3)))
        np.testing.assert_allclose(
            self.model.encode_documents(["red red"]).toarray(), [[weight, 0, 0]]
        )

    def test_empty_corpus(self):
        with self.assertRaisesRegex(ValueError, "empty corpus"):
            self.model.fit([])
        self.assert_original_embeddings()

    def test_all_documents_filtered_out(self):
        def remove_stopwords(text):
            return [word for word in text.split() if word != "the"]

        self.model.analyzer = remove_stopwords
        with self.assertRaisesRegex(ValueError, "no terms"):
            self.model.fit(["the", "  ", "the the"])
        self.assert_original_embeddings()

    def test_empty_vocabulary_at_construction(self):
        with self.assertRaisesRegex(ValueError, "no terms"):
            BM25EmbeddingFunction(analyzer=str.split, corpus=["", "   "])

    def test_analyzer_error_preserves_loaded_model(self):
        def analyze(text):
            if text == "bad":
                raise RuntimeError("analysis failed")
            return text.split()

        with TemporaryDirectory() as directory:
            path = str(Path(directory) / "bm25.json")
            self.model.save(path)
            self.model = BM25EmbeddingFunction(analyzer=analyze)
            self.model.load(path)

        with self.assertRaisesRegex(RuntimeError, "analysis failed"):
            self.model.fit(["new", "bad"])
        self.assert_original_embeddings()

    def test_refit_counts_empty_documents_and_replaces_vocabulary(self):
        self.model.fit(["", "猫 猫 dog", "dog dog"])
        self.assertEqual(self.model.corpus_size, 3)
        self.assertEqual(self.model.avgdl, 5 / 3)
        self.assertEqual(self.model.dim, 2)
        queries = self.model.encode_queries(["red", "猫 猫"])
        self.assertEqual(queries.dtype, np.float32)
        np.testing.assert_allclose(queries.toarray(), [[0, 0], [2 * math.log(2.5 / 1.5), 0]])
        documents = self.model.encode_documents(["", "dog"])
        weight = 2.5 / (1 + 1.5 * (0.25 + 0.75 / (5 / 3)))
        np.testing.assert_allclose(documents.toarray(), [[0, 0], [0, weight]])
