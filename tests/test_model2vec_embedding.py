import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np


class TestModel2VecEmbeddingFunction(unittest.TestCase):
    def test_load_local_directory(self):
        source = Path(__file__).resolve().parents[1] / "src/pymilvus/model/dense/model2vec_embed.py"
        spec = importlib.util.spec_from_file_location("model2vec_embed", source)
        module = importlib.util.module_from_spec(spec)
        model = mock.Mock()
        model.encode.return_value = np.array([[1.0, 2.0]])
        loader = mock.Mock(return_value=model)
        modules = {
            "pymilvus.model.base": SimpleNamespace(BaseEmbeddingFunction=object),
            "pymilvus.model.utils": SimpleNamespace(import_model2vec=lambda: None),
            "model2vec": SimpleNamespace(StaticModel=SimpleNamespace(from_pretrained=loader)),
        }
        with tempfile.TemporaryDirectory() as directory, mock.patch.dict(sys.modules, modules):
            spec.loader.exec_module(module)
            embedding = module.Model2VecEmbeddingFunction(Path(directory))
            loader.assert_called_once_with(Path(directory))
            self.assertEqual(embedding.dim, 2)
