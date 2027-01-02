import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from pymilvus.model.dense.onnx import OnnxEmbeddingFunction


class TestOnnxEmbeddingFunction(unittest.TestCase):
    def test_token_type_ids_follow_session_inputs(self):
        for needs_types in (True, False):
            with self.subTest(needs_types=needs_types):
                names = ["input_ids", "attention_mask"]
                if needs_types:
                    names.append("token_type_ids")
                session = Mock()
                session.get_inputs.return_value = [SimpleNamespace(name=name) for name in names]
                session.run.return_value = [np.array([[[3, 4], [5, 5]]])]

                def tokenize(text, *, return_token_type_ids, **kwargs):
                    tokens = {"input_ids": [42, 0], "attention_mask": [1, 0]}
                    if return_token_type_ids:
                        tokens["token_type_ids"] = [0, 0]
                    return tokens

                with patch(
                    "transformers.AutoTokenizer.from_pretrained", return_value=tokenize
                ), patch("transformers.AutoConfig.from_pretrained"), patch(
                    "huggingface_hub.hf_hub_download"
                ), patch(
                    "onnxruntime.InferenceSession", return_value=session
                ):
                    encoder = OnnxEmbeddingFunction()

                vector = encoder.encode_documents(["sample"])[0]
                inputs = session.run.call_args[0][1]
                self.assertEqual(set(inputs), set(names))
                if needs_types:
                    np.testing.assert_array_equal(inputs["token_type_ids"], [[0, 0]])
                    self.assertEqual(inputs["token_type_ids"].dtype, np.int64)
                np.testing.assert_allclose(vector, [0.6, 0.8])
