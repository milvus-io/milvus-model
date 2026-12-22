import inspect
from typing import Any, List

from pymilvus.model.base import BaseRerankFunction, RerankResult
from pymilvus.model.utils import import_sentence_transformers


class CrossEncoderRerankFunction(BaseRerankFunction):
    def __init__(
        self,
        model_name: str = "",
        device: str = "",
        batch_size: int = 32,
        activation_fct: Any = None,
        **kwargs,
    ):
        import_sentence_transformers()
        import sentence_transformers

        if sentence_transformers is None:
            error_message = "sentence_transformer is not installed."
            raise ImportError(error_message)
        self.model_name = model_name
        self.device = device
        self.batch_size = batch_size
        self.activation_fct = activation_fct
        cross_encoder_cls = sentence_transformers.cross_encoder.CrossEncoder
        # sentence-transformers >= 4 renamed `model_name` -> `model_name_or_path` and
        # `default_activation_function` -> `activation_fn`, so pass the model positionally
        # and pick the activation keyword the installed version understands.
        init_kwargs = {"device": self.device or None}
        if activation_fct is not None:
            init_params = inspect.signature(cross_encoder_cls.__init__).parameters
            activation_key = (
                "activation_fn" if "activation_fn" in init_params else "default_activation_function"
            )
            init_kwargs[activation_key] = activation_fct
        self.model = cross_encoder_cls(model_name, **init_kwargs)

    def __call__(self, query: str, documents: List[str], top_k: int = 5) -> List[RerankResult]:
        query_document_pairs = [[query, doc] for doc in documents]
        scores = self.model.predict(query_document_pairs, batch_size=self.batch_size)

        ranked_order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        if top_k:
            ranked_order = ranked_order[:top_k]

        results = []
        for index in ranked_order:
            results.append(RerankResult(text=documents[index], score=scores[index], index=index))
        return results
