from typing import List, Optional

from pymilvus.model.base import BaseRerankFunction, RerankResult
from pymilvus.model.utils import import_cohere


class CohereRerankFunction(BaseRerankFunction):
    def __init__(self, model_name: str = "rerank-english-v3.0", api_key: Optional[str] = None, return_documents=True, **kwargs):
        import_cohere()
        import cohere

        self.model_name = model_name
        self.client = cohere.ClientV2(api_key)
        # `ClientV2.rerank` has no `return_documents` argument and never echoes documents back,
        # so keep the flag locally and resolve the text from the caller's documents instead.
        self.return_documents = return_documents
        self.rerank_config = dict(kwargs)


    def __call__(self, query: str, documents: List[str], top_k: int = 5) -> List[RerankResult]:
        co_results = self.client.rerank(
            query=query, documents=documents, top_n=top_k, model=self.model_name, **self.rerank_config)
        results = []
        for co_result in co_results.results:
            document_text = ""
            if self.return_documents is True:
                document_text = documents[co_result.index]
            results.append(
                RerankResult(
                    text=document_text,
                    score=co_result.relevance_score,
                    index=co_result.index,
                )
            )
        return results
