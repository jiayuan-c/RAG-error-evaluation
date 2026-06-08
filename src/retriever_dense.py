import numpy as np
from index_io import Query

class DenseRetriever:
    name = "dense"
    def __init__(self, doc_embeddings: np.ndarray):
        self.doc = doc_embeddings         # already normalized (bge-m3 outputs normalized vectors)

    def search(self, query: Query, k: int = 10) -> list[tuple[int, float]]:
        if query.vec is None:
            raise ValueError("DenseRetriever needs query.vec (encode the query first)")
        scores = self.doc @ query.vec      # already normalized → dot product is cosine
        topk = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in topk]
