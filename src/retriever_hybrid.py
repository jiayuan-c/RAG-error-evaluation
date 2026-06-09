"""
retriever_hybrid.py - hybrid retrieval over modules.json.

Combines dense vector retrieval and BM25 sparse retrieval with weighted
reciprocal-rank fusion. The class follows the shared app contract:

    search(Query, k) -> list[tuple[chunk_index, score]]

Usage from the project root:
    python src/retriever_hybrid.py "machine learning"
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from chunk_utils import build_chunk_text, build_payload
from encoder import encode
from index_io import Query
from retriever_bm25 import BM25Retriever
from retriever_dense import DenseRetriever

MODULES_PATH = Path("data/chunks/modules.json")


class HybridRetriever:
    """Fuse dense and BM25 results into one ranking."""

    name = "hybrid"

    def __init__(
        self,
        dense: DenseRetriever,
        bm25: BM25Retriever,
        *,
        dense_weight: float = 0.5,
        bm25_weight: float = 0.5,
        rrf_k: int = 60,
        pool_size: int = 50,
    ) -> None:
        self.dense = dense
        self.bm25 = bm25
        self.dense_weight = dense_weight
        self.bm25_weight = bm25_weight
        self.rrf_k = rrf_k
        self.pool_size = pool_size

    def search(self, query: Query, k: int = 10) -> list[tuple[int, float]]:
        pool_k = max(k, self.pool_size)
        fused: dict[int, float] = {}

        self._add_rrf_scores(fused, self.dense.search(query, k=pool_k), self.dense_weight)
        self._add_rrf_scores(fused, self.bm25.search(query, k=pool_k), self.bm25_weight)

        ranked = sorted(fused.items(), key=lambda item: item[1], reverse=True)
        return [(int(i), float(score)) for i, score in ranked[:k]]

    def _add_rrf_scores(
        self,
        fused: dict[int, float],
        results: list[tuple[int, float]],
        weight: float,
    ) -> None:
        for rank, (chunk_index, _score) in enumerate(results, start=1):
            fused[chunk_index] = fused.get(chunk_index, 0.0) + weight / (self.rrf_k + rank)


def load_modules_as_chunks(modules_path: Path = MODULES_PATH) -> list[dict[str, Any]]:
    """Build app-compatible chunks directly from modules.json."""
    modules: list[dict[str, Any]] = json.loads(modules_path.read_text(encoding="utf-8"))
    chunks = []
    for mod in modules:
        text = build_chunk_text(mod)
        chunks.append(build_payload(mod, text))
    return chunks


def build_hybrid_from_modules(modules_path: Path = MODULES_PATH) -> tuple[list[dict[str, Any]], HybridRetriever]:
    """Create a hybrid retriever directly from modules.json for local testing."""
    chunks = load_modules_as_chunks(modules_path)
    doc_embeddings = encode([chunk["text"] for chunk in chunks])
    dense = DenseRetriever(doc_embeddings)
    bm25 = BM25Retriever(chunks)
    return chunks, HybridRetriever(dense, bm25)


def print_results(chunks: list[dict[str, Any]], results: list[tuple[int, float]], query: str) -> None:
    print(f"\nQuery: {query!r} -> {len(results)} hybrid result(s)")
    print("-" * 72)
    for chunk_index, score in results:
        chunk = chunks[chunk_index]
        print(
            f"[{score:.4f}] {chunk['code']} - {chunk['name']} "
            f"({chunk['ects']} ECTS, sem {chunk['semesters']}, {chunk['teaching_lang']})"
        )
        snippet = chunk["text"][:140].replace("\n", " ")
        print(f"         {snippet}...")


def main() -> None:
    query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "machine learning"
    chunks, retriever = build_hybrid_from_modules()
    q = Query(text=query, vec=encode([query])[0])
    print_results(chunks, retriever.search(q, k=5), query)


if __name__ == "__main__":
    main()
