"""
eval_hybrid.py — run a set of test queries through the hybrid retriever
(dense + BM25, fused via weighted RRF) and save the top-k results per
query, in the same shape as eval_bm25.py / eval_dense.py so all three
are directly comparable.

Unlike retriever_hybrid.py's own build_hybrid_from_modules() (which
re-encodes the whole corpus from scratch every run), this script reuses
the prebuilt data/index/chunks.json + doc_embeddings.npy from
build_index.py — same pattern as eval_dense.py.

Prereqs (run once per corpus, or whenever modules.json changes):
    python build_index.py

Usage:
    python src/eval_hybrid.py --queries data/gold_example.json --out src/hybrid_results.json --top_k 5 
    python eval_hybrid.py --queries ... --dense_weight 0.6 --bm25_weight 0.4 --rrf_k 60
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))  # add src/ to path

from index_io import Query, load_chunks, load_doc_embeddings
from retriever_bm25 import BM25Retriever
from retriever_dense import DenseRetriever
from retriever_hybrid import HybridRetriever
from encoder import encode


def load_queries(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text())
    if isinstance(data, dict):
        data = [data]
    return data


def run_eval(
    queries_path: Path,
    out_path: Path,
    top_k: int = 5,
    *,
    dense_weight: float = 0.5,
    bm25_weight: float = 0.5,
    rrf_k: int = 60,
    pool_size: int = 50,
) -> list[dict[str, Any]]:
    chunks = load_chunks()
    doc_embeddings = load_doc_embeddings()

    dense = DenseRetriever(doc_embeddings)
    bm25 = BM25Retriever(chunks)
    retriever = HybridRetriever(
        dense, bm25,
        dense_weight=dense_weight, bm25_weight=bm25_weight,
        rrf_k=rrf_k, pool_size=pool_size,
    )

    queries = load_queries(queries_path)

    question_texts = [q.get("question", "") for q in queries]
    query_vecs = encode(question_texts)

    results: list[dict[str, Any]] = []
    n_hits = 0
    n_with_gold = 0

    for q, vec in zip(queries, query_vecs):
        query_obj = Query(text=q.get("question", ""), vec=vec)
        retrieved = retriever.search(query_obj, k=top_k)  # list[(chunk_idx, fused_score)]

        top_k_entries = [
            {
                "rank": rank,
                "code": chunks[idx].get("code"),
                "inf_code": chunks[idx].get("inf_code"),
                "name": chunks[idx].get("name"),
                "ects": chunks[idx].get("ects"),
                "score": round(score, 6),
            }
            for rank, (idx, score) in enumerate(retrieved, start=1)
        ]

        entry: dict[str, Any] = {
            "query_id": q.get("query_id"),
            "question": q.get("question", ""),
            "gold_module": q.get("gold_module"),
            "type": q.get("type"),
            "answerable": q.get("answerable"),
            "top5": top_k_entries,
        }

        gold_module = q.get("gold_module")
        if gold_module:
            n_with_gold += 1
            hit = any(
                e["inf_code"] == gold_module or e["code"] == gold_module
                for e in top_k_entries
            )
            entry["hit_at_5"] = hit
            n_hits += int(hit)

        results.append(entry)

    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))

    print(f"[Hybrid eval] {len(queries)} queries -> {out_path}")
    if n_with_gold:
        print(f"[Hybrid eval] Recall@{top_k}: {n_hits}/{n_with_gold} = {n_hits / n_with_gold:.2%}")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate hybrid (dense+BM25 RRF) retrieval over a test query set.")
    parser.add_argument("--queries", type=Path, required=True, help="Path to queries.json (test set)")
    parser.add_argument("--out", type=Path, default=Path("hybrid_results.json"), help="Output JSON path")
    parser.add_argument("--top_k", type=int, default=5, help="Number of results to retrieve per query")
    parser.add_argument("--dense_weight", type=float, default=0.5)
    parser.add_argument("--bm25_weight", type=float, default=0.5)
    parser.add_argument("--rrf_k", type=int, default=60, help="RRF constant (higher = flatter fusion)")
    parser.add_argument("--pool_size", type=int, default=50, help="Candidates pulled from each retriever before fusion")
    args = parser.parse_args()

    run_eval(
        args.queries, args.out, args.top_k,
        dense_weight=args.dense_weight, bm25_weight=args.bm25_weight,
        rrf_k=args.rrf_k, pool_size=args.pool_size,
    )


if __name__ == "__main__":
    main()