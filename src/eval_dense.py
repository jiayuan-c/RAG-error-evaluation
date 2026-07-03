"""
eval_dense.py — run a set of test queries through the dense (bge-m3)
retriever and save the top-k retrieved chunks per query to a JSON file,
in the same shape as eval_bm25.py's output so the two are directly
comparable.

Prereqs (run once per corpus):
    python build_chunks.py --modules data/chunks/modules.json --out data/index/chunks.json
    python embed_chunks.py --chunks data/index/chunks.json --out data/index/doc_embeddings.npy

Usage:
    python src/eval_dense.py --modules data/chunks/modules.json --queries data/gold_example.json --out src/dense_results.json --top_k 5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # add src/ to path

from index_io import Query, load_chunks, load_doc_embeddings
from retriever_dense import DenseRetriever
from encoder import encode


def load_queries(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text())
    if isinstance(data, dict):
        data = [data]
    return data


def run_eval(queries_path: Path, out_path: Path, top_k: int = 5) -> list[dict[str, Any]]:
    chunks = load_chunks()
    doc_embeddings = load_doc_embeddings()
    retriever = DenseRetriever(doc_embeddings)

    queries = load_queries(queries_path)

    # encode all query texts in one batch for speed
    question_texts = [q.get("question", "") for q in queries]
    query_vecs = encode(question_texts)

    results: list[dict[str, Any]] = []
    n_hits = 0
    n_with_gold = 0

    for q, vec in zip(queries, query_vecs):
        query_obj = Query(text=q.get("question", ""), vec=vec)
        retrieved = retriever.search(query_obj, k=top_k)  # list[(chunk_idx, score)]

        top_k_entries = [
            {
                "rank": rank,
                "code": chunks[idx].get("code"),
                "inf_code": chunks[idx].get("inf_code"),
                "name": chunks[idx].get("name"),
                "ects": chunks[idx].get("ects"),
                "score": round(score, 4),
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

    print(f"[Dense eval] {len(queries)} queries -> {out_path}")
    if n_with_gold:
        print(f"[Dense eval] Recall@{top_k}: {n_hits}/{n_with_gold} = {n_hits / n_with_gold:.2%}")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate dense (bge-m3) retrieval over a test query set.")
    parser.add_argument("--queries", type=Path, required=True, help="Path to queries.json (test set)")
    parser.add_argument("--out", type=Path, default=Path("dense_results.json"), help="Output JSON path")
    parser.add_argument("--top_k", type=int, default=5, help="Number of results to retrieve per query")
    parser.add_argument(
        "--modules", type=Path, default=None,
        help="Unused by eval_dense.py — retrieval reads data/index/chunks.json + "
             "doc_embeddings.npy (built ahead of time via build_index.py). "
             "Kept as a no-op flag so the same CLI shape as eval_bm25.py doesn't error out.",
    )
    args = parser.parse_args()

    if args.modules is not None:
        print("[Dense eval] Note: --modules is ignored here; edit data/chunks/modules.json "
              "and rerun build_index.py to change the indexed corpus.")

    run_eval(args.queries, args.out, args.top_k)


if __name__ == "__main__":
    main()