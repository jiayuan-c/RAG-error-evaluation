"""
Run retriever_hybrid over the data/index/chunks.json and data/index/doc_embeddings.npy

Outputs:
  - JSON: top5 results per query, for each query calculating recall@5 and nDCG@5
  - TREC: top10 run file, one row per retrieved document
  - CSV: Recall and nDCG at 5, 10, and 20

Usage:
    python src/run_retrieval_hybrid.py --queries data/Benchmark1.json

Explicit output paths:
    python src/run_retrieval_hybrid.py \
        --queries data/Benchmark1.json \
        --out retrieval_results/hybrid_results_top5.json \
        --trec_out retrieval_results/hybrid_results_top10.trec \
        --metrics_out retrieval_results/hybrid_metrics.csv

Tunable fusion:
    python src/run_retrieval_hybrid.py \
        --queries data/Benchmark1.json \
        --dense_weight 0.6 \
        --bm25_weight 0.4 \
        --rrf_k 60 \
        --pool_size 50
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from encoder import encode
from index_io import Query, load_chunks, load_doc_embeddings
from retriever_bm25 import BM25Retriever
from retriever_dense import DenseRetriever
from retriever_hybrid import HybridRetriever

MAX_K = 20
TREC_K = 10
METRIC_KS = (5, 10, 20)


def load_queries(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = [data]
    return data


def gold_modules(query: dict[str, Any]) -> set[str]:
    gold = query.get("gold_module") or []
    if isinstance(gold, str):
        gold = [gold] if gold else []
    return {str(module_id) for module_id in gold if module_id}


def doc_id(chunk: dict[str, Any]) -> str:
    return str(chunk.get("inf_code") or chunk.get("code"))


def result_entry(rank: int, chunk: dict[str, Any], score: float) -> dict[str, Any]:
    return {
        "rank": rank,
        "code": chunk.get("code"),
        "inf_code": chunk.get("inf_code"),
        "name": chunk.get("name"),
        "ects": chunk.get("ects"),
        "score": round(float(score), 6),
    }


def recall_at(retrieved_doc_ids: list[str], relevant_doc_ids: set[str], k: int) -> float:
    if not relevant_doc_ids:
        return 0.0
    hits = len(set(retrieved_doc_ids[:k]) & relevant_doc_ids)
    return hits / len(relevant_doc_ids)


def ndcg_at(retrieved_doc_ids: list[str], relevant_doc_ids: set[str], k: int) -> float:
    if not relevant_doc_ids:
        return 0.0

    dcg = 0.0
    for rank, retrieved_id in enumerate(retrieved_doc_ids[:k], start=1):
        if retrieved_id in relevant_doc_ids:
            dcg += 1.0 / math.log2(rank + 1)

    ideal_hits = min(len(relevant_doc_ids), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg else 0.0


def write_trec_run(
    path: Path,
    run_rows: list[tuple[str, str, str, int, float, str]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"{qid} {q0} {document_id} {rank} {score:.6f} {run_name}"
        for qid, q0, document_id, rank, score, run_name in run_rows
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_metrics_csv(path: Path, metric_sums: dict[str, float], n_eval_queries: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "k", "value", "num_queries"])
        writer.writeheader()
        for metric in ("recall", "ndcg"):
            for k in METRIC_KS:
                name = f"{metric}@{k}"
                value = metric_sums[name] / n_eval_queries if n_eval_queries else 0.0
                writer.writerow(
                    {
                        "metric": metric,
                        "k": k,
                        "value": f"{value:.6f}",
                        "num_queries": n_eval_queries,
                    }
                )


def run_eval(
    queries_path: Path,
    out_path: Path,
    trec_out_path: Path,
    metrics_out_path: Path,
    top_k: int = MAX_K,
    *,
    dense_weight: float = 0.5,
    bm25_weight: float = 0.5,
    rrf_k: int = 60,
    pool_size: int = 50,
) -> list[dict[str, Any]]:
    chunks = load_chunks()
    dense = DenseRetriever(load_doc_embeddings())
    bm25 = BM25Retriever(chunks)
    retriever = HybridRetriever(
        dense,
        bm25,
        dense_weight=dense_weight,
        bm25_weight=bm25_weight,
        rrf_k=rrf_k,
        pool_size=pool_size,
    )
    queries = load_queries(queries_path)
    retrieval_depth = max(top_k, TREC_K, *METRIC_KS)

    question_texts = [q.get("question", "") for q in queries]
    query_vecs = encode(question_texts)

    results: list[dict[str, Any]] = []
    trec_rows: list[tuple[str, str, str, int, float, str]] = []
    metric_sums = {f"{metric}@{k}": 0.0 for metric in ("recall", "ndcg") for k in METRIC_KS}
    n_eval_queries = 0

    for q, vec in zip(queries, query_vecs):
        qid = str(q.get("query_id"))
        question = q.get("question", "")
        relevant_doc_ids = gold_modules(q)

        retrieved = retriever.search(Query(text=question, vec=vec), k=retrieval_depth)
        retrieved_doc_ids = [doc_id(chunks[idx]) for idx, _ in retrieved]

        top5_entries = [
            result_entry(rank, chunks[idx], score)
            for rank, (idx, score) in enumerate(retrieved[:5], start=1)
        ]

        for rank, (idx, score) in enumerate(retrieved[:TREC_K], start=1):
            trec_rows.append((qid, "Q0", doc_id(chunks[idx]), rank, float(score), "hybrid"))

        entry: dict[str, Any] = {
            "query_id": q.get("query_id"),
            "question": question,
            "gold_module": q.get("gold_module"),
            "type": q.get("type"),
            "answerable": q.get("answerable"),
            "top5": top5_entries,
        }

        if relevant_doc_ids:
            n_eval_queries += 1
            entry["hit_at_5"] = bool(set(retrieved_doc_ids[:5]) & relevant_doc_ids)
            entry["recall_at_5"] = round(recall_at(retrieved_doc_ids, relevant_doc_ids, 5), 6)
            entry["ndcg_at_5"] = round(ndcg_at(retrieved_doc_ids, relevant_doc_ids, 5), 6)
            for k in METRIC_KS:
                metric_sums[f"recall@{k}"] += recall_at(retrieved_doc_ids, relevant_doc_ids, k)
                metric_sums[f"ndcg@{k}"] += ndcg_at(retrieved_doc_ids, relevant_doc_ids, k)

        results.append(entry)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    write_trec_run(trec_out_path, trec_rows)
    write_metrics_csv(metrics_out_path, metric_sums, n_eval_queries)

    print(f"[Hybrid eval] {len(queries)} queries -> {out_path}")
    print(f"[Hybrid eval] TREC top{TREC_K} -> {trec_out_path}")
    print(f"[Hybrid eval] Metrics over {n_eval_queries} queries with gold -> {metrics_out_path}")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run and evaluate hybrid retrieval over the shared chunk index.")
    parser.add_argument("--queries", type=Path, required=True, help="Path to queries JSON.")
    parser.add_argument("--out", type=Path, default=Path("retrieval_results/hybrid_results_top5.json"))
    parser.add_argument("--trec_out", type=Path, default=Path("retrieval_results/hybrid_results_top10.trec"))
    parser.add_argument("--metrics_out", type=Path, default=Path("retrieval_results/hybrid_metrics.csv"))
    parser.add_argument(
        "--top_k",
        type=int,
        default=MAX_K,
        help=f"Internal retrieval depth; values below {MAX_K} are raised to {MAX_K} for metrics.",
    )
    parser.add_argument("--dense_weight", type=float, default=0.5)
    parser.add_argument("--bm25_weight", type=float, default=0.5)
    parser.add_argument("--rrf_k", type=int, default=60, help="RRF constant (higher = flatter fusion).")
    parser.add_argument("--pool_size", type=int, default=50, help="Candidates pulled from each retriever before fusion.")
    args = parser.parse_args()

    run_eval(
        args.queries,
        args.out,
        args.trec_out,
        args.metrics_out,
        args.top_k,
        dense_weight=args.dense_weight,
        bm25_weight=args.bm25_weight,
        rrf_k=args.rrf_k,
        pool_size=args.pool_size,
    )


if __name__ == "__main__":
    main()
