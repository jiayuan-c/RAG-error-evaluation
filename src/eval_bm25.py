from __future__ import annotations
"""
eval_bm25.py — run a set of test queries through the BM25 retriever and
save the top-k retrieved modules/chunks per query to a JSON file.

Usage:
    python eval_bm25.py \
        --modules data/chunks/modules.json \
        --queries queries.json \
        --out bm25_results.json \
        --top_k 5

Input `queries.json` shape (list of objects, gold fields optional):
[
  {
    "query_id": 2,
    "question": "How many credits does IT Security provide?",
    "gold_module": "INF-ITS",
    "gold_answer": "6 ECTS",
    "type": "lookup",
    "answerable": true
  },
  ...
]

Output `bm25_results.json` shape:
[
  {
    "query_id": 2,
    "question": "How many credits does IT Security provide?",
    "gold_module": "INF-ITS",
    "hit_at_5": true,          # only present if gold_module was supplied
    "top5": [
      {"rank": 1, "code": "...", "inf_code": "INF-ITS", "name": "...",
       "ects": 6, "score": 8.42},
      ...
    ]
  },
  ...
]

python src/eval_bm25.py --modules data/chunks/modules.json --queries data/.json --out bm25_results.json --top_k 5
"""


import argparse
import json
from pathlib import Path
from typing import Any

from retriever_bm25 import BM25Index


def load_queries(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text())
    if isinstance(data, dict):
        data = [data]
    return data


def is_hit(retrieved: list[dict[str, Any]], gold_module: str | list[str] | None) -> bool:
    """
    True if any gold_module code appears among the retrieved codes.
    gold_module may be a single code (str) or multiple acceptable codes (list) —
    e.g. an ambiguous question with several valid modules.
    """
    if not gold_module:
        return False
    gold_set = {gold_module} if isinstance(gold_module, str) else set(gold_module)
    gold_set = {g for g in gold_set if g}
    if not gold_set:
        return False
    retrieved_codes = {r.get("inf_code") or r.get("code") for r in retrieved}
    return bool(gold_set & retrieved_codes)


def run_eval(
    modules_path: Path,
    queries_path: Path,
    out_path: Path,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    index = BM25Index(modules_path)
    queries = load_queries(queries_path)

    results: list[dict[str, Any]] = []
    n_hits = 0
    n_with_gold = 0

    for q in queries:
        question = q.get("question", "")
        retrieved = index.search(question, top_k=top_k)

        top_k_entries = [
            {
                "rank": rank,
                "code": r.get("code"),
                "inf_code": r.get("inf_code"),
                "name": r.get("name"),
                "ects": r.get("ects"),
                "score": r.get("score"),
            }
            for rank, r in enumerate(retrieved, start=1)
        ]

        entry: dict[str, Any] = {
            "query_id": q.get("query_id"),
            "question": question,
            "gold_module": q.get("gold_module"),
            "type": q.get("type"),
            "answerable": q.get("answerable"),
            "top5": top_k_entries,
        }

        gold_module = q.get("gold_module")
        if gold_module:
            n_with_gold += 1
            hit = is_hit(retrieved, gold_module)
            entry["hit_at_5"] = hit
            n_hits += int(hit)

        results.append(entry)

    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))

    print(f"[BM25 eval] {len(queries)} queries -> {out_path}")
    if n_with_gold:
        print(f"[BM25 eval] Recall@{top_k}: {n_hits}/{n_with_gold} = {n_hits / n_with_gold:.2%}")

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate BM25 retrieval over a test query set.")
    parser.add_argument("--modules", type=Path, required=True, help="Path to modules.json (chunk corpus)")
    parser.add_argument("--queries", type=Path, required=True, help="Path to queries.json (test set)")
    parser.add_argument("--out", type=Path, default=Path("bm25_results.json"), help="Output JSON path")
    parser.add_argument("--top_k", type=int, default=5, help="Number of results to retrieve per query")
    args = parser.parse_args()

    run_eval(args.modules, args.queries, args.out, args.top_k)


if __name__ == "__main__":
    main()