"""
Extract recall and nDCG fields from a BM25 result JSON file.

Usage:
    python src/extract_recall_ndcg.py

Explicit paths:
    python src/extract_recall_ndcg.py \
        --input eval_results/bm25_results.json \
        --output eval_results/bm25_recall_ndcg.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


DEFAULT_INPUT_CANDIDATES = (
    Path("bm_25.json"),
    Path("eval_results/bm_25.json"),
    Path("eval_results/bm25_results.json"),
)
DEFAULT_OUTPUT = Path("eval_results/bm25_recall_ndcg.csv")


def default_input_path() -> Path:
    for path in DEFAULT_INPUT_CANDIDATES:
        if path.exists():
            return path
    return DEFAULT_INPUT_CANDIDATES[0]


def load_results(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        raise ValueError("Input JSON must be a list of result objects or a single result object.")
    return [item for item in data if isinstance(item, dict)]


def metric_field_names(results: list[dict[str, Any]]) -> list[str]:
    names: set[str] = set()
    for item in results:
        for key in item:
            key_lower = key.lower()
            if key_lower.startswith("recall") or key_lower.startswith("ndcg"):
                names.add(key)
    return sorted(names, key=lambda name: (not name.lower().startswith("recall"), name))


def extract_rows(results: list[dict[str, Any]]) -> tuple[list[str], list[dict[str, Any]]]:
    metric_fields = metric_field_names(results)
    fieldnames = ["query_id", "question", *metric_fields]
    rows: list[dict[str, Any]] = []

    for item in results:
        if not any(field in item for field in metric_fields):
            continue
        rows.append(
            {
                "query_id": item.get("query_id", ""),
                "question": item.get("question", ""),
                **{field: item.get(field, "") for field in metric_fields},
            }
        )

    return fieldnames, rows


def write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract recall and nDCG fields from BM25 JSON results.")
    parser.add_argument("--input", type=Path, default=default_input_path(), help="BM25 result JSON path.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output CSV path.")
    args = parser.parse_args()

    results = load_results(args.input)
    fieldnames, rows = extract_rows(results)
    write_csv(args.output, fieldnames, rows)

    metric_fields = fieldnames[2:]
    print(f"Read {len(results)} result records from {args.input}")
    print(f"Extracted fields: {', '.join(metric_fields) if metric_fields else '(none)'}")
    print(f"Wrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
