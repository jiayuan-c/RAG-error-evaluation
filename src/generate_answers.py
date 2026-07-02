"""
generate_answers.py — feed the top-5 retrieved chunks from each of
eval_bm25.py / eval_dense.py / eval_hybrid.py into generator.generate(),
producing one combined JSON with a generated answer per method per query.

The eval_*.py result files only store chunk *metadata* (code, inf_code,
name, ects) to keep them small — this script looks up the full chunk
*text* from data/index/chunks.json (via inf_code, falling back to code)
before calling the generator, since generate() needs actual context.

Usage:
    python generate_answers.py \
        --bm25   src/bm25_results.json \
        --dense  src/dense_results.json \
        --hybrid src/hybrid_results.json \
        --out    src/generated_answers.json

You can pass any subset of --bm25/--dense/--hybrid (e.g. just --hybrid).

Output shape (one entry per query, one answer field per method present):
[
  {
    "query_id": 2,
    "question": "How many credits does IT Security provide?",
    "gold_module": "INF-ITS",
    "gold_answer": null,          # not in eval_*.py output; merge separately if needed
    "type": "lookup",
    "retrieved": {
      "bm25":   ["INF-PfTI", "INF-ITS"],
      "dense":  ["INF-ITS", "INF-PfTI"],
      "hybrid": ["INF-ITS", "INF-PfTI"]
    },
    "bm25_answer": "...",
    "dense_answer": "...",
    "hybrid_answer": "..."
  },
  ...
]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))  # add src/ to path

from index_io import load_chunks
from generator_ds import generate


def build_chunk_lookup(chunks: list[dict[str, Any]]) -> tuple[dict[str, str], dict[str, str]]:
    """inf_code -> text and code -> text lookups (inf_code preferred, usually unique)."""
    by_inf_code: dict[str, str] = {}
    by_code: dict[str, str] = {}
    for c in chunks:
        text = c.get("text", "")
        if c.get("inf_code"):
            by_inf_code[c["inf_code"]] = text
        if c.get("code"):
            by_code[c["code"]] = text
    return by_inf_code, by_code


def get_context_texts(
    top5: list[dict[str, Any]],
    by_inf_code: dict[str, str],
    by_code: dict[str, str],
) -> tuple[list[str], list[str]]:
    texts, missing = [], []
    for item in top5:
        inf_code, code = item.get("inf_code"), item.get("code")
        text = by_inf_code.get(inf_code) or by_code.get(code)
        if text:
            texts.append(text)
        else:
            missing.append(inf_code or code or "?")
    return texts, missing


def load_results(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text())


def run(
    sources: dict[str, Path],
    out_path: Path,
) -> list[dict[str, Any]]:
    chunks = load_chunks()
    by_inf_code, by_code = build_chunk_lookup(chunks)

    loaded = {method: load_results(path) for method, path in sources.items()}
    results_by_method_qid = {
        method: {r.get("query_id"): r for r in results}
        for method, results in loaded.items()
    }

    # union of all query_ids across the provided methods, in first-seen order
    all_qids: list[Any] = []
    seen = set()
    for results in loaded.values():
        for r in results:
            qid = r.get("query_id")
            if qid not in seen:
                seen.add(qid)
                all_qids.append(qid)

    output: list[dict[str, Any]] = []

    for qid in all_qids:
        # pull question/gold/type from whichever method has this query_id first
        base = next(
            (results_by_method_qid[m][qid] for m in sources if qid in results_by_method_qid[m]),
            {},
        )
        entry: dict[str, Any] = {
            "query_id": qid,
            "question": base.get("question"),
            "gold_module": base.get("gold_module"),
            "gold_answer": base.get("gold_answer"),  # usually not present in eval_*.py output
            "type": base.get("type"),
            "answerable": base.get("answerable"),
            "retrieved": {},
        }

        for method in sources:
            r = results_by_method_qid[method].get(qid)
            if r is None:
                continue

            top5 = r.get("top5", [])
            entry["retrieved"][method] = [item.get("inf_code") or item.get("code") for item in top5]

            texts, missing = get_context_texts(top5, by_inf_code, by_code)
            if missing:
                print(f"[generate] query_id={qid} method={method}: no chunk text found for {missing}")

            if not texts:
                answer = "(no retrieved context — generation skipped)"
            else:
                print(f"[generate] query_id={qid} method={method}: generating...")
                answer = generate(entry["question"], texts)

            entry[f"{method}_answer"] = answer

        output.append(entry)

    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False))
    print(f"[generate] Wrote {len(output)} queries x {len(sources)} methods -> {out_path}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate answers for each retrieval method's top-5 chunks.")
    parser.add_argument("--bm25", type=Path, default=None)
    parser.add_argument("--dense", type=Path, default=None)
    parser.add_argument("--hybrid", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("generated_answers.json"))
    args = parser.parse_args()

    sources = {
        name: path
        for name, path in (("bm25", args.bm25), ("dense", args.dense), ("hybrid", args.hybrid))
        if path is not None
    }
    if not sources:
        raise SystemExit("Provide at least one of --bm25/--dense/--hybrid.")

    run(sources, args.out)


if __name__ == "__main__":
    main()