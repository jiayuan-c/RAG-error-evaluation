"""
generate_answers.py — feed the top-5 retrieved chunks from each of
run_retrieval_bm25.py / run_retrieval_dense.py / run_retrieval_hybrid.py into generator.generate(),
producing one combined JSON with a generated answer per method per query.

The run_retrieval_*.py result files only store chunk *metadata* (code, inf_code,
name, ects) to keep them small — this script looks up the full chunk
*text* from data/index/chunks.json (via inf_code, falling back to code)
before calling the generator, since generate() needs actual context.

Usage:
    python src/generate_answers.py \
  --bm25 retrieval_results/bm25_results_top5.json --dense retrieval_results/dense_results_top5.json --hybrid retrieval_results/hybrid_results_top5.json \
  --gold data/Benchmark1.json \
  --out eval_results/generated_answers.json
  
  rerank:
  python src/generate_answers.py \
  --bm25 rerank_results/rerank_bm25_top3_results.json --dense rerank_results/rerank_dense_top3_results.json --hybrid rerank_results/rerank_hybrid_top3_results.json \
  --gold data/Benchmark1.json \
  --out rerank_results/rerank_top3_generated_answers.json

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
from generate_ds_cal import generate

def get_top_items(r: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the retrieved-items list regardless of whether the eval script
    named the field top3, top5, topk, etc."""
    for key in ("top5", "top3", "topk", "top_k", "top10"):
        if key in r:
            return r[key] or []
    return []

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
    """Build LLM-ready context strings, each prefixed with its module code
    (e.g. "[INF-ITS] ...") so the generator can cite the code in its answer.

    inf_code is preferred; falls back to code only when inf_code is missing
    (None/""), not merely falsy text.
    """
    texts, missing = [], []
    for item in top5:
        inf_code, code = item.get("inf_code"), item.get("code")

        text = by_inf_code.get(inf_code) if inf_code else None
        if text is None:
            text = by_code.get(code) if code else None

        display_code = inf_code or code or "UNKNOWN"

        if text:
            texts.append(f"[{display_code}] {text}")
        else:
            missing.append(display_code)
    return texts, missing


def load_results(path: Path) -> list[dict[str, Any]]:
    return json.loads(path.read_text())


def load_gold(path: Path | None) -> dict[Any, dict[str, Any]]:
    """Load the authoritative gold dataset (e.g. Benchmark1.json) keyed by query_id.

    This file is the source of truth for gold_answer / gold_module / question /
    type / answerable. The eval_*.py retrieval outputs often don't carry
    gold_answer at all (and may carry a stale/partial gold_module), so this
    should take priority whenever present.
    """
    if path is None:
        return {}
    data = json.loads(path.read_text())
    lookup: dict[Any, dict[str, Any]] = {}
    for q in data:
        qid = q.get("query_id")
        if qid is not None:
            lookup[qid] = q
    return lookup


def run(
    sources: dict[str, Path],
    out_path: Path,
    gold_path: Path | None = None,
) -> list[dict[str, Any]]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    chunks = load_chunks()
    by_inf_code, by_code = build_chunk_lookup(chunks)

    gold_by_qid = load_gold(gold_path)
    if gold_path is not None:
        print(f"[generate] Loaded {len(gold_by_qid)} gold entries from {gold_path}")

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
    missing_gold: list[Any] = []

    for qid in all_qids:
        # pull question/gold/type from whichever method has this query_id first
        base = next(
            (results_by_method_qid[m][qid] for m in sources if qid in results_by_method_qid[m]),
            {},
        )
        gold = gold_by_qid.get(qid)
        if gold_path is not None and gold is None:
            missing_gold.append(qid)

        entry: dict[str, Any] = {
            "query_id": qid,
            # prefer the authoritative gold file for these fields; fall back to
            # whatever the retrieval-eval output happened to carry
            "question": (gold or {}).get("question", base.get("question")),
            "gold_module": (gold or {}).get("gold_module", base.get("gold_module")),
            "gold_answer": (gold or {}).get("gold_answer", base.get("gold_answer")),
            "type": (gold or {}).get("type", base.get("type")),
            "answerable": (gold or {}).get("answerable", base.get("answerable")),
            "retrieved": {},
        }

        for method in sources:
            r = results_by_method_qid[method].get(qid)
            if r is None:
                continue

            #top5 = r.get("top5", [])
            top5 = get_top_items(r)
            entry["retrieved"][method] = [item.get("inf_code") or item.get("code") for item in top5]

            texts, missing = get_context_texts(top5, by_inf_code, by_code)
            if missing:
                print(f"[generate] query_id={qid} method={method}: no chunk text found for {missing}")

            if not texts:
                answer = "(no retrieved context — generation skipped)"
            else:
                print(f"[generate] query_id={qid} method={method}: generating...")
                try:
                    answer = generate(entry["question"], texts)
                except Exception as e:
                    print(f"[generate] ERROR query_id={qid} method={method}: {e}")
                    answer = None

            entry[f"{method}_answer"] = answer

        output.append(entry)

        # incremental save so a crash mid-run doesn't lose everything already generated
        out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False))

    if missing_gold:
        print(f"[generate] WARNING: {len(missing_gold)} query_ids not found in gold file: {missing_gold}")

    out_path.write_text(json.dumps(output, indent=2, ensure_ascii=False))
    print(f"[generate] Wrote {len(output)} queries x {len(sources)} methods -> {out_path}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate answers for each retrieval method's top-5 chunks.")
    parser.add_argument("--bm25", type=Path, default=None)
    parser.add_argument("--dense", type=Path, default=None)
    parser.add_argument("--hybrid", type=Path, default=None)
    parser.add_argument(
        "--gold",
        type=Path,
        default=None,
        help="Path to the authoritative gold dataset (e.g. Benchmark1.json). "
             "If given, gold_answer/gold_module/question/type/answerable are taken from here.",
    )
    parser.add_argument("--out", type=Path, default=Path("generated_answers.json"))
    args = parser.parse_args()

    sources = {
        name: path
        for name, path in (("bm25", args.bm25), ("dense", args.dense), ("hybrid", args.hybrid))
        if path is not None
    }
    if not sources:
        raise SystemExit("Provide at least one of --bm25/--dense/--hybrid.")

    run(sources, args.out, gold_path=args.gold)


if __name__ == "__main__":
    main()
