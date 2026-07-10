#!/usr/bin/env python3
"""
failure_distribution.py

Reads a RAG-evaluation JSON file (list of query records, each with a
"judgments" dict keyed by retrieval method, each judgment having
"correct" (bool) and "cites_gold_module" (bool)), and produces a
failure-distribution table per method:

    OK          -> judgment["correct"] is True
    Retrieval   -> judgment["cites_gold_module"] is False
                   (the right module was never retrieved, so generation
                   never had a chance)
    Generation  -> judgment["cites_gold_module"] is True
                   but judgment["correct"] is False
                   (right module retrieved, answer still wrong)

Usage:
    python failure_distribution.py results.json
    python src/failure_distribution.py eval_results/judged_answers.json --csv eval_results/out.csv
    python failure_distribution.py results.json --markdown
    python src/failure_distribution.py eval_results/judged_answers.json --detail
rerank
    python src/failure_distribution.py rerank_results/rerank_top3_llm_judged_answers.json --csv rerank_results/rerank_out.csv
"""

import argparse
import json
import sys
from collections import defaultdict


def classify(judgment: dict) -> str:
    """Return one of 'ok', 'retrieval', 'generation' for a single judgment."""
    correct = judgment.get("correct", False)
    cites_gold = judgment.get("cites_gold_module", False)

    if correct:
        return "ok"
    if not cites_gold:
        return "retrieval"
    return "generation"


def analyze(records: list) -> dict:
    """
    Returns:
        {
          method: {"ok": n, "retrieval": n, "generation": n, "total": n}
        }
    """
    counts = defaultdict(lambda: {"ok": 0, "retrieval": 0, "generation": 0, "total": 0})

    for rec in records:
        judgments = rec.get("judgments", {})
        for method, judgment in judgments.items():
            if judgment is None:
                continue
            bucket = classify(judgment)
            counts[method][bucket] += 1
            counts[method]["total"] += 1

    return counts


def pct(n: int, total: int) -> float:
    return round(100.0 * n / total, 1) if total else 0.0


def build_table(counts: dict):
    """Returns list of row dicts, sorted by method name."""
    rows = []
    for method in sorted(counts.keys()):
        c = counts[method]
        total = c["total"]
        rows.append({
            "method": method,
            "n": total,
            "ok_n": c["ok"],
            "ok_pct": pct(c["ok"], total),
            "retrieval_n": c["retrieval"],
            "retrieval_pct": pct(c["retrieval"], total),
            "generation_n": c["generation"],
            "generation_pct": pct(c["generation"], total),
        })
    return rows


def print_table(rows):
    header = f'{"Method":<10} {"N":>5} {"OK%":>8} {"Retrieval%":>12} {"Generation%":>13}'
    print(header)
    print("-" * len(header))
    for r in rows:
        print(f'{r["method"]:<10} {r["n"]:>5} '
              f'{r["ok_pct"]:>7.1f}% {r["retrieval_pct"]:>11.1f}% {r["generation_pct"]:>12.1f}%')

    # verdict: does retrieval dominate generation, summed/averaged across methods?
    total_retrieval = sum(r["retrieval_n"] for r in rows)
    total_generation = sum(r["generation_n"] for r in rows)
    total_fail = total_retrieval + total_generation
    if total_fail:
        print()
        r_share = pct(total_retrieval, total_fail)
        g_share = pct(total_generation, total_fail)
        print(f"Across all methods, of {total_fail} total failures: "
              f"{total_retrieval} ({r_share}%) are retrieval failures, "
              f"{total_generation} ({g_share}%) are generation failures.")
        if total_retrieval > total_generation:
            print("=> Retrieval failures dominate.")
        elif total_generation > total_retrieval:
            print("=> Generation failures dominate.")
        else:
            print("=> Retrieval and generation failures are tied.")


def print_markdown(rows):
    print("| Method | N | OK% | Retrieval% | Generation% |")
    print("|---|---|---|---|---|")
    for r in rows:
        print(f'| {r["method"]} | {r["n"]} | {r["ok_pct"]}% | {r["retrieval_pct"]}% | {r["generation_pct"]}% |')


def write_csv(rows, path):
    import csv
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "n", "ok_n", "ok_pct", "retrieval_n", "retrieval_pct",
                          "generation_n", "generation_pct"])
        for r in rows:
            writer.writerow([r["method"], r["n"], r["ok_n"], r["ok_pct"],
                              r["retrieval_n"], r["retrieval_pct"],
                              r["generation_n"], r["generation_pct"]])
    print(f"Wrote CSV to {path}", file=sys.stderr)


LABELS = {"ok": "no error", "retrieval": "retrieval error", "generation": "generation error"}


def build_detail_rows(records, method=None):
    """
    One row per (query_id, method) with the classified error type.
    If `method` is given, only that method's judgments are included and the
    method column is omitted (query_id, error_type only).
    """
    rows = []
    for rec in records:
        qid = rec.get("query_id")
        judgments = rec.get("judgments", {})
        methods = [method] if method else sorted(judgments.keys())
        for m in methods:
            judgment = judgments.get(m)
            if judgment is None:
                continue
            label = LABELS[classify(judgment)]
            if method:
                rows.append({"query_id": qid, "error_type": label})
            else:
                rows.append({"query_id": qid, "method": m, "error_type": label})
    return rows


def print_detail_table(rows, method=None):
    if method:
        print(f'{"query_id":<10} {"error_type":<18}')
        print("-" * 30)
        for r in rows:
            print(f'{r["query_id"]:<10} {r["error_type"]:<18}')
    else:
        print(f'{"query_id":<10} {"method":<8} {"error_type":<18}')
        print("-" * 38)
        for r in rows:
            print(f'{r["query_id"]:<10} {r["method"]:<8} {r["error_type"]:<18}')


def print_detail_markdown(rows, method=None):
    if method:
        print("| query_id | error_type |")
        print("|---|---|")
        for r in rows:
            print(f'| {r["query_id"]} | {r["error_type"]} |')
    else:
        print("| query_id | method | error_type |")
        print("|---|---|---|")
        for r in rows:
            print(f'| {r["query_id"]} | {r["method"]} | {r["error_type"]} |')


def write_detail_csv(rows, path, method=None):
    import csv
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        if method:
            writer.writerow(["query_id", "error_type"])
            for r in rows:
                writer.writerow([r["query_id"], r["error_type"]])
        else:
            writer.writerow(["query_id", "method", "error_type"])
            for r in rows:
                writer.writerow([r["query_id"], r["method"], r["error_type"]])
    print(f"Wrote CSV to {path}", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser(description="Compute retrieval vs generation failure distribution.")
    ap.add_argument("json_file", help="Path to the evaluation JSON file (list of query records).")
    ap.add_argument("--csv", metavar="PATH", help="Also write results to this CSV path.")
    ap.add_argument("--markdown", action="store_true", help="Print table as Markdown instead of plain text.")
    ap.add_argument("--detail", action="store_true",
                     help="Print a per-query_id table (query_id, [method,] error_type) "
                          "instead of the summary distribution table.")
    ap.add_argument("--method", metavar="NAME",
                     help="With --detail, restrict to one method (e.g. hybrid) so the "
                          "table has just two columns: query_id, error_type.")
    args = ap.parse_args()

    with open(args.json_file, "r", encoding="utf-8") as f:
        records = json.load(f)

    if not isinstance(records, list):
        print("Error: expected top-level JSON array of query records.", file=sys.stderr)
        sys.exit(1)

    if args.detail:
        rows = build_detail_rows(records, method=args.method)
        if not rows:
            print("No judgments found in file.", file=sys.stderr)
            sys.exit(1)
        if args.markdown:
            print_detail_markdown(rows, method=args.method)
        else:
            print_detail_table(rows, method=args.method)
        if args.csv:
            write_detail_csv(rows, args.csv, method=args.method)
        return

    counts = analyze(records)
    if not counts:
        print("No judgments found in file.", file=sys.stderr)
        sys.exit(1)

    rows = build_table(counts)

    if args.markdown:
        print_markdown(rows)
    else:
        print_table(rows)

    if args.csv:
        write_csv(rows, args.csv)


if __name__ == "__main__":
    main()