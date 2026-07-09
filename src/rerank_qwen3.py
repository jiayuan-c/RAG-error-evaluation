"""
Rerank one top10 TREC run with Qwen/Qwen3-Reranker-0.6B.

Choose one retrieval input at a time with --method:
  - bm25   -> eval_results/bm25_results_top10.trec
  - dense  -> eval_results/dense_results_top10.trec
  - hybrid -> eval_results/hybrid_results_top10.trec

The script reads query text from data/Gold_0_4.json and document text from
data/index/chunks.json, scores each (query, document) pair with Qwen3-Reranker,
then writes top3 and top5 reranked TREC run files plus matching results.json
files for the selected retrieval method.

Usage:
    python src/rerank_qwen3.py --method bm25
    python src/rerank_qwen3.py --method dense
    python src/rerank_qwen3.py --method hybrid

Custom input:
    python src/rerank_qwen3.py --method bm25 --trec eval_results/my_top10.trec
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

from index_io import load_chunks

MODEL_NAME = "Qwen/Qwen3-Reranker-0.6B"
CANDIDATE_DEPTH = 10
OUTPUT_DEPTHS = (3, 5)
DEFAULT_QUERIES = Path("data/Gold_0_4.json")
DEFAULT_OUTPUT_DIR = Path("eval_results")
DEFAULT_TREC_INPUTS = {
    "bm25": Path("eval_results/bm25_results_top10.trec"),
    "dense": Path("eval_results/dense_results_top10.trec"),
    "hybrid": Path("eval_results/hybrid_results_top10.trec"),
}
DEFAULT_INSTRUCTION = (
    "Given a question about a university computer science module handbook, "
    "retrieve the module passage that contains the information needed to answer the question."
)


def load_queries(path: Path) -> dict[str, dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = [data]
    return {str(q.get("query_id")): q for q in data}


def gold_modules(query: dict[str, Any]) -> set[str]:
    gold = query.get("gold_module") or []
    if isinstance(gold, str):
        gold = [gold] if gold else []
    return {str(module_id) for module_id in gold if module_id}


def doc_id(chunk: dict[str, Any]) -> str:
    return str(chunk.get("inf_code") or chunk.get("code"))


def build_doc_lookup(chunks: list[dict[str, Any]]) -> dict[str, tuple[int, dict[str, Any]]]:
    lookup: dict[str, tuple[int, dict[str, Any]]] = {}
    for idx, chunk in enumerate(chunks):
        ids = {str(value) for value in (chunk.get("inf_code"), chunk.get("code")) if value}
        for candidate_id in ids:
            if candidate_id in lookup:
                other_idx, _ = lookup[candidate_id]
                raise ValueError(
                    f"Duplicate document id {candidate_id!r} in chunks at rows {other_idx} and {idx}."
                )
            lookup[candidate_id] = (idx, chunk)
    return lookup


def load_trec(path: Path, candidate_depth: int = CANDIDATE_DEPTH) -> dict[str, list[dict[str, Any]]]:
    candidates_by_qid: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue

        parts = line.split()
        if len(parts) != 6:
            raise ValueError(f"{path}:{line_no}: expected 6 TREC columns, got {len(parts)}")

        qid, q0, document_id, rank, score, run_name = parts
        original_rank = int(rank)
        if original_rank > candidate_depth:
            continue

        candidates_by_qid[qid].append(
            {
                "qid": qid,
                "q0": q0,
                "doc_id": document_id,
                "original_rank": original_rank,
                "original_score": float(score),
                "original_run": run_name,
            }
        )

    for candidates in candidates_by_qid.values():
        candidates.sort(key=lambda row: row["original_rank"])

    return dict(candidates_by_qid)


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


def result_entry(
    rank: int,
    chunk: dict[str, Any],
    qwen_score: float,
    original: dict[str, Any],
    retrieval_method: str,
) -> dict[str, Any]:
    return {
        "rank": rank,
        "code": chunk.get("code"),
        "inf_code": chunk.get("inf_code"),
        "name": chunk.get("name"),
        "ects": chunk.get("ects"),
        "score": round(float(qwen_score), 6),
        "retrieval_method": retrieval_method,
        "original_rank": original["original_rank"],
        "original_score": round(float(original["original_score"]), 6),
        "original_run": original["original_run"],
    }


def write_trec(path: Path, rows: list[tuple[str, str, str, int, float, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{qid} {q0} {docid} {rank} {score:.6f} {run}" for qid, q0, docid, rank, score, run in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_json(path: Path, results: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


def make_model(model_name: str, device: str | None, max_length: int, instruction: str):
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        raise SystemExit(
            "sentence-transformers is required. Install project dependencies with "
            "`pip install -r requirements.txt`."
        ) from exc

    kwargs: dict[str, Any] = {
        "max_length": max_length,
        "prompts": {"module_qa": instruction},
        "default_prompt_name": "module_qa",
    }
    if device:
        kwargs["device"] = device
    return CrossEncoder(model_name, **kwargs)


def build_pairs(
    trec_path: Path,
    queries: dict[str, dict[str, Any]],
    doc_lookup: dict[str, tuple[int, dict[str, Any]]],
    candidate_depth: int,
) -> tuple[
    dict[str, list[dict[str, Any]]],
    list[tuple[str, str]],
    list[tuple[str, dict[str, Any], dict[str, Any]]],
]:
    candidates_by_qid = load_trec(trec_path, candidate_depth)
    pairs: list[tuple[str, str]] = []
    pair_meta: list[tuple[str, dict[str, Any], dict[str, Any]]] = []

    for qid, candidates in candidates_by_qid.items():
        if qid not in queries:
            raise ValueError(f"Query id {qid!r} from {trec_path} is missing in query JSON.")

        question = str(queries[qid].get("question", ""))
        for candidate in candidates:
            candidate_doc_id = candidate["doc_id"]
            if candidate_doc_id not in doc_lookup:
                raise ValueError(
                    f"Document id {candidate_doc_id!r} from {trec_path} is missing "
                    "in data/index/chunks.json."
                )

            _, chunk = doc_lookup[candidate_doc_id]
            pairs.append((question, str(chunk.get("text") or "")))
            pair_meta.append((qid, candidate, chunk))

    return candidates_by_qid, pairs, pair_meta


def score_pairs(
    pairs: list[tuple[str, str]],
    *,
    model_name: str,
    batch_size: int,
    max_length: int,
    device: str | None,
    instruction: str,
    sigmoid: bool,
) -> list[float]:
    print(f"[Qwen3 rerank] Scoring {len(pairs)} query-document pairs with {model_name}...")
    model = make_model(model_name, device, max_length, instruction)

    predict_kwargs: dict[str, Any] = {"batch_size": batch_size, "show_progress_bar": True}
    if sigmoid:
        import torch

        predict_kwargs["activation_fn"] = torch.nn.Sigmoid()

    scores = model.predict(pairs, **predict_kwargs)
    return [float(score) for score in scores]


def build_reranked(
    scores: list[float],
    pair_meta: list[tuple[str, dict[str, Any], dict[str, Any]]],
) -> dict[str, list[tuple[float, dict[str, Any], dict[str, Any]]]]:
    scored_by_qid: dict[str, list[tuple[float, dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for score, (qid, candidate, chunk) in zip(scores, pair_meta):
        scored_by_qid[qid].append((score, candidate, chunk))

    return {
        qid: sorted(scored_rows, key=lambda row: (-row[0], row[1]["original_rank"]))
        for qid, scored_rows in scored_by_qid.items()
    }


def make_depth_outputs(
    method: str,
    depth: int,
    qids: list[str],
    queries: dict[str, dict[str, Any]],
    reranked_by_qid: dict[str, list[tuple[float, dict[str, Any], dict[str, Any]]]],
) -> tuple[list[dict[str, Any]], list[tuple[str, str, str, int, float, str]]]:
    results: list[dict[str, Any]] = []
    trec_rows: list[tuple[str, str, str, int, float, str]] = []
    run_name = f"qwen3rerank_{method}_top{depth}"

    for qid in qids:
        query = queries[qid]
        relevant_doc_ids = gold_modules(query)
        reranked = reranked_by_qid.get(qid, [])
        top_reranked = reranked[:depth]
        retrieved_doc_ids = [doc_id(chunk) for _, _, chunk in top_reranked]

        top_entries = [
            result_entry(rank, chunk, score, candidate, method)
            for rank, (score, candidate, chunk) in enumerate(top_reranked, start=1)
        ]

        for rank, (score, _, chunk) in enumerate(top_reranked, start=1):
            trec_rows.append((qid, "Q0", doc_id(chunk), rank, score, run_name))

        entry: dict[str, Any] = {
            "query_id": query.get("query_id"),
            "question": query.get("question"),
            "gold_module": query.get("gold_module"),
            "type": query.get("type"),
            "answerable": query.get("answerable"),
            "retrieval_method": method,
            f"top{depth}": top_entries,
        }

        if relevant_doc_ids:
            entry[f"hit_at_{depth}"] = bool(set(retrieved_doc_ids) & relevant_doc_ids)
            entry[f"recall_at_{depth}"] = round(recall_at(retrieved_doc_ids, relevant_doc_ids, depth), 6)
            entry[f"ndcg_at_{depth}"] = round(ndcg_at(retrieved_doc_ids, relevant_doc_ids, depth), 6)

        results.append(entry)

    return results, trec_rows


def rerank_one(
    method: str,
    trec_path: Path,
    queries_path: Path,
    output_dir: Path,
    *,
    output_depths: tuple[int, ...] = OUTPUT_DEPTHS,
    candidate_depth: int = CANDIDATE_DEPTH,
    model_name: str = MODEL_NAME,
    batch_size: int = 8,
    max_length: int = 4096,
    device: str | None = None,
    instruction: str = DEFAULT_INSTRUCTION,
    sigmoid: bool = False,
) -> dict[int, list[dict[str, Any]]]:
    chunks = load_chunks()
    doc_lookup = build_doc_lookup(chunks)
    queries = load_queries(queries_path)

    candidates_by_qid, pairs, pair_meta = build_pairs(trec_path, queries, doc_lookup, candidate_depth)
    scores = score_pairs(
        pairs,
        model_name=model_name,
        batch_size=batch_size,
        max_length=max_length,
        device=device,
        instruction=instruction,
        sigmoid=sigmoid,
    )
    reranked_by_qid = build_reranked(scores, pair_meta)

    outputs: dict[int, list[dict[str, Any]]] = {}
    qids = list(candidates_by_qid)
    for depth in output_depths:
        results, trec_rows = make_depth_outputs(method, depth, qids, queries, reranked_by_qid)
        json_path = output_dir / f"qwen3_{method}_rerank_top{depth}_results.json"
        trec_out_path = output_dir / f"qwen3_{method}_rerank_top{depth}.trec"
        write_json(json_path, results)
        write_trec(trec_out_path, trec_rows)
        outputs[depth] = results

        print(f"[Qwen3 rerank] {method} top{depth} JSON -> {json_path}")
        print(f"[Qwen3 rerank] {method} top{depth} TREC -> {trec_out_path}")

    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Rerank one top10 TREC run with Qwen3-Reranker.")
    parser.add_argument("--method", choices=sorted(DEFAULT_TREC_INPUTS), required=True)
    parser.add_argument(
        "--trec",
        type=Path,
        default=None,
        help="Optional custom top10 TREC path. Defaults to the selected method's top10 file.",
    )
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERIES)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--depth",
        dest="depths",
        action="append",
        type=int,
        help="Output depth. Can be passed multiple times. Defaults to 3 and 5.",
    )
    parser.add_argument("--candidate_depth", type=int, default=CANDIDATE_DEPTH)
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--max_length", type=int, default=4096)
    parser.add_argument("--device", default=None, help="Optional sentence-transformers device, e.g. cuda, cpu, mps.")
    parser.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    parser.add_argument("--sigmoid", action="store_true", help="Write 0-1 probability-like scores instead of raw logits.")
    args = parser.parse_args()

    trec_path = args.trec or DEFAULT_TREC_INPUTS[args.method]
    output_depths = tuple(args.depths) if args.depths else OUTPUT_DEPTHS

    rerank_one(
        args.method,
        trec_path,
        args.queries,
        args.output_dir,
        output_depths=output_depths,
        candidate_depth=args.candidate_depth,
        model_name=args.model,
        batch_size=args.batch_size,
        max_length=args.max_length,
        device=args.device,
        instruction=args.instruction,
        sigmoid=args.sigmoid,
    )


if __name__ == "__main__":
    main()
