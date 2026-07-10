"""
Colab-friendly Qwen3 reranker for top10 TREC runs.

What this script does:
  - reads queries from data/Gold_0_4.json
  - reads module chunks from data/index/chunks.json
  - reads a top10 TREC run, e.g. eval_results/bm25_results_top10.trec
  - reranks the top10 candidates per query with Qwen/Qwen3-Reranker-0.6B
  - writes reranked top3/top5 TREC files and matching JSON result files

Recommended Colab setup:
1) Upload needed files to your Google Drive
    MyDrive/
      RAG_Studium_Assistant/
        rerank_qwen3_colab.py
        data/
          Gold_0_4.json
          index/
            chunks.json
        eval_results/
          bm25_results_top10.trec
          dense_results_top10.trec
          hybrid_results_top10.trec

2) Open a new colab notebook, install dependencies and import them:
    !pip -q install -U sentence-transformers transformers accelerate torch
    import sentence_transformers
    import transformers
    import torch

3) Mount Google Drive:
    from google.colab import drive
    drive.mount('/content/drive')

3) Run one retrieval method:
    !python /content/drive/MyDrive/RAG_Studium_Assistant/rerank_qwen3_colab.py \
      --project_root /content/drive/MyDrive/RAG_Studium_Assistant \
      --method bm25

4) Or run all three methods:
    !python /content/drive/MyDrive/RAG_Studium_Assistant/rerank_qwen3_colab.py \
      --project_root /content/drive/MyDrive/RAG_Studium_Assistant \
      --method all

Outputs will be at:
MyDrive/
      RAG_Studium_Assistant/
        eval_results/
            rerank_bm25_top3_results.json
            rerank_bm25_top3.trec
            rerank_bm25_top5_results.json
            rerank_bm25_top5.trec
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

MODEL_NAME = "Qwen/Qwen3-Reranker-0.6B"
CANDIDATE_DEPTH = 10
OUTPUT_DEPTHS = (3, 5)
DEFAULT_QUERIES = Path("data/Gold_0_4.json")
DEFAULT_CHUNKS = Path("data/index/chunks.json")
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


def resolve_path(project_root: Path, path: Path) -> Path:
    """Resolve relative paths against project_root; keep absolute paths unchanged."""
    return path if path.is_absolute() else project_root / path


def require_file(path: Path, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"{label} is not a file: {path}")


def load_json(path: Path) -> Any:
    require_file(path, "JSON file")
    return json.loads(path.read_text(encoding="utf-8"))


def load_queries(path: Path) -> dict[str, dict[str, Any]]:
    data = load_json(path)
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list):
        raise ValueError(f"Query JSON must be a list or a single object: {path}")
    return {str(q.get("query_id")): q for q in data}


def load_chunks(path: Path) -> list[dict[str, Any]]:
    data = load_json(path)

    # Common formats:
    #   1) [chunk, chunk, ...]
    #   2) {"chunks": [chunk, chunk, ...]}
    if isinstance(data, dict) and "chunks" in data:
        data = data["chunks"]

    if not isinstance(data, list):
        raise ValueError(
            f"chunks.json must be a list of chunk objects or a dict with key 'chunks': {path}"
        )
    return data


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
    require_file(path, "TREC run file")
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


def auto_device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def make_model(model_name: str, device: str | None, max_length: int, instruction: str):
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        raise SystemExit(
            "sentence-transformers is required. In Colab run:\n"
            "!pip -q install -U 'sentence-transformers>=3.0.0' 'transformers>=4.51.0' accelerate einops"
        ) from exc

    resolved_device = device or auto_device()
    print(f"[Qwen3 rerank] Using device: {resolved_device}")

    kwargs: dict[str, Any] = {
        "max_length": max_length,
        "device": resolved_device,
        "prompts": {"module_qa": instruction},
        "default_prompt_name": "module_qa",
    }

    # Newer sentence-transformers supports prompts/default_prompt_name.
    # The fallback keeps the script runnable if Colab has an older version cached.
    try:
        return CrossEncoder(model_name, **kwargs)
    except TypeError:
        kwargs.pop("prompts", None)
        kwargs.pop("default_prompt_name", None)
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

    missing_qids: list[str] = []
    missing_doc_ids: list[str] = []

    for qid, candidates in candidates_by_qid.items():
        if qid not in queries:
            missing_qids.append(qid)
            continue

        question = str(queries[qid].get("question", ""))
        for candidate in candidates:
            candidate_doc_id = candidate["doc_id"]
            if candidate_doc_id not in doc_lookup:
                missing_doc_ids.append(candidate_doc_id)
                continue

            _, chunk = doc_lookup[candidate_doc_id]
            pairs.append((question, str(chunk.get("text") or "")))
            pair_meta.append((qid, candidate, chunk))

    if missing_qids:
        preview = ", ".join(missing_qids[:10])
        raise ValueError(f"Query ids from {trec_path} are missing in query JSON, e.g. {preview}")

    if missing_doc_ids:
        preview = ", ".join(sorted(set(missing_doc_ids))[:10])
        raise ValueError(f"Document ids from {trec_path} are missing in chunks.json, e.g. {preview}")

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
    if not pairs:
        return []

    print(f"[Qwen3 rerank] Scoring {len(pairs)} query-document pairs with {model_name}...")
    print(f"[Qwen3 rerank] batch_size={batch_size}, max_length={max_length}")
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
    chunks_path: Path,
    output_dir: Path,
    *,
    output_depths: tuple[int, ...] = OUTPUT_DEPTHS,
    candidate_depth: int = CANDIDATE_DEPTH,
    model_name: str = MODEL_NAME,
    batch_size: int = 2,
    max_length: int = 2048,
    device: str | None = None,
    instruction: str = DEFAULT_INSTRUCTION,
    sigmoid: bool = False,
) -> dict[int, list[dict[str, Any]]]:
    print(f"[Qwen3 rerank] Method: {method}")
    print(f"[Qwen3 rerank] Queries: {queries_path}")
    print(f"[Qwen3 rerank] Chunks: {chunks_path}")
    print(f"[Qwen3 rerank] Input TREC: {trec_path}")
    print(f"[Qwen3 rerank] Output dir: {output_dir}")

    chunks = load_chunks(chunks_path)
    doc_lookup = build_doc_lookup(chunks)
    queries = load_queries(queries_path)

    candidates_by_qid, pairs, pair_meta = build_pairs(trec_path, queries, doc_lookup, candidate_depth)
    print(f"[Qwen3 rerank] Queries in TREC: {len(candidates_by_qid)}")
    print(f"[Qwen3 rerank] Candidate pairs: {len(pairs)}")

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
        json_path = output_dir / f"rerank_{method}_top{depth}_results.json"
        trec_out_path = output_dir / f"rerank_{method}_top{depth}.trec"
        write_json(json_path, results)
        write_trec(trec_out_path, trec_rows)
        outputs[depth] = results

        print(f"[Qwen3 rerank] {method} top{depth} JSON -> {json_path}")
        print(f"[Qwen3 rerank] {method} top{depth} TREC -> {trec_out_path}")

    return outputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Colab-friendly reranker for top10 TREC runs with Qwen3-Reranker.")
    parser.add_argument(
        "--project_root",
        type=Path,
        default=Path("/content"),
        help="Project root in Colab, e.g. /content/drive/MyDrive/RAG_Studium_Assistant.",
    )
    parser.add_argument("--method", choices=["bm25", "dense", "hybrid", "all"], required=True)
    parser.add_argument(
        "--trec",
        type=Path,
        default=None,
        help="Optional custom top10 TREC path. For --method all, omit this.",
    )
    parser.add_argument("--queries", type=Path, default=DEFAULT_QUERIES)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_CHUNKS)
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
    parser.add_argument(
        "--batch_size",
        type=int,
        default=2,
        help="Colab-safe default is 2. Increase to 4/8 only if GPU memory is enough.",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=2048,
        help="Colab-safe default is 2048. Use 4096 if GPU memory is enough.",
    )
    parser.add_argument("--device", default=None, help="Optional device: cuda, cpu. Default auto-detects CUDA.")
    parser.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    parser.add_argument("--sigmoid", action="store_true", help="Write 0-1 probability-like scores instead of raw logits.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    project_root = args.project_root.resolve()
    queries_path = resolve_path(project_root, args.queries)
    chunks_path = resolve_path(project_root, args.chunks)
    output_dir = resolve_path(project_root, args.output_dir)
    output_depths = tuple(args.depths) if args.depths else OUTPUT_DEPTHS

    if args.method == "all":
        if args.trec is not None:
            raise ValueError("Do not pass --trec when --method all. Use one method if you need a custom TREC path.")
        methods = ["bm25", "dense", "hybrid"]
    else:
        methods = [args.method]

    for method in methods:
        trec_path = resolve_path(project_root, args.trec or DEFAULT_TREC_INPUTS[method])
        rerank_one(
            method,
            trec_path,
            queries_path,
            chunks_path,
            output_dir,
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
