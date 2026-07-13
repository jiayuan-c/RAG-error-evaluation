"""
llm_judge.py — use DeepSeek as an LLM judge to compare each method's
generated answer (from generate_answers.py) against gold_answer,
and compute per-method scores.

cites_gold_module is NEVER judged by the LLM. It is computed purely by
set comparison between `retrieved` (top-5 codes for that method) and
`gold_module` (str or list) — see compute_cites_gold_module() below.
This keeps the retrieval-quality signal deterministic and independent of
anything the generation model or judge model might say.

Reads the same DEEPSEEK_API_KEY / DEEPSEEK_MODEL env vars as generator.py
(loaded via .env). Uses temperature=0 for consistent judgments.

Usage:
    python llm_judge.py --in src/generated_answers.json --out eval_results/judged_answers.json
    python src/llm_judge.py --in rerank_results/rerank_top3_generated_answers.json --out rerank_results/rerank_top3_judged_answers.json

Judge output per (query, method) is a small structured verdict:
    {
      "correct": true | false,                    # LLM judgment
      "score": 0.0-1.0,                            # LLM judgment
      "cites_gold_module": true | false | null,    # computed, NOT LLM judgment = true wenn all gold modules included in retrieved.
      "reasoning": "one sentence"                  # LLM judgment
    }
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))  # add src/ to path

from dotenv import load_dotenv

load_dotenv()

JUDGE_MODEL = os.environ.get("DEEPSEEK_JUDGE_MODEL", os.environ.get("DEEPSEEK_MODEL", "deepseek-chat"))
_client = None


def _get_client():
    global _client
    if _client is None:
        from openai import OpenAI
        api_key = os.environ.get("DEEPSEEK_API_KEY")
        if not api_key:
            raise RuntimeError("DEEPSEEK_API_KEY not set. Put it in a .env file (see .env.example).")
        _client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
    return _client


# NOTE: this prompt intentionally does NOT ask the model about module codes /
# citations at all. cites_gold_module is computed in code (see
# compute_cites_gold_module), never inferred from the generated text.
JUDGE_SYSTEM_PROMPT = (
    "You are a strict grading assistant for a university module-handbook QA system. "
    "You compare a generated answer against a gold (reference) answer, "
    "and decide whether the generated answer is factually correct and complete relative to the gold answer. "
    "Ignore differences in phrasing, formatting, or extra caveats — grade on factual correctness only. "
    "If the question is marked unanswerable and gold_answer indicates 'no answer' / null, "
    "a correct generated answer should also decline or say it doesn't know — treat a confident "
    "fabricated answer in that case as incorrect (score 0.0). "
    "Respond with ONLY a JSON object, no markdown fences, no extra text, matching exactly this schema:\n"
    '{"correct": true|false, "score": 0.0-1.0, "reasoning": "one short sentence"}'
)


def build_judge_prompt(
    question: str,
    gold_answer: str | None,
    generated_answer: str,
) -> str:
    return (
        f"Question: {question}\n"
        f"Gold answer: {gold_answer if gold_answer is not None else '(none provided — question may be unanswerable)'}\n"
        f"Generated answer: {generated_answer}\n\n"
        "Grade the generated answer against the gold answer."
    )


def parse_json_response(text: str) -> dict[str, Any]:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    return json.loads(text)


def judge_answer(
    question: str,
    gold_answer: str | None,
    generated_answer: str,
) -> dict[str, Any]:
    """LLM judgment only — returns correct/score/reasoning. Does NOT touch
    cites_gold_module; that's computed separately in code."""
    client = _get_client()
    prompt = build_judge_prompt(question, gold_answer, generated_answer)

    resp = client.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0,
    )
    raw = resp.choices[0].message.content

    try:
        verdict = parse_json_response(raw)
    except (json.JSONDecodeError, TypeError):
        verdict = {
            "correct": False,
            "score": 0.0,
            "reasoning": f"[judge parse error] raw response: {raw!r}",
        }

    # defensive defaults in case the model omits a key
    verdict.setdefault("correct", False)
    verdict.setdefault("score", 0.0)
    verdict.setdefault("reasoning", "")
    return verdict


def compute_cites_gold_module(
    retrieved_codes: list[str] | None,
    gold_module: str | list[str] | None,
) -> bool | None:
    """
    Pure set-comparison logic — no LLM involved.

    The retrieval depth k is NOT fixed at 5 — it's derived from
    len(retrieved_codes), since different methods retrieve different top-k
    (e.g. bm25/dense use top-5, hybrid uses top-3). Using a hardcoded 5 would
    unfairly judge methods with a smaller k.

    Normal case (len(gold_module) <= k): True only if ALL gold_module codes
    appear in the retrieved list — i.e. gold_set is a subset of retrieved_set.
    Every required module must have been recalled.

    Edge case (len(gold_module) > k): a top-k retrieval can never contain more
    than k codes, so recalling every gold module is mathematically impossible.
    In this case the check flips: True if every retrieved code is itself a
    valid gold module — i.e. retrieved_set is a subset of gold_set. This
    rewards retrieval for using all k slots on relevant modules, the best
    achievable outcome when gold_module has more entries than k.

    Returns None if gold_module is missing/empty, or retrieved_codes is
    missing/empty (nothing to check against).
    """
    if not gold_module or not retrieved_codes:
        return None

    gold_set = {gold_module} if isinstance(gold_module, str) else set(gold_module)
    gold_set = {g for g in gold_set if g}  # drop empty/None entries
    if not gold_set:
        return None

    retrieved_set = set(retrieved_codes)
    k = len(retrieved_codes)

    if len(gold_set) > k:
        return retrieved_set.issubset(gold_set)

    return gold_set.issubset(retrieved_set)


METHODS = ("bm25", "dense", "hybrid")


def run(in_path: Path, out_path: Path) -> list[dict[str, Any]]:
    entries = json.loads(in_path.read_text())

    judged: list[dict[str, Any]] = []
    for entry in entries:
        query_id = entry.get("query_id")
        question = entry.get("question")
        gold_answer = entry.get("gold_answer")
        gold_module = entry.get("gold_module")
        retrieved = entry.get("retrieved") or {}

        out_entry: dict[str, Any] = {
            "query_id": query_id,
            "question": question,
            "gold_module": gold_module,
            "gold_answer": gold_answer,
            "type": entry.get("type"),
            "answerable": entry.get("answerable"),
            "judgments": {},
        }

        for method in METHODS:
            key = f"{method}_answer"
            if key not in entry:
                continue
            generated = entry[key]
            print(f"[judge] query_id={query_id} method={method}: judging...")

            # LLM only judges correctness/score/reasoning
            verdict = judge_answer(question, gold_answer, generated)

            # cites_gold_module: pure logic, computed from retrieved vs gold_module
            verdict["cites_gold_module"] = compute_cites_gold_module(
                retrieved.get(method), gold_module
            )

            out_entry["judgments"][method] = verdict

        judged.append(out_entry)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(judged, indent=2, ensure_ascii=False))
    print(f"[judge] Wrote {len(judged)} judged queries -> {out_path}")
    print_summary(judged)
    return judged


def print_summary(judged: list[dict[str, Any]]) -> None:
    print(f"\n{'Method':<10} {'N':>5} {'Accuracy':>10} {'Avg Score':>10} {'Cites Gold':>11}")
    print("-" * 50)
    for method in METHODS:
        scored = [e["judgments"][method] for e in judged if method in e["judgments"]]
        n = len(scored)
        if n == 0:
            continue
        n_correct = sum(1 for v in scored if v.get("correct"))
        avg_score = sum(v.get("score", 0.0) for v in scored) / n
        cites = [v.get("cites_gold_module") for v in scored if v.get("cites_gold_module") is not None]
        cite_rate = sum(1 for c in cites if c) / len(cites) if cites else None
        cite_str = f"{cite_rate:.0%}" if cite_rate is not None else "n/a"
        print(f"{method:<10} {n:>5} {n_correct/n:>10.2%} {avg_score:>10.4f} {cite_str:>11}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="LLM-judge generated answers against gold_answer (correctness only); "
                     "cites_gold_module is computed purely from retrieved vs gold_module."
    )
    parser.add_argument("--in", dest="in_path", type=Path, required=True, help="Path to generated_answers.json")
    parser.add_argument("--out", type=Path, default=Path("judged_answers.json"), help="Output JSON path")
    args = parser.parse_args()

    run(args.in_path, args.out)


if __name__ == "__main__":
    main()