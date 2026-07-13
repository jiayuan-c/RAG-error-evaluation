"""
llm_judge.py — use DeepSeek as an LLM judge to compare each method's
generated answer (from generate_answers.py) against gold_answer,
and compute per-method scores.

cites_gold_module is NOT judged by the LLM — it's computed directly by
checking whether any of gold_module (str or list) appears in that method's
retrieved list. This is a deterministic retrieval-level signal and must not
depend on whether the generated answer text happens to mention the code.

Reads the same DEEPSEEK_API_KEY / DEEPSEEK_MODEL env vars as generator.py
(loaded via .env). Uses temperature=0 for consistent judgments.

Usage:
python src/llm_judge.py --in eval_results/generated_answers.json --out eval_results/judged_answers.json

Judge output per (query, method) is a small structured verdict:
    {
      "correct": true | false,
      "score": 0.0-1.0,          # 1.0 = fully correct, 0.5 = partially, 0.0 = wrong/missing
      "cites_gold_module": true | false | null,   # computed from retrieved vs gold_module, null if gold_module missing
      "reasoning": "one sentence"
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
    True if any gold_module code appears in this method's retrieved list.
    gold_module may be a single code (str) or multiple acceptable codes (list),
    e.g. an ambiguous question with two valid modules.

    Returns None if gold_module is missing/empty (nothing to check against),
    so downstream summaries can distinguish "not applicable" from "missed".
    """
    if not gold_module or retrieved_codes is None:
        return None

    gold_set = {gold_module} if isinstance(gold_module, str) else set(gold_module)
    gold_set = {g for g in gold_set if g}  # drop empty/None entries
    if not gold_set:
        return None

    return any(code in gold_set for code in retrieved_codes)


METHODS = ("bm25", "dense", "hybrid")


def run(in_path: Path, out_path: Path) -> list[dict[str, Any]]:
    entries = json.loads(in_path.read_text())

    judged: list[dict[str, Any]] = []
    for entry in entries:
        query_id = entry.get("query_id")
        question = entry.get("question")
        gold_answer = entry.get("gold_answer")
        gold_module = entry.get("gold_module")
        retrieved = entry.get("retrieved", {})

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
            verdict = judge_answer(question, gold_answer, generated)

            # cites_gold_module is a deterministic retrieval-level signal —
            # computed from `retrieved`, not asked of the LLM.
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
    parser = argparse.ArgumentParser(description="LLM-judge generated answers against gold_answer; "
                                                    "compute cites_gold_module from retrieved vs gold_module.")
    parser.add_argument("--in", dest="in_path", type=Path, required=True, help="Path to generated_answers.json")
    parser.add_argument("--out", type=Path, default=Path("judged_answers.json"), help="Output JSON path")
    args = parser.parse_args()

    run(args.in_path, args.out)


if __name__ == "__main__":
    main()
