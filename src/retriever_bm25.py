"""
retriever_bm25.py — BM25-only retrieval over the parsed modules index.

Dependencies:
    pip install rank-bm25

Usage:
    # Index is built once at import / first query, then cached in memory.
    python retriever_bm25.py                   # runs built-in demo queries
    python retriever_bm25.py "machine learning"  # single query from CLI
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

try:
    from rank_bm25 import BM25Okapi
except ImportError:
    class BM25Okapi:
        """Small fallback used when rank-bm25 is not installed."""

        def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
            self.corpus = corpus
            self.k1 = k1
            self.b = b
            self.doc_len = [len(doc) for doc in corpus]
            self.avgdl = sum(self.doc_len) / len(self.doc_len) if self.doc_len else 0.0
            self.doc_freqs = [Counter(doc) for doc in corpus]

            df: Counter[str] = Counter()
            for doc in corpus:
                df.update(set(doc))
            corpus_size = len(corpus)
            self.idf = {
                term: math.log(1 + (corpus_size - freq + 0.5) / (freq + 0.5))
                for term, freq in df.items()
            }

        def get_scores(self, query_tokens: list[str]) -> list[float]:
            scores = []
            for freqs, doc_len in zip(self.doc_freqs, self.doc_len):
                score = 0.0
                for term in query_tokens:
                    term_freq = freqs.get(term, 0)
                    if term_freq == 0:
                        continue
                    denom = term_freq + self.k1 * (1 - self.b + self.b * doc_len / self.avgdl)
                    score += self.idf.get(term, 0.0) * term_freq * (self.k1 + 1) / denom
                scores.append(score)
            return scores

# ── paths ────────────────────────────────────────────────────────────────────
MODULES_PATH = Path("data/chunks/modules.json")

# ── local imports (same repo) ─────────────────────────────────────────────────
from chunk_utils import build_chunk_text, build_payload
from index_io import Query


# ── tokeniser ────────────────────────────────────────────────────────────────

def tokenise(text: str) -> list[str]:
    """Lowercase, strip punctuation, split on whitespace."""
    text = text.lower()
    text = re.sub(r"[^\w\s]", " ", text)
    return text.split()


# ── index ─────────────────────────────────────────────────────────────────────

class BM25Index:
    """Build a BM25 index from modules.json and expose a search() method."""

    def __init__(self, modules_path: Path = MODULES_PATH) -> None:
        modules: list[dict[str, Any]] = json.loads(modules_path.read_text(encoding="utf-8"))

        self.payloads: list[dict[str, Any]] = []
        corpus: list[list[str]] = []

        for mod in modules:
            chunk_text = build_chunk_text(mod)
            payload = build_payload(mod, chunk_text)
            self.payloads.append(payload)
            corpus.append(tokenise(chunk_text))

        self.bm25 = BM25Okapi(corpus)
        print(f"[BM25] Indexed {len(self.payloads)} modules from {modules_path}")

    # ── public API ────────────────────────────────────────────────────────────

    def search(
        self,
        query: str,
        top_k: int = 5,
        *,
        filter_compulsory: bool | None = None,
        filter_semester: int | None = None,
        filter_lang: str | None = None,
        min_ects: int | None = None,
        max_ects: int | None = None,
    ) -> list[dict[str, Any]]:
        """
        Return the top-k modules ranked by BM25 score.

        Optional keyword filters (applied *before* ranking so scores are
        computed only over the eligible subset):

        filter_compulsory  – True → only compulsory (P), False → only electives
        filter_semester    – keep modules offered in this semester (1-4)
        filter_lang        – keep modules with this teaching language (case-insensitive)
        min_ects / max_ects – ECTS range filter
        """
        query_tokens = tokenise(query)

        # collect (original_index, payload) pairs that pass the filters
        candidates: list[tuple[int, dict]] = []
        for i, p in enumerate(self.payloads):
            if filter_compulsory is not None and p["is_compulsory"] != filter_compulsory:
                continue
            if filter_semester is not None and filter_semester not in p["semesters"]:
                continue
            if filter_lang is not None and filter_lang.lower() not in p["teaching_lang"].lower():
                continue
            if min_ects is not None and (p["ects"] or 0) < min_ects:
                continue
            if max_ects is not None and (p["ects"] or 0) > max_ects:
                continue
            candidates.append((i, p))

        if not candidates:
            return []

        # score only the candidate sub-corpus
        candidate_indices = [i for i, _ in candidates]

        # BM25Okapi.get_scores scores against the *full* corpus, so we
        # score all and then select; this is fast enough for ~100 modules.
        all_scores = self.bm25.get_scores(query_tokens)
        scored = [(all_scores[i], p) for i, p in candidates]
        scored.sort(key=lambda x: x[0], reverse=True)

        return [
            {"score": round(float(score), 4), **payload}
            for score, payload in scored[:top_k]
        ]


class BM25Retriever:
    """BM25 retriever using the shared app retriever interface."""

    name = "bm25"

    def __init__(self, chunks: list[dict[str, Any]]) -> None:
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenise(chunk["text"]) for chunk in chunks])

    def search(self, query: Query, k: int = 10) -> list[tuple[int, float]]:
        scores = self.bm25.get_scores(tokenise(query.text))
        ranked = sorted(enumerate(scores), key=lambda item: item[1], reverse=True)
        return [(int(i), float(score)) for i, score in ranked[:k]]


# ── pretty printer ────────────────────────────────────────────────────────────

def print_results(results: list[dict], query: str) -> None:
    print(f"\n{'─'*60}")
    print(f"Query: {query!r}  →  {len(results)} result(s)")
    print(f"{'─'*60}")
    for r in results:
        print(
            f"[{r['score']:.4f}]  {r['code']} – {r['name']}"
            f"  ({r['ects']} ECTS, sem {r['semesters']}, {r['teaching_lang']})"
        )
        # show first 120 chars of the stored text as a snippet
        snippet = r["text"][:120].replace("\n", " ")
        print(f"         {snippet}…")
    print()


# ── CLI / demo ────────────────────────────────────────────────────────────────

def main() -> None:
    index = BM25Index()

    if len(sys.argv) > 1:
        # single query passed on the command line
        query = " ".join(sys.argv[1:])
        results = index.search(query, top_k=1)
        print_results(results, query)
        return

    # built-in demo queries
    demo_queries = [
        ("machine learning", {}),
        ("security cryptography", {"filter_lang": "English"}),
        ("praktikum", {"filter_compulsory": False, "filter_semester": 1}),
        ("distributed systems", {"min_ects": 6, "max_ects": 9}),
    ]

    for query, kwargs in demo_queries:
        results = index.search(query, top_k=3, **kwargs)
        print_results(results, f"{query}  [filters={kwargs}]")


if __name__ == "__main__":
    main()
