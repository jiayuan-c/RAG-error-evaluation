# step4 — retriever comparison

Run the 574 benchmark2 queries through dense, BM25 and hybrid, and see
which retriever finds which naming form. For each query we also record
whether the typed identifier shares any word with the gold module's text.

Run from the project root (needs the index in `data/index/`):

    python experiments/step4/run_all_ranks.py    # slow, re-encodes 574 queries
    python experiments/step4/analyze_step4.py    # fast

Files:

- `run_all_ranks.py` — rank of the gold module under all three retrievers
  -> `benchmark2_all_ranks.json` (also sets `bm25_score_zero`: the query
  shares no word with the gold text, e.g. "WP3" vs "WP 3")
- `analyze_step4.py` — the 4x3 table (bare forms only) + the real/synthetic
  acronym split + word-overlap examples
- `benchmark2_all_ranks.json` — frozen ranks (also reused by step5)
- `step4_matrix.csv` — the main table for the report

Main numbers (frozen): position codes share no word with the text (41/41),
so BM25 R@5 = 0.12, dense R@1 = 0.61, hybrid R@1 = 0.20 — no retriever is
reliable. Official codes are fine (hybrid 1.00).
