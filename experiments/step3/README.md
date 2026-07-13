# step3 — surface form

Does the way a module is named change whether dense retrieval finds it?
Same information need, we only vary the surface form: full name vs acronym,
bare vs inside a carrier sentence.

Run from the project root (needs the index in `data/index/` and
`data/benchmark2/benchmark2.json`):

    python experiments/step3/run_dense_ranks.py    # slow, re-encodes 574 queries
    python experiments/step3/analyze_step3.py      # fast

Files:

- `run_dense_ranks.py` — dense rank of the gold module for all 574 queries
  -> `benchmark2_dense_ranks.json`
- `analyze_step3.py` — recall table + figure + per-module table
- `benchmark2_dense_ranks.json` — frozen ranks (don't rerun unless the
  benchmark changes)
- `step3_recall.png`, `step3_table.csv` — outputs used in the report

Main numbers (frozen): full name R@1 97.6% bare / 97.1% in a sentence;
acronym 73.2% / 63.4%. The drop is concentrated in a few modules, worst
case INF-MSE rank 1 -> 20.
