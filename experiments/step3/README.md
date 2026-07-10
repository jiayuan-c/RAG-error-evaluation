# Step 3 — Controlled surface-form experiment

Does the *surface form* of a module reference (full name vs acronym, bare vs
embedded in a sentence) change whether dense retrieval finds the module?
(Storyline Scene 4.)

All commands run from the **project root**.

| File | Role |
|---|---|
| `run_dense_ranks.py` | dense rank of the gold module for all 574 queries in `data/benchmark2/benchmark2.json` → `benchmark2_dense_ranks.json` |
| `benchmark2_dense_ranks.json` | raw ranks (574 rows), **frozen result** |
| `analyze_step3.py` | recall table, dilution penalties, paired Wilcoxon, figure + CSV |
| `step3_recall.png` | Figure: R@1/R@5 per form (full/acronym × bare/sentence) |
| `step3_table.csv` | Per-module table: bare/sentence ranks + acronym penalty + clean-baseline flag |

```bash
python experiments/step3_surface_form/run_dense_ranks.py   # ~min, re-encodes 574 queries
python experiments/step3_surface_form/analyze_step3.py     # instant, reproduces figure+CSV
```

Headline numbers (frozen): full name R@1 97.6% bare / 97.1% in-sentence;
acronym 73.2% / 63.4%. Dilution penalty acronym vs full name: Wilcoxon
p≈5.1e-05, but heavy-tailed — median 0, 16% of module×carrier pairs worse,
extreme case INF-MSE rank 1→20. Clean baseline (both bare ranks ≤3): 33/41.
