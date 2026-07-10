# step5: alias index fix

For identifier queries no retriever answers reliably at rank 1 (see step4).
So we add a lookup layer before retrieval: normalize every identifier
(lowercase, no spaces / hyphens) and map it to its module. Exact match -> rank 1,
no match -> fall back to hybrid, nothing changes.

Files:

- `run_alias.py` : build the alias table (164 keys, no collision), mark which
  queries fire it, reuse hybrid ranks from step4 as fallback
  -> `benchmark2_alias_ranks.json`
- `analyze_step5.py` : before / after table -> `step5_before_after.csv`

How to run (from project root, step4 result must exist):

```bash
python experiments/step5/run_alias.py
python experiments/step5/analyze_step5.py
```

Main results (frozen):

- position codes: R@1 goes 0.20 -> 1.00 (median rank 3 -> 1, wilcoxon p = 4.8e-07)
- bare acronyms: 0.41 -> 1.00 (also the synthetic ones, alias doesn't care if
  the word exists in text)
- official codes: hybrid was already 1.00, alias adds nothing there, we say so
- recovery rate on all 164 bare identifier queries: 100%
- what it does NOT fix: sentence queries never fire the alias (0/410),
  the dilution problem from step3 stays open
- no regression: 0/120 realistic questions fire the alias, so on the realistic
  benchmark alias + hybrid = pure hybrid, query by query
