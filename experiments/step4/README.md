# step4: retriever experiment

Run the same 574 benchmark2 queries through dense, bm25 and hybrid,
see which retriever can find which query form.

Files:

- `run_all_ranks.py` : record the rank of gold module under all three retrievers
  -> `benchmark2_all_ranks.json` (also marks bm25_score_zero, see below)
- `analyze_step4.py` : main table (bare queries only, 4 forms x 3 retrievers --
  step4 asks "who can find the identifier itself", the sentence versions are
  step3's topic), wilcoxon test, findable-word diagnostic
- `step4_matrix.csv` : the main table for the report

How to run (from project root):

```bash
python experiments/step4/run_all_ranks.py    # slow, re-encode 574 queries
python experiments/step4/analyze_step4.py    # fast
```

Main results (frozen):

- position codes: the typed code ("WP3") shares no word with the module text ("WP 3"),
  41/41 queries like this. so bm25 almost never finds them (R@5 = 0.12, median rank 21).
  dense survives by subwords (R@5 = 0.95) but R@1 only 0.61. hybrid gets dragged
  down by bm25 (R@1 = 0.20). nobody reaches rank 1 reliably -> this is what step5 fixes
- official codes: "INF-MSE" splits into words that do exist in text, dense and bm25
  both fine (medians 1, wilcoxon p = 0.61, no difference), and hybrid is perfect 1.00/1.00
- hybrid is not always the best: on acronyms hybrid R@1 = 0.41 while pure dense = 0.73,
  fusing with a blind bm25 pulls the good retriever down
- the bm25_score_zero flag also splits acronyms into real ones (12, appear in text,
  dense bare R@1 = 0.92) and synthetic ones (29, made up by us, R@1 = 0.66) --
  we report both groups in the paper
