# step3: surface form experiment

Same information need, only change how the module is written (full name or acronym,
bare or inside a sentence), then check if dense retrieval still finds the module.

Files:

- `run_dense_ranks.py` : run all 574 queries in `data/benchmark2/benchmark2.json`
  with dense retrieval, record the rank of the gold module -> `benchmark2_dense_ranks.json`
- `analyze_step3.py` : compute the recall table, dilution penalty, wilcoxon test,
  and draw the figure
- `step3_recall.png`, `step3_table.csv` : outputs for the report

How to run (from project root):

```bash
python experiments/step3/run_dense_ranks.py   # slow, re-encode 574 queries
python experiments/step3/analyze_step3.py     # fast
```

Main results (frozen, don't rerun unless benchmark changes):

- full name: R@1 = 97.6% bare / 97.1% in sentence  -> robust however you ask,
  the sentence itself does no harm (this row is our control)
- acronym: 73.2% bare / 63.4% in sentence  -> already weak, sentence makes it worse
- the drop is concentrated in a few modules, worst case INF-MSE rank 1 -> 20,
  most modules are fine (see step3_table.csv)
