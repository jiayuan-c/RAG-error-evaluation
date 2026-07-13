# step5 — alias lookup

No retriever finds exact identifiers reliably (see step4), so we stop
retrieving them and look them up instead. Build a table from every
identifier to its module under a normalized key (lowercase, no spaces or
hyphens), so "WP 3" / "WP3" / "wp3" all become "wp3". On a hit return the
module at rank 1, on a miss fall back to hybrid.

step4 must run first: on a miss the alias reuses the hybrid ranks from
`experiments/step4/benchmark2_all_ranks.json`, so retrieval is not run
again. Run from the project root:

    python experiments/step5/run_alias.py      # builds the table, reuses step4 ranks
    python experiments/step5/analyze_step5.py  # before / after table

Files:

- `run_alias.py` — build the 164-key alias table, mark which queries fire it,
  also check it never fires on the 120 realistic questions (`data/Gold_0_4.json`)
  -> `benchmark2_alias_ranks.json`
- `analyze_step5.py` — before (hybrid) vs after (alias+hybrid) per form
  -> `step5_before_after.csv`

Main numbers (frozen): position codes R@1 0.20 -> 1.00, bare acronyms
0.41 -> 1.00; sentence queries fire 0/410 (dilution stays open); realistic
questions fire 0/120 (no regression).
