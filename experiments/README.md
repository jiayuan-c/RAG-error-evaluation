# experiments — controlled benchmark (Benchmark 2)

These experiments study *why* retrieval fails on identifier queries, using
the controlled benchmark. They correspond to the "Reranking / Identifier
Errors and Alias Lookup" evaluation in the report.

## Build the benchmark (once)

From the project root:

    python src/build_controlled_modules.py     # modules.json -> data/benchmark2/controlled_modules.json
    python src/build_controlled_benchmark.py   # + data/benchmark2/carries.json -> data/benchmark2/benchmark2.json

`build_controlled_modules.py` derives the four identifiers per module (full
name, acronym, official code, position code). The acronyms are generated
automatically and were then corrected by hand in
`data/benchmark2/controlled_modules.json` (e.g. the iOS practical course is
PCIOSD, not PCOSD). `build_controlled_benchmark.py` expands full names and
acronyms with the carrier templates in `carries.json` into the 574 queries.

## Run the experiments (in order)

The retrieval index (`data/index/`) must exist first (`python src/build_index.py`).

    step3/   surface form: full name vs acronym, bare vs sentence  (dense only)
    step4/   retriever comparison: 4 forms x {dense, BM25, hybrid}
    step5/   alias lookup fix   (reuses step4's hybrid ranks, so run step4 first)

Each folder has its own README with the exact commands and the frozen
numbers. The `*.json` / `*.csv` / `*.png` outputs are committed and frozen;
rerunning reproduces the same values.
