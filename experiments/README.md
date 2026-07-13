# Experiments based on controlled benchmark (Benchmark 2)

These experiments study *why* retrieval fails on identifier queries, using
the controlled benchmark. They correspond to the "Reranking / Identifier
Errors and Alias Lookup" evaluation in the report.

## Benchmark 2

This benchmark is already built and committed under `data/benchmark2/`
(`controlled_modules.json`, `carries.json`, `benchmark2.json`). To reproduce
the experiments, use these committed files as-is; they are the authoritative
version.

The build scripts in `benchmark2_build/` document how it was made:

| Script | Input → Output |
| --- | --- |
| `benchmark2_build/build_controlled_modules.py` | `modules.json` → `data/benchmark2/controlled_modules.json` |
| `benchmark2_build/build_controlled_benchmark.py` | + `data/benchmark2/carries.json` → `data/benchmark2/benchmark2.json` |

`build_controlled_modules.py` derives the four identifiers per module (full
name, acronym, official code, position code). Its acronyms are only a first
draft: they were then corrected by hand in
`data/benchmark2/controlled_modules.json` (e.g. the iOS practical course is
PCIOSD, not PCOSD). `build_controlled_benchmark.py` expands full names and
acronyms with the carrier templates in `carries.json` into the 574 queries.

> **Do NOT re-run `build_controlled_modules.py`** on the committed data: it
> would overwrite the hand-corrected acronyms. The committed
> `controlled_modules.json` / `benchmark2.json` are the frozen ground truth.

## Run the experiments (in order)

The retrieval index (`data/index/`) must exist first: `python src/build_index.py`.

| Folder | What it tests |
| --- | --- |
| `Query_surface_form/` | Surface form: full name vs. acronym, bare vs. sentence (dense only) |
| `Retriever_comparison/` | Retriever comparison: 4 forms × {dense, BM25, hybrid} |
| `Alias_lookup/` | Alias lookup fix (reuses `Retriever_comparison` ranks, so run it first) |

Each folder has a `run_*.py` that produces the ranks and an `analyze.py` that
writes the table and figure. The `*.json` / `*.csv` / `*.png` outputs are
committed and frozen; rerunning reproduces the same values.
