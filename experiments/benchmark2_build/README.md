# benchmark2_build - how Benchmark 2 was constructed

These two scripts build the controlled benchmark. The result is already
committed under `data/benchmark2/` and is the frozen version used by the
experiments - you normally do not need to run these.

    build_controlled_modules.py     data/chunks/modules.json -> data/benchmark2/controlled_modules.json
    build_controlled_benchmark.py   controlled_modules.json + carries.json -> data/benchmark2/benchmark2.json

Both read/write paths relative to the project root, so run them from there.

One caveat: `build_controlled_modules.py` only auto-derives a first-draft acronym
per module (uppercase letters). The acronyms in the committed
`controlled_modules.json` were then corrected by hand (e.g. PCIOSD, not
PCOSD; CA2, not CA). Re-running the script would overwrite those
corrections, so treat the committed data as ground truth.
