# IR-SoSe2026 - Modulhandbuch QA

Error analysis of a RAG system over the LMU CS Master's module handbook
(INF-M-120). Retrieval with `bge-m3` (dense), BM25 (sparse) and their hybrid;
answer generation and LLM-judging with DeepSeek.

## Setup

Python >= 3.10 (we use 3.12).

    pip install -r requirements.txt

Generation and the LLM judge use DeepSeek through the OpenAI-compatible API.
Create a `.env` file in the project root:

    DEEPSEEK_API_KEY=your_key_here
    # optional, defaults to deepseek-chat:
    # DEEPSEEK_MODEL=deepseek-chat

`.env` is git-ignored. All scripts use paths relative to the project root, so
run every command from the repository root.

## Repository layout

    src/                     RAG system + retrieval/diagnosis scripts
      clean.py               PDF -> data/chunks/modules.json (docling)
      chunk_utils.py         build the chunk text + payload for one module
      build_index.py         encode chunks -> data/index/ (chunks.json + doc_embeddings.npy)
      encoder.py             bge-m3 text -> vector (CUDA / MPS / CPU)
      index_io.py            load the index back; Query container
      retriever_bm25.py      sparse retrieval (BM25)
      retriever_dense.py     dense retrieval (cosine over bge-m3 vectors)
      retriever_hybrid.py    hybrid (weighted reciprocal-rank fusion)
      run_retrieval_*.py     run + score one retriever (Recall@k, nDCG)
      generator_ds.py        DeepSeek answer generation (used)
      generate_answers.py    generate an answer per method from retrieved chunks
      llm_judge.py          LLM-judge answers vs gold (correctness); cites_gold computed in code
      failure_distribution.py  retrieval% / generation% / OK% table
      app.py, generator.py   demo Streamlit UI (legacy Gemini; not used for the results)

    data/
      chunks/modules.json    41 parsed modules (one module = one chunk)
      Benchmark1.json          Benchmark 1: 120 realistic questions + gold
      benchmark2/            Benchmark 2: controlled queries (see experiments/README.md)
      index/                 built retrieval index

    experiments/             Benchmark 2 construction + experiments - see experiments/README.md
      benchmark2_build/      scripts that build data/benchmark2/
      Query_surface_form/ Retriever_comparison/ Alias_lookup/   surface-form / retriever / alias experiments (each with a README)
    eval_results/            Benchmark 1 diagnosis outputs (frozen)
    rerank_results/          reranking experiment (documented with that part)

## Reproducing the results

Everything runs from the project root. The committed `*.json` / `*.csv`
outputs are frozen; rerunning reproduces the same values.

1. Build the retrieval index (once, or when `modules.json` changes):

       python src/build_index.py

2. Retrieval + generation diagnosis on Benchmark 1 (each script takes its own
   `--queries` / `--out` options, see its docstring):

       python src/run_retrieval_dense.py  --queries data/Benchmark1.json
       python src/run_retrieval_bm25.py   --queries data/Benchmark1.json
       python src/run_retrieval_hybrid.py --queries data/Benchmark1.json
       python src/generate_answers.py     ...      # answers per method
       python src/llm_judge.py --in <generated> --out <judged>
       python src/failure_distribution.py eval_results/judged_answers.json --csv eval_results/out.csv

3. Benchmark 2 experiments (surface form, retriever comparison, alias fix):
   see `experiments/README.md` for the exact order and commands.

## References for borrowed components

- BM25: Robertson and Zaragoza, 2009.
- Dense embeddings: BAAI `bge-m3` (Chen et al., 2024).
- Hybrid: reciprocal-rank fusion (Cormack et al., 2009).
- Generation and LLM judge: DeepSeek (deepseek-chat).
