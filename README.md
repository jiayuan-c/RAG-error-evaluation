# Specific errors in RAG system components

A RAG question-answering system over the LMU Computer Science Master's module
handbook (INF-M-120), together with an analysis of where it fails. The
pipeline is chunking, retrieval (BM25 / dense / hybrid), reranking, and answer
generation with DeepSeek. We diagnose the errors on two benchmarks and fix the
two biggest sources. The write-up is in `Paper_PDF.pdf`.

## Setup

We use Python 3.12; anything from 3.10 up should work.

    pip install -r requirements.txt

Generation and the LLM judge call DeepSeek through its OpenAI-compatible API,
so you need a key. Put it in a `.env` file in the repository root:

    DEEPSEEK_API_KEY=your_key_here
    # optional, defaults to deepseek-chat:
    # DEEPSEEK_MODEL=deepseek-chat

`.env` is git-ignored. Every script uses paths relative to the repository
root, so run all commands from there.

## What is where

**`data/`**

| Item | What it is |
| --- | --- |
| `chunks/modules.json` | 41 modules parsed from the handbook (one module = one chunk) |
| `Benchmark1.json` | 120 realistic questions with gold answers (Dataset 1) |
| `benchmark2/` | 574 controlled identifier queries (Dataset 2) |
| `index/` | retrieval index; not committed, rebuilt by `build_index.py` |

**`src/`** - the RAG system and the Dataset 1 diagnosis

| Script | What it does |
| --- | --- |
| `clean.py` | handbook PDF to `data/chunks/modules.json` (docling) |
| `build_index.py` | encode the chunks into `data/index/` |
| `chunk_utils.py`, `encoder.py`, `index_io.py` | shared helpers (chunk text, bge-m3, index I/O) |
| `retriever_bm25.py`, `retriever_dense.py`, `retriever_hybrid.py` | the three retrievers |
| `run_retrieval_*.py` | run one retriever over a query set, score Recall@k and nDCG |
| `generate_answers.py` | answer each question from the retrieved chunks |
| `generator_ds.py`, `generate_ds_cal.py` | DeepSeek generation (plain / calculation-tuned prompt) |
| `llm_judge.py` | judge an answer against the gold answer |
| `failure_distribution.py` | turn the judgments into a retrieval / generation / OK table |
| `rerank_qwen3_colab.py` | Qwen3 reranker (run on Colab for the GPU) |
| `app.py` | small Streamlit demo, optional, not needed for the results |

**`experiments/`** - the controlled Dataset 2 experiments (see `experiments/README.md`)

| Folder | What it tests |
| --- | --- |
| `benchmark2_build/` | scripts that build `data/benchmark2/` |
| `Query_surface_form/` | does phrasing hurt retrieval? full name vs acronym, bare vs sentence |
| `Retriever_comparison/` | which retriever finds which identifier form |
| `Alias_lookup/` | the lookup-table fix for identifier queries |

**Outputs**

| Folder | What it is |
| --- | --- |
| `eval_results/` | Dataset 1 diagnosis outputs (frozen) |
| `rerank_results/` | reranking experiment outputs (frozen) |

## Reproducing the results

Run everything from the repository root. The committed `.json` and `.csv`
outputs are frozen; the commands below regenerate them. Scripts with more
options list them in their docstring.

```text
[1] Build the retrieval index (once)
    python src/build_index.py
    
              |
              v

[2] Dataset 1: locate the errors (retrieval vs generation)
    python src/run_retrieval_dense.py   --queries data/Benchmark1.json
    python src/run_retrieval_bm25.py    --queries data/Benchmark1.json
    python src/run_retrieval_hybrid.py  --queries data/Benchmark1.json

              |
              | feed the retrieved chunks into generation, then judge
              v   

    python src/generate_answers.py      --gold data/Benchmark1.json ...
    python src/llm_judge.py             --in <generated> --out <judged>
    python src/failure_distribution.py  eval_results/judged_answers.json --csv eval_results/out.csv

              |
              v

[3] Reduce retrieval errors, part 1: reranking (Qwen3, on Colab)
    python src/rerank_qwen3_colab.py                      # outputs -> rerank_results/

              |
              v
              
[4] Reduce retrieval errors, part 2 + explain them: Dataset 2 experiments
    (benchmark already built under data/benchmark2/, no need to rebuild)
    python experiments/Query_surface_form/run_dense_ranks.py  &&  python experiments/Query_surface_form/analyze.py
    python experiments/Retriever_comparison/run_all_ranks.py  &&  python experiments/Retriever_comparison/analyze.py
    python experiments/Alias_lookup/run_alias.py              &&  python experiments/Alias_lookup/analyze.py
    (run Retriever_comparison before Alias_lookup: the alias reuses its ranks)
```

## References for the components we use

- BM25: Robertson and Zaragoza, 2009.
- Dense embeddings: BAAI bge-m3 (Chen et al., 2024).
- Hybrid fusion: reciprocal rank fusion (Cormack et al., 2009).
- Reranker: Qwen3-Reranker-0.6B.
- Generation and judging: DeepSeek (deepseek-chat).
