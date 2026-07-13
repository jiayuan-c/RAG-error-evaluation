# IR-SoSe2026 — Modulhandbuch Q&A

Retrieval system over the CS Master's module handbook (INF-M-120)
with `bge-m3` + answer generation with DeepSeek-V4-Flash.

## Pipeline

```text
PDF ─clean.py─> modules.json ─build_index.py─> data/index/ ─app.py─> Q&A UI
```

- **clean.py** — PDF → `data/chunks/modules.json` (parse modules + metadata)
- **chunk_utils.py** — build the chunk text + payload for each module
- **build_index.py** — encode chunks → `data/index/chunks.json` + `doc_embeddings.npy`
- **encoder.py** — `bge-m3` text → vector (auto-picks CUDA / MPS / CPU)
- **index_io.py** — load the index back; `Query` container
- **retriever_bm25.py** — sparse retrieval BM25 as baseline
- **retriever_dense.py** — cosine (dot-product) search over the vectors
- **retriever_hybrid.py** — combine sparse and dense retrieval
- **generator.py** — Gemini answer generation
- **app.py** — Streamlit UI: retrieve → answer + references


## Setup

Requires **Python >= 3.10** (we use 3.12).


### API key

Answer generation uses Google Gemini. Get a free key at
<https://aistudio.google.com/apikey>, then create a `.env` file in the project root:

```bash
GEMINI_API_KEY=your_key_here
# optional, defaults to gemini-2.0-flash:
# GEMINI_MODEL=gemini-2.0-flash
```

`.env` is git-ignored, so your key is never committed. Without a key the app still
runs — it just shows the retrieved sources without a generated answer.

## Run

From the **project root**, run in order:

```bash
python src/clean.py                # PDF -> data/chunks/modules.json (slow; skip if modules.json exists)
python src/build_index.py          # build the index (only needed once / when data changes)
streamlit run src/app.py           # start the UI
```

`clean.py` parses the PDF with docling and only needs to run when the source PDF
changes; `build_index.py` (re)builds `data/index/` and downloads the `bge-m3`
model on first run.

### Retrieval methods

In the UI, pick one from the **Retrieval method** dropdown. The dropdown only lists
methods whose files exist:

- **dense** — `bge-m3` vector similarity (cosine). Available now.
- **bm25** — keyword / BM25 scoring. Appears once `retriever_bm25.py` exists.
- **hybrid** — dense + BM25 fusion. Appears once `retriever_hybrid.py` exists.

To run a retriever on its own (no UI) while developing, from the **project root**:

```bash
PYTHONPATH=src python - <<'PY'
from index_io import Query, load_chunks, load_doc_embeddings
from encoder import encode
from retriever_dense import DenseRetriever          # or BM25Retriever / HybridRetriever

chunks = load_chunks()
r = DenseRetriever(load_doc_embeddings())            # bm25: BM25Retriever(chunks)
q = Query(text="machine learning", vec=encode(["machine learning"])[0])
for i, score in r.search(q, k=5):
    print(round(score, 3), chunks[i]["code"], chunks[i]["name"])
PY
```
## data
### benchmarks
Use `src/build_controlled_modules.py` to create structured module metadata, save the results 
in `data/benchmark2/controlled_modules.json`. Then manually check and change some details to fit our task more.
For example the acronym of ‘Practical Course on iOS Development’ module is marked as ‘PCIOSD’ instead of ‘PCOSD’, 
and ‘Computer Architecture 2’ is marked as ‘CA2’ instead of ‘CA’.

## adding a retriever (BM25 / Hybrid)

`app.py` **auto-discovers** retrievers: it already tries to import `BM25Retriever`
and `HybridRetriever` and, if found, adds them to the method dropdown. So you
**do not edit `app.py`** — just add your file using the *exact* names below and the
shared interface (copy the shape of `retriever_dense.py`):

```python
class BM25Retriever:                 # or HybridRetriever
    name = "bm25"                    # short id used in the UI picker
    def search(self, query: Query, k: int = 10) -> list[tuple[int, float]]:
        # return [(chunk_index, score), ...], best score first, length <= k
        ...
```

**Naming must match exactly** — auto-discovery imports these literal names, so a typo means your retriever silently won't show up:

- `retriever_bm25.py` → class `BM25Retriever`, built as `BM25Retriever(chunks)`
- `retriever_hybrid.py` → class `HybridRetriever`, built as `HybridRetriever(dense, bm25)`

Each class also needs a `name` attribute (e.g. `"bm25"`) and the
`search(query, k) -> list[tuple[int, float]]` method shown above.

**Interface contract (must hold for every retriever):**

- **Input** — a `Query` object (from `index_io`): use `query.text` for BM25,
  `query.vec` for dense parts.
- **Output** — a list of `(chunk_index, score)`, sorted best-first, at most `k` items.
- **`chunk_index`** must index into the *same* `chunks` list returned by
  `load_chunks()` — that is how `app.py` resolves a hit back to a module (`chunks[i]`).

# Retrieval Evaluation Pipeline

Evaluates three retrieval methods (**BM25**, **Dense**, **Hybrid**) on the module
handbook RAG system, then generates and LLM-judges answers produced from each
method's retrieved chunks.

## Pipeline overview

```
modules.json
     │
     ▼
build_index.py ──────────► data/index/chunks.json
                            data/index/doc_embeddings.npy
     │
     ├──► run_retrieval_bm25.py ──► retrieval_results/bm25_results_top5.json
     ├──► run_retrieval_dense.py  ──► retrieval_results/dense_results_top5.json
     └──► run_retrieval_hybrid.py ──► retrieval_results/hybrid_results_top5.json
                    │
                    ▼
          compare_results.py ──► comparison.json      (Recall@5 / MRR per method)
                    │
                    ▼
          generate_answers.py ──► generated_answers.json   (DeepSeek answer per method)
                    │
                    ▼
             llm_judge2.py ──► judged_answers.json      (correctness score per method)
```

## Prerequisites

```bash
pip install rank-bm25 sentence-transformers torch openai python-dotenv
```

Create a `.env` file in the project root:
```
DEEPSEEK_API_KEY=your_key_here
DEEPSEEK_MODEL=deepseek-chat        # optional
```

## Step-by-step

### 1. Build the retrieval index (once, or whenever `modules.json` changes)

```bash
python src/build_index.py
```
Reads `data/chunks/modules.json`, encodes every chunk with `bge-m3`
(`src/encoder.py`), and writes:
- `data/index/chunks.json` — chunk metadata + text (row order matters, aligned with embeddings)
- `data/index/doc_embeddings.npy` — normalized dense vectors, same row order

### 2. Run each retriever against the test set

```bash
python src/run_retrieval_bm25.py --queries data/Gold_0_4.json
python src/run_retrieval_dense.py --queries data/Gold_0_4.json
python src/run_retrieval_hybrid.py --queries data/Gold_0_4.json
```

- `run_retrieval_bm25.py` rebuilds its BM25 index from `data/index/chunks.json`.
- `run_retrieval_dense.py` and `run_retrieval_hybrid.py` read the prebuilt `data/index/chunks.json` + `data/index/doc_embeddings.npy` from step 1 — run `build_index.py` first.
- `run_retrieval_hybrid.py` fuses BM25 + dense via weighted reciprocal-rank fusion (RRF). Tunable:
  ```bash
  python src/run_retrieval_hybrid.py --queries ... --dense_weight 0.6 --bm25_weight 0.4 --rrf_k 60 --pool_size 50
  ```

All three write the same result schema per query:
```json
{
  "q_id": 2,
  "question": "How many credits does IT Security provide?",
  "gold_module": "INF-ITS",
  "gold_answer": "6 ECTS",
  "type": "lookup",
  "answerable": true,
  "top5": [
    {"rank": 1, "code": "P 2", "inf_code": "INF-ITS", "name": "IT Security", "ects": 6, "score": 8.42}
  ],
  "hit_at_5": true
}
```

### 3. Compare retrieval quality (Recall@5, MRR)

```bash
python src/compare_results.py \
    --bm25   retrieval_results/bm25_results_top5.json \
    --dense  retrieval_results/dense_results_top5.json \
    --hybrid retrieval_results/hybrid_results_top5.json \
    --out    eval_results/comparison.json
```
Prints a Recall@5 / MRR table overall and broken down by query `type`.

### 4. Generate answers from each method's retrieved chunks

```bash
python src/generate_answers.py \
    --bm25 retrieval_results/bm25_results_top5.json \
    --dense retrieval_results/dense_results_top5.json \
    --hybrid retrieval_results/hybrid_results_top5.json \
    --gold data/Gold_0_4.json \
    --out eval_results/generated_answers.json
```
Looks up full chunk text from `data/index/chunks.json` (via `inf_code`/`code`),
feeds each method's top-5 chunks + the question into `generator.generate()`
(DeepSeek), and saves the three generated answers side by side per query.

**Cost note:** 1 DeepSeek call per query per method (e.g. 20 queries × 3 methods = 60 calls).

### 5. LLM-judge the generated answers against gold labels

```bash
python src/llm_judge2.py --in eval_results/generated_answers.json --out eval_results/judged_answers.json
```
For each (query, method), asks DeepSeek to grade the generated answer against
`gold_answer` / `gold_module` at `temperature=0`, returning:
```json
{"correct": true, "score": 1.0, "cites_gold_module": true, "reasoning": "..."}
```
Prints a summary table:
```
Method         N   Accuracy  Avg Score  Cites Gold
--------------------------------------------------
bm25          20     60.00%     0.5500         55%
dense         20     75.00%     0.7000         70%
hybrid        20     80.00%     0.7500         80%
```

**Cost note:** 1 more DeepSeek call per query per method (same total as step 4).

## Files

| File | Purpose |
|---|---|
| `chunk_utils.py` | `build_chunk_text()` / `build_payload()` — turns a raw module record into indexed text + metadata |
| `index_io.py` | `Query` dataclass, `load_chunks()`, `load_doc_embeddings()` — shared I/O contract |
| `encoder.py` | bge-m3 embedding wrapper (`sentence-transformers`) |
| `build_index.py` | Builds `chunks.json` + `doc_embeddings.npy` from `modules.json` |
| `retriever_bm25.py` | `BM25Index` + `BM25Retriever` adapter (used by `run_retrieval_bm25.py` and hybrid retrieval) |
| `retriever_dense.py` | `DenseRetriever` — cosine similarity over normalized bge-m3 vectors |
| `retriever_hybrid.py` | `HybridRetriever` — weighted RRF fusion of dense + BM25 |
| `run_retrieval_bm25.py` / `run_retrieval_dense.py` / `run_retrieval_hybrid.py` | Run a queries JSON through one retriever, save top-5 + `hit_at_5` |
| `compare_results.py` | Aggregate Recall@5 / MRR across all three result files |
| `generator.py` | DeepSeek answer generation from question + context chunks |
| `generate_answers.py` | Run all three methods' top-5 chunks through `generator.generate()` |
| `llm_judge2.py` | LLM-judge generated answers against `gold_answer` / `gold_module` |

## Known limitations / things to watch

- Gold labels are module-level (`gold_module`), not chunk-level — fine as long as each module maps to exactly one chunk in `chunk_utils.py`.
- `chunk_utils._extract_ects` is a heuristic (max/sum across module components) — spot-check against a few known modules before trusting the numbers.
- The LLM judge is itself a model, not ground truth — spot-check `reasoning` fields in `judged_answers.json`, especially for `lookup`-type questions where exact figures matter.
- Nothing in this pipeline caches or batches LLM calls — reruns repeat the same API cost.
