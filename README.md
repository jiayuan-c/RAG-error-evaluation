# IR-SoSe2026 — Modulhandbuch Q&A

Retrieval system over the CS Master's module handbook (INF-M-120)
with `bge-m3` + answer generation with Google Gemini.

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
