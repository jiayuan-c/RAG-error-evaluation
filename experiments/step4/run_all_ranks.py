"""Step 4: rank of the gold module under dense / BM25 / hybrid for every
benchmark2 query (all 574 rows: 4 identifier forms, bare + carrier sentences).

Extends step3_surface_form/run_dense_ranks.py to all three retrievers so
Steps 4-5 share one matrix (identifier form x retriever).

Run from the project root:
    python experiments/step4_retrievers/run_all_ranks.py
"""
import sys, json
sys.path.insert(0, "src")  # add src/ to path
from index_io import Query, load_chunks, load_doc_embeddings
from encoder import encode
from retriever_dense import DenseRetriever
from retriever_bm25 import BM25Retriever
from retriever_hybrid import HybridRetriever

BENCH = "data/benchmark2/benchmark2.json"
DST   = "experiments/step4_retrievers/benchmark2_all_ranks.json"

chunks  = load_chunks()
code_of = [c["inf_code"] for c in chunks]
dense   = DenseRetriever(load_doc_embeddings())
bm25    = BM25Retriever(chunks)
hybrid  = HybridRetriever(dense, bm25)

K = len(chunks)  # rank over the full collection (41)


def gold_rank(results, gold):
    for r, (i, score) in enumerate(results, 1):
        if code_of[i] == gold:
            return r, score
    return 999, 0.0


rows = json.load(open(BENCH, encoding="utf-8"))
out = []
for n, r in enumerate(rows, 1):
    q = Query(text=r["text"], vec=encode([r["text"]])[0])

    r["rank_dense"],  _        = gold_rank(dense.search(q, k=K),  r["gold"])
    r["rank_bm25"],   bm_score = gold_rank(bm25.search(q, k=K),   r["gold"])
    r["rank_hybrid"], _        = gold_rank(hybrid.search(q, k=K), r["gold"])
    # score 0 = no token overlap between query and the gold module's text;
    # the BM25 "rank" is then just a tie position and should be read as
    # not-found (feeds the findable-token diagnostic in analyze_step4.py)
    r["bm25_score_zero"] = bm_score == 0.0

    out.append(r)
    if n % 100 == 0:
        print(f"{n}/{len(rows)}")

json.dump(out, open(DST, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(f"done: {len(out)} -> {DST}")
