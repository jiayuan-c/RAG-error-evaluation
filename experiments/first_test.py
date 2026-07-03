import sys; sys.path.insert(0, "src")
from index_io import Query, load_chunks, load_doc_embeddings
from encoder import encode
from retriever_dense import DenseRetriever
from retriever_bm25 import BM25Index

chunks = load_chunks()
dense = DenseRetriever(load_doc_embeddings())
bm = BM25Index()

def rank_dense(q, gold):
    res = dense.search(Query(text=q, vec=encode([q])[0]), k=len(chunks))
    for r, (i, _) in enumerate(res, 1):
        if chunks[i]["inf_code"] == gold:
            return r
    return 999

def rank_bm25(q, gold):
    for r, p in enumerate(bm.search(q, top_k=len(chunks)), 1):
        if p["inf_code"] == gold:
            return r
    return 999

def header(t):
    print("\n" + "=" * 70 + f"\n{t}\n" + "=" * 70)

# ── Part 1a: same course, asked four ways (dense is sensitive to phrasing) ──
header("Part 1a | Same course INF-MSE, four phrasings (dense rank)")
for q in ["MSE",
          "MSE winter",
          "Is MSE available during the winter?",
          "Methods of Software Engineering",
          "Is Methods of Software Engineering available during the winter?"]:
    print(f"  dense rank {rank_dense(q, 'INF-MSE'):>3}  <-  {q!r}")
print("  (read the spread: how stable is the rank across phrasings?)")

# ── Part 1b: the literal code -- dense (meaning) vs bm25 (string) ──────────
header("Part 1b | The literal code 'INF-MSE': dense vs bm25")
print(f"  dense rank: {rank_dense('INF-MSE', 'INF-MSE')}")
print(f"  bm25  rank: {rank_bm25('INF-MSE', 'INF-MSE')}")
print("  (dense matches meaning, not strings; bm25 matches the literal token)")
