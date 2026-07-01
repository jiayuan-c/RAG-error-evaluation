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
          "Methods of Software Engineering"]:
    print(f"  dense rank {rank_dense(q, 'INF-MSE'):>3}  <-  {q!r}")
print("  (read the spread: how stable is the rank across phrasings?)")

# ── Part 1b: the literal code -- dense (meaning) vs bm25 (string) ──────────
header("Part 1b | The literal code 'INF-MSE': dense vs bm25")
print(f"  dense rank: {rank_dense('INF-MSE', 'INF-MSE')}")
print(f"  bm25  rank: {rank_bm25('INF-MSE', 'INF-MSE')}")
print("  (dense matches meaning, not strings; bm25 matches the literal token)")

# ── Part 2: not a one-off -- Recall@1 over a batch ────────────────────────
header("Part 2 | Not a one-off: Recall@1 over 10 questions")
QA = [
    ("How many credits does IT Security provide?", "INF-ITS"),
    ("Is MSE available during the winter?", "INF-MSE"),
    ("What does KRR stand for?", "INF-KRR"),
    ("Is WP2 part of the bachelor program?", "INF-LoSp"),
    ("How many semesters does P1 take?", "INF-PfTI"),
    ("Are there any courses that focus on apple devices?", "INF-IOS"),
    ("Is the IT-Management exam written or oral?", "INF-ITM"),
    ("What specifics for Spatial, Temporal and Multimedia Databases", "INF-STMDB"),
    ("I failed Knowledge Discovery in Databases I, can I retry?", "INF-KDDI"),
    ("How much time for Compiler Technique and Type System in days?", "INF-CtTs"),
]
ranks = [rank_dense(q, g) for q, g in QA]
for (q, g), r in zip(QA, ranks):
    flag = "  <-- missed top-5" if r > 5 else ""
    print(f"  rank {r:>3} | {g:12} | {q[:42]}{flag}")
recall_at_1 = sum(1 for r in ranks if r == 1) / len(ranks)
missed = sum(1 for r in ranks if r > 5)
print(f"\n  Recall@1 = {recall_at_1:.2f}   ({missed} of 10 don't even make the top 5)")