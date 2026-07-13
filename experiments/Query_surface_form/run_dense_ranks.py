import sys, json
sys.path.insert(0, "src") # add src/ to path
from index_io import Query, load_chunks, load_doc_embeddings
from encoder import encode
from retriever_dense import DenseRetriever


BENCH = "data/benchmark2/benchmark2.json"
DST   = "experiments/Query_surface_form/benchmark2_dense_ranks.json"

chunks  = load_chunks()                     
code_of = [c["inf_code"] for c in chunks]     
dense   = DenseRetriever(load_doc_embeddings())


def rank_dense(text, gold):
    vec = encode([text])[0]                      # encodde query to vector
    results = dense.search(Query(text=text, vec=vec), k=len(chunks))
    for r, (i, score) in enumerate(results, 1):  # r is rank, i is index of chunk, score is similarity
        if code_of[i] == gold:                   # find the correct chunk
            return r
    return 999      

rows = json.load(open(BENCH, encoding="utf-8"))
out = []
for r in rows:
    r["rank_dense"] = rank_dense(r["text"], r["gold"])   # add a rank field for each row
    out.append(r)

json.dump(out, open(DST, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(f"done: {len(out)}  -> {DST}")