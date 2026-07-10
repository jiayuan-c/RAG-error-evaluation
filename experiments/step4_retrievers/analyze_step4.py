# step4 analysis: which retriever can find which query form
# 1. main table: form x retriever -> R@1 / R@5 / median rank
# 2. wilcoxon dense vs bm25 on bare official codes
# 3. position codes: how many fall outside top-5 under each retriever
# 4. diagnostic: is the typed code a findable word in the module text?
#    (bm25_score_zero: e.g. student types "WP3" but text writes "WP 3", no word matches)
# run from project root:  python experiments/step4_retrievers/analyze_step4.py

import json, statistics as st, csv
from scipy.stats import wilcoxon

SRC = "experiments/step4_retrievers/benchmark2_all_ranks.json"
DST = "experiments/step4_retrievers/step4_matrix.csv"

rows = json.load(open(SRC, encoding="utf-8"))
RETRIEVERS = ("dense", "bm25", "hybrid")
FORMS = [("full_name", "bare"), ("full_name", "sentence"),
         ("acronym", "bare"), ("acronym", "sentence"),
         ("official_code", "bare"), ("position_code", "bare")]

# main table
table = []
print(f"{'form':24} {'n':>4}", *(f"{m:>19}" for m in RETRIEVERS), " zero-overlap")
print(" " * 29 + "R@1   R@5   med" * 3)
for ident, ctx in FORMS:
    g = [r for r in rows if r["identifier"] == ident and r["context"] == ctx]
    n = len(g)
    row = {"form": f"{ident}/{ctx}", "n": n}
    cells = []
    for m in RETRIEVERS:
        rk = [r[f"rank_{m}"] for r in g]
        r1, r5 = sum(x <= 1 for x in rk) / n, sum(x <= 5 for x in rk) / n
        med = st.median(rk)
        row |= {f"{m}_r1": round(r1, 3), f"{m}_r5": round(r5, 3), f"{m}_med": med}
        cells.append(f"{r1:.2f}  {r5:.2f}  {med:4.1f}")
    zero = sum(r["bm25_score_zero"] for r in g)
    row["bm25_zero_overlap"] = zero
    print(f"{row['form']:24} {n:>4}  " + "   ".join(cells) + f"   {zero}/{n}")
    table.append(row)

with open(DST, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
    w.writeheader(); w.writerows(table)
print(f"saved -> {DST}")

# wilcoxon on bare official codes, dense vs bm25 (read medians for direction, not only p!)
oc = [r for r in rows if r["identifier"] == "official_code"]
d = [r["rank_dense"] for r in oc]; b = [r["rank_bm25"] for r in oc]
stat, p = wilcoxon(d, b)
print(f"\nofficial codes (n={len(oc)}): median dense={st.median(d)}  "
      f"median bm25={st.median(b)}  wilcoxon p={p:.4g}")

# position codes outside top-5
pc = [r for r in rows if r["identifier"] == "position_code"]
fails = {m: sum(r[f"rank_{m}"] > 5 for r in pc) for m in RETRIEVERS}
print(f"position codes (n={len(pc)}) gold outside top-5: " +
      ", ".join(f"{m} {v}/{len(pc)}" for m, v in fails.items()))

# diagnostic: codes that share no word with the gold text, bm25 can never match these
for ident in ("official_code", "position_code"):
    g = [r for r in rows if r["identifier"] == ident]
    zero = [r for r in g if r["bm25_score_zero"]]
    print(f"{ident}: {len(zero)}/{len(g)} queries have no common word with gold module text")
    for r in zero[:5]:
        print(f"   e.g. '{r['text']}' -> gold {r['gold']} "
              f"(bm25 rank {r['rank_bm25']}, dense rank {r['rank_dense']})")
