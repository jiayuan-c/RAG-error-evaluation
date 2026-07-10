# step4 analysis, for every query form and every retriever: R@1, R@5, median rank.
# plus three extra checks:
#   1. wilcoxon dense vs bm25 on official codes (the old H2 question)
#   2. position codes: how many fall outside top-5 under each retriever
#   3. bm25_score_zero: the typed code shares no word with the module text,
#      e.g. student types "WP3" but text writes "WP 3"
# run from project root:  python experiments/step4/analyze_step4.py

import json, statistics, csv
from scipy.stats import wilcoxon

rows = json.load(open("experiments/step4/benchmark2_all_ranks.json", encoding="utf-8"))

FORMS = [("full_name", "bare"), ("full_name", "sentence"),
         ("acronym", "bare"), ("acronym", "sentence"),
         ("official_code", "bare"), ("position_code", "bare")]
RETRIEVERS = ["dense", "bm25", "hybrid"]

# ---- main numbers, one line per form x retriever ----
table = []
for ident, ctx in FORMS:
    group = [r for r in rows if r["identifier"] == ident and r["context"] == ctx]
    n = len(group)
    zero = sum(1 for r in group if r["bm25_score_zero"])
    for m in RETRIEVERS:
        ranks = [r["rank_" + m] for r in group]
        r1 = sum(1 for x in ranks if x <= 1) / n
        r5 = sum(1 for x in ranks if x <= 5) / n
        med = statistics.median(ranks)
        print(f"{ident} {ctx}  {m}:  R@1={r1:.2f}  R@5={r5:.2f}  median rank={med}")
        table.append({"form": ident + "/" + ctx, "retriever": m, "n": n,
                      "recall_at_1": round(r1, 3), "recall_at_5": round(r5, 3),
                      "median_rank": med, "no_word_overlap": zero})
    print(f"   -> {zero}/{n} queries share no word with the gold module text")
    print()

with open("experiments/step4/step4_matrix.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(table[0].keys()))
    writer.writeheader()
    writer.writerows(table)
print("saved -> experiments/step4/step4_matrix.csv")

# ---- check 1: wilcoxon on official codes, dense vs bm25 ----
# only here, because H2 asked exactly this question. we do NOT test position codes:
# their bm25 ranks are just tie order (score 0), testing them would be wrong.
official = [r for r in rows if r["identifier"] == "official_code"]
dense_ranks = [r["rank_dense"] for r in official]
bm25_ranks = [r["rank_bm25"] for r in official]
stat, p = wilcoxon(dense_ranks, bm25_ranks)
print(f"\nofficial codes: median dense={statistics.median(dense_ranks)}, "
      f"median bm25={statistics.median(bm25_ranks)}, wilcoxon p={p:.4g}")

# ---- check 2: position codes outside top-5 ----
position = [r for r in rows if r["identifier"] == "position_code"]
print("position codes outside top-5:")
for m in RETRIEVERS:
    misses = sum(1 for r in position if r["rank_" + m] > 5)
    print(f"   {m}: {misses}/{len(position)}")

# ---- check 3: some examples of zero-overlap codes ----
print("examples of codes with no word overlap (their bm25 rank is only tie order):")
for r in position[:5]:
    if r["bm25_score_zero"]:
        print(f"   '{r['text']}' -> gold {r['gold']}, bm25 rank {r['rank_bm25']}, dense rank {r['rank_dense']}")
