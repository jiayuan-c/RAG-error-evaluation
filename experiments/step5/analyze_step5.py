import json, statistics, csv
from scipy.stats import wilcoxon

rows = json.load(open("experiments/step5/benchmark2_alias_ranks.json", encoding="utf-8"))

FORMS = [("full_name", "bare"), ("full_name", "sentence"),
         ("acronym", "bare"), ("acronym", "sentence"),
         ("official_code", "bare"), ("position_code", "bare")]

table = []
for ident, ctx in FORMS:
    group = [r for r in rows if r["identifier"] == ident and r["context"] == ctx]
    n = len(group)
    before1 = sum(1 for r in group if r["rank_hybrid"] <= 1) / n
    after1 = sum(1 for r in group if r["rank_alias"] <= 1) / n
    before5 = sum(1 for r in group if r["rank_hybrid"] <= 5) / n
    after5 = sum(1 for r in group if r["rank_alias"] <= 5) / n
    fired = sum(1 for r in group if r["alias_fired"])
    print(f"{ident} {ctx}:  R@1 {before1:.2f} -> {after1:.2f}   R@5 {before5:.2f} -> {after5:.2f}   fired {fired}/{n}")
    table.append({"form": ident + "/" + ctx, "n": n,
                  "before_r1": round(before1, 3), "after_r1": round(after1, 3),
                  "before_r5": round(before5, 3), "after_r5": round(after5, 3),
                  "alias_fired": fired})

with open("experiments/step5/step5_before_after.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(table[0].keys()))
    writer.writeheader()
    writer.writerows(table)
print("saved -> experiments/step5/step5_before_after.csv")

# is the improvement on position codes significant? (the query class step5 is for)
position = [r for r in rows if r["identifier"] == "position_code"]
before_ranks = [r["rank_hybrid"] for r in position]
after_ranks = [r["rank_alias"] for r in position]
stat, p = wilcoxon(before_ranks, after_ranks)
print(f"\nposition codes: median rank {statistics.median(before_ranks)} -> "
      f"{statistics.median(after_ranks)}, wilcoxon p={p:.4g}")

# how many bare identifier queries land on rank 1 after the fix
bare = [r for r in rows if r["context"] == "bare"]
recovered = sum(1 for r in bare if r["rank_alias"] == 1)
print(f"recovery on bare queries: {recovered}/{len(bare)}")
