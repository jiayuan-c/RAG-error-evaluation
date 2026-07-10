# step5 analysis: before (pure hybrid) vs after (alias + hybrid) per query form.
# recovery rate = share of bare identifier queries that land on rank 1 after the fix.
# honesty checks: sentence queries never fire the alias (dilution stays unfixed),
# and run_alias.py already showed 0/120 realistic queries fire (no regression).
# run from project root:  python experiments/step5/analyze_step5.py

import json, statistics as st, csv
from scipy.stats import wilcoxon

SRC = "experiments/step5/benchmark2_alias_ranks.json"
DST = "experiments/step5/step5_before_after.csv"

rows = json.load(open(SRC, encoding="utf-8"))
FORMS = [("full_name", "bare"), ("full_name", "sentence"),
         ("acronym", "bare"), ("acronym", "sentence"),
         ("official_code", "bare"), ("position_code", "bare")]

table = []
print(f"{'form':24} {'n':>4}   before R@1/R@5   after R@1/R@5   fired")
for ident, ctx in FORMS:
    g = [r for r in rows if r["identifier"] == ident and r["context"] == ctx]
    n = len(g)
    b1 = sum(r["rank_hybrid"] <= 1 for r in g) / n
    b5 = sum(r["rank_hybrid"] <= 5 for r in g) / n
    a1 = sum(r["rank_alias"] <= 1 for r in g) / n
    a5 = sum(r["rank_alias"] <= 5 for r in g) / n
    fired = sum(r["alias_fired"] for r in g)
    print(f"{ident+'/'+ctx:24} {n:>4}    {b1:.2f} / {b5:.2f}     {a1:.2f} / {a5:.2f}    {fired}/{n}")
    table.append({"form": f"{ident}/{ctx}", "n": n,
                  "before_r1": round(b1, 3), "before_r5": round(b5, 3),
                  "after_r1": round(a1, 3), "after_r5": round(a5, 3),
                  "alias_fired": fired})

with open(DST, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
    w.writeheader(); w.writerows(table)
print(f"saved -> {DST}")

# is the improvement significant? paired wilcoxon on position codes (the class step5 is for)
pc = [r for r in rows if r["identifier"] == "position_code"]
stat, p = wilcoxon([r["rank_hybrid"] for r in pc], [r["rank_alias"] for r in pc])
print(f"\nposition codes before vs after: median {st.median([r['rank_hybrid'] for r in pc])} "
      f"-> {st.median([r['rank_alias'] for r in pc])}, wilcoxon p={p:.4g}")

# recovery rate over all bare identifier queries
bare = [r for r in rows if r["context"] == "bare"]
rec = sum(r["rank_alias"] == 1 for r in bare) / len(bare)
print(f"recovery rate on bare queries: {rec:.2%} ({len(bare)} queries, all forms)")
