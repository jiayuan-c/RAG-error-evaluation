import json, statistics as st
import matplotlib
matplotlib.use("Agg")                 
import matplotlib.pyplot as plt
import numpy as np
import csv


rows = json.load(open("experiments/Query_surface_form/benchmark2_dense_ranks.json", encoding="utf-8"))

def recall(ident, ctx, k):
    rank = [r["rank_dense"] for r in rows
         if r["identifier"] == ident and r["context"] == ctx]
    return sum(1 for x in rank if x <= k) / len(rank), len(rank)

for k in (1, 5):
    print(f"Recall@{k}:")
    for ident in ("full_name", "acronym"):
        for ctx in ("bare", "sentence"):
            rate, n = recall(ident, ctx, k)
            print(f"  {ident:10} {ctx:9} = {rate*100:5.1f}%  (n={n})")

# Lookup table: R[(gold, identifier, context, carrier)] = rank
R = {(r["gold"], r["identifier"], r["context"], r["carrier"]): r["rank_dense"]
     for r in rows}
modules  = sorted({r["gold"] for r in rows})
carriers = sorted({r["carrier"] for r in rows if r["context"] == "sentence"})

groups = [("full_name","bare"), ("full_name","sentence"),
          ("acronym","bare"),   ("acronym","sentence")]
labels = ["full\nbare", "full\nsent", "acr\nbare", "acr\nsent"]
r1 = [recall(i,c,1)[0]*100 for i,c in groups]
r5 = [recall(i,c,5)[0]*100 for i,c in groups]

x = np.arange(len(groups)); w = 0.38
plt.figure(figsize=(8, 6))
plt.bar(x - w/2, r1, w, label="Recall@1")
plt.bar(x + w/2, r5, w, label="Recall@5")
plt.xticks(x, labels); plt.ylabel("Recall (%)"); plt.ylim(0, 105)
plt.title("Step 3: full names robust, acronyms fragile")
plt.legend()
for xi, (a, b) in enumerate(zip(r1, r5)):        # 柱顶标数字
    plt.text(xi - w/2, a + 1, f"{a:.0f}", ha="center", fontsize=8)
    plt.text(xi + w/2, b + 1, f"{b:.0f}", ha="center", fontsize=8)
plt.tight_layout()
plt.savefig("experiments/Query_surface_form/recall.png", dpi=120)
print("saved -> experiments/Query_surface_form/recall.png")

# creat table
table = []
for m in modules:
    fn_b = R[(m, "full_name", "bare", None)]
    ac_b = R[(m, "acronym",   "bare", None)]
    fn_sent = [R[(m, "full_name", "sentence", c)] for c in carriers]
    ac_sent = [R[(m, "acronym",   "sentence", c)] for c in carriers]
    table.append({
        "gold": m,
        "fn_bare": fn_b,
        "fn_sent_mean": round(st.mean(fn_sent), 1),
        "ac_bare": ac_b,
        "ac_sent_mean": round(st.mean(ac_sent), 1),
        "ac_sent_max":  max(ac_sent),
    })

# worst sentence rank on top, so the bad cases are easy to spot
table.sort(key=lambda r: r["ac_sent_max"], reverse=True)

with open("experiments/Query_surface_form/table.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
    w.writeheader(); w.writerows(table)

print("saved -> experiments/Query_surface_form/table.csv")
print(f"{'gold':12} fn_b fn_s  ac_b ac_s ac_max")
for r in table[:10]:
    print(f"{r['gold']:12} {r['fn_bare']:4} {r['fn_sent_mean']:4}  "
          f"{r['ac_bare']:4} {r['ac_sent_mean']:4} {r['ac_sent_max']:5}")