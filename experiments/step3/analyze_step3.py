import json, statistics as st
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use("Agg")                 
import matplotlib.pyplot as plt
import numpy as np
import csv


rows = json.load(open("experiments/step3/benchmark2_dense_ranks.json", encoding="utf-8"))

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

# clean baseline: only count modules whose both bare terms rank in the top 3
clean = [m for m in modules
         if R[(m, "full_name", "bare", None)] <= 3
         and R[(m, "acronym", "bare", None)] <= 3]
print(f"clean baseline: {len(clean)}/{len(modules)} modules")

# one penalty pair per module: mean rank over the 5 carrier sentences, minus bare rank.
# per module, not per (module x carrier): the 5 sentences of one module share the
# same bare rank, so they would not be independent pairs for the wilcoxon
fn_pen, ac_pen = [], []
for m in clean:
    fn_b = R[(m, "full_name", "bare", None)]
    ac_b = R[(m, "acronym",   "bare", None)]
    fn_pen.append(st.mean(R[(m, "full_name", "sentence", c)] for c in carriers) - fn_b)
    ac_pen.append(st.mean(R[(m, "acronym",   "sentence", c)] for c in carriers) - ac_b)

n = len(ac_pen)
worse = sum(1 for p in ac_pen if p > 0)
diffs = [a - f for a, f in zip(ac_pen, fn_pen)]
stat, p = wilcoxon(ac_pen, fn_pen)

print(f"penalty unit = module, N={n}")
print(f"  full_name: median={st.median(fn_pen):.2f}  mean={st.mean(fn_pen):.2f}")
print(f"  acronym  : median={st.median(ac_pen):.2f}  mean={st.mean(ac_pen):.2f}")
print(f"  acronym worse (penalty>0): {worse}/{n} = {worse/n*100:.0f}%")
print(f"  paired diff (acronym-fullname) mean={st.mean(diffs):.2f}")
print(f"  Wilcoxon p={p:.4g}")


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
plt.savefig("experiments/step3/step3_recall.png", dpi=120)
print("saved -> experiments/step3/step3_recall.png")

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
        "ac_penalty":   round(st.mean(ac_sent) - ac_b, 1),
        "clean": "yes" if m in clean else "no",
    })

table.sort(key=lambda r: r["ac_penalty"], reverse=True)

with open("experiments/step3/step3_table.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
    w.writeheader(); w.writerows(table)

print("saved -> experiments/step3/step3_table.csv")
print(f"{'gold':12} fn_b fn_s  ac_b ac_s ac_max  pen  clean")
for r in table[:10]:                                 
    print(f"{r['gold']:12} {r['fn_bare']:4} {r['fn_sent_mean']:4}  "
          f"{r['ac_bare']:4} {r['ac_sent_mean']:4} {r['ac_sent_max']:5}  "
          f"{r['ac_penalty']:4}  {r['clean']}")