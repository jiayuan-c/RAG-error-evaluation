# step5: alias-aware retriever.
# build a lookup table from every identifier to its module, key is normalized
# (lowercase, remove spaces and hyphens), so "WP 3" / "WP3" / "wp3" all -> INF-MSE.
# if the whole query matches one alias -> that module at rank 1,
# otherwise fall back to hybrid. the fallback result is identical to pure hybrid,
# so we just reuse the hybrid ranks from step4, no need to run retrieval again.
# run from project root:  python experiments/step5/run_alias.py

import json, re

MODS  = "data/benchmark2/controlled_modules.json"
RANKS = "experiments/step4/benchmark2_all_ranks.json"
GOLD  = "data/Gold_0_4.json"
DST   = "experiments/step5/benchmark2_alias_ranks.json"


def norm(s):
    return re.sub(r"[\s\-]", "", s.lower())


# build the alias table, also check no two modules share one key
alias = {}
for m in json.load(open(MODS, encoding="utf-8")):
    for ident in m["identifiers"].values():
        key = norm(ident)
        if key in alias and alias[key] != m["gold"]:
            print(f"collision: '{key}' maps to {alias[key]} and {m['gold']}, keep the first one")
            continue
        alias[key] = m["gold"]
print(f"alias table: {len(alias)} keys for 41 modules")

rows = json.load(open(RANKS, encoding="utf-8"))
fired = 0
for r in rows:
    hit = alias.get(norm(r["text"]))
    r["alias_fired"] = hit is not None
    if hit is None:
        r["rank_alias"] = r["rank_hybrid"]   # alias silent, fall back to hybrid
    elif hit == r["gold"]:
        r["rank_alias"] = 1
        fired += 1
    else:
        r["rank_alias"] = 999                # fired but wrong module (collision case)
        fired += 1
        print(f"wrong hit: '{r['text']}' -> {hit}, gold is {r['gold']}")

json.dump(rows, open(DST, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(f"done: alias fired on {fired}/{len(rows)} queries -> {DST}")

# no-regression check: the alias should never fire on the 120 realistic questions,
# then alias+hybrid gives exactly the same results as pure hybrid there
gold = json.load(open(GOLD, encoding="utf-8"))
fires = [g["question"] for g in gold if norm(g["question"]) in alias]
print(f"realistic queries firing the alias: {len(fires)}/{len(gold)}")
for q in fires:
    print("  fired on:", q)
