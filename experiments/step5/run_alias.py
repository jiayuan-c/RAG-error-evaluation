# step5: identifier queries should not be retrieved, just look them up in a table.
# normalize the key (lowercase, no spaces, no hyphens) so "WP 3" and "WP3" both become "wp3".
# run from project root:  python experiments/step5/run_alias.py

import json, re


def norm(s):
    return re.sub(r"[\s\-]", "", s.lower())


# build the table: 41 modules x 4 identifiers = 164 keys
alias = {}
for m in json.load(open("data/benchmark2/controlled_modules.json", encoding="utf-8")):
    for name in m["identifiers"].values():
        key = norm(name)
        if key in alias and alias[key] != m["gold"]:
            print("collision:", key, "->", alias[key], "and", m["gold"])
            continue
        alias[key] = m["gold"]
print("alias table:", len(alias), "keys")

# now rank all 574 queries with the alias-aware retriever.
# if the query matches a key -> that module at rank 1.
# if not, the system just runs hybrid, same as before, so the rank is
# the same hybrid rank we already have from step4. no need to retrieve again.
rows = json.load(open("experiments/step4/benchmark2_all_ranks.json", encoding="utf-8"))
fired = 0
for r in rows:
    hit = alias.get(norm(r["text"]))
    r["alias_fired"] = hit is not None
    if hit is None:
        r["rank_alias"] = r["rank_hybrid"]
    elif hit == r["gold"]:
        r["rank_alias"] = 1
        fired += 1
    else:
        # matched a wrong module. never happened in our data, but check anyway
        r["rank_alias"] = 999
        fired += 1
        print("wrong hit:", r["text"], "->", hit, ", gold is", r["gold"])

json.dump(rows, open("experiments/step5/benchmark2_alias_ranks.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=2)
print("alias fired on", fired, "of", len(rows), "queries")

# safety check: the alias should never fire on the 120 realistic questions.
# if it never fires there, alias + hybrid behaves exactly like pure hybrid on them
gold = json.load(open("data/Gold_0_4.json", encoding="utf-8"))
fires = [g["question"] for g in gold if norm(g["question"]) in alias]
print("realistic questions firing the alias:", len(fires), "of", len(gold))
for q in fires:
    print("  fired on:", q)
