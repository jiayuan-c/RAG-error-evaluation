import json
from pathlib import Path

SRC = "data/chunks/modules.json"
DST = "data/benchmark2/controlled_modules.json"

def acronym(name):
    return "".join(ch for ch in name if ch.isupper()) or None


def main():
    mods = json.load(open(SRC, encoding="utf-8"))
    out = []
    for m in mods:
        inf = m["inf_code"]
        out.append({
            "gold": inf,
            "name": m["name"],
            "identifiers": {
                "full_name":     m["name"],
                "acronym":       acronym(m["name"]),
                "official_code": inf,
                "position_code": m["code"].replace(" ", ""),
            },
        })
    Path(DST).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(DST, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"wrote {len(out)} modules -> {DST}")


if __name__ == "__main__":
    main()
