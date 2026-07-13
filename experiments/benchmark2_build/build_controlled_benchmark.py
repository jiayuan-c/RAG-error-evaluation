import json

MODULES  = "data/benchmark2/controlled_modules.json"
CARRIERS = "data/benchmark2/carries.json"
DST      = "data/benchmark2/benchmark2.json"

SENTENCE_FORMS = {"full_name", "acronym"}

def main():
    mods = json.load(open(MODULES, encoding="utf-8"))
    carriers = json.load(open(CARRIERS, encoding="utf-8"))

    rows = []

    def add_row(row):
        row = {"query_id": f"q{len(rows) + 1:04d}", **row}
        rows.append(row)

    for m in mods:
        gold = m["gold"]
        for form, val in m["identifiers"].items():
            if not val:                       # acronym is None -> skip
                continue
            # bare: 4 types of identifiers
            add_row({"gold": gold, "identifier": form,
                     "context": "bare", "carrier": None, "text": val})
            # sentence：only full_name and acronym are used in sentences
            if form in SENTENCE_FORMS:
                for c in carriers:
                    add_row({"gold": gold, "identifier": form,
                             "context": "sentence", "carrier": c["id"],
                             "text": c["template"].format(X=val)})

    json.dump(rows, open(DST, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"wrote {len(rows)} queries -> {DST}")


if __name__ == "__main__":
    main()
