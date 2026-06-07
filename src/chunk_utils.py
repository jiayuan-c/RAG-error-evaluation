import re


# make the fkey back to human-readable text
FIELD_ORDER = [
    ("type", "Type"),
    ("time_during_study", "Semester"),
    ("type_of_examination", "Examination"),
    ("grading", "Grading"),
    ("responsible", "Responsible for Module"),
    ("teaching_lang", "Teaching language"),
    ("provider", "Provider"),
    ("entry_req", "Entry requirements"),
    ("prior_knowledge", "Prior knowledge"),
    ("duration", "Duration"),
    ("part_of", "Part of"),
    ("usability", "Also offered in"),
]

# Build the chunk text for a single module.
def build_chunk_text(mod: dict) -> str:
    lines = []
    code = mod["code"]
    name = mod["name"]
    inf_code = mod["inf_code"]
    section = mod["section"]
    fields = mod["fields"]

    # e.g. Module P 1: Practical Course (INF-PfTI)
    # Section 2.1 of Masters Programme Computer Science INF-M-120
    lines.append(f"Module {code}: {name} ({inf_code})")
    lines.append(f"Section {section} of Masters Programme Computer Science INF-M-120")
    lines.append("") # empty line between metadata and main content

    # Metadata block
    for fkey, label in FIELD_ORDER:
        if fkey in fields and fields[fkey]:
            lines.append(f"{label}: {fields[fkey]}")

    # Main content block
    if "contents" in fields:
        lines.append("")
        lines.append(f"Contents: {fields['contents']}")

    if "qualification_aims" in fields:
        lines.append("")
        lines.append(f"Qualification Aims: {fields['qualification_aims']}")

    if "literature" in fields:
        lines.append("")
        lines.append(f"Literature: {fields['literature']}")

    # Components table (if present)
    components = fields.get("components", [])
    if components:
        lines.append("")
        lines.append("Components:")
        for comp in components:
            parts = [comp.get("component", "")]
            if "rota" in comp:
                parts.append(f"({comp['rota']})")
            if "attendance" in comp:
                parts.append(f"Attendance: {comp['attendance']}")
            if "selfstudy" in comp:
                parts.append(f"Self-study: {comp['selfstudy']}")
            if "ects" in comp:
                parts.append(f"ECTS: {comp['ects']}")
            lines.append("  - " + " | ".join(p for p in parts if p))

    return "\n".join(lines)


#  build the playload dict for a single module, which includes the chunk text and all metadata fields we want to keep for filtering and display in search results
def extract_semesters(time_during_study: str) -> list[int]:
    """Extract [1, 3] from '1. Semester (INF-M-120), 3. Semester (INF-M-120)'."""
    return sorted(set(int(s) for s in re.findall(r"(\d)\.\s*Semester", time_during_study)))


def extract_ects_from_components_or_text(mod: dict) -> int | None:
    """Extract total ECTS: prefer the components table, fall back to text hints."""
    components = mod["fields"].get("components", [])
    if components:
        total = sum(int(c["ects"]) for c in components if str(c.get("ects", "")).isdigit())
        if total > 0:
            return total
    blob = " ".join(v for v in mod["fields"].values() if isinstance(v, str))
    m = re.search(r"(\d+)\s*credit points are awarded", blob)
    if m:
        return int(m.group(1))
    if mod["code"].strip() == "P 3":
        return 30
    if mod["code"].strip() == "P 1":
        return 12
    return 6


def is_compulsory(mod: dict) -> bool:
    code_prefix = mod["code"].split()[0]  # "P" / "WP" / "VT" / "VP"
    return code_prefix == "P"


def build_payload(mod: dict, chunk_text: str) -> dict:
    fields = mod["fields"]
    return {
        "code": mod["code"],
        "inf_code": mod["inf_code"],
        "section": mod["section"],
        "name": mod["name"],
        "is_compulsory": is_compulsory(mod),
        "module_kind": mod["code"].split()[0],  # one of: P / WP / VT / VP
        "semesters": extract_semesters(fields.get("time_during_study", "")),
        "teaching_lang": fields.get("teaching_lang", ""),
        "responsible": fields.get("responsible", ""),
        "ects": extract_ects_from_components_or_text(mod),
        "exam_format": fields.get("type_of_examination", ""),
        "text": chunk_text,
    }