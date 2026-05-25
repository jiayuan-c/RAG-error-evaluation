import json
import re
from pathlib import Path
from collections import Counter
from docling.document_converter import DocumentConverter

PDF_PATH = Path("data/raw_pdfs/Info.pdf")
MD_PATH = Path("data/chunks/modulhandbuch.md")
OUT_PATH = Path("data/chunks/modules.json")

#module names start with “## + number” in Markdown, which can be used to split the document into modules.
MODULE_HEADER = re.compile(
    r"^##\s+" # "## "
    r"(?P<section>\d+\.\d+)\s+" # section number like "2.1"
    r"(?P<code>(?:P|WP|VT|VP)\s*\d+):\s*" # code like "P 1" or "WP 2"
    r"(?P<name>.+?)\s*" # module name, non-greedy up to...
    r"\((?P<inf_code>(?:M)?INF-[\w-]+)\)\s*$" # inf code like "INF-PfTI" or "M-INF-XYZ"
)

# any | inside content.... | would be matched 
TABLE_LINE = re.compile(r"^\|(.+)\|\s*$")

# field name → key name
FIELD_KEYS = {
    "Type": "type",
    "Usability": "usability",
    "Entry Requ.": "entry_req",
    "Time during the study": "time_during_study",
    "Duration": "duration",
    "Grading": "grading",
    "Type of Examination": "type_of_examination",
    "Responsible for Module": "responsible",
    "Responsible": "responsible",
    "Provider": "provider",
    "Teaching Lang.": "teaching_lang",
    "Teaching": "teaching_lang",  # may be truncated
}

# maps components-table column headers → dict keys
COMPONENT_COL_MAP = {
    "Teaching":      "teaching",
    "Component":     "component",
    "Rota":          "rota",
    "Attendance":    "attendance",
    "Selfstudy":     "selfstudy",
    "Selfstudy ECTS":"ects",
    "ECTS":          "ects",
}

SECTION_KEYS = {
    "Contents": "contents",
    "Qualifikation Aims": "qualification_aims",
    "Qualification Aims": "qualification_aims",
    "Recommended Literature": "literature",
    "Literature": "literature",
    "Prior Knowledge": "prior_knowledge",
}

# column headers to skip (from the components table)
SKIP_AS_KEY = {
    "Component", "Rota", "Attendance",
    "Selfstudy ECTS", "Selfstudy", "ECTS",
    "practical", "lecture", "exercise", "seminar", "training",
}

# When a component name ends with one of these words, docling has split the cell
# across two markdown rows; the next row contains the continuation of the same name.
CONTINUATION_WORDS = {
    "in", "of", "for", "at", "on", "the", "a", "an", "and", "or",
    "to", "with", "by", "from", "into", "over", "about",
}

def _ends_with_continuation(name: str) -> bool:
    """Return True if the component name ends with a preposition/article, indicating a mid-cell line break."""
    if not name.strip():
        return False
    last = name.strip().rstrip(".,;:").lower().split()[-1]
    return last in CONTINUATION_WORDS

# convert the PDF to Markdown
def convert_pdf_to_md(pdf_path: Path, md_path: Path) -> str:
    if md_path.exists():
        print(f"Cache already exists: {md_path}")
        return md_path.read_text()
    print("Converting with docling...")
    converter = DocumentConverter()
    result = converter.convert(str(pdf_path))
    md = result.document.export_to_markdown()
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text(md)
    return md

# split the Markdown into modules, extract fields, and build chunk text for each module.
def split_modules(md: str) -> list[dict]:
    lines = md.split("\n")
    modules = []
    current = None # current module being parsed, or None if outside a module
    buffer = [] 

    for line in lines:
        m = MODULE_HEADER.match(line.strip())
        if m:
            if current is not None:
                current["raw_md"] = "\n".join(buffer).strip()
                modules.append(current)
            current = {
                "section": m.group("section"),
                "code": re.sub(r"\s+", " ", m.group("code")),
                "name": m.group("name").strip(),
                "inf_code": m.group("inf_code"),
            }
            buffer = []
        else:
            if current is not None:
                buffer.append(line)

    if current is not None:
        current["raw_md"] = "\n".join(buffer).strip()
        modules.append(current)

    return modules

# In | a | b | c |:  a |b |c  will be correctly matched 
# turn it to  ['a', 'b', 'c']"""
def parse_table_row(line: str) -> list[str] | None:
    m = TABLE_LINE.match(line.strip())
    if not m:
        return None
    cells = [c.strip() for c in m.group(1).split("|")]
    return cells

# Check if the row is a separator like |---|---|
def is_separator_row(cells: list[str]) -> bool:
    return all(set(c.replace(":", "")) <= set("-") and c for c in cells)

# extract fields from the raw Markdown of a module, using table rows and section headings.
def extract_fields(raw_md: str) -> dict:
    fields = {}
    lines = raw_md.split("\n")

    # 1. scan table rows
    current_field = None
    in_components = False
    comp_cols = {}  # col index → key name
    for line in lines:
        cells = parse_table_row(line)
        if cells is None:
            current_field = None
            in_components = False  # left table area
            continue
        if is_separator_row(cells):
            continue

        # detect components table header (Teaching + multiple cols)
        if cells[0] == "Teaching" and len(cells) > 2:
            in_components = True
            comp_cols = {}
            for i, cell in enumerate(cells):
                # Fix: when two "Selfstudy ECTS" columns appear back-to-back (docling's rendering
                # of wide tables), the first should map to "selfstudy" and the second to "ects".
                # Normal tables use "| (empty) | Selfstudy ECTS |"; the empty column is handled
                # by the elif below.
                if cell == "Selfstudy ECTS":
                    remaining = cells[i + 1:]
                    if any(c in ("Selfstudy ECTS", "ECTS") for c in remaining):
                        comp_cols[i] = "selfstudy"   # another ects column follows, so this one is selfstudy
                    else:
                        comp_cols[i] = "ects"
                elif cell in COMPONENT_COL_MAP:
                    comp_cols[i] = COMPONENT_COL_MAP[cell]
                elif cell == "" and i > 0:
                    comp_cols[i] = "selfstudy"
            current_field = None
            continue

        # parse components table data rows
        if in_components:
            # Accept single teaching word ("practical") OR multi-word combos ("training practical")
            # as long as every word is a known teaching type.
            teaching_words = cells[0].split()
            is_teaching_row = cells[0] == "" or (
                bool(teaching_words) and all(w in SKIP_AS_KEY for w in teaching_words)
            )
            if is_teaching_row:
                comp = {comp_cols[i]: v for i, v in enumerate(cells) if i in comp_cols and v}
                if comp.get("component"):
                    existing = fields.get("components", [])
                    prev = existing[-1] if existing else None
                    if prev and _ends_with_continuation(prev.get("component", "")):
                        # Fix: the previous component name ends with a preposition (e.g. "in"),
                        # so this row is a continuation of the same component, not a new one.
                        # Merge name, teaching, rota, and other fields back together.
                        # Example: docling splits "Individual Practical Course in Advanced Topics in CS"
                        # across two rows; this logic rejoins them into one component.
                        prev["component"] = (prev["component"] + " " + comp["component"]).strip()
                        # teaching: merge with deduplication ("practical" + "training practical" → "practical training")
                        if "teaching" in comp:
                            prev_w = prev.get("teaching", "").split()
                            for w in comp["teaching"].split():
                                if w not in prev_w:
                                    prev_w.append(w)
                            prev["teaching"] = " ".join(prev_w)
                        # rota: merge with deduplication ("WiSe," + "SoSe WiSe," → "WiSe, SoSe")
                        if "rota" in comp:
                            existing_toks = set(re.split(r"[\s,]+", prev.get("rota", "")))
                            for tok in re.split(r"[\s,]+", comp["rota"]):
                                if tok and tok not in existing_toks:
                                    prev["rota"] = prev.get("rota", "").rstrip(", ") + ", " + tok
                                    existing_toks.add(tok)
                        # attendance / selfstudy / ects: fill in if missing; skip if already present (avoid duplication)
                        for key in ("attendance", "selfstudy", "ects"):
                            if key in comp and key not in prev:
                                prev[key] = comp[key]
                    else:
                        fields.setdefault("components", []).append(comp)
                elif fields.get("components"):
                    # Continuation row (no component name): merge extra fields into the last component
                    last = fields["components"][-1]
                    for key in ("rota", "attendance", "selfstudy", "ects"):
                        if key in comp and key not in last:
                            last[key] = comp[key]
                        elif key in comp and key in last:
                            last[key] = (last[key] + " " + comp[key]).strip()
            continue

        # skip remaining component-table column headers
        if cells[0] in SKIP_AS_KEY:
            current_field = None
            continue

        # single-cell row: key and value are packed into one cell
        if len(cells) == 1:
            cell = cells[0]
            # try longest key first to avoid "Type" matching "Type of Examination"
            for key_str in sorted(FIELD_KEYS.keys(), key=len, reverse=True):
                if cell == key_str or (
                    cell.startswith(key_str)
                    and len(cell) > len(key_str)
                    and cell[len(key_str)] == " "
                ):
                    value = cell[len(key_str):].strip()
                    key = FIELD_KEYS[key_str]
                    if value:
                        if key in fields:
                            fields[key] += " " + value
                        else:
                            fields[key] = value
                    current_field = key
                    break
            else:
                current_field = None
            continue

        # known field name
        if cells[0] in FIELD_KEYS:
            key = FIELD_KEYS[cells[0]]
            value = " ".join(c for c in cells[1:] if c).strip()
            if value:
                if key in fields:
                    fields[key] += " " + value
                else:
                    fields[key] = value
            current_field = key
        elif cells[0] == "" and current_field is not None:
            # continuation row
            value = " ".join(c for c in cells[1:] if c).strip()
            if value:
                fields[current_field] = fields.get(current_field, "") + " " + value
        else:
            current_field = None

    # 2. scan section headings and extract
    section_key = None
    section_buf = []

    # save and clear
    def flush_section():
        nonlocal section_key, section_buf
        if section_key and section_buf:
            text = "\n".join(section_buf).strip()
            if text:
                fields[section_key] = text
        section_buf = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("## "):
            heading = stripped[3:].strip().rstrip(":.")  # strip trailing colon/period
            if heading in SECTION_KEYS:
                flush_section()
                section_key = SECTION_KEYS[heading]
            elif section_key is not None:
                section_buf.append(line)  # unknown sub-heading: keep collecting
            continue
        if section_key is not None:
            if re.match(r'^\d+\s*$', stripped):
                pass  # standalone page number: skip but keep collecting
            elif stripped.startswith("Ludwig-Maximilians-University"):
                flush_section()  # provider text signals end of last section
                section_key = None
            else:
                section_buf.append(line)
    flush_section()

    # 3. In some modules exists "Part of" field, which is outside the table and not a section heading
        # e.g. 
        # 2.5 WP 2: Logic and Specification (INF-LoSp)
        # Part of: Masters Programme Computer Science (120 CP)
    m = re.search(r"^Part of:\s*(.+)$", raw_md, re.MULTILINE)
    if m:
        fields["part_of"] = m.group(1).strip()

    # 4. heuristics for provider and teaching_lang if not found in tables
    if "provider" not in fields:
        m = re.search(
            r"(Ludwig-Maximilians-University Munich[\s\S]*?Institute for Computer Science(?:[\s\S]*?(?=\n\n|\Z))?)",
            raw_md,
        )
        if m:
            # up to Institute for Computer Science, plus optional Core/Group lines
            provider_text = m.group(1).strip()
            # truncate at Contents/Qualifikation/Teaching Lang./blank line
            cut = re.search(
                r"\n##|\nTeaching\s*\n|\nContents\b|\nQualifikation\b",
                provider_text,
            )
            if cut:
                provider_text = provider_text[: cut.start()].strip()
            fields["provider"] = re.sub(r"\s+", " ", provider_text).strip()

    if "teaching_lang" not in fields:
        # paragraph form: "Teaching\nLang.\n\nGerman" or "Teaching\nLang.\nGerman"
        m = re.search(
            r"Teaching\s*\n*Lang\.\s*\n+(German(?:,\s*English)?|English(?:,\s*German)?|German|English)",
            raw_md,
        )
        if m:
            fields["teaching_lang"] = m.group(1).strip()

    # cleanup (skip list fields like "components")
    for k, v in list(fields.items()):
        if not isinstance(v, str):
            continue
        fields[k] = re.sub(r"\s+", " ", v).strip()

    # clean rota inside each component (strip trailing commas left by docling)
    for comp in fields.get("components", []):
        if "rota" in comp:
            comp["rota"] = re.sub(r"\s+", " ", comp["rota"]).strip().rstrip(",")

    return fields

def strip_trailing_page_number(text: str) -> str:
    """Fields like qualification_aims often end with a stray page number like ' 29 '."""
    return re.sub(r"\s+\d{1,3}\s*$", "", text).strip()


def dedupe_repeated_block(text: str) -> str:
    """The provider field occasionally repeats the same content 2-4 times like in WP 19, deduplicate it."""
    # Split on 'Ludwig-Maximilians' and keep only the first complete block
    parts = re.split(r"(?=Ludwig-Maximilians-University Munich)", text)
    parts = [p.strip() for p in parts if p.strip()]
    if len(parts) > 1 and all(p == parts[0] for p in parts):
        return parts[0]
    return text


def strip_pipes(text: str) -> str:
    """Remove stray Markdown table pipe characters."""
    return re.sub(r"\s*\|\s*", " ", text).strip()


def final_clean_fields(fields: dict) -> dict:
    """Apply final cleaning to every field."""
    cleaned = {}
    for k, v in fields.items():
        if not isinstance(v, str):
            cleaned[k] = v
            continue
        v = strip_pipes(v)
        if k == "provider":
            v = dedupe_repeated_block(v)
        if k in ("qualification_aims", "contents", "literature"):
            v = strip_trailing_page_number(v)
        if k == "rota":
            v = v.rstrip(",").strip()
        v = re.sub(r"\s+", " ", v).strip()
        cleaned[k] = v
    return cleaned


def main():
    md = convert_pdf_to_md(PDF_PATH, MD_PATH)
    modules = split_modules(md)
    print(f"Modules found: {len(modules)}")

    for mod in modules:
        raw_md = mod.pop("raw_md")
        mod["fields"] = extract_fields(raw_md)
        mod["fields"] = final_clean_fields(mod["fields"])
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(modules, ensure_ascii=False, indent=2))
    print(f"Written to {OUT_PATH}")

    # verify WP 2
    target = next((m for m in modules if m["inf_code"] == "INF-LoSp"), None)
    if target:
        print("\n===== Verify: WP 2 Logic and Specification =====")
        print(json.dumps(target, ensure_ascii=False, indent=2))

    # verify P 1
    target = next((m for m in modules if m["inf_code"] == "INF-PfTI"), None)
    if target:
        print("\n===== Verify: P 1 Practical Course =====")
        print(json.dumps(target, ensure_ascii=False, indent=2))

    # field coverage
    print("\n===== Field Coverage =====")
    field_counts = Counter()
    for mod in modules:
        for k in mod["fields"]:
            field_counts[k] += 1
    for k, c in sorted(field_counts.items(), key=lambda x: -x[1]):
        print(f"  {k}: {c}/{len(modules)}")


if __name__ == "__main__":
    main()