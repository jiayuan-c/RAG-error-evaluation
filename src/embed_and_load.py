"""
Read modules.json, perform final cleaning, build chunk text, call Ollama for embeddings, and write to Qdrant.
"""
import json
import re
import requests
from pathlib import Path
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from uuid import uuid4

MODULES_JSON = Path("data/chunks/modules.json")
QDRANT_URL = "http://localhost:6333"
OLLAMA_URL = "http://localhost:11434"
COLLECTION = "modulhandbuch_inf_m_120"
EMBED_MODEL = "bge-m3"
VECTOR_SIZE = 1024  # bge-m3 outputs 1024 dimensions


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
        v = re.sub(r"\s+", " ", v).strip()
        cleaned[k] = v
    return cleaned

# =====  Chunk text assembly =====
FIELD_ORDER = [
    ("type", "Type"),
    ("time_during_study", "Semester"),
    ("type_of_examination", "Examination"),
    ("grading", "Grading"),
    ("responsible", "Responsible"),
    ("teaching_lang", "Teaching language"),
    ("provider", "Provider"),
    ("entry_req", "Entry requirements"),
    ("prior_knowledge", "Prior knowledge"),
    ("duration", "Duration"),
    ("part_of", "Part of"),
    ("usability", "Also offered in"),
]


def build_chunk_text(mod: dict) -> str:
    """Build the chunk text for a single module."""
    lines = []
    code = mod["code"]
    name = mod["name"]
    inf_code = mod["inf_code"]
    section = mod["section"]
    fields = mod["fields"]

    lines.append(f"Module {code}: {name} ({inf_code})")
    lines.append(f"Section {section} of Masters Programme Computer Science INF-M-120")
    lines.append("")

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


# ===== Playload (structured metadata for Qdrant filtering) =====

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


# ===== Ollama embedding =====

def embed(text: str) -> list[float]:
    """Call Ollama to compute the embedding for the given text."""
    resp = requests.post(
        f"{OLLAMA_URL}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": text},
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["embedding"]


# ===== Qdrant collection setup =====

def setup_collection(client: QdrantClient):
    if client.collection_exists(COLLECTION):
        print(f"Collection {COLLECTION} already exists — deleting and recreating.")
        client.delete_collection(COLLECTION)
    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE),
    )
    print(f"Collection {COLLECTION} created.")


# ===== Main pipeline =====

def main():
    modules = json.loads(MODULES_JSON.read_text())
    print(f"Loaded {len(modules)} modules.")

    # Final cleaning
    for mod in modules:
        mod["fields"] = final_clean_fields(mod["fields"])

    # Build chunks
    chunks = []
    for mod in modules:
        text = build_chunk_text(mod)
        payload = build_payload(mod, text)
        chunks.append({"id": str(uuid4()), "text": text, "payload": payload})

    print(f"\nFirst chunk preview:\n{'-'*70}\n{chunks[0]['text'][:1200]}\n{'-'*70}")

    # Connect to Qdrant and set up collection
    client = QdrantClient(url=QDRANT_URL)
    setup_collection(client)

    # Compute embeddings and upsert
    print(f"\nStarting embedding (model={EMBED_MODEL})...")
    points = []
    for i, ch in enumerate(chunks, 1):
        vec = embed(ch["text"])
        if len(vec) != VECTOR_SIZE:
            raise RuntimeError(
                f"Expected vector size {VECTOR_SIZE}, got {len(vec)}. "
                f"Check EMBED_MODEL / VECTOR_SIZE."
            )
        points.append(PointStruct(id=ch["id"], vector=vec, payload=ch["payload"]))
        print(f"  [{i:2d}/{len(chunks)}] {ch['payload']['code']}: {ch['payload']['name'][:50]}")

    client.upsert(collection_name=COLLECTION, points=points)
    print(f"\nInserted {len(points)} points into Qdrant collection '{COLLECTION}'.")

    # Smoke test: run a quick search
    print("\n===== Smoke test: querying 'machine learning data mining' =====")
    query_vec = embed("machine learning data mining")
    results = client.query_points(
        collection_name=COLLECTION,
        query=query_vec,
        limit=3,
    )
    for r in results.points:
        print(f"  score={r.score:.4f}  {r.payload['code']}: {r.payload['name']}")


if __name__ == "__main__":
    main()