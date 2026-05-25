"""
Read modules.json, perform final cleaning, build chunk text, call Ollama for embeddings, and write to Qdrant.
"""
import json
import requests
from pathlib import Path
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from uuid import uuid4
from chunk_utils import build_chunk_text, build_payload

MODULES_JSON = Path("data/chunks/modules.json")
QDRANT_URL = "http://localhost:6333"
OLLAMA_URL = "http://localhost:11434"
COLLECTION = "modulhandbuch_inf_m_120"
EMBED_MODEL = "bge-m3"
VECTOR_SIZE = 1024  # bge-m3 outputs 1024 dimensions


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