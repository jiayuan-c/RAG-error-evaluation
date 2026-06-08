"""
modules.json -> data/index/chunks.json + data/index/doc_embeddings.npy
"""
import json
from pathlib import Path
import numpy as np
from chunk_utils import build_chunk_text, build_payload
from encoder import encode

MODULES_JSON = Path("data/chunks/modules.json")
OUT_DIR = Path("data/index")

def main():
    modules = json.loads(MODULES_JSON.read_text())
    print(f"Loaded {len(modules)} modules.")

    chunks = []
    for mod in modules:
        text = build_chunk_text(mod)
        chunks.append(build_payload(mod, text))

    texts = [c["text"] for c in chunks]
    print(f"Encoding {len(texts)} chunks with bge-m3 ...")
    emb = encode(texts)                      # (N, 1024) normalized float32

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "chunks.json").write_text(json.dumps(chunks, ensure_ascii=False, indent=2))
    np.save(OUT_DIR / "doc_embeddings.npy", emb)
    print(f"OK: {len(chunks)} chunks, embeddings {emb.shape} -> {OUT_DIR}/")

if __name__ == "__main__":
    main()
