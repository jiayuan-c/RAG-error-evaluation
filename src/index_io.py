import json
from dataclasses import dataclass
from pathlib import Path
import numpy as np

INDEX_DIR = Path("data/index")

@dataclass
class Query:
    text: str
    vec: np.ndarray | None = None   

def load_chunks() -> list[dict]:
    return json.loads((INDEX_DIR / "chunks.json").read_text())

def load_doc_embeddings() -> np.ndarray:
    return np.load(INDEX_DIR / "doc_embeddings.npy")
