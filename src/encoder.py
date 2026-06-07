import numpy as np
from sentence_transformers import SentenceTransformer

EMBED_MODEL = "BAAI/bge-m3"
_model = None


def _pick_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"          # NVIDIA GPU (teammates / servers)
    if torch.backends.mps.is_available():
        return "mps"           # Apple Silicon GPU (this Mac)
    return "cpu"


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        device = _pick_device()
        print(f"[encoder] loading {EMBED_MODEL} on {device}")
        _model = SentenceTransformer(EMBED_MODEL, device=device)
    return _model


def encode(texts: list[str], batch_size: int = 8) -> np.ndarray:
    # bge-m3 is large and chunks can be long, so a small batch keeps memory low.
    model = _get_model()
    return model.encode(
        texts, batch_size=batch_size, normalize_embeddings=True
    ).astype("float32")
