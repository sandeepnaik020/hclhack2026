"""Encode all tickets once with frozen bge (used for classifier heads AND retrieval)."""
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

import config as C

MODEL = "BAAI/bge-small-en-v1.5"

if __name__ == "__main__":
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    m = SentenceTransformer(MODEL, device=dev)
    (C.ROOT / "models").mkdir(exist_ok=True)
    for split, path in [("train", C.TRAIN_POOL_CSV), ("val", C.VAL_CSV), ("test", C.TEST_CSV)]:
        d = pd.read_csv(path)
        e = m.encode(d.text.tolist(), batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        np.save(C.ROOT / "models" / f"emb_{split}.npy", e.astype("float32"))
        print(split, e.shape, flush=True)
