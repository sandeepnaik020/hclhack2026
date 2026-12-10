"""Text -> normalized vectors.

backend "bge": BAAI/bge-small-en-v1.5 (or a fine-tuned folder) via sentence-transformers.
backend "lsa": TF-IDF + truncated SVD fitted on our own corpus. Needs no download; used only to
               run and test the pipeline offline. Report results from "bge".
"""
from __future__ import annotations

import joblib
import numpy as np

from .. import config


class Embedder:
    def __init__(self, backend: str | None = None, model: str | None = None, lsa_path=None):
        self.backend = (backend or config.EMBEDDER_BACKEND).lower()
        self.model_name = model or config.EMBEDDER_MODEL
        self._st = None
        self._lsa = None
        self._lsa_path = lsa_path or (config.ARTIFACTS / "lsa_embedder.joblib")
        if self.backend not in ("bge", "lsa"):
            raise ValueError(f"EMBEDDER_BACKEND must be 'bge' or 'lsa', got {self.backend!r}")

    @property
    def version(self) -> str:
        return f"{self.backend}:{self.model_name if self.backend == 'bge' else 'tfidf-lsa'}"

    # ---- lsa helpers -------------------------------------------------
    def fit_lsa(self, corpus: list[str], dims: int = 256):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.pipeline import make_pipeline

        vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=1, max_features=50000)
        n_feat = len(TfidfVectorizer(min_df=1).fit(corpus).vocabulary_)
        svd = TruncatedSVD(n_components=max(2, min(dims, len(corpus) - 1, n_feat - 1)), random_state=42)
        self._lsa = make_pipeline(vec, svd).fit(corpus)
        self._lsa_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self._lsa, self._lsa_path)
        return self

    def _load(self):
        if self.backend == "bge" and self._st is None:
            from sentence_transformers import SentenceTransformer  # imported only when used

            self._st = SentenceTransformer(self.model_name)
        if self.backend == "lsa" and self._lsa is None:
            if not self._lsa_path.exists():
                raise FileNotFoundError(f"{self._lsa_path} missing: run offline/build_index.py first")
            self._lsa = joblib.load(self._lsa_path)

    def encode(self, texts: list[str], is_query: bool = False, batch_size: int = 64) -> np.ndarray:
        self._load()
        texts = [t or "" for t in texts]
        if self.backend == "bge":
            if is_query and config.QUERY_INSTRUCTION:
                texts = [config.BGE_QUERY_PREFIX + t for t in texts]
            v = self._st.encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)
            return np.asarray(v, dtype=np.float32)
        v = self._lsa.transform(texts).astype(np.float32)
        n = np.linalg.norm(v, axis=1, keepdims=True)
        n[n == 0] = 1.0
        return v / n
