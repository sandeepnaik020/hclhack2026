"""FR-02 + FR-07: hybrid search over the history pool (BM25 + dense vectors, merged with RRF).

Dense search is an exact matrix product over all pool vectors with a boolean mask, so role and
filter restrictions are applied BEFORE ranking (no FAISS post-filtering that could return
fewer than k results). For pools of tens of thousands of tickets this is fast on a CPU.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import numpy as np
from rank_bm25 import BM25Okapi

from .. import config
from .preprocess import search_text, tokenize

RRF_K = 60


def _parse_time(s):
    try:
        d = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
        return d if d.tzinfo else d.replace(tzinfo=timezone.utc)
    except Exception:
        return None


class Retriever:
    def __init__(self, con, embedder, thresholds: dict):
        self.embedder = embedder
        self.th = thresholds
        meta = json.loads((config.ARTIFACTS / "index_meta.json").read_text())
        if meta.get("embedder") != embedder.version:
            raise RuntimeError(
                f"Index was built with {meta.get('embedder')!r} but the app uses {embedder.version!r}. "
                "Run: python -m offline.build_index")
        ids = meta["pool_ids"]
        kb_ids = meta["kb_ids"]
        self.vecs = np.load(config.ARTIFACTS / "pool_vectors.npy")
        self.kb_vecs = np.load(config.ARTIFACTS / "kb_vectors.npy") if kb_ids else np.zeros((0, self.vecs.shape[1]), np.float32)

        rows = {r["ticket_id"]: dict(r) for r in con.execute("SELECT * FROM tickets WHERE split='train'")}
        missing = [i for i in ids if i not in rows]
        if missing:
            raise RuntimeError(f"{len(missing)} indexed tickets are missing from the database; rebuild the index")
        self.pool = [rows[i] for i in ids]
        self.kb = [dict(r) for r in con.execute("SELECT * FROM kb_articles")]
        kb_by_id = {k["kb_id"]: k for k in self.kb}
        self.kb = [kb_by_id[i] for i in kb_ids if i in kb_by_id]

        self.bm25 = BM25Okapi([tokenize(search_text(r["subject"], r["body"])) or ["_"] for r in self.pool])
        self.restricted = np.array([bool(r["restricted"]) for r in self.pool])
        self.is_fix = np.array([bool(r["is_fix"]) and r["status"] == "Resolved" for r in self.pool])
        self.is_open = np.array([r["status"] == "Open" for r in self.pool])

    def open_recent_mask(self, now=None) -> np.ndarray:
        now = now or datetime.now(timezone.utc)
        win = timedelta(hours=self.th["duplicate_window_hours"])
        return np.array([bool(o) and (c := _parse_time(r.get("created_at"))) is not None and now - c <= win
                         for o, r in zip(self.is_open, self.pool)])

    # ---------------------------------------------------------------
    def mask_for(self, role: str, filters: dict | None = None) -> np.ndarray:
        m = np.ones(len(self.pool), dtype=bool)
        if role == "L1":
            m &= ~self.restricted
        for k, v in (filters or {}).items():
            if v:
                m &= np.array([str(r.get(k) or "") == v for r in self.pool])
        return m

    def search(self, query: str, allowed: np.ndarray, k: int = 5, depth: int = 50, qvec=None):
        """Return [(pool_index, rrf_score, dense_similarity, bm25_score)] best first."""
        if not allowed.any():
            return []
        if qvec is None:
            qvec = self.embedder.encode([query], is_query=True)[0]
        dense = self.vecs @ qvec
        dense_m = np.where(allowed, dense, -np.inf)
        bm = self.bm25.get_scores(tokenize(query) or ["_"])
        bm_m = np.where(allowed, bm, -np.inf)
        n_ok = int(allowed.sum())
        d = min(depth, n_ok)
        top_dense = np.argsort(-dense_m)[:d]
        top_bm = [i for i in np.argsort(-bm_m)[:d] if bm_m[i] > 0]
        rrf: dict[int, float] = {}
        for rank, i in enumerate(top_dense):
            rrf[int(i)] = rrf.get(int(i), 0.0) + 1.0 / (RRF_K + rank + 1)
        for rank, i in enumerate(top_bm):
            rrf[int(i)] = rrf.get(int(i), 0.0) + 1.0 / (RRF_K + rank + 1)
        best = sorted(rrf.items(), key=lambda kv: kv[1], reverse=True)[:k]
        return [(i, s, float(dense[i]), float(bm[i])) for i, s in best]

    def search_dense_only(self, qvec, allowed, k=5):
        dense = np.where(allowed, self.vecs @ qvec, -np.inf)
        return [int(i) for i in np.argsort(-dense)[:k]]

    def search_bm25_only(self, query, allowed, k=5):
        bm = np.where(allowed, self.bm25.get_scores(tokenize(query) or ["_"]), -np.inf)
        return [int(i) for i in np.argsort(-bm)[:k]]

    def kb_search(self, qvec, k: int = 2):
        if not len(self.kb):
            return []
        sims = self.kb_vecs @ qvec
        order = np.argsort(-sims)[:k]
        return [(self.kb[i], float(sims[i])) for i in order]

    # ---------------------------------------------------------------
    def rescale(self, sim: float) -> float:
        """Similarity on a 0-1 scale: 0 = no better than a vague probe ("Not working"),
        1 = as good as the 95th-percentile best match of validation tickets. Used for S and the UI."""
        lo, hi = self.th["min_evidence_sim"], self.th["sim_p95"]
        if hi <= lo:
            return float(max(0.0, min(1.0, sim)))
        return float(max(0.0, min(1.0, (sim - lo) / (hi - lo))))

    def is_duplicate(self, row: dict, sim: float, application: str, now=None) -> bool:
        """Duplicate = very similar AND still open AND same application (if known) AND recent."""
        if row.get("status") != "Open" or sim < self.th["duplicate_sim"]:
            return False
        if application and row.get("application") and row["application"] != application:
            return False
        created = _parse_time(row.get("created_at"))
        now = now or datetime.now(timezone.utc)
        return bool(created and now - created <= timedelta(hours=self.th["duplicate_window_hours"]))
