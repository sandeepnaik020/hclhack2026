"""Step 4: set thresholds from data, not guesses. Writes artifacts/thresholds.json.

    python -m offline.tune_thresholds

Only unlabelled distributions are used (no early stopping, no weight fitting), to limit over-fitting:
 * sim_p05 / sim_p95: 5th / 95th percentile of the top-1 similarity of VALIDATION tickets -> the S scale
 * min_evidence_sim: 90th percentile of the top-1 similarity reached by the built-in VAGUE probes ("Not working", ...).
   A match only counts as evidence if it is more similar than anything nonsense can reach. This is
   relative to the embedding model, so it works for bge-small and the LSA stand-in alike.
 * duplicate_sim: for validation tickets, compare top-1 matches in the SAME subcategory (same problem,
   different wording) with matches in a DIFFERENT subcategory: threshold = max(95th pct of different,
   25th pct of same). Duplicates also need: status Open, same application, created within 48 h.
 * step_support_sim: midway between "a sentence vs its own answer" and "a sentence vs another answer"
Band cut-offs (0.75 / 0.5) and equal weights stay fixed; change them only with a separate hold-out.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from app import config
from app.modules.embedder import Embedder
from app.modules.preprocess import search_text, sentences
from app.probes import VAGUE_PROBES


def main():
    df = pd.read_csv(config.TICKETS_CSV, keep_default_na=False)
    meta = json.loads((config.ARTIFACTS / "index_meta.json").read_text())
    pool_vecs = np.load(config.ARTIFACTS / "pool_vectors.npy")
    pool = df.set_index("ticket_id").loc[meta["pool_ids"]].reset_index()
    emb = Embedder()
    th = dict(config.DEFAULT_THRESHOLDS)

    va = df[(df["split"] == "val") & ~df["source"].str.contains("synthetic-open-duplicate")]
    q = emb.encode([search_text(s, b) for s, b in zip(va["subject"], va["body"])], is_query=True)
    sims = q @ pool_vecs.T
    top1, top1_idx = sims.max(axis=1), sims.argmax(axis=1)
    th["sim_p05"], th["sim_p95"] = float(np.percentile(top1, 5)), float(np.percentile(top1, 95))

    fix_mask = (pool["is_fix"].astype(int) == 1).to_numpy()
    probe = emb.encode([search_text(p, p) for p in VAGUE_PROBES], is_query=True) @ pool_vecs.T
    probe_top1 = probe[:, fix_mask].max(axis=1) if fix_mask.any() else probe.max(axis=1)
    th["min_evidence_sim"] = float(np.percentile(probe_top1, 90))

    same = va["subcategory"].to_numpy() == pool["subcategory"].to_numpy()[top1_idx]
    pos, neg = top1[same], top1[~same]
    if len(pos):
        th["duplicate_sim"] = float(max(np.percentile(neg, 95) if len(neg) else -1.0, np.percentile(pos, 25)))

    dups = pool[pool["source"].str.contains("synthetic-open-duplicate-of-")]
    if len(dups):  # sanity check only: injected near-copies should all pass
        ids = {tid: i for i, tid in enumerate(pool["ticket_id"])}
        d = [float(pool_vecs[ids[r["ticket_id"]]] @ pool_vecs[ids[r["source"].rsplit("-of-", 1)[1]]])
             for _, r in dups.iterrows() if r["source"].rsplit("-of-", 1)[1] in ids]
        print(f"injected duplicates above duplicate_sim: {np.mean(np.array(d) >= th['duplicate_sim']):.0%}")

    answers = [a for a in pool.loc[fix_mask, "answer"].tolist() if len(sentences(a)) >= 2][:300]
    if len(answers) >= 10:
        pos_s, neg_s = [], []
        rng = np.random.default_rng(0)
        for i, a in enumerate(answers):
            v = emb.encode(sentences(a))
            pos_s.append(float(np.max(v[1:] @ v[0])))
            other = answers[(i + int(rng.integers(1, len(answers)))) % len(answers)]
            neg_s.append(float(np.max(emb.encode(sentences(other)) @ v[0])))
        p10, n90 = float(np.percentile(pos_s, 10)), float(np.percentile(neg_s, 90))
        th["step_support_sim"] = (p10 + n90) / 2 if p10 > n90 else p10

    (config.ARTIFACTS / "thresholds.json").write_text(json.dumps(th, indent=2))
    print(json.dumps(th, indent=2))


if __name__ == "__main__":
    main()
