"""PILOT 2: does a SHAP-filtered evidence pool retrieve better past resolutions?

For each VALIDATION ticket, retrieve the top-K most similar tickets (TF-IDF cosine on
`text`) from pool A (all) and pool B / C (SHAP-filtered). Score = mean cosine between the
retrieved tickets' resolutions and the ticket's real resolution (TF-IDF on resolutions).
A cheap proxy for "evidence quality"; the real test is Step 11b.
"""
import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

import config as C
from pilot_lr import SETS

K = 5
ASK = re.compile(r"could you (?:please )?provide|please provide|more (?:details|information)|"
                 r"could you (?:please )?(?:share|clarify)", re.I)


def main():
    ev = pd.read_csv(C.VAL_CSV)
    pools = {n: pd.read_csv(p) for n, p in SETS.items()}
    allp = pools["A_all"]
    tv = TfidfVectorizer(**C.TFIDF_PARAMS).fit(allp.text)
    rv = TfidfVectorizer(**C.TFIDF_PARAMS).fit(allp.resolution)
    q, qr = tv.transform(ev.text), rv.transform(ev.resolution)
    real_fix = ~ev.resolution.str.contains(ASK).to_numpy()
    print(f"VALIDATION n={len(ev)}; real resolution is a fix (not clarification-only): {real_fix.sum()}")

    scores = {}
    for name, d in pools.items():
        sim = linear_kernel(q, tv.transform(d.text))
        top = np.argsort(-sim, axis=1)[:, :K]
        R = rv.transform(d.resolution)
        scores[name] = np.array([linear_kernel(qr[i], R[top[i]]).mean() for i in range(len(ev))])

    rng = np.random.default_rng(C.SEED)
    for subset, m in [("all val tickets", np.ones(len(ev), bool)), ("real-fix tickets only", real_fix)]:
        print(f"\n{subset}:")
        for name in SETS:
            print(f"  {name:11s} mean resolution similarity@{K} = {scores[name][m].mean():.4f}")
        for name in ["B_positive", "C_clean"]:
            d = (scores[name] - scores["A_all"])[m]
            bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(C.N_BOOTSTRAP)]
            print(f"  {name} - A_all = {d.mean():+.4f} [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]")


if __name__ == "__main__":
    main()
