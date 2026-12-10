"""Strategies to make SHAP-cleaned training (B) beat noisy training (A) for the bge head.

Same 30%-noise `type` data. SHAP is now computed with the SAME model family that is trained
(linear head on frozen bge embeddings; exact linear SHAP = w . (x - mean)).
Strategy is chosen on VALIDATION; only the chosen one is reported on TEST.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

import config as C
from pilot_lr import mcnemar

M = C.ROOT / "models"
fit = lambda X, y, w=None: LogisticRegression(max_iter=3000, C=4.0, class_weight="balanced").fit(X, y, sample_weight=w)
mf1 = lambda a, b: f1_score(a, b, average="macro")


def oof_bge_shap(E, y, groups):
    s, p_true, pred = np.zeros(len(y)), np.zeros(len(y)), np.empty(len(y), dtype=object)
    cv = StratifiedGroupKFold(n_splits=C.N_FOLDS, shuffle=True, random_state=C.SEED)
    for tr, te in cv.split(E, y, groups):
        clf = fit(E[tr], y[tr])
        idx = np.searchsorted(clf.classes_, y[te])
        d = clf.decision_function(E[te]) - clf.decision_function(E[tr].mean(0, keepdims=True))
        s[te] = d[np.arange(len(te)), idx]
        pr = clf.predict_proba(E[te])
        p_true[te], pred[te] = pr[np.arange(len(te)), idx], clf.classes_[pr.argmax(1)]
    return s, p_true, pred


if __name__ == "__main__":
    A = pd.read_csv(C.DATA / "noise30_A_all.csv")
    va, te = pd.read_csv(C.VAL_CSV), pd.read_csv(C.TEST_CSV)
    E, Ev, Et = np.load(M / "emb_train.npy"), np.load(M / "emb_val.npy"), np.load(M / "emb_test.npy")
    y, fl = A["type"].to_numpy(), A.flipped.to_numpy()
    s_bge, p_true, pred = oof_bge_shap(E, y, A.family_id.to_numpy())
    s_tfidf = A.shap_true.to_numpy()

    relabel = y.copy()
    conf = (pred != y) & (1 - p_true > 0.6)          # model confidently disagrees -> take its label
    relabel[conf] = pred[conf]
    strategies = {
        "A: all noisy (baseline)": (np.ones(len(y), bool), y, None),
        "B0: TF-IDF SHAP > 0 (old)": (s_tfidf > 0, y, None),
        "B1: bge SHAP > 0": (s_bge > 0, y, None),
        "B2: bge SHAP soft weights": (np.ones(len(y), bool), y, 1 / (1 + np.exp(-3 * s_bge))),
        "B3: consensus (both SHAP <= 0 removed)": (~((s_bge <= 0) & (s_tfidf <= 0)), y, None),
        "B4: bge SHAP relabel confident errors": (np.ones(len(y), bool), relabel, None),
    }
    yv = va["type"].to_numpy()
    print(f"{'strategy':42s} rows   noise-left  VAL macroF1")
    res = {}
    for name, (keep, lab, w) in strategies.items():
        clf = fit(E[keep], lab[keep], None if w is None else w[keep])
        res[name] = (clf, mf1(yv, clf.predict(Ev)))
        noise = (lab[keep] != A.type_clean.to_numpy()[keep]).mean()
        print(f"{name:42s} {keep.sum():5d}  {noise:6.1%}      {res[name][1]:.3f}")

    best = max((n for n in res if not n.startswith("A")), key=lambda n: res[n][1])
    yt = te["type"].to_numpy()
    pa, pb = res["A: all noisy (baseline)"][0].predict(Et), res[best][0].predict(Et)
    rng = np.random.default_rng(C.SEED)
    d = [mf1(yt[i], pb[i]) - mf1(yt[i], pa[i]) for i in (rng.integers(0, len(yt), len(yt)) for _ in range(C.N_BOOTSTRAP))]
    print(f"\nChosen on validation: {best}")
    print(f"TEST (n={len(yt)}): A = {mf1(yt, pa):.3f} | {best} = {mf1(yt, pb):.3f} | "
          f"diff = {mf1(yt, pb) - mf1(yt, pa):+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}] "
          f"| McNemar p = {mcnemar(pa == yt, pb == yt):.4f}")
