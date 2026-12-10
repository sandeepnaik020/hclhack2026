"""Train classifier heads on frozen bge embeddings: noisy-type Set A vs SHAP-filtered Set B.

Evaluated on the untouched TEST split (clean labels). Also trains category/priority heads
for the demo app. Saves models/heads.joblib.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

import config as C
from pilot_lr import mcnemar

M = C.ROOT / "models"

if __name__ == "__main__":
    tr, te = pd.read_csv(C.TRAIN_POOL_CSV), pd.read_csv(C.TEST_CSV)
    Etr, Ete = np.load(M / "emb_train.npy"), np.load(M / "emb_test.npy")
    A = pd.read_csv(C.DATA / "noise30_A_all.csv")
    B = pd.read_csv(C.DATA / "noise30_B_shap.csv")
    assert (A.ticket_id.values == tr.ticket_id.values).all()
    b_idx = np.where(A.ticket_id.isin(B.ticket_id))[0]
    fit = lambda X, y: LogisticRegression(max_iter=3000, C=4.0, class_weight="balanced").fit(X, y)

    heads = {"type_A_noisy": fit(Etr, A["type"].values),
             "type_B_shap": fit(Etr[b_idx], A["type"].values[b_idx])}
    yt = te["type"].values
    mf1 = lambda a, b: f1_score(a, b, average="macro")
    pa, pb = heads["type_A_noisy"].predict(Ete), heads["type_B_shap"].predict(Ete)
    rng = np.random.default_rng(C.SEED)
    d = [mf1(yt[i], pb[i]) - mf1(yt[i], pa[i]) for i in (rng.integers(0, len(yt), len(yt)) for _ in range(C.N_BOOTSTRAP))]
    print(f"bge-small heads, type label, 30% noise, TEST n={len(yt)}")
    print(f"  A (all noisy, {len(A)} rows):   macro F1 = {mf1(yt, pa):.3f}")
    print(f"  B (SHAP-filtered, {len(b_idx)} rows): macro F1 = {mf1(yt, pb):.3f}")
    print(f"  B - A = {mf1(yt, pb) - mf1(yt, pa):+.3f} [{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}]"
          f" | McNemar p = {mcnemar(pa == yt, pb == yt):.4f}")

    for lab in ["category", "priority"]:
        heads[lab] = fit(Etr, tr[lab].values)
        print(f"  demo head {lab}: test macro F1 = {mf1(te[lab].values, heads[lab].predict(Ete)):.3f}")
    joblib.dump(heads, M / "heads.joblib")
