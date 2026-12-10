"""Controlled noise experiment: does SHAP filtering remove injected label errors and help?

Label = `type` (the one label with a strong text signal). In TRAIN_POOL only, flip a known
share of labels to a random wrong class. Score out-of-fold SHAP (family-grouped folds),
filter, retrain, evaluate on the CLEAN validation split. Test split stays untouched.
Usage: python noise_experiment.py 0.2 [0.1 0.3 ...]
"""
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold

import config as C
from shap_filter import fit_model_a, shap_true_scores
from pilot_lr import mcnemar

LABEL = "type"


def oof_shap(texts, y, groups):
    s = np.zeros(len(y))
    cv = StratifiedGroupKFold(n_splits=C.N_FOLDS, shuffle=True, random_state=C.SEED)
    for tr, te in cv.split(texts, y, groups):
        vec, clf, Xtr = fit_model_a([texts[i] for i in tr], y[tr])
        s[te] = shap_true_scores(vec, clf, Xtr, [texts[i] for i in te], y[te])[0]
    return s


def run(rate, tr, ev):
    rng = np.random.default_rng(C.SEED)
    texts, y_clean = tr.text.tolist(), tr[LABEL].to_numpy()
    classes = np.unique(y_clean)
    flip = rng.random(len(y_clean)) < rate
    y = y_clean.copy()
    y[flip] = [rng.choice(classes[classes != c]) for c in y_clean[flip]]

    s = oof_shap(texts, y, tr.family_id.to_numpy())
    keep_b = s > 0
    keep_c = s > np.percentile(s, C.SET_C_PERCENTILE)
    yv = ev[LABEL].to_numpy()
    preds = {}
    for name, keep in [("A_noisy_all", np.ones(len(y), bool)), ("B_shap>0", keep_b),
                       ("C_drop_p5", keep_c), ("ORACLE_clean", ~flip)]:
        vec, clf, _ = fit_model_a([texts[i] for i in np.where(keep)[0]], y[keep])
        preds[name] = clf.predict(vec.transform(ev.text))

    print(f"\n=== noise {rate:.0%}: flipped {flip.sum()} of {len(y)} training labels ===")
    for name, keep in [("B_shap>0", keep_b), ("C_drop_p5", keep_c)]:
        removed = ~keep
        print(f"{name}: removed {removed.sum()} | precision (removed that were flipped) = "
              f"{flip[removed].mean():.2f} | recall (flipped that were removed) = {removed[flip].mean():.2f}")
    boots = [rng.integers(0, len(yv), len(yv)) for _ in range(C.N_BOOTSTRAP)]
    mf1 = lambda a, b: f1_score(a, b, average="macro")
    a = preds["A_noisy_all"]
    for name, p in preds.items():
        line = f"  {name:13s} val macro F1 = {mf1(yv, p):.3f}"
        if name != "A_noisy_all":
            d = [mf1(yv[i], p[i]) - mf1(yv[i], a[i]) for i in boots]
            line += (f" | diff vs A = {mf1(yv, p) - mf1(yv, a):+.3f} "
                     f"[{np.percentile(d, 2.5):+.3f}, {np.percentile(d, 97.5):+.3f}] "
                     f"| McNemar p = {mcnemar(a == yv, p == yv):.4f}")
        print(line)


if __name__ == "__main__":
    tr, ev = pd.read_csv(C.TRAIN_POOL_CSV), pd.read_csv(C.VAL_CSV)
    for r in (sys.argv[1:] or ["0.2"]):
        run(float(r), tr, ev)
