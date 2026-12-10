"""PILOT (go/no-go gate before GPU fine-tuning).

Trains the fast Model A (TF-IDF + LR) on Sets A, B and C and compares them on the
VALIDATION split. The test split stays untouched for the final proof (rule 4).
Caveat: Model A both scores the filter and is trained here, which can flatter B/C;
the fine-tuned bge comparison (Steps 5-7) is the real test.
"""
import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.metrics import accuracy_score, f1_score

import config as C
from shap_filter import fit_model_a, shap_true_scores

SETS = {"A_all": C.SET_A_CSV, "B_positive": C.SET_B_CSV, "C_clean": C.SET_C_CSV}


def ece(conf, correct, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return e


def mcnemar(a_ok, b_ok):
    b, c = int((a_ok & ~b_ok).sum()), int((~a_ok & b_ok).sum())
    stat = (abs(b - c) - 1) ** 2 / (b + c) if b + c else 0.0
    return float(chi2.sf(stat, 1))


def main():
    ev = pd.read_csv(C.VAL_CSV)
    y = ev[C.MAIN_LABEL].to_numpy()
    hard_cut = float(dict(l.split("=") for l in (C.DATA / "cuts.txt").read_text().split())["hard_cut"])

    # hard flag for eval tickets: |shap_true| from Model A fit on all of TRAIN_POOL
    full = pd.read_csv(C.SET_A_CSV)
    vec, clf, Xtr = fit_model_a(full.text.tolist(), full[C.MAIN_LABEL].to_numpy())
    s, _ = shap_true_scores(vec, clf, Xtr, ev.text.tolist(), y)
    hard = np.abs(s) <= hard_cut

    preds, probs = {}, {}
    for name, path in SETS.items():
        d = pd.read_csv(path)
        vec, clf, _ = fit_model_a(d.text.tolist(), d[C.MAIN_LABEL].to_numpy())
        p = clf.predict_proba(vec.transform(ev.text))
        preds[name], probs[name] = clf.classes_[p.argmax(1)], p.max(1)

    rng = np.random.default_rng(C.SEED)
    boots = [rng.integers(0, len(y), len(y)) for _ in range(C.N_BOOTSTRAP)]
    ci = lambda v: f"[{np.percentile(v, 2.5):.3f}, {np.percentile(v, 97.5):.3f}]"
    mf1 = lambda yt, yp: f1_score(yt, yp, average="macro")

    rows = []
    print(f"Evaluated on VALIDATION n={len(y)} (hard n={hard.sum()})\n")
    for name in SETS:
        yp, ok = preds[name], preds[name] == y
        bs = [mf1(y[b], yp[b]) for b in boots]
        rows.append(dict(recipe=name, train_rows=len(pd.read_csv(SETS[name])),
                         macro_f1=f"{mf1(y, yp):.3f} {ci(bs)}", accuracy=f"{ok.mean():.3f}",
                         hard_macro_f1=f"{mf1(y[hard], yp[hard]):.3f}",
                         ece=f"{ece(probs[name], ok):.3f}",
                         conf_when_wrong=f"{probs[name][~ok].mean():.3f}"))
    print(pd.DataFrame(rows).to_string(index=False))

    print("\nPaired comparison vs A_all (same bootstrap resamples):")
    a = preds["A_all"]
    for name in ["B_positive", "C_clean"]:
        b = preds[name]
        diff = [mf1(y[i], b[i]) - mf1(y[i], a[i]) for i in boots]
        hd = mf1(y[hard], b[hard]) - mf1(y[hard], a[hard])
        print(f"  {name} - A_all: macro F1 diff = {mf1(y, b) - mf1(y, a):+.3f} {ci(diff)} | "
              f"McNemar p = {mcnemar(a == y, b == y):.3f} | hard macro F1 diff = {hd:+.3f}")


if __name__ == "__main__":
    main()
