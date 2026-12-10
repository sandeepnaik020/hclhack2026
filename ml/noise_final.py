"""Final noise experiment on the untouched TEST split: 4 noise levels x 3 seeds.

Appends results to reports/noise_experiment.md (decision rule is already written at its top).
"""
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor
from sklearn.metrics import f1_score

import config as C
from shap_filter import fit_model_a
from pilot_lr import mcnemar
from noise_experiment import LABEL, oof_shap

RATES = [0.1, 0.2, 0.3, 0.4]
SEEDS = [42, 43, 44]
mf1 = lambda a, b: f1_score(a, b, average="macro")


def one_run(args):
    rate, seed = args
    tr, te = pd.read_csv(C.TRAIN_POOL_CSV), pd.read_csv(C.TEST_CSV)
    rng = np.random.default_rng(seed)
    texts, y_clean = tr.text.tolist(), tr[LABEL].to_numpy()
    classes = np.unique(y_clean)
    flip = rng.random(len(y_clean)) < rate
    y = y_clean.copy()
    y[flip] = [rng.choice(classes[classes != c]) for c in y_clean[flip]]
    s = oof_shap(texts, y, tr.family_id.to_numpy())
    keep_b = s > 0
    out = dict(rate=rate, seed=seed, flipped=int(flip.sum()), removed=int((~keep_b).sum()),
               precision=float(flip[~keep_b].mean()), recall=float((~keep_b)[flip].mean()))
    for name, keep in [("A", np.ones(len(y), bool)), ("B", keep_b), ("ORACLE", ~flip)]:
        vec, clf, _ = fit_model_a([texts[i] for i in np.where(keep)[0]], y[keep])
        out[f"pred_{name}"] = clf.predict(vec.transform(te.text))
    return out


def main():
    yt = pd.read_csv(C.TEST_CSV)[LABEL].to_numpy()
    jobs = [(r, s) for r in RATES for s in SEEDS]
    with ProcessPoolExecutor(max_workers=4) as ex:
        res = list(ex.map(one_run, jobs))

    rng = np.random.default_rng(C.SEED)
    boots = [rng.integers(0, len(yt), len(yt)) for _ in range(C.N_BOOTSTRAP)]
    ci = lambda v: f"[{np.percentile(v, 2.5):+.3f}, {np.percentile(v, 97.5):+.3f}]"

    det, main_rows = [], []
    for rate in RATES:
        rr = [r for r in res if r["rate"] == rate]
        f = {k: np.array([mf1(yt, r[f"pred_{k}"]) for r in rr]) for k in ["A", "B", "ORACLE"]}
        r42 = next(r for r in rr if r["seed"] == 42)
        a, b = r42["pred_A"], r42["pred_B"]
        diff = [mf1(yt[i], b[i]) - mf1(yt[i], a[i]) for i in boots]
        p = mcnemar(a == yt, b == yt)
        lo = np.percentile(diff, 2.5)
        better = f["B"].mean() > f["A"].mean() and lo > 0 and p < 0.05
        recovered = (f["B"].mean() - f["A"].mean()) / (f["ORACLE"].mean() - f["A"].mean())
        det.append(f"| {rate:.0%} | {np.mean([r['removed'] for r in rr]):.0f} | "
                   f"{np.mean([r['precision'] for r in rr]):.2f} ± {np.std([r['precision'] for r in rr]):.2f} | "
                   f"{np.mean([r['recall'] for r in rr]):.2f} ± {np.std([r['recall'] for r in rr]):.2f} |")
        main_rows.append(f"| {rate:.0%} | {f['A'].mean():.3f} ± {f['A'].std():.3f} | "
                         f"{f['B'].mean():.3f} ± {f['B'].std():.3f} | {f['ORACLE'].mean():.3f} ± {f['ORACLE'].std():.3f} | "
                         f"{f['B'].mean() - f['A'].mean():+.3f} {ci(diff)} | {p:.4f} | {recovered:.0%} | "
                         f"{'**B better**' if better else 'no significant difference'} |")

    text = (f"## Results (test split n={len(yt)}, clean labels; 3 seeds; Model A = TF-IDF + LR)\n\n"
            "### Did SHAP find the flipped labels? (mean ± std over seeds)\n"
            "| Noise | Removed | Precision | Recall |\n|---|---|---|---|\n" + "\n".join(det) +
            "\n\n### Did filtering improve the classifier? (macro F1, mean ± std over seeds)\n"
            "| Noise | A: all noisy | B: SHAP-filtered | Oracle: flips removed | B − A [95% CI, seed 42] "
            "| McNemar p (seed 42) | Gain recovered vs oracle | Verdict |\n|---|---|---|---|---|---|---|---|\n"
            + "\n".join(main_rows) + "\n")
    with open(C.REPORTS / "noise_experiment.md", "a") as fh:
        fh.write(text)
    print(text)


if __name__ == "__main__":
    main()
