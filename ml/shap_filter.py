"""STEPS 2-3: out-of-fold SHAP score per training ticket, then build Sets A/B/C.

shap_true = linear SHAP contribution towards the TRUE class
          = decision_function(x)[true] - decision_function(mean training x)[true]
For a linear model this equals the sum of exact SHAP values (independent masker),
so we compute it directly instead of building the full SHAP matrix.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

import config as C


def fit_model_a(texts, labels):
    vec = TfidfVectorizer(**C.TFIDF_PARAMS)
    X = vec.fit_transform(texts)
    clf = LogisticRegression(random_state=C.SEED, **C.LR_PARAMS).fit(X, labels)
    return vec, clf, X


def shap_true_scores(vec, clf, X_train, texts, labels):
    """Total linear SHAP towards each ticket's true class."""
    X = vec.transform(texts)
    mean_x = np.asarray(X_train.mean(axis=0))
    idx = np.searchsorted(clf.classes_, labels)
    df_x = clf.decision_function(X)
    df_mean = clf.decision_function(mean_x)[0]
    return df_x[np.arange(len(idx)), idx] - df_mean[idx], X


def verify_with_shap(vec, clf, X_train, texts, labels, n=200):
    import shap
    rng = np.random.default_rng(C.SEED)
    pick = rng.choice(len(texts), size=min(n, len(texts)), replace=False)
    t, y = [texts[i] for i in pick], [labels[i] for i in pick]
    ours, Xs = shap_true_scores(vec, clf, X_train, t, y)
    expl = shap.LinearExplainer(clf, shap.maskers.Independent(X_train, max_samples=X_train.shape[0]))
    sv = expl.shap_values(Xs.toarray())          # (n, features, classes)
    idx = np.searchsorted(clf.classes_, y)
    theirs = np.array([sv[i, :, idx[i]].sum() for i in range(len(y))])
    return float(np.abs(ours - theirs).max())


def main():
    df = pd.read_csv(C.TRAIN_POOL_CSV)
    texts, y = df.text.tolist(), df[C.MAIN_LABEL].to_numpy()
    df["shap_true"] = np.nan; df["oof_pred"] = ""; df["p_true"] = np.nan

    skf = StratifiedGroupKFold(n_splits=C.N_FOLDS, shuffle=True, random_state=C.SEED)
    for k, (tr, te) in enumerate(skf.split(texts, y, groups=df.family_id)):
        vec, clf, Xtr = fit_model_a([texts[i] for i in tr], y[tr])
        s, Xte = shap_true_scores(vec, clf, Xtr, [texts[i] for i in te], y[te])
        proba = clf.predict_proba(Xte)
        df.loc[df.index[te], "shap_true"] = s
        df.loc[df.index[te], "oof_pred"] = clf.classes_[proba.argmax(1)]
        df.loc[df.index[te], "p_true"] = proba[np.arange(len(te)), np.searchsorted(clf.classes_, y[te])]
        if k == 0:
            print(f"SHAP check vs shap.LinearExplainer (200 tickets): max |diff| = "
                  f"{verify_with_shap(vec, clf, Xtr, [texts[i] for i in te], list(y[te])):.2e}")
        print(f"fold {k + 1}/{C.N_FOLDS} done")

    df["correct"] = df.oof_pred == df[C.MAIN_LABEL]
    print(f"Model A out-of-fold: accuracy={df.correct.mean():.3f}  "
          f"macro F1={f1_score(y, df.oof_pred, average='macro'):.3f}")
    df.to_csv(C.SCORED_CSV, index=False)

    # Hard tickets: lowest third of |shap_true| (cut fixed here, reused on test)
    hard_cut = float(np.quantile(df.shap_true.abs(), 1 / 3))
    df["hard"] = df.shap_true.abs() <= hard_cut
    c_cut = float(np.percentile(df.shap_true, C.SET_C_PERCENTILE))
    (C.DATA / "cuts.txt").write_text(f"hard_cut={hard_cut}\nc_cut={c_cut}\n")

    sets = {"A_all": (df, C.SET_A_CSV),
            "B_positive": (df[df.shap_true > 0], C.SET_B_CSV),
            "C_clean": (df[df.shap_true > c_cut], C.SET_C_CSV)}
    full = df[C.MAIN_LABEL].value_counts()
    for name, (d, path) in sets.items():
        d.to_csv(path, index=False)
        counts = d[C.MAIN_LABEL].value_counts().reindex(full.index, fill_value=0)
        warn = [f"{c} ({counts[c]}/{full[c]})" for c in full.index
                if counts[c] < 0.5 * full[c] or counts[c] < 50]
        print(f"{name}: rows={len(d)} kept={len(d) / len(df):.1%} hard kept={int(d.hard.sum())}"
              f" | WARN classes: {warn or 'none'}")

    C.REPORTS.mkdir(exist_ok=True)
    plt.figure(figsize=(8, 4))
    plt.hist(df.shap_true, bins=80, color="#4C72B0")
    plt.axvline(0, color="red", ls="--", label="Set B cut (0)")
    plt.axvline(c_cut, color="orange", ls="--", label=f"Set C cut (p{C.SET_C_PERCENTILE})")
    plt.xlabel("shap_true (out-of-fold)"); plt.ylabel("tickets"); plt.legend(); plt.tight_layout()
    plt.savefig(C.REPORTS / "shap_hist.png", dpi=120)


if __name__ == "__main__":
    main()
