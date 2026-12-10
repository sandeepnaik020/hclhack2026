"""FR-01: category, subcategory, priority and type from TEXT ONLY.

TF-IDF -> Logistic Regression (class_weight="balanced"), calibrated with 3-fold sigmoid
calibration. No synthetic columns (application, environment) are used as features, so they
cannot leak labels or add noise. Training data keeps its natural class mix (no resampling).
"""
from __future__ import annotations

import re
from collections import Counter

import joblib
import numpy as np

from .. import config

TARGETS = ["category", "subcategory", "priority", "type"]
MIN_CLASS_COUNT = 30  # smaller subcategories are merged into "Other" so calibration is reliable

PRIORITY_RULES = [
    (re.compile(r"\b(production|prod)\s+(is\s+)?down\b", re.I), "production down"),
    (re.compile(r"\boutage\b", re.I), "outage"),
    (re.compile(r"\ball users\b", re.I), "all users"),
    (re.compile(r"\b(whole|entire) (team|company|office|department)\b", re.I), "whole team"),
    (re.compile(r"\bdata (loss|breach)\b", re.I), "data loss/breach"),
]


def merge_rare(values: list[str], min_count: int = MIN_CLASS_COUNT) -> tuple[list[str], set]:
    counts = Counter(values)
    keep = {v for v, c in counts.items() if c >= min_count}
    return [v if v in keep else "Other" for v in values], keep


def train(texts: list[str], labels: dict[str, list[str]], min_count: int = MIN_CLASS_COUNT) -> dict:
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_features=60000)
    X = vec.fit_transform(texts)
    bundle = {"vectorizer": vec, "models": {}, "explainers": {}, "kept": {}, "sub_to_cat": {}}
    merged = {}
    for t in TARGETS:
        y = labels[t]
        if t == "subcategory":
            y, keep = merge_rare(y, min_count)
            bundle["kept"][t] = sorted(keep)
        merged[t] = y
        base = LogisticRegression(class_weight="balanced", max_iter=3000, C=4.0)
        n_min = min(Counter(y).values())
        cv = 3 if n_min >= 3 else 2
        model = CalibratedClassifierCV(base, method="sigmoid", cv=cv).fit(X, y)
        bundle["models"][t] = model
        bundle["explainers"][t] = LogisticRegression(class_weight="balanced", max_iter=3000, C=4.0).fit(X, y)
    pairs = Counter(zip(merged["category"], merged["subcategory"]))
    sub_to_cat: dict[str, set] = {}
    for (c, s), n in pairs.items():
        sub_to_cat.setdefault(s, set()).add(c)
    bundle["sub_to_cat"] = {s: sorted(cs) for s, cs in sub_to_cat.items()}
    bundle["version"] = f"tfidf-lr-calibrated-{len(texts)}"
    return bundle


class Classifier:
    def __init__(self, path=None):
        self.bundle = joblib.load(path or (config.ARTIFACTS / "classifier.joblib"))
        self.version = self.bundle.get("version", "unknown")

    def _top_words(self, x, target: str, label: str, k: int = 3) -> list[str]:
        exp = self.bundle["explainers"][target]
        classes = list(exp.classes_)
        if label not in classes:
            return []
        coef = exp.coef_[classes.index(label)] if exp.coef_.shape[0] > 1 else (
            exp.coef_[0] if classes.index(label) == 1 else -exp.coef_[0])
        row = x.tocoo()
        contrib = {j: v * coef[j] for j, v in zip(row.col, row.data)}
        best = sorted(contrib.items(), key=lambda kv: kv[1], reverse=True)[:k]
        names = self.bundle["vectorizer"].get_feature_names_out()
        return [names[j] for j, c in best if c > 0]

    def predict(self, text: str) -> dict:
        x = self.bundle["vectorizer"].transform([text])
        out = {}
        probs = {}
        for t in TARGETS:
            m = self.bundle["models"][t]
            p = m.predict_proba(x)[0]
            probs[t] = dict(zip(m.classes_, p))
        # category
        cat = max(probs["category"], key=probs["category"].get)
        out["category"] = {"label": cat, "confidence": round(float(probs["category"][cat]), 3),
                           "top_words": self._top_words(x, "category", cat)}
        # subcategory must belong to the predicted category (hierarchy rule)
        allowed = [s for s, cats in self.bundle["sub_to_cat"].items() if cat in cats]
        sub_probs = {s: p for s, p in probs["subcategory"].items() if s in allowed} or probs["subcategory"]
        sub = max(sub_probs, key=sub_probs.get)
        out["subcategory"] = {"label": sub, "confidence": round(float(probs["subcategory"][sub]), 3)}
        # priority + keyword override rules (shown in the UI as rule_fired)
        pr = max(probs["priority"], key=probs["priority"].get)
        rule = next((name for rx, name in PRIORITY_RULES if rx.search(text)), None)
        if rule and pr != "High" and "High" in probs["priority"]:
            pr = "High"
        out["priority"] = {"label": pr, "confidence": round(float(probs["priority"].get(pr, 0.0)), 3),
                           "rule_fired": f'keyword "{rule}"' if rule and pr == "High" else None}
        ty = max(probs["type"], key=probs["type"].get)
        out["type"] = {"label": ty, "confidence": round(float(probs["type"][ty]), 3)}
        return out

    def predict_labels(self, texts: list[str]) -> dict[str, list[str]]:
        """Batch prediction of plain labels (used by evaluation)."""
        res = {t: [] for t in TARGETS}
        for txt in texts:
            p = self.predict(txt)
            for t in TARGETS:
                res[t].append(p[t]["label"])
        return res


def map_subcategory(label: str, kept: list[str]) -> str:
    return label if label in kept else "Other"


def as_array(x):
    return np.asarray(x)
