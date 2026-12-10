"""FR-01: category, subcategory, priority and type from TEXT ONLY.

Features: TF-IDF (default) or frozen bge-small sentence embeddings (features="bge", Arjun's model:
bge-small + calibrated Logistic Regression). Either way: Logistic Regression (class_weight="balanced"),
calibrated with 3-fold sigmoid calibration. The "why" words always come from a TF-IDF explainer. No synthetic columns (application, environment) are used as features, so they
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


def train(texts: list[str], labels: dict[str, list[str]], min_count: int = MIN_CLASS_COUNT,
          dense: np.ndarray | None = None, embedder_version: str | None = None) -> dict:
    """dense: optional bge embeddings of `texts` (rows aligned); if given, models use them as features."""
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_features=60000)
    X = vec.fit_transform(texts)
    F = X if dense is None else dense
    bundle = {"vectorizer": vec, "models": {}, "explainers": {}, "kept": {}, "sub_to_cat": {},
              "features": "tfidf" if dense is None else "bge", "embedder": embedder_version}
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
        model = CalibratedClassifierCV(base, method="sigmoid", cv=cv).fit(F, y)
        bundle["models"][t] = model
        bundle["explainers"][t] = LogisticRegression(class_weight="balanced", max_iter=3000, C=4.0).fit(X, y)
    pairs = Counter(zip(merged["category"], merged["subcategory"]))
    sub_to_cat: dict[str, set] = {}
    for (c, s), n in pairs.items():
        sub_to_cat.setdefault(s, set()).add(c)
    bundle["sub_to_cat"] = {s: sorted(cs) for s, cs in sub_to_cat.items()}
    bundle["version"] = f"{bundle['features']}-lr-calibrated-{len(texts)}"
    return bundle


class Classifier:
    def __init__(self, path=None, embedder=None):
        self.bundle = joblib.load(path or (config.ARTIFACTS / "classifier.joblib"))
        self.version = self.bundle.get("version", "unknown")
        self.features = self.bundle.get("features", "tfidf")
        # share the app's embedder only if it is the same bge model the classifier was trained with
        ok = embedder is not None and embedder.version == self.bundle.get("embedder")
        self._embedder = embedder if ok else None

    def _dense(self, texts: list[str]) -> np.ndarray:
        if self._embedder is None:
            from .embedder import Embedder
            name = (self.bundle.get("embedder") or "bge:").split(":", 1)[1] or None
            self._embedder = Embedder(backend="bge", model=name)
        return self._embedder.encode(texts)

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

    def predict(self, text: str, dense_row: np.ndarray | None = None) -> dict:
        x = self.bundle["vectorizer"].transform([text])
        f = x
        if self.features == "bge":
            f = (dense_row if dense_row is not None else self._dense([text])[0]).reshape(1, -1)
        out = {}
        probs = {}
        for t in TARGETS:
            m = self.bundle["models"][t]
            p = m.predict_proba(f)[0]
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
        dense = self._dense(texts) if self.features == "bge" else [None] * len(texts)
        for txt, d in zip(texts, dense):
            p = self.predict(txt, d)
            for t in TARGETS:
                res[t].append(p[t]["label"])
        return res


def map_subcategory(label: str, kept: list[str]) -> str:
    return label if label in kept else "Other"


def as_array(x):
    return np.asarray(x)
