"""Step 3: train the text-only classifiers on the TRAIN split (natural class mix).

    python -m offline.train_classifier [--min-class-count 30]

Subcategories with fewer than --min-class-count training examples are merged into "Other" so that
calibrated confidence stays reliable. Validation scores are printed; test scores come only from eval/evaluate.py.
"""
from __future__ import annotations

import argparse

import joblib
import pandas as pd
from sklearn.metrics import f1_score

from app import config
from app.modules import classifier as clf
from app.modules.preprocess import search_text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--min-class-count", type=int, default=clf.MIN_CLASS_COUNT)
    ap.add_argument("--features", choices=["tfidf", "bge"], default="tfidf",
                    help="bge = frozen bge-small embeddings as features (Arjun's model)")
    args = ap.parse_args()

    df = pd.read_csv(config.TICKETS_CSV, keep_default_na=False)
    df = df[~df["source"].str.contains("synthetic-open-duplicate")]
    tr, va = df[df["split"] == "train"], df[df["split"] == "val"]
    texts = [search_text(s, b) for s, b in zip(tr["subject"], tr["body"])]
    dense, emb_version = None, None
    if args.features == "bge":
        import json
        import numpy as np
        from app.modules.embedder import Embedder
        emb = Embedder(backend="bge")
        emb_version = emb.version
        meta = json.loads((config.ARTIFACTS / "index_meta.json").read_text())
        pool = np.load(config.ARTIFACTS / "pool_vectors.npy")
        if meta.get("embedder") == emb.version:  # reuse the vectors build_index already computed
            pos = {tid: i for i, tid in enumerate(meta["pool_ids"])}
            dense = pool[[pos[t] for t in tr["ticket_id"]]]
        else:
            dense = emb.encode(texts)
    bundle = clf.train(texts, {t: tr[t].astype(str).tolist() for t in clf.TARGETS}, args.min_class_count,
                       dense=dense, embedder_version=emb_version)
    config.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, config.ARTIFACTS / "classifier.joblib")

    model = clf.Classifier(config.ARTIFACTS / "classifier.joblib")
    vtexts = [search_text(s, b) for s, b in zip(va["subject"], va["body"])]
    pred = model.predict_labels(vtexts)
    for t in clf.TARGETS:
        truth = va[t].astype(str).tolist()
        if t == "subcategory":
            truth = [clf.map_subcategory(x, bundle["kept"]["subcategory"]) for x in truth]
        print(f"validation macro-F1 {t:<12} {f1_score(truth, pred[t], average='macro', zero_division=0):.3f}")
    print("kept subcategories:", bundle["kept"]["subcategory"])


if __name__ == "__main__":
    main()
