"""OPTIONAL, LAST step: fine-tune bge-small-en-v1.5 on our tickets. Do this only if time remains AND the
original model measures poorly in eval/evaluate.py.

    python -m offline.finetune_embeddings --out artifacts/models/bge-small-it-tickets

Design (avoids the traps in the review):
 * pairs come from REAL text only: ticket (subject + body) -> its own real-fix answer. No LLM paraphrases,
   so the model does not learn a paraphraser's style that the evaluation would then reward.
 * hard negatives are mined by hand and FILTERED: candidates in the same subcategory are skipped, because
   in this dataset they are often true duplicates (pushing them away would teach the wrong thing).
 * a batch sampler with no duplicate texts avoids identical strings acting as in-batch negatives.
 * training uses the train split only; 10% of it is held out for a quick sanity check. Validation and test
   tickets are never used, so evaluate.py stays a fair comparison.
After training: set EMBEDDER_MODEL=<out folder>, re-run build_index, tune_thresholds and evaluate, and keep the
model only if retrieval improves AND the validator (traceability.verified) does not get worse.
Requires: pip install sentence-transformers datasets accelerate (GPU recommended, CPU works slowly).
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from app import config
from app.modules.preprocess import search_text


def build_triplets(df: pd.DataFrame, model, n_neg: int = 3, seed: int = 0) -> pd.DataFrame:
    tr = df[(df["split"] == "train") & (df["is_fix"].astype(int) == 1)].reset_index(drop=True)
    anchors = [search_text(s, b) for s, b in zip(tr["subject"], tr["body"])]
    answers = tr["answer"].tolist()
    a_vec = model.encode(anchors, normalize_embeddings=True, batch_size=64)
    p_vec = model.encode(answers, normalize_embeddings=True, batch_size=64)
    sims = a_vec @ p_vec.T
    subs = tr["subcategory"].to_numpy()
    rows = []
    for i in range(len(tr)):
        order = np.argsort(-sims[i])
        negs = [j for j in order if j != i and subs[j] != subs[i] and sims[i, j] < sims[i, i]][:n_neg]
        for j in negs:
            rows.append({"anchor": anchors[i], "positive": answers[i], "negative": answers[j]})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--out", default=str(config.ARTIFACTS / "models" / "bge-small-it-tickets"))
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    from datasets import Dataset
    from sentence_transformers import (SentenceTransformer, SentenceTransformerTrainer,
                                       SentenceTransformerTrainingArguments, losses)
    try:  # sentence-transformers >= 5.4 moved it; the old path is only a deprecated redirect there
        from sentence_transformers.base import BatchSamplers
    except ImportError:
        from sentence_transformers.training_args import BatchSamplers

    df = pd.read_csv(config.TICKETS_CSV, keep_default_na=False)
    model = SentenceTransformer(args.base)
    trip = build_triplets(df, model).sample(frac=1, random_state=0)
    n_hold = max(1, int(len(trip) * 0.1))
    hold, train = trip.iloc[:n_hold], trip.iloc[n_hold:]
    print(f"{len(train)} training triplets, {len(hold)} held out")

    def holdout_acc(m):
        a = m.encode(hold["anchor"].tolist(), normalize_embeddings=True)
        p = m.encode(hold["positive"].tolist(), normalize_embeddings=True)
        n = m.encode(hold["negative"].tolist(), normalize_embeddings=True)
        return float(np.mean((a * p).sum(1) > (a * n).sum(1)))

    print(f"held-out triplet accuracy before: {holdout_acc(model):.3f}")
    targs = SentenceTransformerTrainingArguments(
        output_dir=args.out + "-checkpoints", num_train_epochs=args.epochs, per_device_train_batch_size=args.batch,
        learning_rate=2e-5, warmup_ratio=0.1, batch_sampler=BatchSamplers.NO_DUPLICATES, save_strategy="no",
        logging_steps=50, report_to=[])
    trainer = SentenceTransformerTrainer(model=model, args=targs,
                                         train_dataset=Dataset.from_pandas(train.reset_index(drop=True)),
                                         loss=losses.MultipleNegativesRankingLoss(model))
    trainer.train()
    print(f"held-out triplet accuracy after:  {holdout_acc(model):.3f}")
    model.save(args.out)
    print(f"saved to {args.out}. Next: EMBEDDER_MODEL={args.out} then build_index, tune_thresholds, evaluate")


if __name__ == "__main__":
    main()
