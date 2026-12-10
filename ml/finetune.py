"""Fine-tune a bge encoder + classification head on one training file (Apple MPS / CUDA / CPU).

Example:
  python finetune.py --train_file ../data/noise30_A_all.csv --run_name bge_noise30_A --label type
  python finetune.py ... --time_only      # time 30 steps and print the estimated total
Keeps the epoch with the best validation macro F1; saves model + label map to models/<run_name>/.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

import config as C


def device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def batches(texts, labels, tok, bs, max_len, shuffle, seed):
    idx = np.random.default_rng(seed).permutation(len(texts)) if shuffle else np.arange(len(texts))
    for s in range(0, len(idx), bs):
        b = idx[s:s + bs]
        enc = tok([texts[i] for i in b], truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        yield enc, torch.tensor([labels[i] for i in b])


@torch.no_grad()
def predict(model, tok, texts, max_len, dev, bs=64):
    model.eval()
    out = []
    for enc, _ in batches(texts, [0] * len(texts), tok, bs, max_len, False, 0):
        logits = model(**{k: v.to(dev) for k, v in enc.items()}).logits
        out.append(torch.softmax(logits.float(), -1).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_file", required=True)
    ap.add_argument("--run_name", required=True)
    ap.add_argument("--label", default="type")
    ap.add_argument("--model_name", default="BAAI/bge-base-en-v1.5")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--max_length", type=int, default=128)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--time_only", action="store_true")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    dev = device()
    tr, va = pd.read_csv(a.train_file), pd.read_csv(C.VAL_CSV)
    classes = sorted(tr[a.label].unique())
    l2i = {c: i for i, c in enumerate(classes)}
    X, y = tr.text.tolist(), [l2i[c] for c in tr[a.label]]
    tok = AutoTokenizer.from_pretrained(a.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        a.model_name, num_labels=len(classes), id2label=dict(enumerate(classes)), label2id=l2i).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    steps_per_epoch = -(-len(X) // a.batch_size)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps_per_epoch * a.epochs), steps_per_epoch * a.epochs)
    print(f"device={dev} train_rows={len(X)} classes={classes} steps/epoch={steps_per_epoch}")

    out_dir = C.ROOT / "models" / a.run_name
    best, history, t0 = -1.0, [], time.time()
    for ep in range(a.epochs):
        model.train()
        for step, (enc, lab) in enumerate(batches(X, y, tok, a.batch_size, a.max_length, True, a.seed + ep)):
            loss = model(**{k: v.to(dev) for k, v in enc.items()}, labels=lab.to(dev)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad()
            if a.time_only and step == 29:
                per = (time.time() - t0) / 30
                print(f"{per:.2f}s/step -> ~{per * steps_per_epoch * a.epochs / 60:.0f} min for {a.epochs} epochs "
                      f"(+ validation)")
                return
            if step % 200 == 0:
                print(f"epoch {ep + 1} step {step}/{steps_per_epoch} loss={loss.item():.3f} "
                      f"elapsed={(time.time() - t0) / 60:.1f}m", flush=True)
        p = predict(model, tok, va.text.tolist(), a.max_length, dev)
        f1 = f1_score([l2i[c] for c in va[a.label]], p.argmax(1), average="macro")
        history.append(dict(epoch=ep + 1, val_macro_f1=round(f1, 4), minutes=round((time.time() - t0) / 60, 1)))
        print(f"epoch {ep + 1}: validation macro F1 = {f1:.4f}", flush=True)
        if f1 > best:
            best = f1
            model.save_pretrained(out_dir); tok.save_pretrained(out_dir)
    json.dump(dict(vars(a), classes=classes, history=history, best_val_macro_f1=best),
              open(out_dir / "train_info.json", "w"), indent=2)
    print(f"saved best (val macro F1 {best:.4f}) to {out_dir}")


if __name__ == "__main__":
    main()
