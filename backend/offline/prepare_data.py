"""Step 1: build data/tickets.csv (+ data/kb_articles.json) in one schema for the whole app.

Real data (Tobi-Bueck/customer-support-tickets, Kaggle CSV or a filtered CSV of your own):
    python -m offline.prepare_data --source tobi --input path/to/tickets.csv
Synthetic demo data (no download):
    python -m offline.prepare_data --source demo

What it does (and what the evaluation report must say):
 * keeps English rows of the IT queues; drops empty and exact-duplicate tickets
 * labels come from the DATASET, not from our keyword rules (no circular ground truth):
     category = queue, subcategory = tag_1 (rare ones merged later), priority = priority, type = type
 * is_fix = answer looks like real fix steps (length, few questions, action words) -> only these are evidence
 * keeps the natural class mix; split 70/15/15 (train = history pool, val = tuning, test = final report)
 * SYNTHETIC columns (listed in data/DATA_CARD.md): ticket_id, application (detected from text, filter only,
   never a classifier feature), environment, assignment_group, status, restricted, created_at,
   resolved_at_manual (simulated manual baseline), and a few injected open near-duplicates
"""
from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from app import config
from app.modules.preprocess import detect_application
from app.modules.recommender import ACTION

IT_QUEUES = ["IT Support", "Technical Support", "Service Outages and Maintenance"]
PRIORITY_MAP = {"critical": "High", "high": "High", "medium": "Medium", "low": "Low", "very_low": "Low", "very low": "Low"}
SECURITY_TAGS = {"security", "breach", "compliance", "data breach", "malware", "phishing"}
MANUAL_HOURS = {"High": 4.0, "Medium": 9.0, "Low": 16.0}  # simulated baseline means, documented as simulated


def is_real_fix(answer: str, min_len: int = 200) -> bool:
    a = str(answer or "")
    return len(a) >= min_len and a.count("?") <= 1 and bool(ACTION.search(a))


def from_tobi(path: str, queues: list[str]) -> pd.DataFrame:
    if path.startswith("hf:"):
        from datasets import load_dataset  # optional dependency
        df = load_dataset(path[3:], split="train").to_pandas()
    else:
        df = pd.read_csv(path)
    n0 = len(df)
    df = df[df["language"].astype(str).str.lower().eq("en")]
    n_en = len(df)
    if queues:
        df = df[df["queue"].isin(queues)]
    df = df.dropna(subset=["subject", "body", "answer"])
    df = df[df["body"].astype(str).str.strip().ne("")]
    key = (df["subject"].astype(str).str.lower().str.strip() + "|" + df["body"].astype(str).str.lower().str.strip())
    df = df[~key.duplicated()].copy()
    print(f"rows: {n0} total -> {n_en} English -> {len(df)} after queue filter, empty and duplicate removal")

    tags = [c for c in df.columns if c.startswith("tag_")]
    out = pd.DataFrame({
        "subject": df["subject"].astype(str), "body": df["body"].astype(str), "answer": df["answer"].astype(str),
        "category": df["queue"].astype(str),
        "subcategory": df.get("tag_1", pd.Series("Other", index=df.index)).fillna("Other").astype(str).str.strip().str.title(),
        "priority": df["priority"].astype(str).str.lower().map(PRIORITY_MAP).fillna(df["priority"].astype(str).str.title()),
        "type": df["type"].astype(str),
    })
    out["is_fix"] = [int(is_real_fix(a)) for a in out["answer"]]
    out["application"] = [detect_application(f"{s} {b}") or "Other" for s, b in zip(out["subject"], out["body"])]
    out["assignment_group"] = [f"{re.sub(r'[^A-Za-z]+', '-', c).strip('-')}-{'L2' if p == 'High' else 'L1'}"
                               for c, p in zip(out["category"], out["priority"])]
    tagsets = df[tags].astype(str).apply(lambda r: {t.strip().lower() for t in r if t and t != "nan"}, axis=1) if tags else None
    out["restricted"] = [int(bool(ts & SECURITY_TAGS)) for ts in tagsets] if tagsets is not None else 0
    out["source"] = "tobi-bueck"
    print("priority:", out["priority"].value_counts().to_dict())
    print("category:", out["category"].value_counts().to_dict())
    print(f"real-fix answers: {out['is_fix'].sum()} of {len(out)} (spot-check 20 rows by eye)")
    return out.reset_index(drop=True)


def paraphrase_families(texts: list[str], threshold: float = 0.5) -> np.ndarray:
    """Connected components of 'TF-IDF cosine >= threshold'. The hackathon data contains many reworded
    copies of the same ticket; splitting by family keeps copies out of both train and test."""
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    from sklearn.feature_extraction.text import TfidfVectorizer

    X = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2), min_df=2, max_features=50000).fit_transform(texts)
    rows, cols = [], []
    for s in range(0, X.shape[0], 2000):
        r, c = np.nonzero((X[s:s + 2000] @ X.T).toarray() >= threshold)
        rows.append(r + s); cols.append(c)
    r, c = np.concatenate(rows), np.concatenate(cols)
    g = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(X.shape[0],) * 2)
    return connected_components(g, directed=False)[1]


def from_hackathon(path: str) -> pd.DataFrame:
    """The hackathon's tickets_clean.csv (ticket_id,title,description,symptoms,search_text,category,
    subcategory,type,priority,resolution). Labels: Arjun's IT taxonomy from the symptom tags."""
    from offline.it_taxonomy import map_tags

    df = pd.read_csv(path)
    n0 = len(df)
    df = df.dropna(subset=["description", "resolution"])
    df["title"] = df["title"].fillna("").astype(str)
    key = (df["title"].str.lower().str.strip() + "|" + df["description"].astype(str).str.lower().str.strip())
    df = df[~key.duplicated()].copy()
    tags = df["symptoms"].fillna("").astype(str).str.split(",")
    mapped = [map_tags(t) for t in tags]
    df["it_category"] = [m[0] for m in mapped]
    df["it_subcategory"] = [m[1] for m in mapped]
    keep = df["it_category"].notna()
    print(f"rows: {n0} -> {len(df)} after empty/duplicate removal -> {int(keep.sum())} with an IT-taxonomy tag")
    df, tags = df[keep], tags[keep]

    out = pd.DataFrame({
        "subject": df["title"], "body": df["description"].astype(str), "answer": df["resolution"].astype(str),
        "category": df["it_category"], "subcategory": df["it_subcategory"],
        "priority": df["priority"].astype(str).str.lower().map(PRIORITY_MAP).fillna("Medium"),
        "type": df["type"].astype(str),
    })
    out["is_fix"] = [int(is_real_fix(a)) for a in out["answer"]]
    out["application"] = [detect_application(f"{s} {b}") or "Other" for s, b in zip(out["subject"], out["body"])]
    out["assignment_group"] = [f"{re.sub(r'[^A-Za-z]+', '-', c).strip('-')}-{'L2' if p == 'High' else 'L1'}"
                               for c, p in zip(out["category"], out["priority"])]
    out["restricted"] = [int(bool({t.strip().lower() for t in ts} & SECURITY_TAGS)) for ts in tags]
    out["source"] = "hackathon:" + df["ticket_id"].astype(str)
    out = out.reset_index(drop=True)
    out["family_id"] = paraphrase_families([f"{s} | {b}" for s, b in zip(out["subject"], out["body"])])
    print("category:", out["category"].value_counts().to_dict())
    print("priority:", out["priority"].value_counts().to_dict())
    print(f"real-fix answers: {out['is_fix'].sum()} of {len(out)}; paraphrase families: {out['family_id'].nunique()}")
    return out


def from_demo() -> tuple[pd.DataFrame, list[dict]]:
    from offline.demo_data import generate
    rows, kb = generate()
    return pd.DataFrame(rows), kb


def finalize(df: pd.DataFrame, seed: int = 42, dup_per_subcategory: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    # stratified 70/15/15 by category, natural class mix kept
    df["split"] = "train"
    if "family_id" in df.columns:  # family-aware 70/15/15: reworded copies never cross splits
        from sklearn.model_selection import StratifiedGroupKFold

        cv = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=seed)
        folds = np.empty(len(df), int)
        for k, (_, te) in enumerate(cv.split(df, df["category"], groups=df["family_id"])):
            folds[te] = k
        df.loc[folds < 3, "split"] = "val"
        df.loc[(folds >= 3) & (folds < 6), "split"] = "test"
        df = df.drop(columns="family_id")
    else:  # stratified 70/15/15 by category
        for _, idx in df.groupby("category").groups.items():
            idx = list(idx)
            n = len(idx)
            n_val, n_test = int(round(n * 0.15)), int(round(n * 0.15))
            df.loc[idx[:n_val], "split"] = "val"
            df.loc[idx[n_val:n_val + n_test], "split"] = "test"
    df["ticket_id"] = [f"INC{100000 + i}" for i in range(len(df))]
    df["environment"] = rng.choice(["prod", "uat", "dev"], len(df), p=[0.6, 0.25, 0.15])
    df["status"] = np.where(df["split"] == "train", "Resolved", "Closed")
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    created = [start + timedelta(minutes=int(m)) for m in rng.integers(0, 330 * 24 * 60, len(df))]
    df["created_at"] = [c.isoformat(timespec="seconds") for c in created]
    hours = [MANUAL_HOURS.get(p, 8.0) * float(rng.lognormal(0, 0.4)) for p in df["priority"]]
    df["resolved_at_manual"] = [(c + timedelta(hours=h)).isoformat(timespec="seconds") for c, h in zip(created, hours)]

    # inject a few OPEN near-duplicates of real-fix history tickets, created within the last day (synthetic)
    pool = df[(df["split"] == "train") & (df["is_fix"] == 1)]
    if dup_per_subcategory:  # demo: one open duplicate per subcategory so every demo topic can show one
        dups = pool.groupby("subcategory", group_keys=False).head(1).copy()
    else:
        n_dup = max(3, int(len(pool) * 0.02))
        dups = pool.sample(n=min(n_dup, len(pool)), random_state=seed).copy()
    now = datetime.now(timezone.utc)
    dups["ticket_id"] = [f"INC{800000 + i}" for i in range(len(dups))]
    dups["subject"] = "Still happening: " + dups["subject"]
    dups["body"] = dups["body"] + " Several colleagues report the same problem."
    dups["answer"], dups["is_fix"], dups["status"] = "", 0, "Open"
    dups["created_at"] = [(now - timedelta(hours=float(h))).isoformat(timespec="seconds") for h in rng.uniform(1, 20, len(dups))]
    dups["resolved_at_manual"] = ""
    dups["source"] = dups["source"] + "+synthetic-open-duplicate-of-" + pool.loc[dups.index, "ticket_id"]
    df = pd.concat([df, dups], ignore_index=True)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["tobi", "demo", "hackathon"], required=True)
    ap.add_argument("--input", help="CSV path, or hf:Tobi-Bueck/customer-support-tickets")
    ap.add_argument("--queues", default=",".join(IT_QUEUES), help="comma-separated queues to keep ('' = all)")
    ap.add_argument("--kb", help="JSON list of {kb_id,title,category,body} (approved knowledge articles)")
    args = ap.parse_args()

    if args.source == "tobi":
        if not args.input:
            ap.error("--input is required for --source tobi")
        df = from_tobi(args.input, [q for q in args.queues.split(",") if q])
        if args.kb:
            kb = json.loads(open(args.kb, encoding="utf-8").read())
        elif config.KB_JSON.exists():
            kb = json.loads(config.KB_JSON.read_text(encoding="utf-8"))  # keep the existing approved articles
        else:
            kb = []
    elif args.source == "hackathon":
        df = from_hackathon(args.input or str(config.BASE_DIR.parent / "data" / "tickets_clean.csv"))
        kb = json.loads(open(args.kb, encoding="utf-8").read()) if args.kb else []  # demo KB is off-topic here
    else:
        df, kb = from_demo()
    df = finalize(df, dup_per_subcategory=(args.source == "demo"))
    cols = ["ticket_id", "subject", "body", "answer", "category", "subcategory", "priority", "type", "application",
            "environment", "assignment_group", "status", "restricted", "created_at", "resolved_at_manual", "split",
            "is_fix", "source"]
    config.TICKETS_CSV.parent.mkdir(parents=True, exist_ok=True)
    df[cols].to_csv(config.TICKETS_CSV, index=False)
    config.KB_JSON.write_text(json.dumps(kb, indent=2, ensure_ascii=False))
    print(df["split"].value_counts().to_dict(), f"-> {config.TICKETS_CSV}  (+ {len(kb)} KB articles)")
    if not kb:
        print("NOTE: no KB articles given; write 15-30 approved articles and pass --kb data/kb_articles.json")


if __name__ == "__main__":
    main()
