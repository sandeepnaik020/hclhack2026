"""Step 2: load tickets + KB into SQLite and build the search vectors.

    python -m offline.build_index

Uses EMBEDDER_BACKEND / EMBEDDER_MODEL from .env (default: BAAI/bge-small-en-v1.5, not fine-tuned).
The history pool = the train split. Audit tables (analyses, events, feedback) are never touched.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from app import config, db
from app.modules.embedder import Embedder
from app.modules.preprocess import search_text


def load_db(con, df: pd.DataFrame, kb: list[dict]):
    con.execute("DELETE FROM tickets WHERE split != 'incoming'")
    con.execute("DELETE FROM kb_articles")
    cols = ["ticket_id", "subject", "body", "answer", "category", "subcategory", "priority", "type", "application",
            "environment", "assignment_group", "status", "restricted", "created_at", "resolved_at_manual", "split",
            "is_fix", "source"]
    df = df[cols].where(pd.notna(df[cols]), "")
    con.executemany(f"INSERT INTO tickets({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                    [tuple(int(v) if k in ("restricted", "is_fix") else str(v) for k, v in zip(cols, row))
                     for row in df.itertuples(index=False)])
    con.executemany("INSERT INTO kb_articles(kb_id, title, body, category) VALUES (?,?,?,?)",
                    [(k["kb_id"], k["title"], k["body"], k.get("category", "")) for k in kb])
    con.commit()


def main():
    df = pd.read_csv(config.TICKETS_CSV, keep_default_na=False)
    kb = json.loads(config.KB_JSON.read_text(encoding="utf-8")) if config.KB_JSON.exists() else []
    con = db.connect()
    db.init(con)
    load_db(con, df, kb)

    pool = df[df["split"] == "train"]
    pool_texts = [search_text(s, b) for s, b in zip(pool["subject"], pool["body"])]
    kb_texts = [f"{k['title']}. {k['body']}" for k in kb]

    emb = Embedder()
    if emb.backend == "lsa":
        answers = [a for a in df.loc[df["split"] == "train", "answer"] if a]
        emb.fit_lsa(pool_texts + answers + kb_texts)
    config.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    np.save(config.ARTIFACTS / "pool_vectors.npy", emb.encode(pool_texts))
    np.save(config.ARTIFACTS / "kb_vectors.npy", emb.encode(kb_texts) if kb_texts else np.zeros((0, 1), np.float32))
    (config.ARTIFACTS / "index_meta.json").write_text(json.dumps({
        "embedder": emb.version, "pool_ids": pool["ticket_id"].tolist(), "kb_ids": [k["kb_id"] for k in kb]}))
    print(f"indexed {len(pool)} history tickets and {len(kb)} KB articles with {emb.version}")


if __name__ == "__main__":
    main()
