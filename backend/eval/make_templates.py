"""Make the two files people fill in by hand (the human ground truth the brief asks for).

    python -m eval.make_templates

 * data/gold_set_template.csv: 80 test tickets + 10 vague probes. Fill true_category, true_subcategory,
   true_priority, is_vague (1/0), labeller; save as data/gold_set.csv.
 * eval/retrieval_judgments_template.csv: 30 queries x top-5 results. Fill relevant (1/0); save as
   eval/retrieval_judgments.csv. evaluate.py reports both when present.
"""
from __future__ import annotations

import pandas as pd

from app import config
from app.modules.preprocess import search_text
from app.probes import VAGUE_PROBES
from eval.evaluate import EVAL_DIR


def main():
    df = pd.read_csv(config.TICKETS_CSV, keep_default_na=False)
    test = df[(df["split"] == "test") & ~df["source"].str.contains("synthetic-open-duplicate")]
    g = test.sample(n=min(80, len(test)), random_state=1)[["ticket_id", "subject", "body"]].copy()
    vague = pd.DataFrame({"ticket_id": [f"VAGUE{i + 1:02d}" for i in range(len(VAGUE_PROBES))],
                          "subject": VAGUE_PROBES, "body": VAGUE_PROBES})
    g = pd.concat([g, vague], ignore_index=True)
    for c in ("true_category", "true_subcategory", "true_priority", "is_vague", "labeller", "notes"):
        g[c] = ""
    g.to_csv(config.DATA_DIR / "gold_set_template.csv", index=False)

    from app.pipeline import AppState
    state = AppState()
    R = state.retriever
    import numpy as np
    allowed = np.ones(len(R.pool), dtype=bool)
    rows = []
    for qi, (_, t) in enumerate(test.sample(n=min(30, len(test)), random_state=2).iterrows()):
        for rank, (i, _rrf, sim, _bm) in enumerate(R.search(search_text(t["subject"], t["body"]), allowed, k=5)):
            p = R.pool[i]
            rows.append({"query_id": qi + 1, "query_ticket": t["ticket_id"], "query_text": f"{t['subject']} | {t['body'][:300]}",
                         "rank": rank + 1, "result_ticket": p["ticket_id"],
                         "result_text": f"{p['subject']} | {p['body'][:300]}", "relevant": ""})
    pd.DataFrame(rows).to_csv(EVAL_DIR / "retrieval_judgments_template.csv", index=False)
    print(f"wrote {len(g)} gold rows and {len(rows)} retrieval judgment rows")


if __name__ == "__main__":
    main()
