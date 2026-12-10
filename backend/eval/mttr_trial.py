"""Turn a real timed trial into the MTTR numbers shown on the dashboard.

    python -m eval.mttr_trial data/mttr_trial.csv

CSV columns: ticket_id, priority, mode (manual|assisted), minutes, analyst, order
Trial design (avoids the learning effect): use DIFFERENT ticket sets for the two arms, or give each
analyst half the tickets manually first and half assisted first (counterbalanced 'order').
Writes artifacts/mttr_trial.json; /metrics/mttr then reports it with simulated=false.
"""
from __future__ import annotations

import json
import statistics
import sys

import pandas as pd

from app import config


def summary(df: pd.DataFrame) -> dict:
    def mean_h(x):
        return round(statistics.fmean(x) / 60, 2) if len(x) else None

    m, a = df[df["mode"] == "manual"]["minutes"], df[df["mode"] == "assisted"]["minutes"]
    out = {
        "simulated": False,
        "source": "timed trial (eval/mttr_trial.py)",
        "manual_hours": mean_h(m), "assisted_hours": mean_h(a),
        "manual_median_hours": round(m.median() / 60, 2) if len(m) else None,
        "assisted_median_hours": round(a.median() / 60, 2) if len(a) else None,
        "reduction_pct": round((m.mean() - a.mean()) / m.mean() * 100, 1) if len(m) and len(a) and m.mean() else None,
        "n_manual": int(len(m)), "n_assisted": int(len(a)),
        "by_priority": [],
    }
    for p in ["High", "Medium", "Low"]:
        sub = df[df["priority"] == p]
        if len(sub):
            out["by_priority"].append({"priority": p, "manual_hours": mean_h(sub[sub["mode"] == "manual"]["minutes"]),
                                       "assisted_hours": mean_h(sub[sub["mode"] == "assisted"]["minutes"])})
    return out


if __name__ == "__main__":
    df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else config.DATA_DIR / "mttr_trial.csv")
    res = summary(df)
    (config.ARTIFACTS / "mttr_trial.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
