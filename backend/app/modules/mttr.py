"""FR-09: MTTR.

Two sources are kept apart, never mixed into one "reduction" number:
 - Logged: assisted analyses that were marked resolved in the app (created_at -> resolved event).
 - Baseline: simulated manual resolution times of the test tickets (from data prep), labelled simulated.
A reduction % is reported only from a real timed trial (artifacts/mttr_trial.json, made by
eval/mttr_trial.py from data/mttr_trial.csv), where both arms were measured the same way.
"""
from __future__ import annotations

import json
import statistics
from datetime import datetime, timezone

from .. import config, db


def _t(s):
    d = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


def _mean(xs):
    return round(statistics.fmean(xs), 2) if xs else None


def compute(con) -> dict:
    trial = config.ARTIFACTS / "mttr_trial.json"
    if trial.exists():
        return json.loads(trial.read_text())

    # logged assisted times
    assisted, by_pr_a = [], {}
    q = """SELECT a.created_at, a.classification_json, MIN(e.at) AS resolved_at
           FROM analyses a JOIN audit_events e ON e.analysis_id = a.analysis_id AND e.event_type='resolve'
           GROUP BY a.analysis_id"""
    for r in con.execute(q):
        h = (_t(r["resolved_at"]) - _t(r["created_at"])).total_seconds() / 3600
        assisted.append(h)
        pr = (db.loads(r["classification_json"]) or {}).get("priority", {}).get("label", "Unknown")
        by_pr_a.setdefault(pr, []).append(h)

    # simulated manual baseline
    manual, by_pr_m = [], {}
    for r in con.execute("SELECT priority, created_at, resolved_at_manual FROM tickets "
                         "WHERE split='test' AND resolved_at_manual IS NOT NULL AND resolved_at_manual != ''"):
        h = (_t(r["resolved_at_manual"]) - _t(r["created_at"])).total_seconds() / 3600
        manual.append(h)
        by_pr_m.setdefault(r["priority"], []).append(h)

    order = ["High", "Medium", "Low"]
    prios = [p for p in order if p in by_pr_m or p in by_pr_a] + sorted((set(by_pr_m) | set(by_pr_a)) - set(order))
    return {
        "simulated": True,
        "source": "manual = simulated baseline from data prep; assisted = times logged in this app. "
                  "No reduction % until a timed trial is run (eval/mttr_trial.py).",
        "manual_hours": _mean(manual),
        "assisted_hours": _mean(assisted),
        "reduction_pct": None,
        "n_manual": len(manual),
        "n_assisted": len(assisted),
        "by_priority": [{"priority": p, "manual_hours": _mean(by_pr_m.get(p, [])),
                         "assisted_hours": _mean(by_pr_a.get(p, []))} for p in prios],
    }
