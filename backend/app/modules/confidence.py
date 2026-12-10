"""FR-05: one confidence score + band, with hard rules and a weakest-signal gate.

Signals (all 0-1):
  C = classifier probability of the predicted category
  S = top-1 dense similarity rescaled: 0 = vague-probe level (min_evidence_sim), 1 = validation 95th pct
  A = share of the top-5 similar tickets whose (dataset) category equals the predicted category
  G = share of fix steps that passed the validator -- ONLY when an LLM wrote the steps.
      With LLM_PROVIDER=none, G is left out and the weights are renormalised over C, S, A.
score = weighted mean of the available signals.
Band: High >= high_band, Low < low_band, else Medium. If any signal is below weak_signal_floor,
the band cannot be High (one terrible signal is not hidden by the average).
"""
from __future__ import annotations

WEIGHTS = {"C": 0.25, "S": 0.25, "A": 0.25, "G": 0.25}
NAMES = {"C": "classifier", "S": "match strength", "A": "agreement", "G": "validated steps"}


def score(signals: dict, th: dict, hard_low: list[str]) -> dict:
    avail = {k: float(v) for k, v in signals.items() if v is not None}
    wsum = sum(WEIGHTS[k] for k in avail) or 1.0
    s = sum(WEIGHTS[k] * v for k, v in avail.items()) / wsum
    weakest = min(avail, key=avail.get) if avail else None

    if hard_low:
        band, reason = "low", hard_low[0]
    elif s >= th["high_band"]:
        band, reason = "high", "Strong, consistent evidence"
        if weakest and avail[weakest] < th["weak_signal_floor"]:
            band, reason = "medium", f"Average is high but {NAMES[weakest]} is weak ({avail[weakest]:.0%}); please verify"
    elif s < th["low_band"]:
        band, reason = "low", f"Weak evidence (lowest signal: {NAMES[weakest]} {avail[weakest]:.0%})" if weakest else "Weak evidence"
    else:
        band, reason = "medium", f"Partial support (lowest signal: {NAMES[weakest]} {avail[weakest]:.0%}); please verify" if weakest else "Partial support"
    return {
        "score": round(s, 3),
        "band": band,
        "signals": {k: round(v, 3) for k, v in avail.items()},
        "reason": reason,
    }
