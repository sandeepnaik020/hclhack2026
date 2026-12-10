"""FR-04: check every fix step against the text it cites.

Two independent checks (so the embedder does not only grade its own retrieval):
 1. Exact facts: error codes, version numbers, file paths, registry keys, quoted settings and
    command-like words in the step must appear in the cited text.
 2. Meaning: the step must be similar enough to its best-matching cited sentence.
A step passes only if both checks pass. Citations to sources that were not retrieved are dropped,
and steps left with no citation are removed.
"""
from __future__ import annotations

import re

import numpy as np

from .preprocess import sentences

FACT_PATTERNS = [
    re.compile(r"\b0x[0-9a-f]{4,8}\b", re.I),                 # hex error codes
    re.compile(r"\b[A-Z]{2,6}-\d{2,6}\b"),                    # ORA-12541 style codes
    re.compile(r"\b\d+\.\d+(?:\.\d+)*\b"),                    # versions, IPs
    re.compile(r"[A-Za-z]:\\[^\s,;]+"),                        # Windows paths
    re.compile(r"(?<![\w])/(?:[\w.-]+/)+[\w.-]*"),             # unix paths
    re.compile(r"\bHK(?:LM|CU|EY_[A-Z_]+)\\[^\s,;]+", re.I),   # registry keys
    re.compile(r"`([^`]+)`"),                                  # anything in backticks
    re.compile(r'"([^"]{2,60})"'),                             # quoted settings
    re.compile(r"\bset\s+[\w .-]{2,30}?\s+to\s+([\w.-]+)", re.I),  # "set MTU to 1400" -> the value
    re.compile(r"(?<![\w.])\d{2,}(?![\w.])"),                  # plain numbers: ports, sizes, timeouts
    re.compile(r"\b(ipconfig|netsh|gpupdate|sfc|dism|chkdsk|ping|tracert|nslookup|systemctl|"
               r"service|sudo|apt|yum|pip|npm|kubectl|docker|powershell|regedit|net use)\b[^\n.,;]*", re.I),
]


def critical_facts(step: str) -> list[str]:
    found = []
    for rx in FACT_PATTERNS:
        for m in rx.finditer(step):
            s = (m.group(1) if m.groups() else m.group(0)).strip()
            if s:
                found.append(s)
    return found


def facts_supported(step: str, cited_text: str) -> tuple[bool, list[str]]:
    low = cited_text.lower()
    missing = []
    for f in critical_facts(step):
        # for command-like matches, the command word itself must appear; else the whole fact
        key = f.split()[0] if re.match(r"^[A-Za-z-]+\s", f) else f
        if key.lower() not in low:
            missing.append(f)
    return (not missing), missing


def validate(paths: list[dict], evidence: dict[str, dict], embedder, step_sim_threshold: float):
    """paths: [{title, steps:[{text, citations}]}]; evidence: id -> {full_text, ...}.
    Returns (clean_paths, share_verified, details)."""
    clean, total, ok = [], 0, 0
    details = []
    for p in paths:
        steps = []
        for s in p.get("steps", []):
            cites = [c for c in dict.fromkeys(s.get("citations", [])) if c in evidence]
            if not cites or not s.get("text", "").strip():
                details.append({"step": s.get("text", ""), "dropped": "no valid citation"})
                continue
            cited_text = "\n".join(evidence[c]["full_text"] for c in cites)
            facts_ok, missing = facts_supported(s["text"], cited_text)
            sents = sentences(cited_text) or [cited_text]
            vecs = embedder.encode([s["text"]] + sents)
            sim = float(np.max(vecs[1:] @ vecs[0])) if len(sents) else 0.0
            verified = bool(facts_ok and sim >= step_sim_threshold)
            total += 1
            ok += int(verified)
            steps.append({"text": s["text"].strip(), "citations": cites, "verified": verified})
            details.append({"step": s["text"], "facts_missing": missing, "similarity": round(sim, 3), "verified": verified})
        if steps:
            clean.append({"path_id": f"path-{len(clean) + 1}", "title": p.get("title") or f"Option {len(clean) + 1}", "steps": steps})
    share = (ok / total) if total else 0.0
    return clean, share, details
