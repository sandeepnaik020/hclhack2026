"""ResolveIQ backend: real pipeline behind the frontend's API contract (see frontend/src/api).

Run from the repo root:  HF_HUB_OFFLINE=1 .venv/bin/uvicorn backend.resolveiq_api.main:app --port 8001
Pipeline per ticket: clean text -> frozen bge-small embedding -> classifier heads
(type head trained on SHAP-filtered data) -> top-5 similar past tickets -> qwen3:4b writes
cited steps (Ollama) -> citation check -> confidence band / escalation.
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import Response
from sentence_transformers import SentenceTransformer
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "ml"))
from text_utils import build_text  # noqa: E402

LLM = "qwen3:4b"
GROUP = {"Technical Support": "Tech-Support-L2", "IT Support": "IT Service Desk", "Product Support": "Product-L2",
         "Customer Service": "Customer-Service", "Billing and Payments": "Billing-Team",
         "Returns and Exchanges": "Returns-Team", "Service Outages and Maintenance": "Ops-NOC",
         "Sales and Pre-Sales": "Sales-Team", "Human Resources": "HR-Desk", "General Inquiry": "Service Desk"}

app = FastAPI(title="ResolveIQ")
enc = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
heads = joblib.load(ROOT / "models" / "heads.joblib")
kb = pd.read_csv(ROOT / "data" / "train_pool.csv").fillna("")
emb = np.load(ROOT / "models" / "emb_train.npy")
AUDIT, FEEDBACK, counter = [], [], [0]
import re
_MASK = [(re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "[EMAIL]"), (re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b"), "[IP]"),
         (re.compile(r"\+?\d[\d\s().-]{7,}\d"), "[PHONE]")]


def mask(text, role):
    if role != "L1" or not isinstance(text, str):
        return text
    for pat, tok in _MASK:
        text = pat.sub(tok, text)
    return text
now = lambda: datetime.now().isoformat(timespec="seconds")


def label(key, x):
    clf = heads[key]
    p = clf.predict_proba(x)[0]
    return {"label": str(clf.classes_[p.argmax()]).title() if key == "priority" else str(clf.classes_[p.argmax()]),
            "confidence": round(float(p.max()), 2)}


def row(r, score, role="L1"):
    return {"ticket_id": r.ticket_id, "subject": mask(r.title or r.text[:80], role), "category": r.category,
            "priority": r.priority.title(), "application": r.subcategory, "status": "Resolved",
            "created_at": None, "resolution": mask(r.resolution, role), "score": round(float(score), 2),
            "is_duplicate": bool(score >= 0.95)}


def write_steps(ticket, ev):
    evidence = "\n".join(f"[{r.ticket_id}] {r.resolution[:400]}" for r in ev.itertuples())
    prompt = ("You are an IT support assistant. Using ONLY the past resolutions in EVIDENCE, write 3-5 short "
              "numbered resolution steps for the NEW TICKET. Every step must cite the ticket ID(s) it is based on. "
              "If the evidence has no real fix, return no steps and one clarification question.\n"
              'Return JSON: {"title":"short fix title","steps":[{"text":"...","citations":["INC-..."]}],'
              '"clarification_question":""}\n\n'
              f"<NEW_TICKET>\n{ticket}\n</NEW_TICKET>\n\n<EVIDENCE>\n{evidence}\n</EVIDENCE>")
    r = requests.post("http://localhost:11434/api/chat", timeout=180, json={
        "model": LLM, "stream": False, "think": False, "format": "json", "keep_alive": "2h",
        "options": {"temperature": 0.1, "num_predict": 450}, "messages": [{"role": "user", "content": prompt}]})
    return json.loads(r.json()["message"]["content"])


@app.post("/analyze")
def analyze(t: dict, x_analyst_id: str = Header("unknown"), x_user_role: str = Header("L1")):
    created = now()
    text = build_text(t.get("title", ""), t.get("description", ""))
    x = enc.encode([text], normalize_embeddings=True)
    sims = emb @ x[0]
    top = np.argsort(-sims)[:5]
    ev = kb.iloc[top]
    best = float(sims[top[0]])
    cls = {"category": label("category", x), "priority": label("priority", x),
           "type": label("type_B_shap", x), "subcategory": {"label": ev.iloc[0].subcategory, "confidence": round(best, 2)}}
    cls["priority"]["rule_fired"] = None
    cls["category"]["top_words"] = []
    neighbour_cat = ev.category.value_counts()
    agree = float(neighbour_cat.iloc[0] / len(ev))
    too_short = len(text.split()) < 6

    paths, evidence, question = [], [], None
    try:
        out = write_steps(text, ev)
        valid = set(ev.ticket_id)
        steps = [{"text": s.get("text", ""), "citations": [c for c in s.get("citations", []) if c in valid],
                  "verified": any(c in valid for c in s.get("citations", []))} for s in out.get("steps", [])]
        if steps:
            paths = [{"path_id": "path-1", "title": out.get("title") or "Recommended fix", "steps": steps}]
        question = out.get("clarification_question") or None
    except Exception:  # LLM down -> extractive fallback
        paths = [{"path_id": "path-1", "title": "Past resolutions (extractive fallback)",
                  "steps": [{"text": r.resolution[:200], "citations": [r.ticket_id], "verified": True}
                            for r in ev.head(3).itertuples()]}]
    cited = {c for p in paths for s in p["steps"] for c in s["citations"]}
    evidence = [{"source_id": r.ticket_id, "source_type": "ticket", "excerpt": r.resolution[:300],
                 "why": f"Similar past ticket (similarity {sims[i]:.2f}, {r.category} / {r.subcategory})"}
                for i, r in zip(top, ev.itertuples()) if r.ticket_id in cited]
    G = (sum(s["verified"] for p in paths for s in p["steps"]) / max(1, sum(len(p["steps"]) for p in paths)))
    score = round(0.45 * best + 0.25 * agree + 0.15 * cls["category"]["confidence"] + 0.15 * G, 2)
    band = "low" if (too_short or best < 0.75 or not paths) else "high" if score >= 0.7 else "medium"
    reason = ("Description is too short to match reliably" if too_short else
              f"Best match similarity {best:.2f}; {int(agree * 5)} of 5 similar tickets share a category; "
              f"{G:.0%} of steps cite retrieved tickets")
    counter[0] += 1
    result = {
        "ticket_id": f"NEW-{counter[0]:05d}", "analysis_id": f"AN-{counter[0]:06d}",
        "timestamps": {"created_at": created, "recommendation_at": now()},
        "classification": cls, "similar_tickets": [row(r, sims[i], x_user_role) for i, r in zip(top, ev.itertuples())],
        "recommendation": {"paths": paths if band != "low" or paths else [], "evidence": evidence},
        "confidence": {"score": score, "band": band, "reason": reason,
                       "signals": {"C": cls["category"]["confidence"], "S": round(best, 2), "A": round(agree, 2), "G": round(G, 2)}},
        "escalation": {"suggested_group": GROUP.get(cls["category"]["label"], "Service Desk"),
                       "clarifying_question": question or ("Which application is affected, and is there an error "
                                                           "message or code?" if band == "low" else None)},
    }
    AUDIT.insert(0, {"analysis_id": result["analysis_id"], "ticket_id": result["ticket_id"], "created_at": created,
                     "analyst_id": x_analyst_id, "role": x_user_role, "input": t, "classification": cls,
                     "evidence": evidence, "recommendation": {"paths": paths}, "confidence": result["confidence"],
                     "recommendation_at": result["timestamps"]["recommendation_at"], "recommendation_shown_at": None,
                     "decision": None, "resolved_at": None, "resolution_note": None})
    return result


@app.get("/search")
def search(q: str = "", category: str = "", status: str = "", x_user_role: str = Header("L1")):
    d = kb if not category else kb[kb.category == category]
    if q:
        sims = emb[d.index] @ enc.encode([q], normalize_embeddings=True)[0]
        d = d.assign(score=sims).sort_values("score", ascending=False).head(25)
    else:
        d = d.head(25).assign(score=None)
    res = [{"ticket_id": r.ticket_id, "subject": r.title or r.text[:80], "body": mask(r.description, x_user_role), "category": r.category,
            "subcategory": r.subcategory, "priority": r.priority.title(), "application": r.subcategory,
            "environment": "", "assignment_group": GROUP.get(r.category, ""), "status": "Resolved",
            "created_at": "", "resolution": mask(r.resolution, x_user_role),
            "score": None if r.score is None else round(float(r.score), 2)} for r in d.itertuples()]
    return {"results": res, "total": len(res)}


@app.get("/filters")
def filters():
    return {"application": [], "category": sorted(kb.category.unique()), "status": ["Resolved"],
            "assignment_group": sorted(set(GROUP.values())), "environment": []}


@app.post("/feedback")
def feedback(body: dict, x_analyst_id: str = Header("unknown")):
    FEEDBACK.append({**body, "by": x_analyst_id, "at": now()})
    if r := _find(body.get("analysis_id")):
        r.setdefault("feedback", []).append(FEEDBACK[-1])
    return {"status": "ok", "received": body, "total_feedback": len(FEEDBACK)}


def _find(aid):
    return next((r for r in AUDIT if r["analysis_id"] == aid), None)


@app.post("/tickets/{tid}/decision")
def decision(tid: str, body: dict, x_analyst_id: str = Header("unknown")):
    at = now()
    if r := _find(body.get("analysis_id")):
        r["decision"] = {"value": body.get("decision"), "by": x_analyst_id, "at": at,
                         "escalate_to": body.get("escalate_to"), "edited_text": body.get("edited_text"),
                         "reason": body.get("reason")}
    return {"status": "ok", "decided_at": at}


@app.post("/tickets/{tid}/resolve")
def resolve(tid: str, body: dict):
    at, minutes = now(), None
    if r := _find(body.get("analysis_id")):
        r["resolved_at"], r["resolution_note"] = at, body.get("resolution_note", "")
        minutes = round((datetime.fromisoformat(at) - datetime.fromisoformat(r["created_at"])).seconds / 60, 1)
    return {"status": "ok", "resolved_at": at, "time_to_resolve_minutes": minutes}


@app.get("/audit")
def audit(x_user_role: str = Header("L1")):
    if x_user_role != "Admin":
        raise HTTPException(403, "Audit log is available to Admin only")
    return {"rows": AUDIT}


@app.get("/audit/export")
def audit_export(format: str = "json", x_user_role: str = Header("L1")):
    if x_user_role != "Admin":
        raise HTTPException(403, "Audit log is available to Admin only")
    return Response(json.dumps(AUDIT, indent=2), media_type="application/json")


@app.get("/metrics/mttr")
def mttr():
    """Measured from this app's own timestamps (created -> resolved). Manual baseline needs the study."""
    done = [r for r in AUDIT if r["resolved_at"]]
    hrs = [(datetime.fromisoformat(r["resolved_at"]) - datetime.fromisoformat(r["created_at"])).total_seconds() / 3600
           for r in done]
    assisted = round(float(np.mean(hrs)), 3) if hrs else 0
    return {"simulated": False, "manual_hours": 0, "assisted_hours": assisted, "reduction_pct": 0, "n_manual": 0,
            "n_assisted": len(hrs), "by_priority": []}


_EVAL = {}


def _target(y, p):
    labels = sorted(set(y))
    cm = confusion_matrix(y, p, labels=labels)
    per = []
    for i, l in enumerate(labels):
        tp, sup, pred = cm[i, i], cm[i].sum(), cm[:, i].sum()
        pr, rc = (tp / pred if pred else 0), (tp / sup if sup else 0)
        per.append({"label": l, "precision": round(pr, 3), "recall": round(rc, 3),
                    "f1": round(2 * pr * rc / (pr + rc) if pr + rc else 0, 3), "support": int(sup)})
    return {"accuracy": round(float(np.trace(cm) / cm.sum()), 3),
            "macro_f1": round(float(np.mean([c["f1"] for c in per])), 3),
            "labels": labels, "confusion": cm.tolist(), "per_class": per}


@app.get("/metrics/eval")
def metrics_eval():
    if not _EVAL:  # real numbers on the untouched test split
        te, Et = pd.read_csv(ROOT / "data" / "test.csv"), np.load(ROOT / "models" / "emb_test.npy")
        t = {k: _target(te[k].values, heads[h].predict(Et)) for k, h in
             [("category", "category"), ("priority", "priority")]}
        c = t["category"]
        _EVAL.update({"classification": {"accuracy": c["accuracy"], "macro_f1": c["macro_f1"], "labels": c["labels"],
                                         "confusion": c["confusion"], "targets": t},
                      "retrieval": {"recall_at_5": None, "mrr": None, "ablation": []},
                      "fallback": {"vague_cases": 0, "flagged_low": 0}})
    return _EVAL
