"""FastAPI app. Run: uvicorn app.main:app --port 8000   (from the backend/ folder)"""
from __future__ import annotations

import csv
import io
import json
import logging
import threading
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

from . import config, db, schemas
from .auth import current_user, require_admin
from .modules import mttr
from .modules.preprocess import mask, search_text
from .pipeline import AppState, analyze, audit_rows

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.core = AppState()
    app.state.lock = threading.Lock()  # SQLite writes one at a time
    log.info("Ready: %s", app.state.core.versions)
    yield
    app.state.core.con.close()


app = FastAPI(title="IT Ticket Assistant API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.CORS_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-Analyst-Id", "X-User-Role"],
)


def core(request: Request) -> AppState:
    return request.app.state.core


def _t(s):
    d = datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    return d if d.tzinfo else d.replace(tzinfo=timezone.utc)


# ------------------------------------------------------------------ health
@app.get("/health")
def health(request: Request):
    c = core(request)
    n_pool = len(c.retriever.pool)
    return {"status": "ok", "versions": c.versions, "pool_tickets": n_pool, "kb_articles": len(c.retriever.kb),
            "llm_provider": c.llm.name}


# ------------------------------------------------------------------ FR-01..05, FR-08
@app.post("/analyze", response_model=schemas.AnalyzeResponse)
def analyze_route(body: schemas.AnalyzeRequest, request: Request, user=Depends(current_user)):
    with request.app.state.lock:
        return analyze(core(request), body.model_dump(), user)


# ------------------------------------------------------------------ FR-07
@app.get("/filters", response_model=schemas.FiltersResponse)
def filters(request: Request, user=Depends(current_user)):
    R = core(request).retriever
    allowed = R.mask_for(user["role"])
    out = {}
    for k in ("application", "category", "status", "assignment_group", "environment"):
        out[k] = sorted({str(r.get(k)) for r, ok in zip(R.pool, allowed) if ok and r.get(k)})
    return out


# ------------------------------------------------------------------ FR-02 + FR-07
@app.get("/search", response_model=schemas.SearchResponse)
def search(request: Request, user=Depends(current_user), q: str = "", application: str = "", category: str = "",
           status: str = "", assignment_group: str = "", environment: str = "", date_from: str = "",
           date_to: str = "", limit: int = Query(200, ge=1, le=500)):
    c = core(request)
    R, role = c.retriever, user["role"]
    allowed = R.mask_for(role, {"application": application, "category": category, "status": status,
                                "assignment_group": assignment_group, "environment": environment})
    if date_from or date_to:
        lo, hi = date_from or "0000", (date_to + "T23:59:59") if date_to else "9999"
        allowed &= np.array([lo <= str(r.get("created_at") or "") <= hi for r in R.pool])
    if q.strip():
        hits = R.search(search_text(q, ""), allowed, k=min(limit, 50))
        idx = [(i, round(R.rescale(sim), 3)) for i, _rrf, sim, _bm in hits]
    else:
        idx = sorted(((int(i), None) for i in np.flatnonzero(allowed)),
                     key=lambda t: str(R.pool[t[0]].get("created_at") or ""), reverse=True)[:limit]
    show = (lambda s: mask(s)) if role == "L1" else (lambda s: s or "")
    results = []
    for i, score in idx:
        r = R.pool[i]
        results.append({"ticket_id": r["ticket_id"], "subject": show(r["subject"]), "body": show(r["body"]),
                        "resolution": show(r["answer"] if r["is_fix"] else ""), "category": r["category"],
                        "subcategory": r["subcategory"], "priority": r["priority"], "application": r["application"],
                        "environment": r["environment"], "assignment_group": r["assignment_group"],
                        "status": r["status"], "created_at": r["created_at"], "score": score})
    return {"results": results, "total": len(results)}


# ------------------------------------------------------------------ FR-06
@app.post("/feedback", response_model=schemas.StatusResponse)
def feedback(body: schemas.FeedbackRequest, request: Request, user=Depends(current_user)):
    c = core(request)
    con = db.thread_con()
    if not con.execute("SELECT 1 FROM analyses WHERE analysis_id=?", (body.analysis_id,)).fetchone():
        raise HTTPException(404, "Unknown analysis_id")
    with request.app.state.lock:
        con.execute("INSERT INTO feedback(analysis_id, item_type, item_id, verdict, comment, reviewer, created_at) "
                      "VALUES (?,?,?,?,?,?,?)", (body.analysis_id, body.item_type, body.item_id, body.verdict,
                                                 body.comment or "", user["id"], db.now_iso()))
        con.commit()
    return {"status": "ok"}


def _analysis(analysis_id: str, ticket_id: str):
    a = db.thread_con().execute("SELECT * FROM analyses WHERE analysis_id=?", (analysis_id,)).fetchone()
    if not a or a["ticket_id"] != ticket_id:
        raise HTTPException(404, "Unknown analysis_id for this ticket")
    return a


# ------------------------------------------------------------------ FR-05 / FR-09 (append-only events)
@app.post("/tickets/{ticket_id}/decision", response_model=schemas.DecisionResponse)
def decision(ticket_id: str, body: schemas.DecisionRequest, request: Request, user=Depends(current_user)):
    _analysis(body.analysis_id, ticket_id)
    con = db.thread_con()
    at = db.now_iso()
    payload = body.model_dump(exclude={"reviewer", "analysis_id"})
    with request.app.state.lock:
        con.execute("INSERT INTO audit_events(analysis_id, ticket_id, event_type, actor, at, payload_json) "
                      "VALUES (?,?,?,?,?,?)", (body.analysis_id, ticket_id, "decision", user["id"], at, db.dumps(payload)))
        con.commit()
    return {"status": "ok", "decided_at": at}


@app.post("/tickets/{ticket_id}/resolve", response_model=schemas.ResolveResponse)
def resolve(ticket_id: str, body: schemas.ResolveRequest, request: Request, user=Depends(current_user)):
    a = _analysis(body.analysis_id, ticket_id)
    con = db.thread_con()
    at = db.now_iso()
    payload = body.model_dump(exclude={"reviewer", "analysis_id"})
    with request.app.state.lock:
        con.execute("INSERT INTO audit_events(analysis_id, ticket_id, event_type, actor, at, payload_json) "
                      "VALUES (?,?,?,?,?,?)", (body.analysis_id, ticket_id, "resolve", user["id"], at, db.dumps(payload)))
        con.commit()
    minutes = round((_t(at) - _t(a["created_at"])).total_seconds() / 60, 1)
    return {"status": "ok", "resolved_at": at, "time_to_resolve_minutes": minutes}


# ------------------------------------------------------------------ FR-08 (Admin only)
@app.get("/audit")
def audit(request: Request, user=Depends(current_user)):
    require_admin(user)
    return {"rows": audit_rows(db.thread_con())}


EXPORT_COLS = ["analysis_id", "ticket_id", "created_at", "analyst_id", "role", "input", "classification", "evidence",
               "recommendation", "confidence", "recommendation_at", "recommendation_shown_at", "decision",
               "decision_history", "resolved_at", "resolution_note", "model_versions", "prompt_hash", "llm_provider"]


@app.get("/audit/export")
def audit_export(request: Request, user=Depends(current_user), format: str = Query("csv", pattern="^(csv|json)$")):
    require_admin(user)
    rows = audit_rows(db.thread_con())
    if format == "json":
        return Response(json.dumps(rows, indent=2, ensure_ascii=False), media_type="application/json",
                        headers={"Content-Disposition": "attachment; filename=audit_log.json"})
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(EXPORT_COLS)
    for r in rows:
        w.writerow([json.dumps(r[k], ensure_ascii=False) if isinstance(r.get(k), (dict, list)) else (r.get(k) or "")
                    for k in EXPORT_COLS])
    return Response(buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=audit_log.csv"})


# ------------------------------------------------------------------ FR-09 + evaluation
@app.get("/metrics/mttr")
def metrics_mttr(request: Request, user=Depends(current_user)):
    return mttr.compute(db.thread_con())


EMPTY_EVAL = {
    "note": "No evaluation yet: run python -m eval.evaluate",
    "classification": {"accuracy": None, "macro_f1": None, "labels": [], "confusion": []},
    "retrieval": {"recall_at_5": None, "mrr": None, "ablation": []},
    "fallback": {"vague_cases": 0, "flagged_low": 0},
}


@app.get("/metrics/eval")
def metrics_eval(user=Depends(current_user)):
    f = config.ARTIFACTS / "eval.json"
    return json.loads(f.read_text()) if f.exists() else EMPTY_EVAL
