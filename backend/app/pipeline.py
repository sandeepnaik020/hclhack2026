"""The /analyze pipeline: preprocess -> classify -> retrieve -> recommend -> validate -> confidence -> audit."""
from __future__ import annotations

import logging
import uuid
from collections import Counter

from . import config, db
from .modules import confidence as conf_mod
from .modules.classifier import Classifier
from .modules.embedder import Embedder
from .modules.preprocess import extract_entities, mask, search_text, sentences
from .modules.recommender import llm_paths, none_paths
from .modules.retriever import Retriever
from .modules.validator import validate
from .llm.providers import NoneClient, make_client

log = logging.getLogger("pipeline")


class AppState:
    """Everything loaded once at startup."""

    def __init__(self):
        self.con = db.connect()
        db.init(self.con)
        self.th = config.load_thresholds()
        self.embedder = Embedder()
        self.classifier = Classifier(embedder=self.embedder)
        self.retriever = Retriever(self.con, self.embedder, self.th)
        self.llm = make_client()
        self.embedder.encode(["warm up"])  # load the model now, not on the first request

    @property
    def versions(self) -> dict:
        return {"embedder": self.embedder.version, "classifier": self.classifier.version,
                "llm": f"{self.llm.name}:{getattr(self.llm, 'model', '')}"}


def _show(text: str, role: str) -> str:
    return mask(text) if role == "L1" else (text or "")


def _excerpt(embedder, query_vec, text: str, n: int = 3, max_chars: int = 400) -> str:
    sents = sentences(text)
    if not sents:
        return (text or "")[:max_chars]
    vecs = embedder.encode(sents)
    order = sorted(sorted(range(len(sents)), key=lambda i: -float(vecs[i] @ query_vec))[:n])
    ex = " ".join(sents[i] for i in order)
    return ex if len(ex) <= max_chars else ex[: max_chars - 1] + "…"


def _new_ticket_id(con) -> str:
    n = con.execute("SELECT COUNT(*) FROM tickets WHERE split='incoming'").fetchone()[0]
    return f"INC9{n + 1:05d}"


def analyze(state: AppState, req: dict, user: dict) -> dict:
    th, R, role = state.th, state.retriever, user["role"]
    created_at = db.now_iso()
    title, desc = req.get("title", "").strip(), req.get("description", "").strip()
    text = search_text(title, desc)
    ents = extract_entities(f"{title} {desc}")
    application = (req.get("application") or "").strip() or ents["application"]

    # FR-01
    cls = state.classifier.predict(text)

    # FR-02 (role restriction applied before ranking)
    allowed = R.mask_for(role)
    qvec = state.embedder.encode([text], is_query=True)[0]
    # Duplicate check first: open tickets created in the last 48 h, very similar, same application
    dup_hits = [h for h in R.search(text, allowed & R.open_recent_mask(), k=3, qvec=qvec)
                if R.is_duplicate(R.pool[h[0]], h[2], application)]
    dup_ids = {h[0] for h in dup_hits}
    hits = dup_hits + [h for h in R.search(text, allowed, k=5 + len(dup_hits), qvec=qvec) if h[0] not in dup_ids]
    hits = hits[:5]
    similar = []
    for i, _rrf, sim, _bm in hits:
        r = R.pool[i]
        similar.append({
            "ticket_id": r["ticket_id"], "subject": _show(r["subject"], role), "category": r["category"],
            "priority": r["priority"], "application": r["application"], "status": r["status"],
            "created_at": r["created_at"], "resolution": _show(r["answer"] if r["is_fix"] else "", role),
            "score": round(R.rescale(sim), 3), "is_duplicate": R.is_duplicate(r, sim, application),
            "_sim": sim, "_category": r["category"], "_group": r["assignment_group"],
        })

    # Evidence: resolved tickets with real fixes + KB articles, above the minimum similarity
    fix_hits = R.search(text, allowed & R.is_fix, k=3, qvec=qvec)
    evidence = []
    for i, _rrf, sim, _bm in fix_hits[:2]:
        if sim < th["min_evidence_sim"]:
            continue
        r = R.pool[i]
        evidence.append({"source_id": r["ticket_id"], "source_type": "ticket", "full_text": r["answer"], "sim": sim,
                         "why": f"Resolved ticket in {r['category']} / {r['subcategory']}"
                                f"{', application ' + r['application'] if r['application'] else ''}; "
                                f"similarity {R.rescale(sim):.2f}"})
    for kb, sim in R.kb_search(qvec, k=1):
        if sim >= th["min_evidence_sim"]:
            evidence.append({"source_id": kb["kb_id"], "source_type": "kb", "full_text": kb["body"], "sim": sim,
                             "why": f"Approved knowledge article: {kb['title']}; similarity {R.rescale(sim):.2f}"})
    for e in evidence:
        e["excerpt"] = _excerpt(state.embedder, qvec, e["full_text"])

    # Hard rules that force Low
    hard_low = []
    if len(desc) < th["min_description_chars"]:
        hard_low.append("Description is too short to match reliably")
    if not evidence:
        hard_low.append("No similar resolved tickets or approved articles found")

    # FR-03 + FR-04
    paths, share, llm_used, ph, llm_note = [], None, False, None, None
    if not hard_low:
        raw = None
        if not isinstance(state.llm, NoneClient):
            raw, insufficient, ph, err = llm_paths(state.llm, title, desc, cls, evidence)
            if raw is not None:
                llm_used = True
                if insufficient:
                    hard_low.append("The LLM judged the evidence insufficient for this ticket")
            else:
                llm_note = f"LLM unavailable ({err}); steps copied from evidence"
        if raw is None:
            raw = none_paths(evidence)
        if not hard_low:
            ev_map = {e["source_id"]: e for e in evidence}
            paths, share, _details = validate(raw, ev_map, state.embedder, th["step_support_sim"])
            if not paths:
                hard_low.append("No usable fix steps in the evidence")

    # FR-05
    top_sim = max((s["_sim"] for s in similar), default=None)
    signals = {
        "C": cls["category"]["confidence"],
        "S": R.rescale(top_sim) if top_sim is not None else 0.0,
        "A": (sum(1 for s in similar if s["_category"] == cls["category"]["label"]) / len(similar)) if similar else 0.0,
        "G": share if llm_used else None,
    }
    confidence = conf_mod.score(signals, th, hard_low)
    if llm_note and confidence["band"] != "low":
        confidence["reason"] += f" ({llm_note})"
    if confidence["band"] == "low":
        paths = []

    groups = Counter(s["_group"] for s in similar if s["_group"])
    suggested_group = groups.most_common(1)[0][0] if groups else "ServiceDesk-L2"
    question = None
    if confidence["band"] == "low":
        missing = []
        if not application:
            missing.append("which application or service is affected")
        if not ents["error_codes"]:
            missing.append("the exact error message or code")
        missing.append("when it started and who is affected")
        question = "Please add " + ", ".join(missing[:2]) + "."

    # What the analyst sees (masked for L1)
    if role == "L1":
        for p in paths:
            for st in p["steps"]:
                st["text"] = mask(st["text"])
    out_evidence = [{"source_id": e["source_id"], "source_type": e["source_type"],
                     "excerpt": _show(e["excerpt"], role), "why": e["why"]} for e in evidence]
    out_similar = [{k: v for k, v in s.items() if not k.startswith("_")} for s in similar]

    con = db.thread_con()
    ticket_id = _new_ticket_id(con)
    analysis_id = f"AN-{uuid.uuid4().hex[:10].upper()}"
    recommendation_at = db.now_iso()
    result = {
        "ticket_id": ticket_id,
        "analysis_id": analysis_id,
        "timestamps": {"created_at": created_at, "recommendation_at": recommendation_at},
        "classification": cls,
        "similar_tickets": out_similar,
        "recommendation": {"paths": paths, "evidence": out_evidence},
        "confidence": confidence,
        "escalation": {"suggested_group": suggested_group, "clarifying_question": question},
    }

    # FR-08: append-only audit record (full, unmasked text is kept for Admin review)
    con.execute(
        "INSERT INTO tickets(ticket_id, subject, body, answer, category, subcategory, priority, type, application, "
        "environment, assignment_group, status, restricted, created_at, split, is_fix, source) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (ticket_id, title, desc, "", cls["category"]["label"], cls["subcategory"]["label"], cls["priority"]["label"],
         cls["type"]["label"], application, req.get("environment") or ents["environment"], suggested_group, "New", 0,
         created_at, "incoming", 0, "analyzed"))
    con.execute(
        "INSERT INTO analyses VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (analysis_id, ticket_id, user["id"], role, created_at, recommendation_at,
         db.dumps({"title": title, "description": desc, "application": req.get("application") or "",
                   "environment": req.get("environment") or ""}),
         db.dumps(cls), db.dumps([{"ticket_id": s["ticket_id"], "score": s["score"], "is_duplicate": s["is_duplicate"]}
                                  for s in out_similar]),
         db.dumps([{"source_id": e["source_id"], "source_type": e["source_type"], "excerpt": e["excerpt"], "why": e["why"]}
                   for e in evidence]),
         db.dumps({"paths": paths} if paths else None), db.dumps(confidence), db.dumps(state.versions), ph,
         state.llm.name if llm_used else "none"))
    con.commit()
    return result


# ---------------------------------------------------------------- audit + MTTR helpers
def audit_rows(con) -> list[dict]:
    events: dict[str, list] = {}
    for e in con.execute("SELECT * FROM audit_events ORDER BY event_id"):
        events.setdefault(e["analysis_id"], []).append(dict(e))
    rows = []
    for a in con.execute("SELECT * FROM analyses ORDER BY created_at DESC, rowid DESC"):
        evs = events.get(a["analysis_id"], [])
        decisions = [e for e in evs if e["event_type"] == "decision"]
        resolves = [e for e in evs if e["event_type"] == "resolve"]
        shown = next((db.loads(e["payload_json"]).get("recommendation_shown_at") for e in evs
                      if db.loads(e["payload_json"]).get("recommendation_shown_at")), None)
        d = decisions[-1] if decisions else None
        dp = db.loads(d["payload_json"]) if d else {}
        r = resolves[0] if resolves else None
        cls = db.loads(a["classification_json"]) or {}
        rows.append({
            "analysis_id": a["analysis_id"], "ticket_id": a["ticket_id"], "created_at": a["created_at"],
            "analyst_id": a["analyst_id"], "role": a["role"],
            "input": db.loads(a["input_json"]),
            "classification": {k: {"label": v.get("label"), "confidence": v.get("confidence")} for k, v in cls.items()},
            "evidence": db.loads(a["evidence_json"]) or [],
            "recommendation": db.loads(a["recommendation_json"]),
            "confidence": {k: (db.loads(a["confidence_json"]) or {}).get(k) for k in ("score", "band")},
            "recommendation_at": a["recommendation_at"],
            "recommendation_shown_at": shown,
            "decision": ({"value": dp.get("decision"), "by": d["actor"], "at": d["at"],
                          "escalate_to": dp.get("escalate_to"), "edited_text": dp.get("edited_text"),
                          "reason": dp.get("reason")} if d else None),
            "decision_history": [{"value": db.loads(e["payload_json"]).get("decision"), "by": e["actor"], "at": e["at"]}
                                 for e in decisions],
            "resolved_at": r["at"] if r else None,
            "resolution_note": db.loads(r["payload_json"]).get("resolution_note") if r else None,
            "model_versions": db.loads(a["model_versions_json"]), "prompt_hash": a["prompt_hash"],
            "llm_provider": a["llm_provider"],
        })
    return rows
