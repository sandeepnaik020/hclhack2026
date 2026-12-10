# IT Ticket Assistant: Frontend (React + Vite)

The user interface for the HCLTech hackathon use case *Intelligent IT Ticket Analysis and Resolution Assistant*.
It has three screens and talks to the FastAPI backend over a JSON API.

A built-in **mock mode** (on by default) uses fake data, so you can build and demo the UI before the backend is ready.
A yellow **Mock data** badge in the header shows when this is on. The mock follows the same role rules the backend must follow.

## Run it

```bash
npm install
cp .env.example .env      # VITE_USE_MOCK=true uses fake data
npm run dev               # open http://localhost:5173
```

To use the real backend:

1. Start FastAPI on `http://localhost:8000`.
2. In `.env` set `VITE_USE_MOCK=false` (and `VITE_BACKEND_URL` if the backend runs somewhere else).
3. Restart `npm run dev`. Calls to `/api/...` are forwarded to the backend (see `vite.config.js`), so there are no CORS problems in development.

Production build: `npm run build` (output in `dist/`). If you serve `dist/` from another server, forward `/api/*` to the backend
there too, or enable CORS in FastAPI (allow the `X-Analyst-Id` and `X-User-Role` headers).

## Screens and requirements

| Screen | What it does | Requirements |
| --- | --- | --- |
| Analyze ticket | Form + 4 sample tickets; category, subcategory, priority, type with confidence; confidence banner with reason and signals; for low confidence: "Escalate to L2 / human review" button and a clarification box that re-analyzes with added details; fix options, each with its evidence (source ID, excerpt, why); similar tickets tagged **Duplicate** or **Similar** with a similarity score; Useful / Incorrect / Unresolved on every match and every fix option; Accept / Edit / Reject / Escalate; Mark resolved; ticket timeline (created, recommendation shown, decision, resolved, time to resolve) | FR-01 to FR-06, FR-09 |
| Search history | Text search + filters (application, category, status, assignment group, environment, date range); results table; click a row for full detail and resolution notes | FR-02, FR-07 |
| Dashboard | MTTR manual vs assisted (+ by priority); classification quality for **category, subcategory and priority** (macro-F1, accuracy, confusion matrix, per-class precision/recall/F1); retrieval comparison; audit log with full records and CSV/JSON export (**Admin only**) | FR-08, FR-09, evaluation report |

## Users and roles

The header has a fixed "Signed in as" list (the analyst ID cannot be typed, so the audit trail can be trusted):

| User | Role | Restricted tickets | Ticket text | Audit log | Exports |
| --- | --- | --- | --- | --- | --- |
| analyst01 | L1 | hidden | masked: emails → `[EMAIL]`, phones → `[PHONE]`, IPs → `[IP]` | no | no |
| analyst02 | L2 | visible | full text | no | no |
| admin01 | Admin | visible | full text | yes | yes |

Every API call sends the headers `X-Analyst-Id` and `X-User-Role`.
**The backend must enforce these rules** (filter restricted tickets, mask text for L1, return 403 on `/audit` and
`/audit/export` for non-Admin). The UI only hides things; that is not security on its own.
Switching user clears what was on screen, so data seen by one role is not left visible to another.

## Folder structure

```
src/
├── main.jsx, App.jsx          # entry, header (signed-in user), tab navigation
├── styles.css                 # all styles (no CSS framework)
├── api/
│   ├── client.js              # every backend call in one place, adds role headers
│   └── mock.js                # fake backend for mock mode (follows the role rules)
├── utils/
│   ├── format.js              # %, hours, dates
│   └── mask.js                # maskSensitive(): emails, phones, IPs
├── components/
│   ├── Common.jsx             # Card, ConfidenceBar, Spinner, ErrorBox
│   ├── TicketForm.jsx         # new ticket + samples
│   ├── ClassificationCard.jsx # FR-01
│   ├── ConfidenceBanner.jsx   # FR-05 (escalate + clarification)
│   ├── Recommendation.jsx     # FR-03, FR-04 (evidence per option)
│   ├── EvidenceModal.jsx      # FR-04
│   ├── SimilarTickets.jsx     # FR-02 (Duplicate / Similar)
│   ├── FeedbackButtons.jsx    # FR-06
│   ├── DecisionBar.jsx        # FR-05, FR-09
│   └── TicketTimeline.jsx     # FR-09
└── pages/
    ├── AnalyzePage.jsx
    ├── SearchPage.jsx
    └── DashboardPage.jsx
```

## API contract the backend must follow

All paths below are the backend paths (the frontend calls them as `/api/<path>`).
All requests carry headers `X-Analyst-Id: <id>` and `X-User-Role: L1 | L2 | Admin`.
Fields marked *(new)* were added in the review update; the frontend still works if they are missing.

### `POST /analyze`

Request:

```json
{ "title": "VPN keeps disconnecting", "description": "GlobalProtect drops every 10 minutes. Error 809.",
  "application": "VPN", "environment": "prod", "user_role": "L1", "analyst_id": "analyst01" }
```

Response:

```json
{
  "ticket_id": "INC102001",
  "analysis_id": "AN-000123",
  "timestamps": { "created_at": "2026-12-10T08:00:00Z", "recommendation_at": "2026-12-10T08:00:01Z" },
  "classification": {
    "category":    { "label": "Network", "confidence": 0.86, "top_words": ["vpn", "809"] },
    "subcategory": { "label": "VPN", "confidence": 0.78 },
    "priority":    { "label": "Medium", "confidence": 0.61, "rule_fired": null },
    "type":        { "label": "Incident", "confidence": 0.83 }
  },
  "similar_tickets": [
    { "ticket_id": "INC100245", "subject": "VPN drops every few minutes", "category": "Network",
      "priority": "Medium", "application": "VPN", "status": "Resolved", "created_at": "2026-10-02T09:14:00",
      "resolution": "Updated VPN client...", "score": 0.82, "is_duplicate": false }
  ],
  "recommendation": {
    "paths": [
      { "path_id": "path-1", "title": "Update VPN client and reset adapter",
        "steps": [ { "text": "Update the VPN client", "citations": ["INC100245"], "verified": true } ] }
    ],
    "evidence": [
      { "source_id": "INC100245", "source_type": "ticket", "excerpt": "...updated the client...",
        "why": "Same symptom and error code on the same application" }
    ]
  },
  "confidence": { "score": 0.74, "band": "medium", "signals": { "C": 0.86, "S": 0.82, "A": 0.6, "G": 1.0 },
                  "reason": "Only 3 of 5 similar tickets agree" },
  "escalation": { "suggested_group": "Network-L2", "clarifying_question": null }
}
```

- `timestamps` *(new)*.
- `band` must be `high`, `medium` or `low`. For `low`, send empty `paths` and fill `clarifying_question` and/or `suggested_group`.
- Every source cited in a step must appear in `evidence` with `excerpt` and `why` (shown under each fix option).
- `is_duplicate: true` shows the **Duplicate** tag, otherwise **Similar**.
- For role L1: restricted tickets excluded, and `subject`, `resolution`, `excerpt` masked.

### Other endpoints

| Endpoint | Request | Response |
| --- | --- | --- |
| `GET /filters` | none | `{ "application": [], "category": [], "status": [], "assignment_group": [], "environment": [] }` |
| `GET /search` | query: `q, application, category, status, assignment_group, environment, date_from, date_to` | `{ "results": [ { ticket_id, subject, body, resolution, category, subcategory, priority, application, environment, assignment_group, status, created_at } ], "total": 12 }` (L1: restricted excluded, text masked) |
| `POST /feedback` | `{ analysis_id, item_type: "match"\|"fix", item_id, verdict: "useful"\|"incorrect"\|"unresolved", comment, reviewer }` | `{ "status": "ok" }` |
| `POST /tickets/{id}/decision` | `{ analysis_id, decision: "accepted"\|"edited"\|"rejected"\|"escalated", reviewer, recommendation_shown_at (new), edited_text?, escalate_to?, reason? }` | `{ "status": "ok", "decided_at": "..." }` (decided_at new) |
| `POST /tickets/{id}/resolve` | `{ analysis_id, resolution_note, reviewer, recommendation_shown_at (new) }` | `{ "status": "ok", "resolved_at": "...", "time_to_resolve_minutes": 12.5 }` (new fields) |
| `GET /audit` | none; **Admin only, else 403** | `{ "rows": [ audit row ] }` (see below) |
| `GET /audit/export?format=csv\|json` | **Admin only, else 403** | file download of the same rows (CSV: nested objects as JSON strings) |
| `GET /metrics/mttr` | none | `{ manual_hours, assisted_hours, reduction_pct, n_manual, n_assisted, simulated, by_priority: [ { priority, manual_hours, assisted_hours } ] }` |
| `GET /metrics/eval` | none | see below |

### Audit row *(new, complete record for FR-08)*

```json
{
  "analysis_id": "AN-000123", "ticket_id": "INC102001", "created_at": "...",
  "analyst_id": "analyst01", "role": "L1",
  "input": { "title": "...", "description": "...", "application": "VPN", "environment": "prod" },
  "classification": { "category": { "label": "Network", "confidence": 0.86 }, "subcategory": { ... },
                      "priority": { ... }, "type": { ... } },
  "evidence": [ { "source_id": "INC100245", "source_type": "ticket", "excerpt": "...", "why": "..." } ],
  "recommendation": { "paths": [ { "title": "...", "steps": [ { "text": "...", "citations": ["INC100245"] } ] } ] },
  "confidence": { "score": 0.81, "band": "high" },
  "recommendation_at": "...", "recommendation_shown_at": "...",
  "decision": { "value": "accepted", "by": "analyst01", "at": "...", "escalate_to": null, "edited_text": null, "reason": null },
  "resolved_at": "...", "resolution_note": "..."
}
```

`recommendation` is `null` for low confidence; `decision`, `resolved_at` and `resolution_note` are `null` until they happen.

### `GET /metrics/eval`

```json
{
  "classification": {
    "accuracy": 0.74, "macro_f1": 0.69, "labels": ["..."], "confusion": [[...]],
    "targets": {
      "category":    { "accuracy": 0.74, "macro_f1": 0.69, "labels": [], "confusion": [[...]],
                       "per_class": [ { "label": "Network", "precision": 0.8, "recall": 0.83, "f1": 0.81, "support": 75 } ] },
      "subcategory": { "...same shape..." },
      "priority":    { "...same shape..." }
    }
  },
  "retrieval": { "recall_at_5": 0.81, "mrr": 0.63, "ablation": [ { "method": "BM25 only", "recall_at_5": 0.64, "mrr": 0.47 } ] },
  "fallback": { "vague_cases": 10, "flagged_low": 9 }
}
```

`targets` is *new*. The top-level `accuracy`, `macro_f1`, `labels`, `confusion` (category) are kept for older backends.

## Before the demo

Run the four sample tickets (and the clarification flow on "Vague: not working") so the audit log, timeline and
MTTR records are not empty. All numbers in `src/api/mock.js` are made up for the UI; replace them with real
backend results before reporting.
