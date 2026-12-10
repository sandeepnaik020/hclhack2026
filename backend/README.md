# IT Ticket Assistant: Backend (FastAPI)

The backend for the HCLTech hackathon use case *Intelligent IT Ticket Analysis and Resolution Assistant*.
It returns exactly the JSON the React frontend expects (`frontend/README.md`, "API contract"), so the frontend
works by setting `VITE_USE_MOCK=false`.

**In one line:** a ticket comes in → it is cleaned and personal data is hidden → a text classifier predicts
category, subcategory, priority and type → hybrid search (keywords + meaning) finds similar past tickets and
open duplicates → fix steps are built only from resolved tickets and approved articles, each step citing its
source → every step is checked against its source → one confidence score decides: show the fix, ask to verify,
or send to a human → everything is written to an append-only audit log.

## Quick start (demo data, no downloads)

Windows: use `python` instead of `python3` and `copy` instead of `cp`.

```bash
cd backend
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# for a no-download demo, set EMBEDDER_BACKEND=lsa in .env
python3 -m offline.bootstrap --source demo               # data -> index -> classifier -> thresholds -> evaluation
uvicorn app.main:app --port 8000
```

Then in `frontend/.env` set `VITE_USE_MOCK=false` and run `npm run dev`. Open http://localhost:5173.
API docs: http://localhost:8000/docs.

The demo data is **synthetic** (generated from templates, `source = synthetic-demo`), so its scores are
unrealistically high. Never report them.

## Real data (Tobi-Bueck customer-support tickets)

1. Download the CSV (Kaggle: *multilingual-customer-support-tickets*), or use your own filtered CSV with
   the same columns (`subject, body, answer, type, queue, priority, language, tag_1..tag_8`).
2. Write 15-30 approved knowledge articles as `data/kb_articles.json`:
   `[{"kb_id": "KB001", "title": "...", "category": "...", "body": "..."}]`, and label them synthetic if an LLM wrote them.
3. In `.env`: `EMBEDDER_BACKEND=bge`, `EMBEDDER_MODEL=BAAI/bge-small-en-v1.5` (downloaded from Hugging Face on first use).
4. Build everything:
   ```bash
   python3 -m offline.bootstrap --source tobi --input path/to/tickets.csv --kb data/kb_articles.json
   ```
   This keeps English rows of the IT queues, removes empty and duplicate tickets, keeps the natural class mix,
   splits 70 / 15 / 15, trains, tunes thresholds and evaluates. Spot-check 20 rows of `is_fix` by eye.
5. Human ground truth (the brief asks how labels were made):
   ```bash
   python3 -m eval.make_templates
   ```
   Fill `data/gold_set_template.csv` (80 tickets + 10 vague ones) and save it as `data/gold_set.csv`.
   Fill `eval/retrieval_judgments_template.csv` (30 queries × top 5) and save it as
   `eval/retrieval_judgments.csv`. Then run `python3 -m eval.evaluate` again; both appear in `artifacts/eval.json`.
6. MTTR trial: fill `data/mttr_trial_template.csv` (see the trial design in `eval/mttr_trial.py`), save it as
   `data/mttr_trial.csv`, and run `python3 -m eval.mttr_trial`. Until then the dashboard shows the simulated
   baseline and logged times separately, with **no** reduction %.

## LLM for fix steps (optional)

`.env`: `LLM_PROVIDER=gemini`, `GEMINI_API_KEY=...`, `GEMINI_MODEL=<exact model ID from Google AI Studio>`,
or `LLM_PROVIDER=ollama`, `OLLAMA_MODEL=<tag from ollama list>`. No model name is guessed in the code.
With `LLM_PROVIDER=none` (default), steps are the action sentences copied from the best resolved tickets. That
works only because data prep keeps real-fix answers as evidence, and it reads less smoothly than the LLM.
If the LLM fails or times out (20 s per call, 30 s total), the app falls back to `none` for that ticket and says so.

## Build order (graded features first)

1. Data prep, with the English filter, dedup, real-fix filter and a hand-labelled gold set.
2. Baseline hybrid search with the original bge-small.
3. Classifier on text only.
4. FastAPI core.
5. Feedback, decision, resolve, audit, MTTR and role rules.
6. LLM layer and the citation check.
7. Evaluation.
8. Fine-tuning (`offline/finetune_embeddings.py`), **only** if time remains and the original model measures
   poorly. Afterwards re-run build_index, tune_thresholds and evaluate, and keep it only if retrieval improves
   and `traceability.verified` does not drop.

All of steps 1-7 are implemented here. Step 8 is optional and was not run (see "Testing").

## How the design review was addressed

| Review point | What the code does |
| --- | --- |
| Graded features came after fine-tuning | Build order above: feedback, audit, MTTR and roles are core; fine-tuning is last and optional |
| 2k sample vs full English set; double balancing | Full English IT set, natural class mix, `class_weight="balanced"` only; test split not rebalanced |
| Circular labels from our own keyword rules | Labels come from the dataset (`queue`, `tag_1`, `priority`, `type`); plus a hand-labelled gold set |
| Synthetic `application` could poison the classifier | Classifier uses **text only**; `application` (detected from text) is used for filters and duplicates only |
| Fine-tuning tested on its own paraphrase style | Fine-tuning pairs are real text only (ticket → its own fix). Retrieval relevance = same subcategory AND similar answer, plus human judgments |
| Hard negatives that are really duplicates | Negatives from the same subcategory are skipped |
| Citation check graded by the same embedder | Two checks: exact facts (codes, versions, numbers, paths, commands, `set X to Y`) must appear in the cited text, AND meaning similarity |
| Confidence breaks without an LLM | G is left out and weights are renormalised; a weak-signal gate stops High when any signal is below 0.3; S and A are defined in `confidence.py` |
| Weak `none` fallback | Only real-fix answers are evidence; action sentences only; identical options merged; no claim that it equals the LLM path |
| Restricted tickets with FAISS | Exact masked matrix search: role filters apply **before** ranking, always k results if they exist |
| Role header spoofable | Role is looked up from the `users` table by `X-Analyst-Id`; `X-User-Role` is ignored |
| Audit log not append-only | Decisions and resolutions are new events; database triggers block UPDATE and DELETE; decision history is exported |
| Missing duplicate detection | Separate search over open tickets from the last 48 h, same application, similarity ≥ tuned threshold; open duplicates are injected and labelled synthetic |
| Regex-only masking, prompt injection | Masks emails, phones, IPs, hostnames, UNC paths, usernames and names after greetings/sign-offs; ticket and evidence are wrapped in tags and the model is told to ignore instructions inside them |
| Validation reused for everything | Thresholds use unlabelled percentiles only; no weight fitting on validation; calibration uses cross-validation inside train; test used once |
| Blocking LLM calls | Sync routes run in a thread pool; per-call timeout + total budget; the UI shows a loading state |
| Weak MTTR trial | Real assisted times and the simulated baseline are never combined; reduction % only from a counterbalanced trial |
| Calibration with tiny classes | Subcategories with fewer than 30 training tickets are merged into "Other" |

## API

All routes except `/health` need the header `X-Analyst-Id` (analyst01 = L1, analyst02 = L2, admin01 = Admin).

| Route | Purpose |
| --- | --- |
| `GET /health` | status, model versions, pool size |
| `POST /analyze` | full pipeline (FR-01 to FR-05, FR-08) |
| `GET /search`, `GET /filters` | history search with filters (FR-02, FR-07) |
| `POST /feedback` | Useful / Incorrect / Unresolved (FR-06) |
| `POST /tickets/{id}/decision`, `POST /tickets/{id}/resolve` | append-only events with timestamps (FR-05, FR-09) |
| `GET /audit`, `GET /audit/export?format=csv\|json` | Admin only, else 403 (FR-08) |
| `GET /metrics/mttr`, `GET /metrics/eval` | dashboard numbers (FR-09, evaluation report) |

Role rules: L1 never sees restricted tickets (excluded before ranking) and gets emails, phones, IPs, hosts and
names masked; L2 and Admin see full text; only Admin sees the audit log and exports. The audit keeps full text
for Admin review.

## Folder structure

```
backend/
├── app/            main.py (routes), pipeline.py (/analyze), schemas.py (contract), auth.py, db.py, config.py, probes.py
│   ├── modules/    preprocess, embedder, classifier, retriever, recommender, validator, confidence, mttr
│   └── llm/        base.py (schema), prompt.py, providers.py (none / gemini / ollama)
├── offline/        bootstrap, prepare_data, demo_data, build_index, train_classifier, tune_thresholds, finetune_embeddings
├── eval/           evaluate.py, make_templates.py, mttr_trial.py
├── data/           tickets.csv, kb_articles.json, DATA_CARD.md, templates
├── artifacts/      app.db, vectors, classifier, thresholds.json, eval.json (generated)
└── tests/          test_api.py, test_llm_path.py
```

## Testing

```bash
pip install -r requirements-dev.txt
python3 -m offline.bootstrap --source demo   # needs built artifacts first
python3 -m pytest -q
```

**Tested so far:** with the LSA stand-in embedder and the synthetic demo data, 18 API tests pass
(contract, roles, masking, append-only audit, parallel requests, the LLM path with a fake model, invented-fact
detection). A 33-point browser test of the real frontend against this backend also passes (L1, L2, Admin),
with no console or server errors.

**Not tested here:** the real bge-small model, Gemini or Ollama calls, the real Tobi-Bueck data, and the
fine-tuning run. The build environment could not download models or datasets. The Gemini settings and the
sentence-transformers names were checked against the current packages (google-genai, sentence-transformers
6.3.0). Run the steps above on your machine, then check `/health`, `artifacts/eval.json` and the frontend.

## Known limitations

- Login is simulated: the analyst ID header stands in for real authentication.
- Masking is rule-based, so unusual names or identifiers can slip through. Review samples before sending text to a cloud LLM.
- L1 search runs over full text and returns masked text, so a search can still confirm that a hidden word exists.
- `application`, `environment`, `assignment_group`, timestamps, restricted flags and open duplicates are synthetic (see `data/DATA_CARD.md`).
- The LSA stand-in is much weaker than bge-small at matching different wordings. Use it only to run the app offline.
