# ResolveIQ: AI assistant for IT support tickets

Built by our team for the **HCL Hackathon 2026**.

ResolveIQ reads a new IT support ticket, assigns its category, subcategory and priority, finds the most similar
past tickets, and drafts fix steps in which **every step cites the past ticket it came from**. Each answer gets
a confidence band, so the app can show it, ask an agent to verify it, or send the ticket to a person.

## Results (held-out test split, `backend/artifacts_hackathon/eval.json`)

| What | Result |
|---|---|
| Category: accuracy / macro F1 | 0.897 / 0.874 |
| Subcategory: accuracy / macro F1 | 0.819 / 0.746 |
| Category accuracy, high-confidence band | 0.963 (82 of 120 pipeline runs) |
| Category accuracy, low-confidence band | 0.143, so these tickets go to a person |
| Fix steps with a valid, checked citation | 337 of 337 (100%) |
| Retrieval Recall@5 / MRR | 0.554 / 0.415 |

Priority is the weakest target (accuracy 0.458): the text of a ticket says little about its real urgency.

**Label-noise experiment.** We used SHAP to find and remove mislabeled training tickets. With 40% of labels
flipped on purpose, it found the wrong labels with 86% precision and raised macro F1 from 0.719 to 0.757
(McNemar p = 0.0001). At 10–30% noise the gain was not statistically significant. Full method and results:
[`reports/noise_experiment.md`](reports/noise_experiment.md).

## Tech stack

Python, FastAPI, scikit-learn, sentence-transformers (BAAI/bge-small-en-v1.5), BM25, SHAP, Ollama (Qwen 2.5),
JavaScript (React and Vite).

## Data

English IT-queue rows of the public *customer-support-tickets* dataset by Tobi-Bueck (Kaggle /
Hugging Face), licensed **CC BY-NC 4.0**. The source describes it as synthetic. See
[`backend/data/DATA_CARD.md`](backend/data/DATA_CARD.md).

## Team

| GitHub | Role |
|---|---|
| [sandeepnaik020](https://github.com/sandeepnaik020) | Team lead |
| [arjun-a-k](https://github.com/arjun-a-k) | Team member |
| [Bendi2402](https://github.com/Bendi2402) | Team member |
| [srikanth2245](https://github.com/srikanth2245) | Team member |
| [shahulhameed2002](https://github.com/shahulhameed2002) | Team member |


## Contributions

| GitHub | Contribution |
|---|---|
| [shahulhameed2002](https://github.com/shahulhameed2002) | **Frontend (React + Vite)**<br>• **Ticket analysis screen:** category, priority and confidence, similar past tickets, and fix steps linked to their source, so analysts can check before acting.<br>• **Low-confidence handling:** escalates or asks a clarifying question instead of guessing.<br>• **Search history:** find past fixes with filters.<br>• **Dashboard and audit log:** accuracy, resolution time (MTTR) and a record of every decision.<br><br>**Backend (Python + FastAPI)**<br>• **API:** connects the screens to the AI pipeline with validated requests.<br>• **Hybrid search (BM25 + dense, RRF):** matches exact words like error codes and similar meaning, then merges both; also flags duplicates.<br>• **Citation checker:** removes any fix step not found in its cited ticket.<br>• **Confidence scoring:** decides to show, verify or escalate.<br>• **Database and audit log:** stores every analysis and decision for review.<br>• **Automated tests:** catch breaking changes early. |
| [arjun-a-k](https://github.com/arjun-a-k) | — |
| [Bendi2402](https://github.com/Bendi2402) | — |
| [srikanth2245](https://github.com/srikanth2245) | — |
| [sandeepnaik020](https://github.com/sandeepnaik020) | — |
```
hclhack2026/
├── frontend/      # UI / client app
├── backend/       # API, services, data/ML code
├── docs/          # problem statement, architecture, presentation material
├── scripts/       # setup, seed and helper scripts
└── .github/       # PR and issue templates
```

## Getting started

```bash
git clone https://github.com/sandeepnaik020/hclhack2026.git
cd hclhack2026
```

Then follow `frontend/README.md` and `backend/README.md`, or use the one-command script below.

## How we work

See [CONTRIBUTING.md](CONTRIBUTING.md). Short version: branch off `main`, open a PR, get one review, merge.

## Run the whole pipeline (one command)

```bash
git clone https://github.com/sandeepnaik020/hclhack2026.git && cd hclhack2026
./scripts/run_all.sh          # first run builds everything (~15 min), then opens on http://localhost:5173
```

Needs Python 3.10+, Node 18+ and (optional) [Ollama](https://ollama.com) for the LLM (`qwen2.5:3b` is pulled
automatically). Without Ollama it still runs: fix steps are then copied from cited past tickets.
Ports: `BACKEND_PORT=8002 FRONTEND_PORT=5174 ./scripts/run_all.sh`. Rebuild: `REBUILD=1 ./scripts/run_all.sh`.

**Pipeline:** `data/tickets_clean.csv` → IT taxonomy labels from tags (`backend/offline/it_taxonomy.py`, never a
model input) → family-aware 70/15/15 split (reworded copies never cross splits) → bge-small search index
(BM25 + dense, RRF) → bge-small + calibrated logistic regression classifiers → confidence thresholds tuned on
validation → evaluation on test (`backend/artifacts_hackathon/eval.json`, `worked_examples.md`).
At runtime: classify → retrieve → LLM writes cited steps → every step checked against its source → confidence
band → show / verify / escalate → audit log.
