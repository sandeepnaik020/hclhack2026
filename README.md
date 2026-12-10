# hclhack2026

Our team's project for the **HCL Hackathon 2026**.

> 📝 Problem statement and solution summary go here once we have them.

## Team

| Name | Role | GitHub |
|------|------|--------|
| Sandeep Naik | Team lead | [sandeepnaik020](https://github.com/sandeepnaik020) |
|  |  | [arjun-a-k](https://github.com/arjun-a-k) |
|  |  | [Bendi2402](https://github.com/Bendi2402) |
|  |  | [srikanth2245](https://github.com/srikanth2245) |
|  |  | [shahulhameed2002](https://github.com/shahulhameed2002) |

## Repository layout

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

Then follow the setup steps in `frontend/README.md` and `backend/README.md` (to be filled in once the stack is chosen).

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
