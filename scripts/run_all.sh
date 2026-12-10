#!/usr/bin/env bash
# One command from a fresh clone: set up, build (first run only) and start the whole pipeline
# on the hackathon data (data/tickets_clean.csv).
#
#   ./scripts/run_all.sh                     # backend :8000, frontend :5173, LLM qwen2.5:3b via Ollama
#   BACKEND_PORT=8002 FRONTEND_PORT=5174 ./scripts/run_all.sh
#   LLM_PROVIDER=none ./scripts/run_all.sh   # no LLM: fix steps are copied from cited past tickets
#   REBUILD=1 ./scripts/run_all.sh           # rebuild data, index and classifier
#
# Needs: Python 3.10+, Node 18+, and (optional) Ollama. macOS / Linux (Windows: use Git Bash or WSL).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BACKEND_PORT="${BACKEND_PORT:-8000}"
FRONTEND_PORT="${FRONTEND_PORT:-5173}"
OLLAMA_MODEL="${OLLAMA_MODEL:-qwen2.5:3b}"   # no "thinking" mode, so it answers within the backend's timeout
cd "$ROOT"

# 1. Python environment
PY="${PYTHON:-$(command -v python3.11 || command -v python3.12 || command -v python3)}"
[ -x .venv/bin/python ] || "$PY" -m venv .venv
.venv/bin/python -c 'import sys; assert sys.version_info >= (3, 10), "Python 3.10+ needed"'
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -r backend/requirements.txt

# 2. Data
[ -f data/tickets_clean.csv ] || { echo "ERROR: data/tickets_clean.csv is missing"; exit 1; }

# 3. Settings for the hackathon run (env vars override backend/.env; demo artifacts stay untouched)
export ARTIFACTS_DIR=artifacts_hackathon DB_PATH=artifacts_hackathon/app.db
export TICKETS_CSV=artifacts_hackathon/tickets.csv KB_JSON=artifacts_hackathon/kb_articles.json
export EMBEDDER_BACKEND=bge EMBEDDER_MODEL=BAAI/bge-small-en-v1.5
export LLM_TIMEOUT_S="${LLM_TIMEOUT_S:-60}" LLM_TOTAL_BUDGET_S="${LLM_TOTAL_BUDGET_S:-90}"
export CORS_ORIGINS="http://localhost:${FRONTEND_PORT}"

# 4. LLM (optional): local Ollama model, otherwise extractive fallback
if [ "${LLM_PROVIDER:-ollama}" = "ollama" ] && command -v ollama >/dev/null 2>&1; then
  curl -s localhost:11434/api/tags >/dev/null 2>&1 || { (ollama serve >/dev/null 2>&1 &); sleep 3; }
  ollama list | grep -q "^${OLLAMA_MODEL}" || ollama pull "$OLLAMA_MODEL"
  export LLM_PROVIDER=ollama OLLAMA_MODEL
else
  [ "${LLM_PROVIDER:-ollama}" = "ollama" ] && echo "Ollama not found: running without an LLM (LLM_PROVIDER=none)"
  export LLM_PROVIDER=none
fi

# 5. Build data, search index, classifier, thresholds and evaluation (first run, ~10-15 min)
cd backend
if [ "${REBUILD:-0}" = "1" ] || [ ! -f artifacts_hackathon/app.db ]; then
  ../.venv/bin/python -m offline.bootstrap --source hackathon
fi

# 6. Backend
../.venv/bin/uvicorn app.main:app --port "$BACKEND_PORT" &
BACKEND_PID=$!
trap 'kill $BACKEND_PID 2>/dev/null' EXIT
echo "Waiting for the backend on :$BACKEND_PORT ..."
for _ in $(seq 1 90); do curl -s -o /dev/null "localhost:$BACKEND_PORT/docs" && break; sleep 2; done

# 7. Frontend (real backend, no mock data)
cd ../frontend
[ -d node_modules ] || npm install
export VITE_USE_MOCK=false VITE_BACKEND_URL="http://localhost:${BACKEND_PORT}"
echo "Open http://localhost:${FRONTEND_PORT}"
npx vite --port "$FRONTEND_PORT" --strictPort
