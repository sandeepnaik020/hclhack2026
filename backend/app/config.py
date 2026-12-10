"""All settings in one place. Values come from backend/.env (see .env.example)."""
import json
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def _path(name: str, default: str) -> Path:
    p = Path(os.getenv(name, default))
    return p if p.is_absolute() else BASE_DIR / p


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


DATA_DIR = BASE_DIR / "data"
ARTIFACTS = _path("ARTIFACTS_DIR", "artifacts")
DB_PATH = _path("DB_PATH", "artifacts/app.db")
TICKETS_CSV = _path("TICKETS_CSV", "data/tickets.csv")
KB_JSON = _path("KB_JSON", "data/kb_articles.json")

# Embedder: "bge" = sentence-transformers model (BAAI/bge-small-en-v1.5 or a fine-tuned folder)
#           "lsa" = TF-IDF + LSA stand-in that needs no download (for offline tests only)
EMBEDDER_BACKEND = os.getenv("EMBEDDER_BACKEND", "bge").strip().lower()
EMBEDDER_MODEL = os.getenv("EMBEDDER_MODEL", "BAAI/bge-small-en-v1.5")
QUERY_INSTRUCTION = _bool("QUERY_INSTRUCTION", False)
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# LLM: none | gemini | ollama. No model name is guessed: set it in .env.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "none").strip().lower()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "")
LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "20"))
LLM_TOTAL_BUDGET_S = float(os.getenv("LLM_TOTAL_BUDGET_S", "30"))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.1"))

CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",") if o.strip()]

# Defaults; offline/tune_thresholds.py overwrites them in artifacts/thresholds.json
DEFAULT_THRESHOLDS = {
    "sim_p05": 0.0,           # top-1 similarity at the 5th percentile (validation) -> S = 0
    "sim_p95": 1.0,           # top-1 similarity at the 95th percentile (validation) -> S = 1
    "min_evidence_sim": 0.0,  # below this top-1 similarity there is no usable evidence (forces Low)
    "duplicate_sim": 0.9,     # similarity needed to call an open ticket a duplicate
    "duplicate_window_hours": 48,
    "step_support_sim": 0.35, # step vs cited text similarity needed for "verified"
    "high_band": 0.75,
    "low_band": 0.5,
    "weak_signal_floor": 0.3, # if any signal is below this, the band cannot be High
    "min_description_chars": 25,
}


def load_thresholds() -> dict:
    t = dict(DEFAULT_THRESHOLDS)
    f = ARTIFACTS / "thresholds.json"
    if f.exists():
        t.update(json.loads(f.read_text()))
    return t
