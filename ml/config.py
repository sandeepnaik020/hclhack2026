"""Central paths and settings for the ML pipeline (CLAUDE.md rule 7)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
REPORTS = ROOT / "reports"

RAW_CSV = DATA / "tickets_clean.csv"
TRAIN_POOL_CSV = DATA / "train_pool.csv"   # 85% minus validation
VAL_CSV = DATA / "val.csv"
TEST_CSV = DATA / "test.csv"               # never used for any decision
SCORED_CSV = DATA / "train_pool_scored.csv"
SET_A_CSV = DATA / "set_A_all.csv"
SET_B_CSV = DATA / "set_B_positive.csv"
SET_C_CSV = DATA / "set_C_clean.csv"

SEED = 42
TEST_SIZE = 0.15
VAL_SIZE = 0.10          # share of TRAIN_POOL held out as validation
MIN_WORDS = 3
MAIN_LABEL = "category"
N_FOLDS = 5
SET_C_PERCENTILE = 5     # Set C drops shap_true below this percentile
N_BOOTSTRAP = 1000

# Model A (TF-IDF + Logistic Regression)
TFIDF_PARAMS = dict(ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)
LR_PARAMS = dict(max_iter=2000, class_weight="balanced")

# Paraphrase families: tickets linked by TF-IDF cosine >= this (connected components)
# go to the same split, so reworded copies never cross train/val/test.
FAMILY_COSINE = 0.5
