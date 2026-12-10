"""Run the whole offline build in order.

    python -m offline.bootstrap --source demo                       # synthetic demo data, no download
    python -m offline.bootstrap --source tobi --input tickets.csv   # real data
    python -m offline.bootstrap --source hackathon                  # hackathon data/tickets_clean.csv
"""
from __future__ import annotations

import argparse
import subprocess
import sys


def run(*args):
    print("\n$ python -m", " ".join(args), flush=True)
    subprocess.run([sys.executable, "-m", *args], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["tobi", "demo", "hackathon"], required=True)
    ap.add_argument("--input")
    ap.add_argument("--kb")
    ap.add_argument("--min-class-count", type=int, default=None)
    ap.add_argument("--skip-eval", action="store_true")
    a = ap.parse_args()
    prep = ["offline.prepare_data", "--source", a.source] + (["--input", a.input] if a.input else []) + (["--kb", a.kb] if a.kb else [])
    run(*prep)
    run("offline.build_index")
    mcc = a.min_class_count if a.min_class_count is not None else (8 if a.source == "demo" else 30)
    run("offline.train_classifier", "--min-class-count", str(mcc),
        "--features", "bge" if a.source == "hackathon" else "tfidf")
    run("offline.tune_thresholds")
    if not a.skip_eval:
        run("eval.evaluate", *(["--max-retrieval", "600"] if a.source == "hackathon" else []))
    print("\nDone. Start the API: uvicorn app.main:app --port 8000")


if __name__ == "__main__":
    main()
