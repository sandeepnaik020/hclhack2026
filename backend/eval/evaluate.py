"""Final evaluation on the TEST split. Writes artifacts/eval.json (the /metrics/eval contract) and
eval/worked_examples.{json,md}.

    python -m eval.evaluate [--max-pipeline 120] [--use-llm]

 * Classification: dataset labels (and data/gold_set.csv human labels when filled in).
 * Retrieval: a pool ticket counts as relevant when it has the same subcategory AND its answer is similar
   (TF-IDF cosine >= 0.3, independent of the embedder being tested), so near-identical tickets are not
   scored as misses. Human judgments in eval/retrieval_judgments.csv are reported separately when filled in.
 * Fallback: 10 built-in vague probes + vague rows of the gold set must land in Low.
 * Pipeline runs use a temporary copy of the database, so the real audit log is not touched.
"""
from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from app import config
from app.modules import classifier as clf
from app.modules.preprocess import search_text

EVAL_DIR = Path(__file__).resolve().parent
# worked examples go next to the artifacts of a non-default run (e.g. artifacts_hackathon/)
OUT_DIR = EVAL_DIR if config.ARTIFACTS.name == "artifacts" else config.ARTIFACTS
from app.probes import VAGUE_PROBES


def target_metrics(truth, pred, max_labels=12):
    labels = [l for l, _ in Counter(truth).most_common(max_labels)]
    keep = [i for i, t in enumerate(truth) if t in labels]
    t2 = [truth[i] for i in keep]
    p2 = [pred[i] if pred[i] in labels else "(other)" for i in keep]
    cm = confusion_matrix(t2, p2, labels=labels).tolist()
    pr, rc, f1, sup = precision_recall_fscore_support(truth, pred, labels=labels, zero_division=0)
    return {
        "accuracy": round(accuracy_score(truth, pred), 3),
        "macro_f1": round(f1_score(truth, pred, average="macro", zero_division=0), 3),
        "labels": labels, "confusion": cm,
        "per_class": [{"label": l, "precision": round(float(a), 3), "recall": round(float(b), 3),
                       "f1": round(float(c), 3), "support": int(d)} for l, a, b, c, d in zip(labels, pr, rc, f1, sup)],
    }


def retrieval_eval(state, test: pd.DataFrame, k=5, max_queries: int = 0):
    R = state.retriever
    if max_queries and len(test) > max_queries:  # fixed random sample keeps large datasets fast
        test = test.sample(n=max_queries, random_state=42)
    pool = pd.DataFrame(R.pool)
    tf = TfidfVectorizer(sublinear_tf=True).fit(list(pool["answer"]) + list(test["answer"]))
    pool_ans = tf.transform(pool["answer"])
    allowed = np.ones(len(pool), dtype=bool)
    res = {"BM25 only": [], "Vector only": [], "Hybrid (RRF)": []}
    n_q = 0
    for _, t in test.iterrows():
        if not t["answer"]:
            continue
        sim_ans = (pool_ans @ tf.transform([t["answer"]]).T).toarray().ravel()
        rel = set(np.flatnonzero((pool["subcategory"].to_numpy() == t["subcategory"]) & (sim_ans >= 0.3)))
        if not rel:
            continue
        n_q += 1
        text = search_text(t["subject"], t["body"])
        qv = state.embedder.encode([text], is_query=True)[0]
        ranked = {
            "BM25 only": R.search_bm25_only(text, allowed, k=10),
            "Vector only": R.search_dense_only(qv, allowed, k=10),
            "Hybrid (RRF)": [i for i, *_ in R.search(text, allowed, k=10, qvec=qv)],
        }
        for name, ids in ranked.items():
            rank = next((r + 1 for r, i in enumerate(ids) if i in rel), None)
            res[name].append((rank is not None and rank <= k, 1.0 / rank if rank else 0.0))
    ab = [{"method": f"{m} ({state.embedder.version})" if m != "BM25 only" else m,
           "recall_at_5": round(float(np.mean([h for h, _ in v])), 3) if v else None,
           "mrr": round(float(np.mean([r for _, r in v])), 3) if v else None} for m, v in res.items()]
    return ab, n_q


def judged_retrieval():
    f = EVAL_DIR / "retrieval_judgments.csv"
    if not f.exists():
        return None
    j = pd.read_csv(f, keep_default_na=False)
    j = j[j["relevant"].astype(str).str.strip().isin(["0", "1"])]
    if j.empty:
        return None
    j["relevant"] = j["relevant"].astype(int)
    p5 = j.groupby("query_id")["relevant"].mean().mean()
    mrr = j.sort_values("rank").groupby("query_id").apply(
        lambda g: next((1.0 / r for r, v in zip(g["rank"], g["relevant"]) if v), 0.0)).mean()
    return {"queries": int(j["query_id"].nunique()), "precision_at_5": round(float(p5), 3), "mrr": round(float(mrr), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-pipeline", type=int, default=120, help="test tickets run through the full pipeline")
    ap.add_argument("--use-llm", action="store_true", help="call the configured LLM (costs API calls)")
    ap.add_argument("--max-retrieval", type=int, default=0, help="test queries for the retrieval study (0 = all)")
    args = ap.parse_args()

    df = pd.read_csv(config.TICKETS_CSV, keep_default_na=False)
    test = df[(df["split"] == "test") & ~df["source"].str.contains("synthetic-open-duplicate")].copy()

    # temporary DB copy so evaluation never writes to the real audit log
    tmp = Path(tempfile.mkdtemp())
    shutil.copy(config.DB_PATH, tmp / "eval.db")
    config.DB_PATH = tmp / "eval.db"
    from app.llm.providers import NoneClient
    from app.pipeline import AppState, analyze
    state = AppState()
    if not args.use_llm:
        state.llm = NoneClient()
    kept = state.classifier.bundle["kept"]["subcategory"]

    # ---- classification on the test split (dataset labels)
    texts = [search_text(s, b) for s, b in zip(test["subject"], test["body"])]
    pred = state.classifier.predict_labels(texts)
    targets = {}
    for t in ("category", "subcategory", "priority"):
        truth = test[t].astype(str).tolist()
        if t == "subcategory":
            truth = [clf.map_subcategory(x, kept) for x in truth]
        targets[t] = target_metrics(truth, pred[t])

    gold_metrics = None
    gf = config.DATA_DIR / "gold_set.csv"
    if gf.exists():
        g = pd.read_csv(gf, keep_default_na=False)
        g = g[g["true_category"].astype(str).str.strip() != ""]
        if len(g):
            gp = state.classifier.predict_labels([search_text(s, b) for s, b in zip(g["subject"], g["body"])])
            gold_metrics = {"n": len(g), **{t: round(accuracy_score(g[f"true_{t}"].astype(str), gp[t]), 3)
                                            for t in ("category", "priority") if f"true_{t}" in g}}

    # ---- retrieval
    ablation, n_q = retrieval_eval(state, test, max_queries=args.max_retrieval)
    hybrid = ablation[-1]

    # ---- pipeline: confidence bands, traceability, worked examples
    user = {"id": "eval", "role": "Admin"}
    runs = []
    for _, t in test.head(args.max_pipeline).iterrows():
        r = analyze(state, {"title": t["subject"], "description": t["body"], "application": "", "environment": ""}, user)
        runs.append((t, r))
    band_acc = {}
    for b in ("high", "medium", "low"):
        sel = [(t, r) for t, r in runs if r["confidence"]["band"] == b]
        if sel:
            band_acc[b] = {"n": len(sel), "category_accuracy": round(
                float(np.mean([r["classification"]["category"]["label"] == t["category"] for t, r in sel])), 3)}
    steps = [s for _, r in runs for p in r["recommendation"]["paths"] for s in p["steps"]]
    traceability = {"steps": len(steps),
                    "with_valid_citation": round(float(np.mean([bool(s["citations"]) for s in steps])), 3) if steps else None,
                    "verified": round(float(np.mean([s["verified"] for s in steps])), 3) if steps else None}

    vague = VAGUE_PROBES + (g[g.get("is_vague", "").astype(str) == "1"]["body"].tolist()
                            if gf.exists() and "is_vague" in g else [])
    vague_low = sum(analyze(state, {"title": v, "description": v}, user)["confidence"]["band"] == "low" for v in vague)

    examples = {}
    for t, r in runs:
        b = r["confidence"]["band"]
        if b not in examples:
            examples[b] = {"input": {"title": t["subject"], "description": t["body"]},
                           "true_labels": {k: t[k] for k in ("category", "subcategory", "priority")}, "result": r}
    (OUT_DIR / "worked_examples.json").write_text(json.dumps(examples, indent=2, ensure_ascii=False))
    md = ["# Worked examples (generated by eval/evaluate.py)\n"]
    for b, ex in examples.items():
        r = ex["result"]
        md.append(f"## {b.title()} confidence: {ex['input']['title']}\n")
        md.append(f"**Input:** {ex['input']['description']}\n")
        c = r["classification"]
        md.append(f"**Classification:** {c['category']['label']} ({c['category']['confidence']:.0%}) / "
                  f"{c['subcategory']['label']} / priority {c['priority']['label']} "
                  f"(true: {ex['true_labels']['category']} / {ex['true_labels']['subcategory']} / {ex['true_labels']['priority']})\n")
        md.append("**Similar tickets:** " + ", ".join(f"{s['ticket_id']} ({s['score']:.2f}{', duplicate' if s['is_duplicate'] else ''})"
                                                     for s in r["similar_tickets"]) + "\n")
        for p in r["recommendation"]["paths"]:
            md.append(f"**{p['title']}**\n")
            md += [f"{i + 1}. {s['text']} [{', '.join(s['citations'])}]{'' if s['verified'] else ' (unverified)'}"
                   for i, s in enumerate(p["steps"])]
            md.append("")
        for e in r["recommendation"]["evidence"]:
            md.append(f"- Evidence {e['source_id']}: \"{e['excerpt']}\" (why: {e['why']})")
        md.append(f"\n**Confidence:** {r['confidence']['score']:.2f} {r['confidence']['band']}: {r['confidence']['reason']}\n")
    (OUT_DIR / "worked_examples.md").write_text("\n".join(md))

    cat = targets["category"]
    out = {
        "dataset": {"test_tickets": len(test), "retrieval_queries": n_q, "pipeline_runs": len(runs),
                    "sources": sorted(test["source"].unique().tolist()), "embedder": state.embedder.version,
                    "classifier": state.classifier.version, "llm_used": bool(args.use_llm)},
        "classification": {"accuracy": cat["accuracy"], "macro_f1": cat["macro_f1"], "labels": cat["labels"],
                           "confusion": cat["confusion"], "targets": targets, "gold": gold_metrics},
        "retrieval": {"recall_at_5": hybrid["recall_at_5"], "mrr": hybrid["mrr"], "ablation": ablation,
                      "judged": judged_retrieval()},
        "fallback": {"vague_cases": len(vague), "flagged_low": int(vague_low)},
        "confidence_bands": band_acc,
        "traceability": traceability,
    }
    (config.ARTIFACTS / "eval.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] for k in ("dataset", "retrieval", "fallback", "confidence_bands", "traceability")}, indent=2))
    print({t: (m["accuracy"], m["macro_f1"]) for t, m in targets.items()})
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
