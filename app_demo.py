"""ResolveIQ demo (Streamlit). Run: .venv/bin/streamlit run app_demo.py"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "ml"))
from text_utils import build_text  # noqa: E402

LLM = "qwen3:4b"
st.set_page_config(page_title="ResolveIQ", layout="wide")


@st.cache_resource
def load():
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
    heads = joblib.load(ROOT / "models" / "heads.joblib")
    kb = pd.read_csv(ROOT / "data" / "train_pool.csv")
    emb = np.load(ROOT / "models" / "emb_train.npy")
    test = pd.read_csv(ROOT / "data" / "test.csv").sample(40, random_state=1)
    return enc, heads, kb, emb, test


def top_label(clf, x):
    p = clf.predict_proba(x)[0]
    i = p.argmax()
    return clf.classes_[i], float(p[i])


def generate(ticket, evidence):
    ev = "\n".join(f"[{r.ticket_id}] {r.resolution[:400]}" for r in evidence.itertuples())
    prompt = (
        "You are an IT support assistant. Using ONLY the past resolutions in EVIDENCE, write 3-5 short "
        "numbered resolution steps for the NEW TICKET. Every step must cite the ticket ID(s) it is based on. "
        "If the evidence does not contain a real fix, say so and write one clarification question instead.\n"
        'Return JSON: {"steps":[{"text":"...","citations":["INC-..."]}],"clarification_question":""}\n\n'
        f"<NEW_TICKET>\n{ticket}\n</NEW_TICKET>\n\n<EVIDENCE>\n{ev}\n</EVIDENCE>"
    )
    r = requests.post("http://localhost:11434/api/chat", timeout=180, json={
        "model": LLM, "stream": False, "think": False, "format": "json",
        "options": {"temperature": 0.1, "num_predict": 400},
        "messages": [{"role": "user", "content": prompt}]})
    return json.loads(r.json()["message"]["content"])


enc, heads, kb, emb, test = load()
st.title("ResolveIQ")
st.caption("Every recommendation shows its proof, and when the proof is weak, the system says so.")

pick = st.selectbox("Load a test ticket (never seen in training)", ["(type your own)"] + test.ticket_id.tolist())
default = "" if pick == "(type your own)" else test.set_index("ticket_id").loc[pick, "description"]
title = st.text_input("Title", "" if pick == "(type your own)" else str(test.set_index("ticket_id").loc[pick, "title"] or ""))
desc = st.text_area("Description", default, height=140)

if st.button("Analyze", type="primary") and desc.strip():
    t0 = time.time()
    text = build_text(title, desc)
    x = enc.encode([text], normalize_embeddings=True)

    st.subheader("1. Classification")
    c = st.columns(4)
    for col, (name, key) in zip(c, [("Type (SHAP-filtered B)", "type_B_shap"), ("Type (all data A)", "type_A_noisy"),
                                    ("Category", "category"), ("Priority", "priority")]):
        lab, p = top_label(heads[key], x)
        col.metric(name, lab, f"{p:.0%} confidence", delta_color="off")

    st.subheader("2. Similar past tickets (frozen bge search)")
    sims = emb @ x[0]
    top = np.argsort(-sims)[:5]
    ev = kb.iloc[top].assign(similarity=sims[top].round(3))
    st.dataframe(ev[["ticket_id", "similarity", "category", "type", "title", "resolution"]], hide_index=True)

    best = float(sims[top[0]])
    cat_lab, cat_p = top_label(heads["category"], x)
    band = "High" if best >= 0.85 else "Medium" if best >= 0.75 else "Low"
    st.subheader("3. Recommended resolution (qwen3:4b, grounded in the tickets above)")
    if band == "Low":
        st.warning(f"Low confidence (best match similarity {best:.2f}). Escalating / asking for clarification "
                   "instead of guessing.")
    try:
        out = generate(text, ev)
        valid = set(ev.ticket_id)
        for i, s in enumerate(out.get("steps", []), 1):
            cites = [c for c in s.get("citations", []) if c in valid]
            tag = "✅ cited" if cites else "⚠️ unverified"
            st.markdown(f"**{i}.** {s.get('text', '')}  \n<sub>{tag}: {', '.join(cites) or 'no valid citation'}</sub>",
                        unsafe_allow_html=True)
        if out.get("clarification_question"):
            st.info(f"Clarification question: {out['clarification_question']}")
    except Exception as e:  # LLM down -> extractive fallback
        st.error(f"LLM unavailable ({e}); showing past resolutions instead.")
        for r in ev.itertuples():
            st.markdown(f"- **[{r.ticket_id}]** {r.resolution}")

    st.subheader("4. Confidence")
    st.progress(min(best, 1.0), text=f"{band} — best match similarity {best:.2f}; category confidence {cat_p:.0%}")
    st.caption(f"Total latency: {time.time() - t0:.1f}s")
    a, b, c3, d = st.columns(4)
    a.button("Accept"); b.button("Edit"); c3.button("Reject"); d.button("Escalate")
