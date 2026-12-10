"""STEP 0-1: inspect, clean and split. The TEST split is carved out first.

The data consists of "families" of reworded copies of the same ticket that share labels.
A random split would put copies in both train and test (leakage, inflated scores), so we
group tickets into families and split by family.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

import config as C
from text_utils import build_text

LABELS = ["category", "subcategory", "type", "priority"]


def find_families(texts):
    """Connected components of the graph 'TF-IDF cosine >= FAMILY_COSINE' (labels not used)."""
    X = TfidfVectorizer(**C.TFIDF_PARAMS).fit_transform(texts)
    rows, cols = [], []
    for s in range(0, X.shape[0], 2000):
        r, c = np.nonzero((X[s:s + 2000] @ X.T).toarray() >= C.FAMILY_COSINE)
        rows.append(r + s); cols.append(c)
    r, c = np.concatenate(rows), np.concatenate(cols)
    g = sp.coo_matrix((np.ones(len(r)), (r, c)), shape=(X.shape[0],) * 2)
    return connected_components(g, directed=False)[1]


def group_split(df, share):
    """Family-grouped split, stratified by category; returns (rest, held_out)."""
    k = round(1 / share)
    cv = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=C.SEED)
    rest, held = next(cv.split(df, df[C.MAIN_LABEL], groups=df.family_id))
    return df.iloc[rest], df.iloc[held]


def main():
    df = pd.read_csv(C.RAW_CSV)
    n0 = len(df)
    first_tag = df.symptoms.str.split(",").str[0].str.strip()
    print(f"rows={n0}  missing titles={df.title.isna().sum()}")
    print(f"leak check: subcategory == first symptoms tag in {(first_tag == df.subcategory.str.strip()).mean():.2%} of rows")

    df["text"] = [build_text(t, d) for t, d in zip(df.title, df.description)]
    removed = {}
    m = df[LABELS].isna().any(axis=1); removed["missing label"] = int(m.sum()); df = df[~m]
    m = df.text.str.split().str.len() < C.MIN_WORDS; removed["< 3 words"] = int(m.sum()); df = df[~m]
    m = df.text.duplicated(keep="first"); removed["duplicate text"] = int(m.sum()); df = df[~m]
    print("removed per rule:", removed, f"-> {len(df)} rows left")

    words = df.text.str.split().str.len()
    print(f"text words: mean={words.mean():.0f} median={words.median():.0f} p95={words.quantile(.95):.0f} max={words.max()}")

    df = df.reset_index(drop=True)
    df["family_id"] = find_families(df.text.tolist())
    sz = df.family_id.value_counts()
    print(f"families: {len(sz)} (singletons {(sz == 1).sum()}, largest {sz.max()}); "
          f"label purity in families: {df.groupby('family_id').category.agg(lambda x: x.value_counts().iloc[0] / len(x))[sz[sz > 1].index].mean():.3f}")

    pool, test = group_split(df, C.TEST_SIZE)
    train, val = group_split(pool, C.VAL_SIZE)
    cols = ["ticket_id", "family_id", "text", "title", "description", "symptoms"] + LABELS + ["resolution"]
    test[cols].to_csv(C.TEST_CSV, index=False)
    val[cols].to_csv(C.VAL_CSV, index=False)
    train[cols].to_csv(C.TRAIN_POOL_CSV, index=False)
    print(f"split: train_pool(minus val)={len(train)}  val={len(val)}  test={len(test)}")


if __name__ == "__main__":
    main()
