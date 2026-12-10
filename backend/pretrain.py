from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

# 1. Load cleaned data & split DataFrame once (same split order as before!)
ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(ROOT / "data" / "tickets_clean.csv")
# leak-free input: the CSV's search_text column contains the symptom tags (subcategory leak)
df["model_text"] = (df["title"].fillna("") + " " + df["description"].fillna("")).str.strip()
df = df.sample(3000, random_state=42)   # remove later for full 19k run

train_df, test_df = train_test_split(
    df, test_size=0.2, random_state=42, stratify=df["category"]
)

# 2. Load cached BGE vectors if they exist (saves 2.5 mins!)
if Path("X_train_vec.npy").exists() and Path("X_test_vec.npy").exists():
    X_train_vec = np.load("X_train_vec.npy")
    X_test_vec  = np.load("X_test_vec.npy")
    print("Loaded cached BGE embeddings!")
else:
    embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")
    X_train_vec = embedder.encode(train_df["model_text"].tolist(), normalize_embeddings=True, show_progress_bar=True)
    X_test_vec  = embedder.encode(test_df["model_text"].tolist(),  normalize_embeddings=True, show_progress_bar=True)
    np.save("X_train_vec.npy", X_train_vec)
    np.save("X_test_vec.npy",  X_test_vec)

# 3. Train & save all 4 models into models/
Path("models").mkdir(exist_ok=True)
targets = ["category", "subcategory", "type", "priority"]

for target in targets:
    base_clf = LogisticRegression(C=5, max_iter=1000)
    clf = CalibratedClassifierCV(base_clf, cv=3)
    clf.fit(X_train_vec, train_df[target])

    train_acc = accuracy_score(train_df[target], clf.predict(X_train_vec))
    y_pred    = clf.predict(X_test_vec)
    test_acc  = accuracy_score(test_df[target], y_pred)
    macro_f1  = f1_score(test_df[target], y_pred, average="macro")

    print(f"{target:12s} | Train Acc: {train_acc:.3f} | Test Acc: {test_acc:.3f} | Macro F1: {macro_f1:.3f}")
    joblib.dump(clf, f"models/{target}_model.pkl")

print("\nAll 4 models saved in models/!")