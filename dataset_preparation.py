import re
from pathlib import Path
import pandas as pd
import numpy as np

import argparse

_ap = argparse.ArgumentParser(description="Merge the two raw Kaggle ticket CSVs into data/tickets_clean.csv")
_raw = Path(__file__).resolve().parent / "data" / "raw"
_ap.add_argument("--csv1", default=str(_raw / "aa_dataset-tickets-multi-lang-5-2-50-version.csv"))
_ap.add_argument("--csv2", default=str(_raw / "dataset-tickets-multi-lang-4-20k.csv"))
_args = _ap.parse_args()
df1 = pd.read_csv(_args.csv1)
df2 = pd.read_csv(_args.csv2)
print(df1.head())
print(df2.head())
# 1. Align common columns & combine (auto-drops extra cols like 'version')
common_cols = [c for c in df1.columns if c in df2.columns]
df = pd.concat([df1[common_cols], df2[common_cols]], ignore_index=True)

# 2. Keep English only & drop rows missing body or answer
df = df[df["language"] == "en"].dropna(subset=["body", "answer"]).copy()

# 3. Fill missing subject and tag_* columns dynamically
tag_cols = sorted([c for c in df.columns if c.startswith("tag_")])
df[["subject", *tag_cols]] = df[["subject", *tag_cols]].fillna("")

# 4. Drop overlapping duplicates across df1 & df2
df = df.drop_duplicates(subset=["subject", "body"], keep="first").reset_index(drop=True)

# 5. Build symptoms from top 4 non-empty tags
df["symptoms"] = df[tag_cols[:4]].apply(lambda r: ", ".join(v for v in r if v), axis=1)

# 6. Rename columns to shared team schema
column_map = {
    "subject": "title",
    "body": "description",
    "answer": "resolution",
    "queue": "category",
    "tag_1": "subcategory",
}
df = df.rename(columns=column_map)

# 7. Clean whitespace & mask PII (emails, IPs, phones, placeholders)
pii_patterns = {
    r"\b[\w\.-]+@[\w\.-]+\.\w+\b": "[EMAIL]",
    r"\b(?:\d{1,3}\.){3}\d{1,3}\b": "[IP]",
    r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}\b": "[PHONE]",
    r"<name>|<acc_num>|<tel_num>": "[USER]",
}

def mask_pii(text):
    text = str(text)
    for pattern, token in pii_patterns.items():
        text = re.sub(pattern, token, text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text).strip()

for col in ["title", "description", "resolution"]:
    df[col] = df[col].apply(mask_pii)

# 8. Add ticket_id & unified search_text
df.insert(0, "ticket_id", [f"INC-{i:05d}" for i in range(1, len(df) + 1)])
df["search_text"] = (df["title"] + " " + df["description"] + " " + df["symptoms"]).str.strip()

# 9. Keep final columns & save
final_cols = [
    "ticket_id", "title", "description", "symptoms", "search_text",
    "category", "subcategory", "type", "priority", "resolution",
]
df = df[[c for c in final_cols if c in df.columns]]

output_path = Path(__file__).resolve().parent / "data" / "tickets_clean.csv"
output_path.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output_path, index=False)

#print("Final shape:", df.shape)
print(df1.shape)