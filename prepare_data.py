import argparse
import re
from pathlib import Path
import pandas as pd

REQUIRED_COLS = {"subject", "body", "answer", "language"}

# Clean, non-overlapping Enterprise IT Taxonomy mapped from raw tags
TAG_TO_CATEGORY = {
    "Security": "Security & Access",
    "Login": "Security & Access",
    "Bug": "Software Bug & Crash",
    "Crash": "Software Bug & Crash",
    "Performance": "Performance & Outage",
    "Outage": "Performance & Outage",
    "Disruption": "Performance & Outage",
    "Network": "Network & Infrastructure",
    "Hardware": "Network & Infrastructure",
    "Billing": "Billing & Account",
    "Feature": "Feature & Change Request",
    "Documentation": "Feature & Change Request",
    "Feedback": "Feature & Change Request",
}

PII_PATTERNS = {
    r"\b[\w\.-]+@[\w\.-]+\.\w+\b": "[EMAIL]",
    r"\b(?:\d{1,3}\.){3}\d{1,3}\b": "[IP]",
    r"\b(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)\d{3}[-.\s]?\d{4}\b": "[PHONE]",
    r"<name>|<acc_num>|<tel_num>": "[USER]",
}

GREETING_PATTERN = re.compile(
    r"^(?:dear\s+[\w\s\-]+,|hello\s+[\w\s\-]*,|hi\s+[\w\s\-]*,)\s*",
    flags=re.IGNORECASE,
)


def mask_pii(text: str) -> str:
    """Mask PII, strip generic email greetings, and normalize whitespace while keeping error codes."""
    text = str(text)
    for pattern, token in PII_PATTERNS.items():
        text = re.sub(pattern, token, text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip()
    text = GREETING_PATTERN.sub("", text).strip()
    return text


def load_and_merge(input_dir: Path, language: str = "en") -> pd.DataFrame:
    """Auto-discover valid ticket CSVs, align shared columns, and merge."""
    frames = []
    for csv_path in sorted(input_dir.glob("*.csv")):
        df = pd.read_csv(csv_path, low_memory=False)
        if REQUIRED_COLS.issubset(df.columns):
            frames.append(df[df["language"] == language])

    if not frames:
        raise FileNotFoundError(f"No valid ticket CSVs found in {input_dir}")

    common_cols = set.intersection(*(set(f.columns) for f in frames))
    common_cols = [c for c in frames[0].columns if c in common_cols]
    return pd.concat([f[common_cols] for f in frames], ignore_index=True)


def map_taxonomy(row, tag_cols):
    """Map the first matching technical tag to (category, subcategory)."""
    for col in tag_cols[:3]:
        val = str(row[col]).strip()
        if val in TAG_TO_CATEGORY:
            return TAG_TO_CATEGORY[val], val
    return None, None


def clean_tickets(df: pd.DataFrame, min_body_len: int = 40) -> pd.DataFrame:
    """Full cleaning: remove nulls/short/dupes, map clean IT taxonomy, mask PII, prevent leakage."""
    df = df.dropna(subset=["subject", "body", "answer"]).copy()
    df["subject"] = df["subject"].astype(str).str.strip()
    df["body"] = df["body"].astype(str).str.strip()

    # Drop empty subjects, very short noisy bodies, and exact duplicates
    df = df[(df["subject"].str.len() >= 3) & (df["body"].str.len() >= min_body_len)]
    df = df.drop_duplicates(subset=["subject", "body"], keep="first").reset_index(drop=True)

    tag_cols = sorted([c for c in df.columns if c.startswith("tag_")])
    df[tag_cols] = df[tag_cols].fillna("").astype(str)

    # Map clean Enterprise IT Category & Subcategory (drops generic/unmapped noise)
    mapped = df.apply(lambda r: map_taxonomy(r, tag_cols), axis=1)
    df["category"] = [m[0] for m in mapped]
    df["subcategory"] = [m[1] for m in mapped]
    df = df.dropna(subset=["category"]).reset_index(drop=True)

    # Build symptoms string for display/metadata (NOT included in classification input to avoid leakage!)
    df["symptoms"] = df[tag_cols[:4]].apply(
        lambda r: ", ".join(v for v in r if v), axis=1
    )

    df = df.rename(columns={
        "subject": "title",
        "body": "description",
        "answer": "resolution",
        "queue": "assignment_group",
    })

    for col in ["title", "description", "resolution"]:
        df[col] = df[col].apply(mask_pii)

    df.insert(0, "ticket_id", [f"INC-{i:05d}" for i in range(1, len(df) + 1)])

    # Leak-free input text for classification & retrieval
    df["search_text"] = (df["title"] + " " + df["description"]).str.strip()

    keep_cols = [
        "ticket_id", "title", "description", "symptoms", "search_text",
        "category", "subcategory", "type", "priority", "assignment_group", "resolution",
    ]
    return df[[c for c in keep_cols if c in df.columns]]


def main():
    parser = argparse.ArgumentParser(description="Fully clean and merge IT ticket datasets.")
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "raw",  # folder with the raw Kaggle CSVs
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "data" / "tickets_clean_it.csv",
    )
    parser.add_argument("--lang", type=str, default="en")
    args = parser.parse_args()

    raw_df = load_and_merge(args.input_dir, language=args.lang)
    clean_df = clean_tickets(raw_df)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    clean_df.to_csv(args.output, index=False)

    print(f"Saved {len(clean_df):,} fully cleaned tickets -> {args.output.resolve()}")
    print("\nClean Categories:\n", clean_df["category"].value_counts())
    print("\nSubcategories:\n", clean_df["subcategory"].value_counts())
    print("\nTicket Types:\n", clean_df["type"].value_counts())
    print("\nPriorities:\n", clean_df["priority"].value_counts())


if __name__ == "__main__":
    main()
