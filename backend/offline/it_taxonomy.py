"""Enterprise IT taxonomy (from Arjun's prepare_data.py): map a ticket's tags to category/subcategory.

The original dataset `category` is near-arbitrary for unseen tickets (macro-F1 ~0.31 on a family-aware
split), while this tag-based taxonomy is learnable from the text (macro-F1 ~0.88-0.89). Tags are used only to
build the LABEL; they are never a model input (no leakage).
"""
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


def map_tags(tags: list[str], first_n: int = 3) -> tuple[str | None, str | None]:
    """First of the first `first_n` tags that has a mapping -> (category, subcategory)."""
    for t in tags[:first_n]:
        t = str(t).strip()
        if t in TAG_TO_CATEGORY:
            return TAG_TO_CATEGORY[t], t
    return None, None
