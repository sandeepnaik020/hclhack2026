"""Builds the classifier input `text` = title | description, cleaned.

Never uses `symptoms` or `search_text` (they leak the subcategory label).
The same function will be reused by the backend at inference time.
"""
import re

_PII = [
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "<EMAIL>"),
    (re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b"), "<IP>"),
    (re.compile(r"\+?\d[\d\s().-]{7,}\d"), "<PHONE>"),
]
_GREETING = re.compile(
    r"^\s*(hello|hi)?\s*,?\s*(dear\s+|respected\s+)?(customer\s+support(\s+team)?|support\s+team|\[?support team\]?|"
    r"\[?name\]?|sir\s+or\s+madam|team|customer service)\s*[,:]?\s*",
    re.IGNORECASE,
)
_SIGNOFF = re.compile(
    r"(best regards|kind regards|regards|sincerely|thank you|thanks)[\s,.!]*(\[?\w+\]?)?\s*$",
    re.IGNORECASE,
)
_PLACEHOLDER = re.compile(r"\[[A-Za-z _]+\]|<name>", re.IGNORECASE)
_HTML = re.compile(r"<br\s*/?>|\\n|\n", re.IGNORECASE)
_SPACES = re.compile(r"\s+")


def clean(s) -> str:
    if not isinstance(s, str):
        return ""
    s = _HTML.sub(" ", s)
    for pat, tok in _PII:
        s = pat.sub(tok, s)
    s = _PLACEHOLDER.sub(" ", s)
    s = _GREETING.sub("", s)
    s = _SIGNOFF.sub("", s.strip())
    return _SPACES.sub(" ", s).strip()


def build_text(title, description) -> str:
    t, d = clean(title), clean(description)
    return f"{t} | {d}" if t else d
