"""Cleaning, masking and simple entity extraction.

Masking is rule-based: emails, phone numbers, IP addresses, hostnames, UNC paths, usernames and
names after greetings/sign-offs. Rules cannot catch every name; this is a documented limitation.
The same email/phone/IP rules are used by the frontend (src/utils/mask.js).
"""
import re

EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
PHONE = re.compile(r"(?<![\w.])\+?\d[\d\s-]{5,}\d(?![\w.])")
DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
HOSTNAME = re.compile(r"\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:local|corp|internal|lan|intra)\b", re.I)
UNC = re.compile(r"\\\\[\w.-]+\\[\w$.-]+(?:\\[\w$.-]+)*")
USERNAME = re.compile(r"\b(user(?:name)?|user id|login|account)\s*[:=]\s*[\w.\\-]+", re.I)
GREETING_NAME = re.compile(r"\b(Dear|Hi|Hello)\s+(?!Customer|Support|Team|Sir|Madam|IT\b|all\b)([A-Z][a-z]+(?:\s[A-Z][a-z]+)?)")
SIGNOFF_NAME = re.compile(r"\b(Regards|Thanks|Thank you|Best|Sincerely|Cheers),?\s*\n+\s*([A-Z][a-z]+(?:\s[A-Z][a-z]+)?)\s*$", re.M)


def _phone(m: re.Match) -> str:
    s = m.group(0)
    if DATE.match(s.strip()):
        return s
    return "[PHONE]" if len(re.findall(r"\d", s)) >= 7 else s


def mask(text) -> str:
    if text is None:
        return ""
    t = str(text)
    t = EMAIL.sub("[EMAIL]", t)
    t = UNC.sub("[PATH]", t)
    t = HOSTNAME.sub("[HOST]", t)
    t = IPV4.sub("[IP]", t)
    t = PHONE.sub(_phone, t)
    t = USERNAME.sub(lambda m: f"{m.group(1)}: [USER]", t)
    t = GREETING_NAME.sub(lambda m: f"{m.group(1)} [NAME]", t)
    t = SIGNOFF_NAME.sub(lambda m: f"{m.group(1)},\n[NAME]", t)
    return t


BOILERPLATE = [
    r"^\s*(dear|hello|hi)\b[^\n]*,?\s*$",
    r"i hope (this|my) (message|email) (finds|reaches) you[^.]*\.",
    r"^\s*(best|kind|warm)? ?regards,?.*$",
    r"^\s*(thank you|thanks)( in advance)?[^.\n]*[.!]?\s*$",
    r"^\s*sincerely,?.*$",
    # filler that says nothing about the problem (so vague tickets end up nearly empty).
    # Priority words such as "urgent" or "asap" are kept: the priority classifier needs them.
    r"\b(?:it\s+is|it's|is|still|just)?\s*(?:not|n't)\s+working\b",
    r"\b(?:please\s+help|help\s+please|need\s+help|please\s+fix\s+(?:it|this))\b",
    r"\bplease\b",
    r"\badditional details\s*:",
]
_BOILER = [re.compile(p, re.I | re.M) for p in BOILERPLATE]


def clean(text) -> str:
    """Remove greetings/sign-offs and squeeze whitespace (used for search and classification)."""
    t = str(text or "")
    for rx in _BOILER:
        t = rx.sub(" ", t)
    t = re.sub(r"<[^>]{1,30}>", " ", t)  # dataset placeholders like <name>, <tel_num>
    return re.sub(r"\s+", " ", t).strip()


def search_text(subject, body) -> str:
    return clean(f"{subject or ''}. {body or ''}")


ERROR_CODE = re.compile(r"\b(0x[0-9a-f]{6,8}|[A-Z]{2,5}-\d{3,6}|error\s*(?:code)?\s*:?\s*\d{3,5})\b", re.I)

APP_KEYWORDS = {
    "VPN": ["vpn", "globalprotect", "anyconnect", "forticlient"],
    "Outlook": ["outlook", "mailbox", "exchange"],
    "Teams": ["teams", "microsoft teams"],
    "Active Directory": ["active directory", "password", "locked out", "account locked", "mfa", "single sign-on", "sso"],
    "SAP": ["sap", "erp"],
    "Printer": ["printer", "print queue", "spooler"],
    "Wi-Fi": ["wi-fi", "wifi", "wireless"],
    "CRM": ["crm", "salesforce"],
    "Database": ["database", "sql server", "oracle", "mysql", "postgres"],
    "Cloud": ["aws", "azure", "gcp", "cloud"],
}

ENV_WORDS = {"prod": ["prod", "production"], "uat": ["uat", "staging", "test environment"], "dev": ["dev ", "development"]}


def detect_application(text: str) -> str:
    t = f" {str(text).lower()} "
    for app, words in APP_KEYWORDS.items():
        if any(re.search(rf"(?<![a-z]){re.escape(w)}(?![a-z])", t) for w in words):
            return app
    return ""


def extract_entities(text: str) -> dict:
    t = str(text)
    env = ""
    low = f" {t.lower()} "
    for k, words in ENV_WORDS.items():
        if any(w in low for w in words):
            env = k
            break
    return {
        "application": detect_application(t),
        "error_codes": sorted(set(m.group(0) for m in ERROR_CODE.finditer(t))),
        "environment": env,
    }


TOKEN = re.compile(r"[a-z0-9]+(?:[-.][a-z0-9]+)*")


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(str(text).lower())


SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def sentences(text: str) -> list[str]:
    return [s.strip() for s in SENT_SPLIT.split(str(text or "")) if len(s.strip()) > 3]
