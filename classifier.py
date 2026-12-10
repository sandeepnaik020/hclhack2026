# Valid subcategories under each category (for the hierarchy check)
VALID_SUBCATEGORIES = {
    "Security & Access":        ["Security", "Login"],
    "Software Bug & Crash":     ["Bug", "Crash"],
    "Performance & Outage":     ["Performance", "Outage", "Disruption"],
    "Network & Infrastructure": ["Network", "Hardware"],
    "Billing & Account":        ["Billing"],
    "Feature & Change Request": ["Feature", "Documentation", "Feedback"],
}

# Deterministic override rules -> force priority = "high"
CRITICAL_PATTERNS = [
    ("production_down", "production down"),
    ("all_users",       "all users"),
    ("system_outage",   "system outage"),
    ("data_breach",     "data breach"),
    ("security_breach", "security breach"),
]
import joblib
from sentence_transformers import SentenceTransformer

class TicketClassifier:
    def __init__(self, model_dir="models"):
        self.embedder = SentenceTransformer("BAAI/bge-small-en-v1.5")
        self.models = {
            t: joblib.load(f"{model_dir}/{t}_model.pkl")
            for t in ["category", "subcategory", "type", "priority"]
        }

    def _top_prediction(self, model, vec, allowed=None):
        probs = model.predict_proba(vec)[0]
        classes = model.classes_
        # Optional hierarchy filter: keep only allowed subcategories
        pairs = [
            (cls, float(p)) for cls, p in zip(classes, probs)
            if allowed is None or cls in allowed
        ]
        best_cls, best_prob = max(pairs, key=lambda x: x[1])
        return best_cls, round(best_prob, 3)

    def predict(self, title: str, description: str) -> dict:
        text = f"{title} {description}".strip()
        vec = self.embedder.encode([text], normalize_embeddings=True)

        # 1. Category & Type
        cat, cat_conf   = self._top_prediction(self.models["category"], vec)
        ttype, type_conf = self._top_prediction(self.models["type"], vec)

        # 2. Subcategory WITH hierarchy check (only allow children of predicted category)
        allowed_subs = VALID_SUBCATEGORIES.get(cat)
        sub, sub_conf = self._top_prediction(self.models["subcategory"], vec, allowed=allowed_subs)

        # 3. Priority + deterministic override rules
        prio, prio_conf = self._top_prediction(self.models["priority"], vec)
        rule_fired = None
        lower_text = text.lower()
        for rule_name, keyword in CRITICAL_PATTERNS:
            if keyword in lower_text:
                prio, prio_conf, rule_fired = "high", 0.99, f"keyword:{rule_name}"
                break

        return {
            "category": {"label": cat, "confidence": cat_conf},
            "subcategory": {"label": sub, "confidence": sub_conf},
            "type": {"label": ttype, "confidence": type_conf},
            "priority": {"label": prio, "confidence": prio_conf, "rule_fired": rule_fired},
        }