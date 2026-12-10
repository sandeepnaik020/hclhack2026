"""FR-03: turn retrieved evidence into 1-3 fix options.

With an LLM: strict prompt (prompt.py), JSON schema, then the validator checks every step.
Without an LLM (LLM_PROVIDER=none): steps are the action sentences copied from the best resolved
tickets and KB articles. This is weaker than the LLM path (answers in the data can be long
emails), so it is a fallback, not an equal alternative.
"""
from __future__ import annotations

import logging
import re
import time

from .. import config
from ..llm.base import LLMError
from ..llm.prompt import SYSTEM, build_user_prompt, prompt_hash
from .preprocess import mask, sentences

log = logging.getLogger("recommender")

# Verb stems, so "update", "updated" and "updating" all count as an action
ACTION = re.compile(
    r"\b(restart|reboot|updat|upgrad|reinstall|install|uninstall|reset|clear|delet|remov|re-?regist|"
    r"enabl|disabl|check|verif|ensur|configur|set|chang|switch|ran\b|run|open|clos|sign(?:ed)? (?:in|out)|"
    r"log(?:ged)? (?:in|out)|unlock|renew|flush|reconnect|connect|disconnect|roll(?:ed)? ?back|appl|increas|"
    r"replac|re-?add|add|grant|assign|sync|synchroni[sz]|patch|repair|re-?creat|test|tri(?:ed|es)?\b|try|"
    r"go to|navigat|start|isolat|scan|rebuil|re-?ran|perform|select|re-?join|join|report|uninstall)\w*", re.I)
QUESTION_ONLY = re.compile(r"\?\s*$")


def action_steps(text: str, max_steps: int = 5) -> list[str]:
    out = []
    for s in sentences(text):
        if QUESTION_ONLY.search(s) or len(s) < 12:
            continue
        if ACTION.search(s):
            out.append(s.rstrip(".") )
        if len(out) >= max_steps:
            break
    return out


def none_paths(evidence: list[dict]) -> list[dict]:
    paths, seen = [], set()
    for e in evidence:
        steps = action_steps(e["full_text"])
        key = tuple(s.lower() for s in steps)
        if not steps or key in seen:  # identical resolution text -> not a second option
            continue
        seen.add(key)
        title = (f"Steps from resolved ticket {e['source_id']}" if e["source_type"] == "ticket"
                 else f"Steps from knowledge article {e['source_id']}")
        paths.append({"title": title, "steps": [{"text": s, "citations": [e["source_id"]]} for s in steps]})
        if len(paths) >= 2:
            break
    return paths


def llm_paths(client, title: str, body: str, predicted: dict, evidence: list[dict]):
    """Returns (paths, insufficient_evidence, prompt_hash, error). Ticket text is masked before sending."""
    user = build_user_prompt(mask(title), mask(body), predicted,
                             [{**e, "full_text": mask(e["full_text"])} for e in evidence])
    ph = prompt_hash(SYSTEM, user)
    deadline = time.monotonic() + config.LLM_TOTAL_BUDGET_S
    last_err = None
    for attempt in range(2):  # one retry, only while the total time budget allows
        remaining = deadline - time.monotonic()
        if remaining < 3:
            break
        try:
            ans = client.generate(SYSTEM, user, timeout_s=min(config.LLM_TIMEOUT_S, remaining))
            paths = [p.model_dump() for p in ans.paths][:3]
            for p in paths:
                p["steps"] = p["steps"][:5]
            return paths, bool(ans.insufficient_evidence), ph, None
        except LLMError as e:
            last_err = str(e)
            log.warning("LLM attempt %d failed: %s", attempt + 1, e)
    return None, False, ph, last_err or "LLM time budget exhausted"
