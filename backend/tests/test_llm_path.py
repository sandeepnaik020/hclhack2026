"""LLM path with a fake client (no network): G signal, validator flags, insufficient evidence, fallback."""
import pytest

from app.llm.base import LLMAnswer, LLMClient, LLMError, LLMPath, LLMStep

VPN = {"title": "VPN keeps disconnecting",
       "description": "Since this morning the VPN drops every 10 minutes with error 809. Only my laptop is affected."}
USER = {"id": "analyst02", "role": "L2"}


class FakeLLM(LLMClient):
    name, model = "fake", "fake-1"

    def __init__(self, mode):
        self.mode = mode
        self.prompts = []

    def generate(self, system, user, timeout_s):
        self.prompts.append(user)
        if self.mode == "error":
            raise LLMError("boom")
        if self.mode == "insufficient":
            return LLMAnswer(insufficient_evidence=True, reason="not enough", paths=[])
        import re
        blocks = re.findall(r'<evidence id="([^"]+)"[^>]*>\n(.*?)\n</evidence>', user, re.S)
        sid, text = blocks[0]
        sents = [x.strip() for x in re.split(r"(?<=[.!?])\s+", text) if len(x.strip()) > 10][:2]
        steps = [LLMStep(text=x.rstrip("."), citations=[sid]) for x in sents]  # faithful restatement
        if self.mode == "invent":
            steps.append(LLMStep(text="Set the MTU to 1400 in the registry", citations=[sid]))
            steps.append(LLMStep(text="Call the vendor", citations=["INC-NOT-RETRIEVED"]))
        return LLMAnswer(insufficient_evidence=False, reason="", paths=[LLMPath(title="Fix VPN", steps=steps)])


@pytest.fixture(scope="module")
def state(temp_db):
    from app.pipeline import AppState
    s = AppState()
    yield s
    s.con.close()


def run(state, mode, req=VPN, user=USER):
    from app.pipeline import analyze
    state.llm = FakeLLM(mode)
    return analyze(state, dict(req), user), state.llm


def test_good_llm_answer_has_G_and_verified_steps(state):
    d, llm = run(state, "good")
    assert "G" in d["confidence"]["signals"] and d["confidence"]["signals"]["G"] == 1.0
    assert all(s["verified"] for p in d["recommendation"]["paths"] for s in p["steps"])
    assert "<ticket>" in llm.prompts[0]


def test_invented_facts_flagged_and_bad_citation_dropped(state):
    d, _ = run(state, "invent")
    steps = [s for p in d["recommendation"]["paths"] for s in p["steps"]]
    assert not any("vendor" in s["text"].lower() for s in steps)          # uncited step dropped
    mtu = next(s for s in steps if "MTU" in s["text"])
    assert mtu["verified"] is False                                      # invented value caught
    assert d["confidence"]["signals"]["G"] < 1.0


def test_insufficient_evidence_forces_low(state):
    d, _ = run(state, "insufficient")
    assert d["confidence"]["band"] == "low" and d["recommendation"]["paths"] == []


def test_llm_error_falls_back_to_evidence_steps(state):
    d, _ = run(state, "error")
    assert d["recommendation"]["paths"] and "G" not in d["confidence"]["signals"]
    assert "LLM unavailable" in d["confidence"]["reason"]


def test_text_sent_to_llm_is_masked(state):
    req = {"title": "VPN keeps disconnecting", "description": VPN["description"] + " Call me on +91 98450 12345 or priya@contoso.com"}
    _, llm = run(state, "good", req)
    assert "98450" not in llm.prompts[0] and "contoso" not in llm.prompts[0]
