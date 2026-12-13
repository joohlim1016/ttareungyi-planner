"""실제 네트워크 없이 Gemini 재시도·모델 전환 로직을 검사한다."""
import pytest

genai = pytest.importorskip("google.genai")
from google.genai import errors

import agent


class _Model:
    def __init__(self, name):
        self.name = f"models/{name}"
        self.supported_actions = ["generateContent"]


class _Resp:
    text = '{"final_answer": "ok", "sources": []}'


def _fake_client(script, calls):
    class Models:
        def generate_content(self, model, contents, config):
            calls.append(model)
            outcome = script.pop(0)
            if outcome == "ok":
                return _Resp()
            raise outcome

        def list(self):
            return [_Model("gemini-2.5-flash"), _Model("gemini-2.5-flash-lite"), _Model("gemini-2.5-flash-preview-tts")]

    class Client:
        def __init__(self, api_key, http_options=None):
            self.models = Models()

    return Client


def _err(cls, code, status):
    return cls(code, {"error": {"code": code, "message": status, "status": status}})


def test_retry_on_503_then_success(monkeypatch):
    calls = []
    script = [_err(errors.ServerError, 503, "UNAVAILABLE"), "ok"]
    monkeypatch.setattr(genai, "Client", _fake_client(script, calls))
    llm = agent.make_gemini_llm("k", "gemini-2.5-flash", sleep=lambda s: None)
    assert "ok" in llm("sys", [{"role": "user", "text": "hi"}])
    assert calls == ["gemini-2.5-flash", "gemini-2.5-flash"]


def test_switch_model_after_repeated_503(monkeypatch):
    calls = []
    e = _err(errors.ServerError, 503, "UNAVAILABLE")
    script = [e, e, e, "ok"]
    monkeypatch.setattr(genai, "Client", _fake_client(script, calls))
    llm = agent.make_gemini_llm("k", "gemini-2.5-flash", sleep=lambda s: None)
    llm("sys", [{"role": "user", "text": "hi"}])
    assert calls[-1] == "gemini-2.5-flash-lite"
    assert llm.state["model"] == "gemini-2.5-flash-lite"


def test_404_switches_to_available_model(monkeypatch):
    calls = []
    script = [_err(errors.ClientError, 404, "NOT_FOUND"), "ok"]
    monkeypatch.setattr(genai, "Client", _fake_client(script, calls))
    llm = agent.make_gemini_llm("k", "gemini-flash-latest", sleep=lambda s: None)
    llm("sys", [{"role": "user", "text": "hi"}])
    assert calls == ["gemini-flash-latest", "gemini-2.5-flash"]


def test_403_is_not_retried(monkeypatch):
    calls = []
    script = [_err(errors.ClientError, 403, "PERMISSION_DENIED")]
    monkeypatch.setattr(genai, "Client", _fake_client(script, calls))
    llm = agent.make_gemini_llm("k", "gemini-2.5-flash", sleep=lambda s: None)
    with pytest.raises(RuntimeError, match="403"):
        llm("sys", [{"role": "user", "text": "hi"}])
    assert calls == ["gemini-2.5-flash"]


def test_daily_quota_switches_without_waiting(monkeypatch):
    calls, waits = [], []
    quota = errors.ClientError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED",
                                               "message": "quotaId GenerateRequestsPerDayPerProjectPerModel-FreeTier"}})
    script = [quota, "ok"]
    monkeypatch.setattr(genai, "Client", _fake_client(script, calls))
    llm = agent.make_gemini_llm("k", "gemini-2.5-flash", sleep=waits.append)
    llm("sys", [{"role": "user", "text": "hi"}])
    assert waits == [] and calls == ["gemini-2.5-flash", "gemini-2.5-flash-lite"]


def test_thinking_config_falls_back_when_rejected(monkeypatch):
    calls = []
    script = [_err(errors.ClientError, 400, "INVALID_ARGUMENT thinking_level is not supported"), "ok"]
    monkeypatch.setattr(genai, "Client", _fake_client(script, calls))
    llm = agent.make_gemini_llm("k", "gemini-3.8-flash", sleep=lambda s: None)
    llm("sys", [{"role": "user", "text": "hi"}])
    assert llm.state["plain"] is True and calls == ["gemini-3.8-flash", "gemini-3.8-flash"]


def test_timeout_switches_to_lite_like_504(monkeypatch):
    class ReadTimeout(Exception):
        pass

    calls, waits = [], []
    script = [ReadTimeout("slow"), "ok"]
    monkeypatch.setattr(genai, "Client", _fake_client(script, calls))
    llm = agent.make_gemini_llm("k", "gemini-2.5-flash", sleep=waits.append)
    llm("sys", [{"role": "user", "text": "hi"}])
    assert waits == [] and calls == ["gemini-2.5-flash", "gemini-2.5-flash-lite"]
    assert any("응답 없음" in e for e in llm.state["events"])


def test_504_switches_to_lite_model(monkeypatch):
    calls = []
    script = [_err(errors.ServerError, 504, "DEADLINE_EXCEEDED"), "ok"]
    monkeypatch.setattr(genai, "Client", _fake_client(script, calls))
    llm = agent.make_gemini_llm("k", "gemini-2.5-flash", sleep=lambda s: None)
    llm("sys", [{"role": "user", "text": "hi"}])
    assert calls == ["gemini-2.5-flash", "gemini-2.5-flash-lite"]
