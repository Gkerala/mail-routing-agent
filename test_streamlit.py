"""공개 데모 화면 검사. LLM을 부르지 않는다."""
import pytest
from streamlit.testing.v1 import AppTest

import agent

DRAFT = {"questions": ["가능한가요"], "draft": "처음 초안", "need_check": [], "quotes": ["가능한가요"]}


@pytest.fixture
def page(monkeypatch):
    calls = []

    def run(**mail):
        calls.append(mail)
        return {"route": "reply_needed", "confidence": 0.95, "second": "", "reason": "<b>이유</b>", "handoff": "", "result": DRAFT}

    def revise(mail, draft, requests):
        calls.append((draft, requests))
        return {"problem": "원문에 없는 숫자: 9"} if requests[-1] == "거절" else {
            "problem": "", "draft": draft + "+", "need_check": [], "note": "고침"}
    monkeypatch.setattr(agent, "run", run)
    monkeypatch.setattr(agent, "revise", revise)
    import streamlit
    streamlit.cache_resource.clear()
    at = AppTest.from_file("streamlit_app.py", default_timeout=30).run()
    at.calls = calls
    return at


def submit(at):
    return next(b for b in at.button if b.label == "분류하고 처리하기").click().run()


def test_chat_keeps_history_and_draft(page):
    page.button[0].click().run()
    submit(page)
    for text in ("짧게", "거절", "정중하게"):
        page.chat_input[0].set_value(text).run()
    assert not page.exception
    # 거절된 요청은 기록에서 빠지고 초안도 그대로다
    assert page.calls[1:] == [("처음 초안", ["짧게"]), ("처음 초안+", ["짧게", "거절"]), ("처음 초안+", ["짧게", "정중하게"])]


def test_empty_body_does_not_call_llm(page):
    submit(page)
    assert page.calls == [] and "본문" in page.error[0].value


def test_usage_limit_stops_calls(page):
    page.button[0].click().run()
    page.session_state["used"] = 19
    submit(page)
    submit(page)
    assert len(page.calls) == 1 and "한도" in page.error[0].value


def test_daily_limit_is_shared_by_visitors(page):
    page.button[0].click().run()
    for _ in range(50):
        page.session_state["used"] = 0  # 매번 새로 접속한 것처럼
        submit(page)
    assert len(page.calls) == 50 and not page.error
    page.session_state["used"] = 0
    submit(page)
    assert len(page.calls) == 50 and "한도" in page.error[0].value
