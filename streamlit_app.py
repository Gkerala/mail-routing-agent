"""인터넷에 공개하는 데모 화면(Streamlit Community Cloud). 실행: streamlit run streamlit_app.py

분류와 처리는 agent.py를 그대로 쓴다. 누가 쓰든 배포한 사람의 API 키로 요금이 나가므로 횟수를 제한한다.
"""
from datetime import date
from html import escape

import streamlit as st

st.set_page_config(page_title="메일함 정리 라우팅 에이전트", page_icon="📮")
st.secrets.load_if_toml_exists()  # 배포 설정에 넣은 키를 환경변수로 올린다

import agent  # noqa: E402  (키를 올린 뒤에 불러야 LLM 설정이 반영된다)

PER_VISIT, PER_DAY, TURNS = 20, 200, 10
DONE = {"reply_needed": "답장 초안을 썼습니다", "action_needed": "할 일로 바꿨습니다",
        "reading": "세 줄로 요약했습니다", "spam_suspect": "위험 신호를 정리했습니다"}
FIELD = {"questions": "상대가 물은 것", "draft": "답장 초안", "need_check": "보내기 전에 채울 것", "todo": "할 일", "due": "기한",
         "if_missed": "하지 않으면", "summary": "세 줄 요약", "signals": "위험 신호", "advice": "이렇게 하세요", "quotes": "근거로 쓴 원문"}
SAMPLES = {
    "답장 필요": ("문모임 <moon@club.example>", "발표 부탁", "1월 모임에서 20분 정도 발표해 주실 수 있을까요? 주제는 자유입니다. 가능 여부를 알려 주세요."),
    "확인 필요": ("한빛수영장 <noreply@hanbit-pool.example>", "1월 수영 강습 등록 안내", "신청하신 1월 수영 강습은 12월 29일까지 안내 창구에서 등록을 마쳐야 합니다. 등록하지 않으면 자리가 다음 대기자에게 넘어갑니다. 발신 전용 메일입니다."),
    "읽을거리": ("동네서점 <news@bookshop.example>", "이달의 새 책", "이번 달에는 에세이 4권과 소설 2권이 들어왔습니다. 1월 3일에는 문을 열지 않습니다."),
    "스팸 의심": ("계정보안 <alert@secure-check.example>", "[긴급] 계정 잠김", "1시간 안에 http://secure-check.example 에서 비밀번호와 카드 번호를 입력하지 않으면 계정이 삭제됩니다."),
    "애매함": ("현우 <hw@mail.example>", "저번 건", "저번에 말한 거 그대로 하면 되지"),
}


@st.cache_resource
def usage() -> dict:
    # ponytail: 앱이 다시 켜지면 0부터 센다. 최종 방어선은 OpenAI 쪽 지출 한도다
    return {"day": None, "count": 0}


def allowed() -> bool:
    """LLM을 부르기 직전에 한 번 센다. 한도를 넘으면 부르지 않는다."""
    total, mine = usage(), st.session_state.get("used", 0)
    if total["day"] != date.today():
        total.update(day=date.today(), count=0)
    if mine >= PER_VISIT or total["count"] >= PER_DAY:
        st.error("사용 한도에 도달했습니다. 저장소를 내려받으면 자기 키로 제한 없이 실행할 수 있습니다.")
        return False
    total["count"] += 1
    st.session_state.used = mine + 1
    return True


def plain(text: str) -> None:
    """메일과 LLM 결과는 글자로만 보여 준다. 마크다운의 링크나 이미지로 해석되지 않게 한다."""
    st.html(f'<div style="white-space:pre-wrap;overflow-wrap:anywhere">{escape(str(text))}</div>')


def fill(sample: tuple) -> None:
    st.session_state.update(zip(("sender", "subject", "body"), sample))


def show(s: dict) -> None:
    if s["handoff"]:
        st.warning("사람에게 넘김: 처리하지 않았습니다")
    else:
        st.success("자동 처리: " + DONE[s["route"]])
    st.subheader("고른 범주: " + agent.ROUTE_KO[s["route"]])
    plain(s["reason"])
    st.progress(s["confidence"], f"확신도 {s['confidence']:.2f} (기준 {agent.THRESHOLD:.2f})")
    second = agent.ROUTE_KO.get(s["second"])
    st.caption((f"두 번째 후보: {second} · " if second else "") + f"모델: {agent.MODELS[agent.LLM]}")
    if s["handoff"]:
        st.markdown("**넘긴 이유**")
        plain(s["handoff"])
    for key, value in s["result"].items():
        if value == []:
            continue
        st.markdown(f"**{FIELD[key]}**")
        plain("\n".join(f"• {v}" for v in value) if isinstance(value, list) else value or "메일에 없음")


def chat(mail: str) -> None:
    """답장 초안을 대화로 고친다. 대화는 이 접속에만 남는다."""
    state = st.session_state
    st.markdown("**초안에 대해 이어서 말하기**")
    for said, out in state.log:
        with st.chat_message("user"):
            plain(said)
        with st.chat_message("assistant"):
            if out["problem"]:
                plain("초안을 바꾸지 않았습니다. " + out["problem"])
                continue
            plain(out["note"])
            st.divider()
            plain(out["draft"])
            if out["need_check"]:
                plain("보내기 전에 채울 것: " + ", ".join(out["need_check"]))
    asked = [said for said, out in state.log if not out["problem"]]
    text = st.chat_input("예: 더 정중하게 바꿔 줘", max_chars=500, disabled=len(asked) >= TURNS)
    if text and text.strip() and allowed():
        with st.spinner("고치는 중입니다."):
            out = agent.revise(mail, state.draft, [*asked, text.strip()])
        state.draft = out.get("draft", state.draft)
        state.log = [*state.log, (text.strip(), out)]
        st.rerun()


st.title("메일함 정리 라우팅 에이전트")
st.write("메일이 어느 범주에 속하는지 먼저 고르고, 고른 범주에 맞는 방식으로 처리합니다. 애매한 메일은 처리하지 않고 사람에게 넘깁니다.")
st.info("넣은 글은 OpenAI로 전송됩니다. 실제 메일이나 개인 정보는 넣지 마세요. "
        f"한 번 접속하면 {PER_VISIT}번까지 쓸 수 있습니다.")
for column, (name, sample) in zip(st.columns(len(SAMPLES)), SAMPLES.items()):
    column.button(name, on_click=fill, args=(sample,), width="stretch")
with st.form("mail_form"):
    sender = st.text_input("보낸 사람", key="sender", max_chars=200)
    subject = st.text_input("제목", key="subject", max_chars=300)
    body = st.text_area("본문", key="body", max_chars=5000, height=150)
    go = st.form_submit_button("분류하고 처리하기", type="primary", width="stretch")
if go:
    mail = {"sender": sender.strip(), "subject": subject.strip(), "body": body.strip()}
    if not mail["body"]:
        st.error("본문을 넣어 주세요.")
    elif allowed():
        with st.spinner("처리하는 중입니다. 보통 몇 초 걸립니다."):
            done = agent.run(**mail)
        st.session_state.update(done=done, mail=agent.mail_text(mail), draft=done["result"].get("draft"), log=[])
if "done" in st.session_state:
    show(st.session_state.done)
    if st.session_state.draft:
        chat(st.session_state.mail)
