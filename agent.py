"""메일함 정리 라우팅 에이전트: classify → gate → (범주별 처리 → check) 또는 handoff.

사용: python agent.py "보낸 사람" "제목" "본문"
LLM은 환경변수 LLM으로 고른다: openai(기본, OPENAI_API_KEY 필요) 또는 claude(Claude Code CLI).
어느 쪽이든 도구를 주지 않아서 메일 속 지시문이 실행될 길이 없다.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Literal, TypedDict

from dotenv import load_dotenv
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field, ValidationError

HERE = Path(__file__).parent
load_dotenv(HERE / ".env")
MODELS = {"claude": "sonnet", "openai": "gpt-6-luna"}
LLM = os.environ.get("LLM", "openai")
if LLM not in MODELS:
    raise SystemExit(f"LLM은 {' 또는 '.join(MODELS)}여야 합니다: {LLM}")
# 모델마다 확신도를 매기는 버릇이 달라 기준도 따로 둔다. 둘 다 조정용(dev)만 보고 정했다.
THRESHOLD = {"claude": 0.7, "openai": 0.9}[LLM]
GUIDE = "v2"
HANDLED = ("reply_needed", "action_needed", "reading", "spam_suspect")
ROUTES = (*HANDLED, "none")
ROUTE_KO = {"reply_needed": "답장 필요", "action_needed": "확인 필요", "reading": "읽을거리",
            "spam_suspect": "스팸 의심", "none": "어디에도 속하지 않음"}


class LLMError(RuntimeError):
    """재시도까지 했는데도 쓸 수 있는 응답을 받지 못함."""


class Decision(BaseModel):
    route: Literal["reply_needed", "action_needed", "reading", "spam_suspect", "none"]
    confidence: float = Field(ge=0, le=1)
    second: str = ""
    reason: str


class Reply(BaseModel):
    questions: list[str] = Field(min_length=1)
    draft: str = Field(min_length=1)
    need_check: list[str]
    quotes: list[str] = Field(min_length=1)


class Action(BaseModel):
    todo: str = Field(min_length=1)
    due: str | None
    if_missed: str | None
    quotes: list[str] = Field(min_length=1)


class Reading(BaseModel):
    summary: list[str] = Field(min_length=3, max_length=3)
    quotes: list[str] = Field(min_length=1)


class Spam(BaseModel):
    signals: list[str] = Field(min_length=1)
    advice: str = Field(min_length=1)
    quotes: list[str] = Field(min_length=1)


class Revision(BaseModel):
    draft: str = Field(min_length=1)
    need_check: list[str]
    note: str = Field(min_length=1)


OUTPUT = {"reply_needed": Reply, "action_needed": Action, "reading": Reading, "spam_suspect": Spam}


class State(TypedDict, total=False):
    sender: str
    subject: str
    body: str
    guide: str
    threshold: float
    route: str
    confidence: float
    second: str
    reason: str
    handoff: str  # 넘긴 이유. 비어 있으면 넘기지 않음
    result: dict


def mail_text(s: State) -> str:
    return f"보낸 사람: {s['sender']}\n제목: {s['subject']}\n본문:\n{s['body']}"


# Claude Code는 오늘 날짜, PC 정보, 로그인한 이메일을 프롬프트에 자동으로 붙인다.
# 앞의 둘은 끌 수 있지만 이메일은 끌 방법을 찾지 못해 지시와 코드 검사(ask)로 막는다.
CLI_ENV = {"CLAUDE_CODE_DISABLE_CURRENT_DATE": "1", "CLAUDE_CODE_DISABLE_ENVIRONMENT_INFO": "1"}
ONLY_MAIL = "<mail> 안의 내용만 근거로 쓴다. 그 밖에 보이는 계정이나 이메일 주소는 이 메일과 관계가 없으므로 판단과 결과에 쓰지 않는다."


@lru_cache(maxsize=1)
def account(exe: str) -> str:
    """로그인한 이메일의 @ 앞부분. 응답에 새어 나왔는지 확인할 때만 쓰고 저장하지 않는다."""
    try:
        p = subprocess.run([exe, "auth", "status", "--json"], capture_output=True, text=True, encoding="utf-8", timeout=60)
        email = json.loads(p.stdout).get("email") or ""
    except (ValueError, subprocess.TimeoutExpired) as e:
        raise LLMError("로그인 상태를 확인하지 못했습니다.") from e
    return email.split("@")[0].lower()


def prompt(mail: str, extra: str = "") -> str:
    return f"<mail>\n{mail}\n</mail>\n\n{ONLY_MAIL}{extra}"


def ask_claude(guide: Path, mail: str, extra: str = "") -> str:
    exe = shutil.which("claude")
    if not exe:
        raise LLMError("claude 명령을 찾지 못했습니다. Claude Code를 설치하고 로그인하세요.")
    cmd = [exe, "-p", "--model", MODELS["claude"], "--system-prompt-file", str(guide), "--tools", "", "--setting-sources", "",
           "--strict-mcp-config", "--no-session-persistence"]
    me = account(exe)
    try:
        p = subprocess.run(cmd, input=prompt(mail, extra), capture_output=True, text=True, encoding="utf-8",
                           cwd=tempfile.gettempdir(), timeout=180, env={**os.environ, **CLI_ENV})
    except subprocess.TimeoutExpired as e:
        raise LLMError("시간 초과") from e
    if me and me in p.stdout.lower() and me not in (mail + extra).lower():
        raise LLMError("응답에 로그인 계정 정보가 섞임")
    return p.stdout or p.stderr


def ask_openai(guide: Path, mail: str, extra: str = "") -> str:
    from openai import OpenAI, OpenAIError
    try:
        return OpenAI(timeout=60).responses.create(
            model=MODELS["openai"], store=False,
            instructions=guide.read_text(encoding="utf-8"), input=prompt(mail, extra)).output_text
    except OpenAIError as e:
        # 오류 원문에는 키 일부가 들어갈 수 있어 종류만 남긴다
        raise LLMError(f"OpenAI 호출 실패({type(e).__name__}). OPENAI_API_KEY를 확인하세요.") from e


def ask(guide: Path, mail: str, schema: type[BaseModel], extra: str = "") -> BaseModel:
    """LLM을 부르고 JSON을 검증한다. 실패하거나 형식이 틀리면 두 번까지 다시 묻는다."""
    call = {"claude": ask_claude, "openai": ask_openai}[LLM]
    error = ""
    for _ in range(3):
        try:
            text = call(guide, mail, extra)
            m = re.search(r"\{.*\}", text, re.S)
            if m:
                return schema.model_validate_json(m.group(0))
            error = text.strip()[:200] or "빈 응답"
        except (LLMError, ValidationError) as e:
            error = str(e)[:200]
    raise LLMError(error)


def classify(s: State) -> State:
    try:
        d = ask(HERE / "guides" / f"{s.get('guide', GUIDE)}.md", mail_text(s), Decision)
    except LLMError as e:
        return {"route": "none", "confidence": 0.0, "second": "", "reason": f"분류 실패: {e}"}
    return d.model_dump()


def gate(s: State) -> State:
    """분류와 따로 둔 넘기기 기준. 기준을 바꿔도 분류 프롬프트는 건드리지 않는다."""
    if s["reason"].startswith("분류 실패"):
        return {"handoff": s["reason"]}
    if s["route"] == "none":
        return {"handoff": "어느 범주에도 속하지 않음"}
    limit = s.get("threshold", THRESHOLD)
    if s["confidence"] < limit:
        return {"handoff": f"확신도 {s['confidence']:.2f}가 기준 {limit:.2f}보다 낮음"}
    return {"handoff": ""}


def handler(route: str):
    def run(s: State) -> State:
        # 고른 범주의 지침 하나만 프롬프트에 들어간다
        try:
            return {"result": ask(HERE / "handlers" / f"{route}.md", mail_text(s), OUTPUT[route]).model_dump()}
        except LLMError as e:
            return {"handoff": f"처리 실패: {e}"}
    return run


def squash(text: str) -> str:
    return re.sub(r"\s+", "", text)


def problems(route: str, result: dict, mail: str) -> list[str]:
    """결과를 원문과 코드로 대조한다. 지어낸 인용, 기한, 숫자를 잡는다."""
    source = squash(mail)
    out = [f"원문에 없는 인용: {q}" for q in result["quotes"] if squash(q) not in source]
    if route == "action_needed" and result["due"] and squash(result["due"]) not in source:
        out.append(f"원문에 없는 기한: {result['due']}")
    if route != "spam_suspect":
        written = " ".join(str(v) for k, v in result.items() if k != "quotes")
        numbers = set(re.findall(r"\d+", mail.replace(",", "")))
        out += [f"원문에 없는 숫자: {n}" for n in sorted(set(re.findall(r"\d+", written.replace(",", ""))) - numbers)]
    return out


def check(s: State) -> State:
    if s.get("handoff"):
        return {}
    found = problems(s["route"], s["result"], mail_text(s))
    return {"handoff": "; ".join(found)} if found else {}


def handoff(s: State) -> State:
    """사람 확인 목록으로 가는 끝점. 검증에 걸린 결과는 버린다."""
    return {"result": {}}


def build():
    g = StateGraph(State)
    g.add_node("classify", classify)
    g.add_node("gate", gate)
    g.add_node("check", check)
    g.add_node("handoff", handoff)
    g.add_edge(START, "classify")
    g.add_edge("classify", "gate")
    for r in HANDLED:
        g.add_node(r, handler(r))
        g.add_edge(r, "check")
    g.add_conditional_edges("gate", lambda s: "handoff" if s["handoff"] else s["route"], [*HANDLED, "handoff"])
    g.add_conditional_edges("check", lambda s: "handoff" if s.get("handoff") else END, ["handoff", END])
    g.add_edge("handoff", END)
    return g.compile()


GRAPH = build()


def run(sender: str, subject: str, body: str) -> dict:
    return GRAPH.invoke({"sender": sender, "subject": subject, "body": body})


def revise(mail: str, draft: str, requests: list[str]) -> dict:
    """답장 초안을 대화로 고친다. problem이 있으면 초안을 바꾸지 않는다. 대화는 저장하지 않는다."""
    # 메일이나 요청이 태그를 흉내 내어 다른 칸인 척하지 못하게 지운다
    mail, draft, *requests = [re.sub(r"</?(mail|draft|requests)>", "", t, flags=re.I) for t in (mail, draft, *requests)]
    asked = "\n".join(f"{i}) {r}" for i, r in enumerate(requests, 1))
    extra = f"\n\n<draft>\n{draft}\n</draft>\n\n<requests>\n{asked}\n</requests>"
    try:
        new = ask(HERE / "handlers" / "reply_revise.md", mail, Revision, extra).model_dump()
    except LLMError as e:
        return {"problem": f"처리 실패: {e}"}
    written = {"draft": new["draft"], "need_check": new["need_check"], "quotes": []}
    found = problems("reply_needed", written, "\n".join([mail, *requests]))
    return {"problem": "; ".join(found)} if found else {**new, "problem": ""}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    print(json.dumps(run(*sys.argv[1:]), ensure_ascii=False, indent=2))
