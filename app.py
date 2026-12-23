"""데모 화면. 실행: python app.py → http://127.0.0.1:8000 (이 PC에서만 열린다)"""
from pathlib import Path
from typing import Annotated

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from starlette.middleware.trustedhost import TrustedHostMiddleware

import agent

app = FastAPI(title="메일함 정리 라우팅 에이전트")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])


class Mail(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    sender: str = Field(default="", max_length=200)
    subject: str = Field(default="", max_length=300)
    body: str = Field(min_length=1, max_length=5000)


class Chat(Mail):
    draft: str = Field(min_length=1, max_length=5000)
    requests: list[Annotated[str, StringConstraints(min_length=1, max_length=500)]] = Field(min_length=1, max_length=10)


@app.get("/")
def page() -> FileResponse:
    return FileResponse(Path(__file__).parent / "index.html")


@app.post("/api/route")
def route(mail: Mail) -> dict:
    s = agent.run(**mail.model_dump())
    return {**{k: s[k] for k in ("route", "confidence", "reason", "handoff", "result")},
            "route_ko": agent.ROUTE_KO[s["route"]], "second_ko": agent.ROUTE_KO.get(s["second"], ""),
            "threshold": agent.THRESHOLD, "model": agent.MODELS[agent.LLM]}


@app.post("/api/revise")
def revise(chat: Chat) -> dict:
    mail = agent.mail_text(chat.model_dump(include={"sender", "subject", "body"}))
    return agent.revise(mail, chat.draft, chat.requests)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
