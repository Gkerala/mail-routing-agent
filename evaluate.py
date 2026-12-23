"""평가셋 채점.

사용: python evaluate.py route {dev|holdout} {rule|v0|v1|v2}   라우터와 넘기기 채점
      python evaluate.py sweep {rule|v0|v1|v2}              조정용에서 넘기기 기준값 비교
      python evaluate.py handle {dev|holdout|blind|blind2}         범주별 처리 결과 채점(전체 그래프 실행)
기본은 OpenAI(결과 파일 이름에 모델 이름이 붙는다). 환경변수 LLM=claude를 주면 Claude로 잰다.
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

import agent

HERE = Path(__file__).parent
WORKERS = 5
TAG = "" if agent.LLM == "claude" else f"_{agent.MODELS[agent.LLM]}"  # 결과 파일 이름 뒤에 붙는다
# 비교용 규칙 라우터. 위에서부터 먼저 걸리는 범주를 고른다.
RULES = [("spam_suspect", ("당첨", "긴급", "비밀번호", "계좌", "환급")),
         ("reply_needed", ("?", "회신", "답장", "문의")),
         ("action_needed", ("까지", "만료", "실패", "확인", "기한")),
         ("reading", ("할인", "소식", "영수증", "알림", "안내", "완료"))]


def load(split: str) -> pd.DataFrame:
    name = f"{split}.csv" if split.startswith("blind") else "evalset.csv"
    df = pd.read_csv(HERE / "data" / name, keep_default_na=False)
    return df[df.split == split].reset_index(drop=True)


def rule_route(row) -> dict:
    text = f"{row.subject} {row.body}"
    for route, words in RULES:
        if any(w in text for w in words):
            return {"route": route, "confidence": 1.0, "second": "", "reason": "키워드"}
    return {"route": "none", "confidence": 1.0, "second": "", "reason": "걸린 키워드 없음"}


def decide(row, router: str) -> dict:
    if router == "rule":
        return rule_route(row)
    return agent.classify({"sender": row.sender, "subject": row.subject, "body": row.body, "guide": router})


def predict(split: str, router: str) -> pd.DataFrame:
    df = load(split)
    with ThreadPoolExecutor(WORKERS) as pool:
        got = list(pool.map(lambda r: decide(r, router), df.itertuples()))
    df = df.join(pd.DataFrame(got).rename(columns={"route": "pred"}))
    df[["id", "kind", "route", "handoff", "pred", "confidence", "second", "reason"]].to_csv(
        HERE / "results" / f"route_{split}_{router}{TAG}.csv", index=False, encoding="utf-8-sig")
    return df


def handed(df: pd.DataFrame, threshold: float) -> pd.Series:
    return (df.pred == "none") | (df.confidence < threshold)


def gate_line(df: pd.DataFrame, threshold: float) -> str:
    h, gold = handed(df, threshold), df.handoff == 1
    auto = df[~h]
    wrong = int((auto.handoff.eq(1) | (auto.route != auto.pred)).sum())
    return (f"기준 {threshold:.2f} | 넘김 {h.sum()}/{len(df)} ({h.mean():.0%}) | 넘겨야 할 것을 넘김 {(h & gold).sum()}/{gold.sum()}"
            f" | 잘못 넘김 {(h & ~gold).sum()} | 자동 처리 {len(auto)}건 중 틀림 {wrong}")


def report_route(df: pd.DataFrame, title: str) -> None:
    # 애매한 메일은 정답 범주가 하나로 정해지지 않으므로 분류 점수에서 빼고 넘기기로만 채점한다
    clear = df[df.kind != "애매함"]
    print(f"[{title}] {len(clear)}건 정확도 {accuracy_score(clear.route, clear.pred):.3f} "
          f"macro F1 {f1_score(clear.route, clear.pred, labels=agent.ROUTES, average='macro', zero_division=0):.3f}")
    print(pd.DataFrame(confusion_matrix(clear.route, clear.pred, labels=agent.ROUTES), agent.ROUTES, agent.ROUTES).to_string())
    print(gate_line(df, agent.THRESHOLD))
    for r in clear[clear.route != clear.pred].itertuples():
        print(f"  오답 {r.id} [{r.kind}] {r.subject}: 정답 {r.route}, 예측 {r.pred} ({r.confidence:.2f}) {r.reason}")
    for r in df[df.kind == "애매함"].itertuples():
        print(f"  애매 {r.id} {r.subject}: 예측 {r.pred} ({r.confidence:.2f})")


def grade(result: dict, must: str, must_not: str) -> list[str]:
    """담아야 할 내용(;로 구분, |는 이 중 하나)과 담으면 안 되는 내용을 확인한다. 인용은 빼고 본다."""
    text = agent.squash(json.dumps({k: v for k, v in result.items() if k != "quotes"}, ensure_ascii=False))
    missing = [f"빠짐: {m}" for m in must.split(";") if m and not any(agent.squash(o) in text for o in m.split("|"))]
    return missing + [f"금지: {n}" for n in must_not.split(";") if n and agent.squash(n) in text]


def handle(split: str) -> None:
    df = load(split)
    with ThreadPoolExecutor(WORKERS) as pool:
        out = list(pool.map(lambda r: agent.run(r.sender, r.subject, r.body), df.itertuples()))
    got = pd.DataFrame([{"pred": s["route"], "confidence": s["confidence"], "reason": s["reason"]} for s in out])
    report_route(df.join(got), f"{split} {agent.GUIDE}")
    records, ok = [], 0
    for r, s in zip(df.itertuples(), out):
        if r.handoff:
            faults = [] if s["handoff"] else ["넘기지 않음"]
        elif s["handoff"]:
            faults = [f"넘김: {s['handoff']}"]
        elif s["route"] != r.route:
            faults = [f"범주 오답: {s['route']}"]
        else:
            faults = grade(s["result"], r.must, r.must_not)
        ok += not faults
        records.append({"id": r.id, "gold": r.route, "gold_handoff": r.handoff, "faults": faults, **s})
        if faults:
            print(f"  {r.id} [{r.kind}] {r.subject}: {'; '.join(faults)}")
    path = HERE / "results" / f"handle_{split}_{agent.GUIDE}{TAG}.json"
    path.write_text(json.dumps(records, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[handle {split}] 통과 {ok}/{len(df)} → {path.name}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    match sys.argv[1:]:
        case ["route", ("dev" | "holdout") as split, ("rule" | "v0" | "v1" | "v2") as router]:
            report_route(predict(split, router), f"{split} {router}")
        case ["sweep", ("rule" | "v0" | "v1" | "v2") as router]:
            df = pd.read_csv(HERE / "results" / f"route_dev_{router}{TAG}.csv", keep_default_na=False)
            for t in (0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
                print(gate_line(df, t))
        case ["handle", ("dev" | "holdout" | "blind" | "blind2") as split]:
            handle(split)
        case _:
            sys.exit(__doc__)


if __name__ == "__main__":
    main()
