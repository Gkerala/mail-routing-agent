"""블라인드 200건(blind 40 + blind2 160)에서 두 버전을 비교한다. 저장된 결과만 읽고 LLM은 부르지 않는다.

원점수: evaluate.py의 채점 그대로.
보정: 스팸 의심으로 옳게 분류했는데 결과에 '피싱|사기|사칭|스팸' 같은 단어가 없다는 이유만으로 떨어진 것을 통과로 본다.
      화면에 범주 이름 '스팸 의심'이 함께 나오기 때문이다. 결과를 본 뒤에 정한 규칙이라 원점수와 함께 적는다.
"""
import json
import sys
from math import comb
from pathlib import Path

import pandas as pd

HERE = Path(__file__).parent
FILES = {"Claude": "handle_{}_v2.json", "OpenAI": "handle_{}_v2_gpt-6-luna.json"}


def spam_word_only(fault: str) -> bool:
    return fault.startswith("빠짐: ") and "스팸" in fault.removeprefix("빠짐: ").split("|")


def load() -> pd.DataFrame:
    parts = []
    for split in ("blind", "blind2"):
        df = pd.read_csv(HERE / "data" / f"{split}.csv", keep_default_na=False)
        for name, file in FILES.items():
            rows = {r["id"]: r for r in json.loads((HERE / "results" / file.format(split)).read_text(encoding="utf-8"))}
            df[name] = [not rows[i]["faults"] for i in df.id]
            df[name + " 보정"] = [all(rows[i]["route"] == "spam_suspect" and spam_word_only(f) for f in rows[i]["faults"])
                                for i in df.id]
        parts.append(df)
    return pd.concat(parts, ignore_index=True)


def sign_p(a: int, b: int) -> float:
    """한쪽만 통과한 건수 a, b가 우연으로 이만큼 갈릴 확률(양측 부호 검정)."""
    n = a + b
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(a, b) + 1)) / 2**n)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    df = load()
    new = df.split == "blind2"
    groups = {"전체 200": new | ~new, "첫 40": ~new, "새 160": new, "새 160 중 어려움": new & (df.kind == "어려움"),
              "새 160 중 Claude 출제": new & df.id.str.startswith("C"), "새 160 중 GPT 출제": new & df.id.str.startswith("G")}
    for name, mask in groups.items():
        d = df[mask]
        for tag in ("", " 보정"):
            c, o = d["Claude" + tag], d["OpenAI" + tag]
            a, b = int((c & ~o).sum()), int((~c & o).sum())
            print(f"{name}{tag or ' 원점수'}: Claude {c.sum()}/{len(d)}, OpenAI {o.sum()}/{len(d)} | 한쪽만 통과 {a}:{b} | p={sign_p(a, b):.2f}")


if __name__ == "__main__":
    main()
