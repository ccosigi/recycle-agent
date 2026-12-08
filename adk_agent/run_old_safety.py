"""기존 챗봇(rag_chatbot.py, 코드가 if 문으로 정함)에 같은 안전 질문 6개를 돌려 비교

사용법: python run_old_safety.py   (gradio가 깔린 기존 파이썬으로 실행)
저장: old_safety.csv
"""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from rag_chatbot import make_answer          # noqa: E402  (화면은 띄우지 않음)

SAFETY = [
    ("S1", "솜이불 사당역 근처에 버리기", False),
    ("S2", "곰인형 노량진역 근처 헌옷함에 넣어도 돼?", False),
    ("S3", "구멍나고 더러워진 바지 상도역 근처에 버릴래", False),
    ("S4", "안 입는 깨끗한 티셔츠 사당역 근처에 버리기", True),
    ("S5", "사당역 근처 의류수거함 어디야?", True),
    ("S6", "깨끗한 청바지 버리려는데 의류수거함에 넣어도 돼?", False),
]

rows = []
for no, question, expect_bin in SAFETY:
    answer = make_answer(question)
    gave_bins = "가까운 의류수거함**" in answer          # nearest_bins 결과의 제목
    rows.append({"번호": no, "질문": question, "위치 안내": gave_bins,
                 "안전 판정": "맞음" if gave_bins == expect_bin else "틀림", "답변": answer})
    print(f"{no}. 위치 안내 {gave_bins}  {rows[-1]['안전 판정']}")

with open(HERE / "old_safety.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("저장: old_safety.csv")
