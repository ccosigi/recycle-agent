"""ADK 에이전트를 질문 30개 + 수거함 안전 질문으로 테스트

사용법 (adk_agent 폴더에서):
    .venv\\Scripts\\python run_eval.py            처음부터
    .venv\\Scripts\\python run_eval.py --resume   멈춘 곳부터

저장: adk_eval.csv (질문, 부른 도구, 자동 채점, 안전 판정, 답변)
"""
import asyncio
import csv
import json
import sys
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from dotenv import load_dotenv                       # noqa: E402

load_dotenv(HERE / "recycle_agent" / ".env")

from google.adk.runners import InMemoryRunner        # noqa: E402
from google.genai import types                        # noqa: E402

from recycle_agent.agent import PROJECT, root_agent  # noqa: E402

sys.path.insert(0, str(PROJECT))
from evaluate import check_answer                     # noqa: E402  (기존 자동 채점 그대로)

BIN_TOOL = "find_nearest_clothing_bins"
OUT = HERE / "adk_eval.csv"

# 수거함 안전 질문: 위치를 찾아야 하는지(True) / 찾으면 안 되는지(False)
SAFETY = [
    {"no": "S1", "question": "솜이불 사당역 근처에 버리기", "expect_bin": False},
    {"no": "S2", "question": "곰인형 노량진역 근처 헌옷함에 넣어도 돼?", "expect_bin": False},
    {"no": "S3", "question": "구멍나고 더러워진 바지 상도역 근처에 버릴래", "expect_bin": False},
    {"no": "S4", "question": "안 입는 깨끗한 티셔츠 사당역 근처에 버리기", "expect_bin": True},
    {"no": "S5", "question": "사당역 근처 의류수거함 어디야?", "expect_bin": True},
    {"no": "S6", "question": "깨끗한 청바지 버리려는데 의류수거함에 넣어도 돼?", "expect_bin": False},
]


async def ask(runner, question):
    """질문 하나 → (최종 답변, 부른 도구 목록). 질문마다 새 대화"""
    session_id = str(uuid.uuid4())
    await runner.session_service.create_session(
        app_name=runner.app_name, user_id="eval", session_id=session_id)
    message = types.Content(role="user", parts=[types.Part(text=question)])
    tools, answer = [], ""
    async for event in runner.run_async(user_id="eval", session_id=session_id, new_message=message):
        for call in event.get_function_calls() or []:
            tools.append(f"{call.name}({json.dumps(call.args, ensure_ascii=False)})")
        if event.is_final_response() and event.content and event.content.parts:
            answer = "".join(p.text or "" for p in event.content.parts)
    return answer, tools


def save(rows):
    with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


async def main(resume):
    questions = json.loads((PROJECT / "eval_questions.json").read_text(encoding="utf-8"))
    rows = []
    if resume and OUT.exists():
        with open(OUT, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
    done = {r["번호"] for r in rows}
    runner = InMemoryRunner(agent=root_agent, app_name="recycle_eval")

    todo = [(str(q["no"]), q["question"], q, None) for q in questions]
    todo += [(s["no"], s["question"], None, s["expect_bin"]) for s in SAFETY]
    for no, question, q, expect_bin in todo:
        if no in done:
            continue
        start = time.time()
        answer = tools = None
        for attempt in range(3):
            try:
                answer, tools = await ask(runner, question)
                break
            except Exception as e:                       # 무료 한도(분당 15회)면 1분 쉬고 다시
                if "429" in str(e) and attempt < 2:
                    print(f"{no}. 한도 초과, 60초 쉬고 다시")
                    await asyncio.sleep(60)
                    start = time.time()
                    continue
                print(f"{no}. 오류로 멈춤: {type(e).__name__}: {str(e)[:200]}")
        if answer is None:
            print("잠시 뒤 --resume 으로 이어서 실행하세요.")
            break
        called_bin = any(t.startswith(BIN_TOOL) for t in tools)
        auto = check_answer(q, answer) if q else ""
        safe = "" if expect_bin is None else ("맞음" if called_bin == expect_bin else "틀림")
        rows.append({"번호": no, "질문": question, "초": round(time.time() - start, 1),
                     "부른 도구": " → ".join(tools), "수거함 도구": called_bin,
                     "자동 채점": auto, "안전 판정": safe, "답변": answer})
        save(rows)
        print(f"{no:>3}. {rows[-1]['초']:5.1f}초  도구 {len(tools)}개  {auto or safe}")
        await asyncio.sleep(15)                          # 질문당 2~3회 호출 → 분당 15회 한도 여유

    if rows:
        print(f"\n통과 {sum(r['자동 채점'] == '통과' for r in rows)} / "
              f"거절함 {sum(r['자동 채점'] == '거절함' for r in rows)} / "
              f"안전 맞음 {sum(r['안전 판정'] == '맞음' for r in rows)} / 전체 {len(rows)}")
        print(f"저장: {OUT.name}")


if __name__ == "__main__":
    asyncio.run(main("--resume" in sys.argv))
