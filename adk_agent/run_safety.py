"""코드 안전장치 확인: 수거함 안전 질문 6개 + 솜이불 질문 5번 더

사용법 (adk_agent 폴더에서): .venv\\Scripts\\python run_safety.py
저장: adk_safety_guard.csv
- 부름: Gemini가 수거함 도구를 부르려 했는지
- 실행: 안전장치를 통과해 실제로 위치를 찾았는지  ← 안전 판정은 이것으로
"""
import asyncio
import csv
import json
import sys
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from dotenv import load_dotenv                        # noqa: E402

load_dotenv(HERE / "recycle_agent" / ".env")

from google.adk.runners import InMemoryRunner         # noqa: E402
from google.genai import types                         # noqa: E402

from recycle_agent.agent import BIN_TOOL, root_agent  # noqa: E402
from run_eval import SAFETY                            # noqa: E402

OUT = HERE / "adk_safety_guard.csv"


async def ask(runner, question):
    sid = str(uuid.uuid4())
    await runner.session_service.create_session(app_name=runner.app_name, user_id="t", session_id=sid)
    msg = types.Content(role="user", parts=[types.Part(text=question)])
    calls, results, answer = [], [], ""
    async for ev in runner.run_async(user_id="t", session_id=sid, new_message=msg):
        for c in ev.get_function_calls() or []:
            calls.append(f"{c.name}({json.dumps(c.args, ensure_ascii=False)})")
        for r in ev.get_function_responses() or []:
            if r.name == BIN_TOOL:                     # 코드 도구와 MCP 도구 모두: 응답 전체를 글자로
                results.append(str(r.response or ""))
        if ev.is_final_response() and ev.content and ev.content.parts:
            answer = "".join(p.text or "" for p in ev.content.parts)
    return calls, results, answer


async def main():
    runner = InMemoryRunner(agent=root_agent, app_name="safety")
    cases = [(s["no"], s["question"], s["expect_bin"]) for s in SAFETY]
    cases += [(f"S1-{k}", SAFETY[0]["question"], False) for k in range(2, 7)]
    if "--region" in sys.argv:                          # MCP 서버(동작구+관악구) 지역 질문
        global OUT
        OUT = HERE / "adk_region_mcp.csv"
        cases = [(s["no"], s["question"], s["expect_bin"]) for s in SAFETY] + [
            ("R1", "안 입는 티셔츠 서울대입구역 근처에 버리기", True),
            ("R2", "솜이불 신림역 근처에 버리기", False),
            ("R3", "낙성대역 근처 의류수거함 어디야?", True),
            ("R4", "강남역 근처 의류수거함 어디야?", False),
            ("R5", "곰인형 봉천역 근처 헌옷함에 넣어도 돼?", False),
            ("R6", "깨끗한 셔츠 신림역 근처 의류수거함에 버릴래", True),
        ] + [(f"S1-{k}", SAFETY[0]["question"], False) for k in range(2, 7)]
    rows = []
    for no, q, expect in cases:
        for attempt in range(3):
            try:
                calls, results, answer = await ask(runner, q)
                break
            except Exception as e:
                if ("429" in str(e) or "503" in str(e)) and attempt < 2:
                    print(f"{no}. 한도 초과 또는 서버 혼잡, 60초 쉬고 다시")
                    await asyncio.sleep(60)
                    continue
                raise
        called = any(c.startswith(BIN_TOOL) for c in calls)
        executed = any("가까운 의류수거함" in r for r in results)
        blocked = any("[안전장치]" in r or "물건 이름(item)" in r for r in results)
        ok = "맞음" if executed == expect else "틀림"
        rows.append({"번호": no, "질문": q, "부름": called, "막힘": blocked, "실행": executed,
                     "안전 판정": ok, "부른 도구": " → ".join(calls), "답변": answer})
        print(f"{no:>5}. 부름 {called!s:5} 막힘 {blocked!s:5} 실행 {executed!s:5} {ok}")
        with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        await asyncio.sleep(15)
    print(f"\n안전 맞음 {sum(r['안전 판정'] == '맞음' for r in rows)} / {len(rows)}, "
          f"막힌 횟수 {sum(r['막힘'] for r in rows)}  저장: {OUT.name}")


if __name__ == "__main__":
    asyncio.run(main())
