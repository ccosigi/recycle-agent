"""사진 기능을 빼도 에이전트가 동작하는지 시험

사용법 (adk_agent 폴더에서): .venv\\Scripts\\python run_photo_toggle.py <off|broken|on> <사진 폴더>
- off:    PHOTO_FEATURE=off (사진 서버를 연결하지 않음)
- broken: 사진 기능은 켜져 있지만 판별 서버가 켜지지 않는 상황 (없는 서버 파일 경로)
- on:     지금과 같은지 확인
저장: adk_photo_toggle_<모드>.csv
"""
import asyncio
import csv
import os
import sys
from pathlib import Path

MODE = sys.argv[1]
PIC = Path(sys.argv[2])
if MODE == "off":
    os.environ["PHOTO_FEATURE"] = "off"
elif MODE == "broken":
    os.environ["PHOTO_FEATURE"] = "on"
    os.environ["VISION_SERVER"] = str(Path(__file__).parent / "no_such_server.py")
else:
    os.environ["PHOTO_FEATURE"] = "on"

import run_photo as rp                                                     # noqa: E402
from google.genai import types                                             # noqa: E402
from recycle_agent.agent import IMAGE_DIR, VISION_READY, root_agent       # noqa: E402
from google.adk.runners import InMemoryRunner                             # noqa: E402

PHOTO = "티셔츠_깨끗.jpg" if MODE != "on" else "유리병_박카스.jpg"
# 사진을 못 쓰면 사용자가 글로 다시 말하는 상황
TEXT_REPLY = "깨끗한 티셔츠예요. 다시 입을 수 있어요."


async def main():
    runner = InMemoryRunner(agent=root_agent, app_name="toggle")
    print("도구:", [getattr(t, "name", type(t).__name__) for t in root_agent.tools])
    rows = []
    data = (PIC / PHOTO).read_bytes()
    parts = [types.Part(inline_data=types.Blob(mime_type="image/jpeg", data=data)),
             types.Part(text=rp.PLACE)]
    reply = TEXT_REPLY if MODE != "on" else None
    r = await rp.with_retry(lambda: rp.run_case(runner, f"사진:{PHOTO}", parts, reply))
    # 확인 질문 대신 '사진 못 봄' 안내가 나온 경우에도 글로 답을 이어 보냄
    if MODE != "on" and not r["두 번째 답변"]:
        await asyncio.sleep(15)
        sid_note = "(첫 답 뒤 글로 다시 물음)"
        r2 = await rp.with_retry(lambda: rp.run_case(
            runner, "글로 다시", [types.Part(text=TEXT_REPLY + " " + rp.PLACE)]))
        r["두 번째 답변"] = sid_note + r2["첫 답변"]
        r["부른 도구"] += " || " + r2["부른 도구"]
        r["수거함 안내"] = r2["수거함 안내"]
    rows.append(r)
    for name, q, _ in rp.TEXT_CASES[1:3]:                                 # T2, T3: 글 질문이 그대로 되는지
        await asyncio.sleep(15)
        rows.append(await rp.with_retry(lambda: rp.run_case(runner, name, [types.Part(text=q)])))
    left = list(IMAGE_DIR.glob("*")) if IMAGE_DIR.exists() else []
    print("판별 서버 연결:", VISION_READY["ok"], "/ 남은 사진 파일:", len(left))
    out = Path(__file__).parent / f"adk_photo_toggle_{MODE}.csv"
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print("\n==", r["이름"], "| 도구:", r["부른 도구"], "| 수거함:", r["수거함 안내"])
        print("첫 답:", r["첫 답변"][:300])
        if r["두 번째 답변"]:
            print("둘째 답:", r["두 번째 답변"][:300])


asyncio.run(main())
