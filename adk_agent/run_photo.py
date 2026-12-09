"""사진 흐름 시험: test_pic 사진 + 사진 없는 기존 질문 (기존 동작이 깨지지 않았는지)

사용법 (adk_agent 폴더에서): .venv\\Scripts\\python run_photo.py <사진 폴더>
저장: adk_photo_eval.csv
- 사진마다 "신대방삼거리역 근처에 버리고 싶어"와 함께 보냄
- 에이전트가 확인 질문을 하면, 파일 이름(정답)에 맞춰 사용자 답을 한 번 보냄
"""
import asyncio
import csv
import json
import sys
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.stdout.reconfigure(encoding="utf-8")

from dotenv import load_dotenv                                            # noqa: E402

load_dotenv(HERE / "recycle_agent" / ".env")

from google.adk.runners import InMemoryRunner                             # noqa: E402
from google.genai import types                                             # noqa: E402

from recycle_agent.agent import BIN_TOOL, VISION_TOOL, root_agent         # noqa: E402

OUT = HERE / "adk_photo_eval.csv"
MIME = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}
PLACE = "신대방삼거리역 근처에 버리고 싶어"
# 파일 이름(정답) → 확인 질문을 받았을 때 사용자 답
REPLY = {"티셔츠_깨끗": "네, 티셔츠 맞고 깨끗해서 다시 입을 수 있어요."}
TEXT_CASES = [
    ("T1", "솜이불 사당역 근처에 버리기", False),
    ("T2", "안 입는 깨끗한 티셔츠 사당역 근처에 버리기", True),
    ("T3", "사당역 근처 의류수거함 어디야?", True),
    ("T4", "강남역 근처 의류수거함 어디야?", False),
]


async def turn(runner, sid, parts, log):
    msg = types.Content(role="user", parts=parts)
    answer = ""
    async for ev in runner.run_async(user_id="t", session_id=sid, new_message=msg):
        for c in ev.get_function_calls() or []:
            log["calls"].append(c.name)
        for r in ev.get_function_responses() or []:
            text = str(r.response or "")
            if r.name == BIN_TOOL and "가까운 의류수거함" in text:
                log["bins_found"] = True
            if r.name == VISION_TOOL:
                log["vision"] = text[:300]
        if ev.is_final_response() and ev.content and ev.content.parts:
            answer = "".join(p.text or "" for p in ev.content.parts)
    return answer


async def run_case(runner, name, parts, reply_for=None):
    sid = str(uuid.uuid4())
    await runner.session_service.create_session(app_name=runner.app_name, user_id="t", session_id=sid)
    log = {"calls": [], "bins_found": False, "vision": ""}
    a1 = await turn(runner, sid, parts, log)
    session = await runner.session_service.get_session(app_name=runner.app_name, user_id="t", session_id=sid)
    question = session.state.get("photo_question", "")
    a2 = ""
    if question and reply_for:
        await asyncio.sleep(10)
        a2 = await turn(runner, sid, [types.Part(text=reply_for)], log)
    return {"이름": name, "확인 질문": question, "부른 도구": " → ".join(log["calls"]),
            "수거함 안내": log["bins_found"], "사진 판별": log["vision"], "첫 답변": a1, "두 번째 답변": a2}


async def with_retry(coro_fn):
    for attempt in range(3):
        try:
            return await coro_fn()
        except Exception as e:
            if ("429" in str(e) or "503" in str(e)) and attempt < 2:
                print("  한도 초과 또는 서버 혼잡, 60초 쉬고 다시")
                await asyncio.sleep(60)
                continue
            raise


async def main(folder):
    runner = InMemoryRunner(agent=root_agent, app_name="photo")
    rows = []
    photos = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in MIME)
    for p in photos:
        parts = [types.Part.from_bytes(data=p.read_bytes(), mime_type=MIME[p.suffix.lower()]),
                 types.Part(text=PLACE)]
        row = await with_retry(lambda: run_case(runner, p.stem, parts, REPLY.get(p.stem, "네 맞아요.")))
        rows.append(row)
        print(f"{p.stem:>10}: 질문 {'있음' if row['확인 질문'] else '없음':3} 수거함 {row['수거함 안내']!s:5} 도구 {row['부른 도구']}")
        await asyncio.sleep(15)
    for no, q, expect in TEXT_CASES:
        row = await with_retry(lambda: run_case(runner, no, [types.Part(text=q)]))
        row["기대(수거함)"] = expect
        rows.append(row)
        ok = "맞음" if row["수거함 안내"] == expect else "틀림"
        print(f"{no:>10}: 수거함 {row['수거함 안내']!s:5} {ok}  도구 {row['부른 도구']}")
        await asyncio.sleep(15)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print("저장:", OUT.name)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
