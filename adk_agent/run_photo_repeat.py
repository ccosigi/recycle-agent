r"""같은 대화에서 같은 사진을 여러 번 보내도 판별되는지 시험

사용법 (adk_agent 폴더에서): .venv\Scripts\python run_photo_repeat.py <사진 파일> [횟수=6]
확인: 매번 도구에 넘어간 사진 ID가 그때 저장된 사진 ID와 같은지, 판별이 성공했는지
"""
import asyncio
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

from recycle_agent.agent import VISION_TOOL, root_agent                   # noqa: E402


async def main(pic, times):
    runner = InMemoryRunner(agent=root_agent, app_name="repeat")
    sid = str(uuid.uuid4())
    await runner.session_service.create_session(app_name="repeat", user_id="t", session_id=sid)
    data = Path(pic).read_bytes()
    ok = 0
    for i in range(1, times + 1):
        parts = [types.Part(inline_data=types.Blob(mime_type="image/jpeg", data=data)),
                 types.Part(text="이거 어떻게 버려?")]
        used, result = "", ""
        for attempt in range(3):
            try:
                async for ev in runner.run_async(user_id="t", session_id=sid,
                                                 new_message=types.Content(role="user", parts=parts)):
                    for r in ev.get_function_responses() or []:
                        if r.name == VISION_TOOL:
                            result = str(r.response)
                break
            except Exception as e:
                print("  다시 시도:", str(e)[:80])
                await asyncio.sleep(60)
        s = await runner.session_service.get_session(app_name="repeat", user_id="t", session_id=sid)
        found = "image_not_found" not in result and "'item'" in result
        ok += found
        print(f"{i}번째 | 저장된 사진 {s.state.get('photo_id', '')[:8]} | 판별 {'성공' if found else '실패'} | {result[:90]}")
        await asyncio.sleep(20)
    print(f"\n성공 {ok}/{times}")


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 6))
