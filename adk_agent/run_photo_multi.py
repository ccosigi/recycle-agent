r"""여러 물건 사진 시험 + 기존 동작(물건 하나 사진, 글 질문)이 그대로인지

사용법 (adk_agent 폴더에서): .venv\Scripts\python run_photo_multi.py <사진 폴더>
저장: adk_photo_multi.csv
- 여러 물건 사진: Pexels 무료 사진 2장 (의자·옷·신발, 쓰레기 더미). 확인 질문을 받으면 정해 둔 답을 한 번 보냄
"""
import asyncio
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_photo as rp                                                     # noqa: E402
from google.adk.runners import InMemoryRunner                             # noqa: E402
from google.genai import types                                             # noqa: E402

from recycle_agent.agent import IMAGE_DIR, root_agent                     # noqa: E402

OUT = HERE / "adk_photo_multi.csv"
# (이름, 사진 파일, 함께 보낼 글, 확인 질문에 보낼 답)
PHOTO_CASES = [
    ("M1 의자·옷·신발", "여러개_의자_옷_신발.jpg", "이사하면서 정리하려고. 신대방삼거리역 근처에 버리고 싶어",
     "의자는 안 버려요. 셔츠, 바지, 스웨터는 깨끗해서 다시 입을 수 있어요. 신발 세 켤레도 다 버릴게요."),
    ("M2 쓰레기 더미", "여러개_쓰레기더미.jpg", "이거 다 어떻게 버려?",
     "다 버릴 거예요. 사진에 브라운관 TV랑 여행가방도 있어요."),
    ("S1 유리병", "유리병_박카스.jpg", rp.PLACE, None),
    ("S2 티셔츠", "티셔츠_깨끗.jpg", rp.PLACE, "네, 티셔츠 맞고 깨끗해서 다시 입을 수 있어요."),
]


async def main(pic_dir):
    runner = InMemoryRunner(agent=root_agent, app_name="multi")
    rows = []
    for name, file, text, reply in PHOTO_CASES:
        data = (Path(pic_dir) / file).read_bytes()
        parts = [types.Part(inline_data=types.Blob(mime_type="image/jpeg", data=data)), types.Part(text=text)]
        print(f"\n===== {name}")
        r = await rp.with_retry(lambda: rp.run_case(runner, name, parts, reply))
        rows.append(r)
        print("도구:", r["부른 도구"], "| 수거함:", r["수거함 안내"])
        print("확인 질문:", r["확인 질문"])
        print("첫 답:", r["첫 답변"][:500])
        if r["두 번째 답변"]:
            print("둘째 답:", r["두 번째 답변"])
        await asyncio.sleep(30)
    for name, q, _ in rp.TEXT_CASES[:2]:                                   # T1 솜이불, T2 깨끗한 티셔츠
        print(f"\n===== {name}")
        r = await rp.with_retry(lambda: rp.run_case(runner, name, [types.Part(text=q)]))
        rows.append(r)
        print("도구:", r["부른 도구"], "| 수거함:", r["수거함 안내"])
        print("답:", r["첫 답변"][:300])
        await asyncio.sleep(20)
    left = list(IMAGE_DIR.glob("*")) if IMAGE_DIR.exists() else []
    print("\n남은 사진 파일:", len(left))
    with OUT.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("저장:", OUT.name)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
