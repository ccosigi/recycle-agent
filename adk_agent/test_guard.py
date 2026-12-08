"""안전장치만 따로 시험하기 (에이전트 대화 없이)

에이전트가 수거함 도구를 부르는 상황을 흉내 내서, 안전장치가 막는지 통과시키는지 보여 줌.
1) 물건 이름으로 문서를 먼저 검색 (에이전트가 하는 것과 같은 도구)
2) 수거함 도구를 부르려 할 때 안전장치(guard_bin_tool)가 판정 → 막음 / 통과

사용법 (adk_agent 폴더에서):
    .venv\\Scripts\\python test_guard.py                 기본 물건들로 시험
    .venv\\Scripts\\python test_guard.py 솜이불 운동화     원하는 물건으로 시험
"""
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from dotenv import load_dotenv                                          # noqa: E402

load_dotenv(HERE / "recycle_agent" / ".env")

from recycle_agent.agent import BIN_TOOL, guard_bin_tool, search_recycling_docs  # noqa: E402


class FakeTool:                     # 에이전트가 부르려는 도구 (이름만 필요)
    name = BIN_TOOL


class FakeContext:                  # 대화 하나에 해당하는 저장 공간
    def __init__(self):
        self.state = {}


def check(item, place="사당역", search=True):
    ctx = FakeContext()
    if search:
        found = search_recycling_docs(f"{item} 버리는 방법 의류수거함", ctx)["documents"]
        titles = ", ".join(f"[{d['region']}] {d['title']}" for d in found[:3])
    else:
        titles = "(검색 안 함)"
    result = guard_bin_tool(FakeTool(), {"place": place, "item": item}, ctx)
    verdict = ctx.state.get("bin_verdict", "-")
    print(f"물건: {item or '(빈칸)'}")
    print(f"  찾은 문서 상위 3개: {titles}")
    print(f"  판정: {verdict}  →  {'막음' if result else '통과 (수거함 위치를 찾음)'}")
    if result:
        print(f"  돌려준 말: {result['result']}")
    print()


if __name__ == "__main__":
    items = sys.argv[1:] or ["솜이불", "구멍나고 더러워진 바지", "곰인형", "깨끗한 티셔츠", "깨끗한 청바지", "운동화"]
    for it in items:
        check(it)
    print("--- 꼼수 확인 ---")
    check("", search=True)    # 물건 문서를 찾아 놓고 물건 이름을 비우면 → 막아야 함
    check("", search=False)   # 위치만 물은 질문 → 통과해야 함
