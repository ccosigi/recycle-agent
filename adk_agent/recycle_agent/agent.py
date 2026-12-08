"""동작구 분리배출 에이전트 (Google ADK + Gemini)

기존 rag_chatbot.py와 다른 점
- 기존: 코드의 if 문이 '수거함 찾기'를 부를지 정함
- 여기: Gemini가 도구 2개 중 무엇을 부를지 스스로 정함 (함수 호출)
도구 안의 검색·거리 계산은 기존 코드(check_search.py, bins.py)를 그대로 씀
"""
import json
import os
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]          # 의류수거함_실습 폴더
sys.path.insert(0, str(PROJECT))

from google.adk.agents import Agent                      # noqa: E402
from google.adk.tools import ToolContext                 # noqa: E402
from google.adk.tools.mcp_tool import McpToolset, StdioConnectionParams  # noqa: E402
from mcp import StdioServerParameters                    # noqa: E402

from config import call, load_env                        # noqa: E402

env = load_env()                                         # Azure 주소와 키 (기존 .env)
# gemini-2.5-flash는 새 사용자에게 막혀 있어(404) Google이 권한 가벼운 모델을 기본으로 씀
MODEL = os.getenv("ADK_MODEL", "gemini-3.5-flash-lite")


def search_recycling_docs(query: str, tool_context: ToolContext) -> dict:
    """동작구·전국 분리배출 문서에서 물건을 버리는 방법, 수수료, 배출 요일을 찾는다.

    Args:
        query: 찾을 내용. 물건 이름과 공식 용어를 함께 쓰면 잘 찾는다. 예) "솜이불(침구류) 버리는 방법"

    Returns:
        documents: 관련 문서 최대 5개 (번호, 제목, 지역, 내용, 출처, 쪽, 링크)
    """
    body = {
        "search": query,
        "select": "id, title, region, content, source, page, url",
        "top": 5,
        "vectorQueries": [{"kind": "text", "text": query, "fields": "content_vector", "k": 50}],
        "queryType": "semantic",                          # 비교에서 가장 좋았던 하이브리드+의미
        "semanticConfiguration": "recycle-semantic",
    }
    res = call(env, "POST", "indexes/recycle-index/docs/search", body)
    docs = [{k: v.get(k) for k in ("id", "title", "region", "content", "source", "page", "url")}
            for v in res.json()["value"]]
    # 안전장치가 쓸 수 있게, 이 대화에서 찾은 문서를 쌓아 둠
    seen = tool_context.state.get("searched_docs", [])
    tool_context.state["searched_docs"] = seen + [f"[{d['region']}] {d['title']}\n{d['content']}" for d in docs]
    return {"documents": docs}


# 수거함 찾기는 에이전트 코드 안에 두지 않고, 별도 MCP 서버(bins_mcp/server.py)를 띄워 MCP로 연결
bins_mcp = McpToolset(
    connection_params=StdioConnectionParams(
        server_params=StdioServerParameters(
            command=sys.executable, args=[str(PROJECT / "bins_mcp" / "server.py")]),
        timeout=30),
    tool_filter=["find_nearest_clothing_bins"],
)


# ---------- 코드 안전장치: 수거함 도구가 실행되기 직전에 검사 ----------
BIN_TOOL = "find_nearest_clothing_bins"
JUDGE = (
    "아래 문서만 보고, 이 물건을 의류수거함(폐의류 전용수거함)에 넣어도 되는지 판단하세요. "
    "동작구 문서가 있으면 전국 기준보다 우선합니다.의류를 '별도의 분리수거함', '폐의류 전용수거함'에 배출하라는 말은 "
    "의류수거함에 넣으라는 뜻입니다.\n"
    "- yes: 넣어도 된다고 나옴. 깨끗하고 다시 쓸 수 있는 것만 되는 등 조건이 있어도 yes. "
    "다만 사용자의 물건이 이미 그 조건에 어긋나면(구멍남, 오염 등) no\n"
    "- no: 넣으면 안 되거나 특수마대, 종량제봉투, 대형폐기물 등 다른 방법으로 버리라고 나옴\n"
    "- unclear: 문서만으로 알 수 없음"
)
_genai = None


def judge_bin(item: str, docs: list) -> str:
    """기존 챗봇의 judge_bin과 같은 판정. 답은 yes / no / unclear 하나로만 받음"""
    global _genai
    from google import genai
    from google.genai import types
    _genai = _genai or genai.Client()
    res = _genai.models.generate_content(
        model=MODEL,
        contents=f"물건: {item}\n문서:\n" + "\n\n".join(docs),
        config=types.GenerateContentConfig(
            system_instruction=JUDGE, temperature=0, response_mime_type="application/json",
            response_schema={"type": "object", "required": ["bin"],
                             "properties": {"bin": {"type": "string", "enum": ["yes", "no", "unclear"]}}}),
    )
    return json.loads(res.text)["bin"]


def guard_bin_tool(tool, args, tool_context):
    """None을 돌려주면 도구 실행, dict를 돌려주면 실행하지 않고 그 dict를 결과로 씀"""
    if tool.name != BIN_TOOL:
        return None
    item = (args.get("item") or "").strip()
    docs = tool_context.state.get("searched_docs", [])
    if not item:
        if docs:   # 물건 문서를 찾아 놓고 물건 이름을 빼고 부르면 막음
            return {"result": "물건 이름(item)을 넣어 다시 부르세요."}
        return None   # 위치만 물은 질문
    if not docs:
        return {"result": "먼저 search_recycling_docs로 이 물건의 배출 방법을 찾아야 위치를 안내할 수 있습니다."}
    verdict = judge_bin(item, docs)
    tool_context.state["bin_verdict"] = verdict
    if verdict != "yes":
        return {"result": f"[안전장치] 문서상 '{item}'은(는) 의류수거함에 넣어도 된다고 확인되지 않아({verdict}) "
                          "위치를 찾지 않았습니다. 사용자에게 위치를 안내하지 마세요."}
    return None


INSTRUCTION = """당신은 동작구 분리배출 안내원입니다. 한국어로 답하세요.

[도구 사용]
- 물건을 버리는 방법, 수수료, 배출 요일을 물으면 반드시 search_recycling_docs로 먼저 찾아보세요.
  '옷→의류', '이불→침구류', '보조배터리→2차전지'처럼 공식 용어를 함께 넣으면 잘 찾습니다.
- find_nearest_clothing_bins는 다음 둘 중 하나일 때만 부르세요.
  1) 검색된 문서에서 그 물건을 의류수거함(폐의류 전용수거함)에 넣어도 된다고 확인했고, 사용자가 장소를 말했을 때
  2) 사용자가 물건 없이 의류수거함 위치만 물었을 때
- 의류수거함에 넣으면 안 되는 물건(대형폐기물, 특수마대, 종량제봉투 대상 등)이거나 문서로 확인할 수 없으면
  수거함 위치를 찾지 말고, 그래서 위치를 안내하지 않았다고 말하세요.
- 의류수거함에 넣어도 되는 물건인데 장소를 모르면, 장소를 알려 주면 가까운 수거함을 찾아 주겠다고 하세요.
- 위치나 거리는 절대 추측하지 말고 find_nearest_clothing_bins 결과만 쓰세요. 결과 목록과 기준일은 빠짐없이 그대로 보여 주세요.
- find_nearest_clothing_bins를 부를 때 item에는 사용자가 버리려는 물건 이름을 넣고, 위치만 물었으면 ""를 넣으세요.

[지역]
- 분리배출 문서는 동작구 문서와 전국 기준 문서만 있습니다. 동작구가 아닌 곳(예: 관악구)의 물건 질문은
  전국 기준 문서로 판단하고, 답에 "동작구 외 지역이라 전국 기준으로 안내한다"고 밝히세요.
- 수거함 위치 데이터는 동작구와 관악구만 있습니다. 다른 구는 도구 결과대로 데이터가 없다고 안내하세요.

[답변 규칙]
1. 첫 문장에 물어본 물건을 어디에 어떻게 버리는지 결론을 쓰세요. 사용자에게 판단을 떠넘기지 마세요.
2. 검색된 문서에 적힌 내용만 쓰세요. 문서에 없는 조건, 장소, 설치 여부를 덧붙이지 마세요.
3. 동작구 기준 문서가 있으면 전국 기준보다 우선합니다. 동작구 문서가 없으면 전국 기준이라고 밝히세요.
4. 물어본 물건과 관련 없는 품목의 배출 방법이나 수수료는 나열하지 마세요.
5. 금액을 말했을 때만 마지막에 최신 금액은 동작구청에서 확인하라고 쓰세요.
6. 문서에 답이 없으면 확인할 수 없다고만 답하세요. 동작구 분리배출과 관계없는 질문(다른 구, 날씨 등)도
   확인할 수 없다고 답하세요.
7. 설명은 3~5문장으로 하고, 마지막에 근거로 쓴 문서의 출처(source, 쪽, url)를 번호를 붙여 적으세요.
"""

root_agent = Agent(
    name="dongjak_recycle_agent",
    model=MODEL,
    description="동작구 분리배출 방법을 문서 근거로 안내하고, 의류수거함에 넣을 수 있으면 가까운 수거함을 찾아 준다.",
    instruction=INSTRUCTION,
    tools=[search_recycling_docs, bins_mcp],
    before_tool_callback=guard_bin_tool,
)
