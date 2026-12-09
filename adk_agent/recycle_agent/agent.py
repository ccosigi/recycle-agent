"""동작구 분리배출 에이전트 (Google ADK + Gemini)

기존 rag_chatbot.py와 다른 점
- 기존: 코드의 if 문이 '수거함 찾기'를 부를지 정함
- 여기: Gemini가 도구 2개 중 무엇을 부를지 스스로 정함 (함수 호출)
도구 안의 검색·거리 계산은 기존 코드(check_search.py, bins.py)를 그대로 씀
"""
import json
import os
import sys
import time
import uuid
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


def _search(query, top, tool_context):
    """Azure AI Search 하이브리드+의미 검색 → 문서 목록 (안전장치용으로 찾은 문서도 쌓아 둠)"""
    body = {
        "search": query,
        "select": "id, title, region, content, source, page, url",
        "top": top,
        "vectorQueries": [{"kind": "text", "text": query, "fields": "content_vector", "k": 50}],
        "queryType": "semantic",                          # 비교에서 가장 좋았던 하이브리드+의미
        "semanticConfiguration": "recycle-semantic",
    }
    res = call(env, "POST", "indexes/recycle-index/docs/search", body)
    docs = [{k: v.get(k) for k in ("id", "title", "region", "content", "source", "page", "url")}
            for v in res.json()["value"]]
    for d in docs:                                        # 웹페이지는 쪽 번호가 없어 0으로 들어 있음 → 빼서 "(0쪽)" 표시를 막음
        if not d.get("page"):
            d.pop("page", None)
    # 안전장치가 쓸 수 있게, 이 대화에서 찾은 문서를 쌓아 둠
    seen = tool_context.state.get("searched_docs", [])
    tool_context.state["searched_docs"] = seen + [f"[{d['region']}] {d['title']}\n{d['content']}" for d in docs]
    return docs


def search_recycling_docs(query: str, tool_context: ToolContext) -> dict:
    """동작구·전국 분리배출 문서에서 물건을 버리는 방법, 수수료, 배출 요일을 찾는다.

    Args:
        query: 찾을 내용. 물건 이름과 공식 용어를 함께 쓰면 잘 찾는다. 예) "솜이불(침구류) 버리는 방법"

    Returns:
        documents: 관련 문서 최대 5개 (번호, 제목, 지역, 내용, 출처, 쪽, 링크)
    """
    return {"documents": _search(query, 5, tool_context)}


MAX_SEARCH_ITEMS = 12


def search_many_items(items: list[str], tool_context: ToolContext) -> dict:
    """물건 여러 개의 버리는 방법을 한 번에 찾는다. 사진 속 물건 목록처럼 물건이 2개 이상일 때 쓴다.

    Args:
        items: 물건 이름 목록. 재질과 공식 용어를 함께 쓰면 잘 찾는다. 예) ["가죽 구두", "셔츠(의류)", "종이상자"]

    Returns:
        results: 물건마다 관련 문서 최대 3개 ({item, documents})
    """
    # Gemini 호출을 아끼려고 검색은 코드가 물건마다 돌림 (도구 한 번 = Gemini 왕복 한 번)
    results = []
    for item in [i for i in items if i and i.strip()][:MAX_SEARCH_ITEMS]:
        results.append({"item": item, "documents": _search(f"{item} 버리는 방법", 3, tool_context)})
    return {"results": results}


# 수거함 찾기는 에이전트 코드 안에 두지 않고, 별도 MCP 서버(bins_mcp/server.py)를 띄워 MCP로 연결
bins_mcp = McpToolset(
    connection_params=StdioConnectionParams(
        server_params=StdioServerParameters(
            command=sys.executable, args=[str(PROJECT / "bins_mcp" / "server.py")]),
        timeout=30),
    tool_filter=["find_nearest_clothing_bins"],
)

# 사진 판별은 선택 기능: 별도 MCP 서버(vision_mcp/server.py, Azure gpt-4o-mini)를 꽂았다 뺐다 함
# .env의 PHOTO_FEATURE=off 이면 서버를 연결하지 않고, 글로 묻는 기능만 동작
PHOTO_FEATURE = os.getenv("PHOTO_FEATURE", "on").strip().lower() not in ("off", "0", "false", "no")
VISION_READY = {"ok": None}                              # None: 아직 모름, True/False: 서버 연결 결과


class OptionalMcpToolset(McpToolset):
    """서버가 켜지지 않아도 에이전트 전체가 멈추지 않게, 실패하면 도구 없이 계속 감"""

    async def get_tools(self, readonly_context=None):
        if VISION_READY["ok"] is False:                   # 한 번 실패하면 이 실행 동안은 다시 시도하지 않음
            return []
        try:
            tools = await super().get_tools(readonly_context)
            VISION_READY["ok"] = True
            return tools
        except Exception as e:                            # 서버 시작 실패, 연결 끊김 등
            if VISION_READY["ok"] is not False:
                print(f"[사진 기능] 판별 서버에 연결하지 못해 사진 없이 진행합니다: {e}", file=sys.stderr)
            VISION_READY["ok"] = False
            return []


vision_mcp = OptionalMcpToolset(
    connection_params=StdioConnectionParams(
        server_params=StdioServerParameters(
            command=sys.executable,
            args=[os.getenv("VISION_SERVER", str(PROJECT / "vision_mcp" / "server.py"))]),
        timeout=60),
    tool_filter=["identify_item"],
)
if not PHOTO_FEATURE:
    VISION_READY["ok"] = False


# ---------- 사진 받기: 사용자가 올린 사진을 임시 폴더에 저장하고 사진 ID만 기록 ----------
IMAGE_DIR = PROJECT / ".image_tmp"                       # vision_mcp 서버가 읽는 폴더와 같음
EXT = {"image/jpeg": ".jpg", "image/jpg": ".jpg", "image/png": ".png", "image/webp": ".webp"}
VISION_TOOL = "identify_item"
PHOTO_TTL = 600                                         # 임시 사진을 남겨 둘 수 있는 최대 시간(초)


def save_photo(callback_context):
    """새 메시지에 사진이 있으면 저장하고, 사진 확인 상태를 처음부터 다시 시작"""
    content = callback_context.user_content
    parts = (content.parts or []) if content else []
    photos = [p for p in parts if getattr(p, "inline_data", None) and p.inline_data.mime_type in EXT]
    state = callback_context.state
    state["photo_unavailable"] = ""                      # 이번 메시지 사진을 못 쓰는 이유 (off / error)
    if photos and not PHOTO_FEATURE:
        state["photo_unavailable"] = "off"                # 기능이 꺼져 있으면 사진을 저장하지 않음
        return None
    if photos:
        if state.get("photo_id"):                         # 판별되지 못하고 남은 이전 사진이 있으면 지움
            (IMAGE_DIR / state["photo_id"]).unlink(missing_ok=True)
        IMAGE_DIR.mkdir(exist_ok=True)
        for old in IMAGE_DIR.iterdir():                   # 다른 대화에서 판별 전에 끝나 남은 사진도 10분 지나면 지움
            if old.is_file() and time.time() - old.stat().st_mtime > PHOTO_TTL:
                old.unlink(missing_ok=True)
        blob = photos[0].inline_data
        image_id = uuid.uuid4().hex + EXT[blob.mime_type]
        (IMAGE_DIR / image_id).write_bytes(blob.data)
        state["photo_id"] = image_id
        state["photo_checked"] = False                    # 사진 판별 도구를 아직 안 부름
        state["photo_confirmed"] = False                  # 사용자 확인 전
        state["photo_question"] = ""
    elif state.get("photo_question") and not state.get("photo_confirmed"):
        # 확인 질문 다음에 온 사용자 답 = 확인
        state["photo_confirmed"] = True
    return None


def strip_photo(callback_context, llm_request):
    """Gemini에게 보내는 메시지에서 사진을 빼고 표시만 남김.
    사진은 판별 서버(Azure)에만 보내고, Gemini는 판별 결과(글)만 보게 해서 사진이 나가는 곳을 하나로 줄임"""
    from google.genai import types
    removed = 0
    for content in llm_request.contents or []:
        parts = content.parts or []
        kept = []
        for p in parts:
            if getattr(p, "inline_data", None) and (p.inline_data.mime_type or "").startswith("image/"):
                removed += 1
                kept.append(types.Part(text="[사용자가 사진을 첨부함. 사진 내용은 identify_item 결과로만 판단]"))
            else:
                kept.append(p)
        content.parts = kept
    st = callback_context.state
    if removed:
        st["photo_parts_stripped"] = st.get("photo_parts_stripped", 0) + removed
    # 기능은 켜져 있는데 판별 서버가 안 켜진 경우: 사진을 지우고 '사진 없이' 진행
    if st.get("photo_id") and not st.get("photo_checked") and VISION_READY["ok"] is False:
        (IMAGE_DIR / st["photo_id"]).unlink(missing_ok=True)
        st["photo_id"] = ""
        st["photo_unavailable"] = "error"
        llm_request.append_instructions([UNAVAILABLE["error"]])
    return None


def _item_label(it):
    label = f"{it.get('item', '?')} ({it.get('material', '?')})"
    if (it.get("count") or 1) > 1:
        label += f" ×{it['count']}"
    if it.get("confidence") == "low" or it.get("material") == "알 수 없음":
        label += " - 확실하지 않음"
    return label


def photo_question(r):
    """사진 판별 결과(물건 목록) → (확인 질문, 바로 진행해도 되는지). 질문 문장은 코드가 만듦"""
    items = r.get("items") if isinstance(r, dict) else None
    if not isinstance(r, dict) or r.get("error") or not items:
        return "사진으로 물건을 알아보지 못했어요. 어떤 물건을 버리시는지 알려 주세요.", False
    if len(items) == 1 and not r.get("more_items_hidden"):
        it = items[0]
        name = it.get("item", "")
        if it.get("confidence") == "low" or it.get("material") == "알 수 없음":
            return f"사진만으로는 헷갈려요. {name}처럼 보이는데, 어떤 물건(재질)인지 알려 주세요.", False
        if it.get("wearable"):                            # 옷·신발은 상태를 항상 확인 (사진 판정은 틀릴 수 있음)
            if it.get("condition") == "해짐·오염":
                return (f"사진 속 물건은 {name}(으)로 보이는데, 얼룩이나 해진 부분처럼 보이는 곳이 있어요. "
                        "다시 쓸 수 있는 상태인가요, 아니면 해지거나 오염됐나요?"), False
            return f"사진 속 물건은 {name}(으)로 보여요. 맞나요? 그리고 다시 쓸 수 있는 깨끗한 상태인가요?", False
        return "", True
    # 물건이 여러 개면 항상 목록을 보여 주고 확인받음 (놓친 물건, 버리지 않을 물건이 있을 수 있음)
    lines = "\n".join(f"{n}. {_item_label(it)}" for n, it in enumerate(items, 1))
    q = f"사진에서 이 물건들이 보여요.\n{lines}\n"
    if r.get("more_items_hidden"):
        q += "물건이 겹쳐 있어 다 찾지 못했을 수 있어요.\n"
    q += "버리지 않을 물건이나 빠진 물건이 있으면 알려 주세요."
    if any(it.get("wearable") for it in items):
        q += " 옷·신발은 다시 쓸 수 있는 깨끗한 상태인지도 알려 주세요."
    return q, False


def _tool_dict(resp):
    """MCP 도구 응답에서 결과 dict를 꺼냄"""
    if isinstance(resp, dict):
        if isinstance(resp.get("structuredContent"), dict):
            sc = resp["structuredContent"]
            return sc.get("result", sc) if isinstance(sc.get("result"), dict) else sc
        for c in resp.get("content") or []:
            text = c.get("text") if isinstance(c, dict) else getattr(c, "text", None)
            if text:
                try:
                    return json.loads(text)
                except ValueError:
                    pass
        return resp
    return {}


def after_vision(tool, args, tool_context, tool_response):
    """사진 판별 직후: 사진 파일 삭제, 확인 질문이 필요한지 코드로 정해 결과에 붙임"""
    if tool.name != VISION_TOOL:
        return None
    image_id = args.get("image_id", "")
    if image_id and "/" not in image_id and "\\" not in image_id:
        (IMAGE_DIR / image_id).unlink(missing_ok=True)   # 판단이 끝나면 사진은 바로 지움
    r = _tool_dict(tool_response)
    question, ok = photo_question(r)
    st = tool_context.state
    st["photo_checked"] = True
    st["photo_result"] = r
    st["photo_question"] = question
    st["photo_confirmed"] = ok
    out = dict(r) if isinstance(r, dict) else {}
    if question:
        out["ask_user"] = question
        out["next"] = "다른 도구를 부르지 말고 ask_user 질문만 그대로 사용자에게 하세요."
    else:
        out["next"] = "items의 물건 이름과 재질로 search_recycling_docs를 불러 버리는 방법을 찾으세요."
    return out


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
    st = tool_context.state
    if tool.name == VISION_TOOL:
        # 사진 ID는 Gemini가 베껴 쓰지 않고 코드가 넣음
        # (대화가 길어지면 Gemini가 32자리 ID를 잘못 옮겨 없는 사진을 찾던 문제: 같은 사진 6번 중 5·6번째)
        if st.get("photo_id"):
            args["image_id"] = st["photo_id"]
        return None
    if tool.name != BIN_TOOL:
        return None
    if st.get("photo_id") and not st.get("photo_checked"):
        return {"result": "사진이 있으니 먼저 identify_item으로 사진 속 물건을 알아보세요."}
    if st.get("photo_id") and not st.get("photo_confirmed"):
        return {"result": "[사진 확인 전] 사용자가 물건과 상태를 확인하기 전에는 위치를 찾지 않습니다. "
                          f"먼저 이 질문을 하세요: {st.get('photo_question', '')}"}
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

[사진]
- 사용자가 사진을 올리면(현재 사진 ID가 있고 아직 판별 전이면) 가장 먼저 identify_item(image_id=현재 사진 ID)를 부르세요.
  당신에게는 사진 대신 "[사용자가 사진을 첨부함]" 표시만 전달되므로, 물건은 identify_item 결과로만 판단하세요.
- identify_item 결과에 ask_user가 있으면 다른 도구를 부르지 말고 그 질문만 그대로 하고 답을 기다리세요.
- 사용자가 답하면, 사용자가 확인한 물건 이름과 상태를 기준으로 search_recycling_docs → (넣어도 되면) find_nearest_clothing_bins 순서로 진행하세요.
  find_nearest_clothing_bins의 item에는 상태를 함께 넣으세요. 예) "깨끗한 운동화", "구멍 난 양말"
- ask_user가 없으면 item과 material(재질)로 바로 search_recycling_docs를 부르세요. 예) "유리병 버리는 방법"

[여러 물건]
- 버릴 물건이 2개 이상이면(사진 속 물건 목록을 사용자가 확인한 경우 포함) search_many_items를 한 번만 불러
  버릴 물건 전체를 넘기세요. 사용자가 빼 달라고 한 물건은 넣지 말고, 더해 달라고 한 물건은 넣으세요.
- 답은 버리는 방법별로 묶어 쓰세요. 예) "재활용품(집 앞 배출): 종이상자", "특수마대: 가죽 구두, 고무 슬리퍼",
  "의류수거함: 셔츠, 바지". 방법마다 한두 문장으로 설명하고, 문서로 확인되지 않는 물건은 따로 "확인할 수 없음"으로 묶으세요.
- 의류수거함에 넣어도 된다고 확인된 물건이 있고 사용자가 장소를 말했으면 find_nearest_clothing_bins를 한 번 부르고,
  item에는 의류수거함에 넣을 물건만 상태와 함께 넣으세요. 예) "깨끗한 셔츠, 깨끗한 바지"
- 여러 물건 답은 3~5문장 제한을 지키지 않아도 됩니다.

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
7. 설명은 3~5문장으로 하고, 마지막에 근거로 쓴 문서의 출처(source, 쪽, url)를 번호를 붙여 적으세요. 쪽(page)이 없는 문서는 쪽을 적지 마세요.
"""

UNAVAILABLE = {
    "off": "사용자가 사진을 보냈지만 사진 기능이 꺼져 있습니다. 사진은 볼 수 없다고 짧게 말하고, "
           "버리려는 물건 이름(과 옷·신발이면 상태)을 글로 알려 달라고 하세요. 도구는 부르지 마세요.",
    "error": "사용자가 사진을 보냈지만 지금 사진 판별 서버를 쓸 수 없습니다. 사진을 확인하지 못했다고 짧게 말하고, "
             "버리려는 물건 이름(과 옷·신발이면 상태)을 글로 알려 달라고 하세요. 도구는 부르지 마세요.",
}


def instruction(ctx):
    """지시문 + 지금 대화의 사진 상태 (Gemini가 사진 ID를 알 수 있게)"""
    st = ctx.state
    photo = st.get("photo_id") or ""
    if st.get("photo_unavailable") in UNAVAILABLE:
        status = UNAVAILABLE[st["photo_unavailable"]]
    elif photo and not st.get("photo_checked"):
        status = f"현재 사진 ID: {photo} (아직 판별 전, 먼저 identify_item을 부르세요)"
    elif photo and not st.get("photo_confirmed"):
        status = f"사진 확인 질문을 했고 사용자 답을 기다리는 중: {st.get('photo_question', '')}"
    elif photo:
        status = f"사진 판별 결과(사용자 확인 끝): {json.dumps(st.get('photo_result', {}), ensure_ascii=False)}"
    else:
        status = "현재 사진 없음"
    return INSTRUCTION + "\n[현재 사진 상태]\n" + status


root_agent = Agent(
    name="dongjak_recycle_agent",
    model=MODEL,
    description="동작구 분리배출 방법을 문서 근거로 안내하고, 의류수거함에 넣을 수 있으면 가까운 수거함을 찾아 준다. 사진도 받는다.",
    instruction=instruction,
    tools=[search_recycling_docs, search_many_items, bins_mcp] + ([vision_mcp] if PHOTO_FEATURE else []),
    before_agent_callback=save_photo,
    before_model_callback=strip_photo,
    before_tool_callback=guard_bin_tool,
    after_tool_callback=after_vision,
)
