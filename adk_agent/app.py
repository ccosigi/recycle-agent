r"""동작구 분리배출 에이전트 - Gradio 화면

에이전트 코드(recycle_agent/agent.py)는 그대로 두고, 화면만 붙임.
- 왼쪽: 채팅 (글 + 사진 한 장)
- 오른쪽: "에이전트가 한 일" - 이번 답에서 Gemini가 부른 도구와 안전장치 결과를 순서대로

실행 (adk_agent 폴더에서): .venv\Scripts\python app.py
"""
import mimetypes
import re
import sys
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from dotenv import load_dotenv                                            # noqa: E402

load_dotenv(HERE / "recycle_agent" / ".env")

import gradio as gr                                                       # noqa: E402
from google.adk.runners import InMemoryRunner                             # noqa: E402
from google.genai import types                                            # noqa: E402

from recycle_agent.agent import (BIN_TOOL, PHOTO_FEATURE, VISION_TOOL,    # noqa: E402
                                 _tool_dict, root_agent)

APP = "recycle_ui"
runner = InMemoryRunner(agent=root_agent, app_name=APP)
MIME_OK = {"image/jpeg", "image/png", "image/webp"}
EMPTY = {"text": "", "files": []}                    # 입력창 비우기


# ---------- "에이전트가 한 일" 문장 만들기 ----------
def call_line(name, args):
    if name == VISION_TOOL:
        return "📷 **사진 판별** 요청 (MCP 서버 → Azure gpt-4o-mini)"
    if name == "search_recycling_docs":
        return f"🔎 **문서 검색** (Azure AI Search): \"{args.get('query', '')}\""
    if name == "search_many_items":
        return f"🔎 **여러 물건 문서 검색** (Azure AI Search, 물건마다): {', '.join(args.get('items', []))}"
    if name == BIN_TOOL:
        item = args.get("item") or "물건 없음, 위치만"
        return f"📍 **수거함 찾기** 요청 (MCP 서버): 장소 \"{args.get('place', '')}\", 물건 \"{item}\""
    return f"🔧 {name}"


def mcp_text(resp):
    """MCP 도구 응답에서 글만 꺼냄"""
    if isinstance(resp, dict):
        sc = resp.get("structuredContent")
        if isinstance(sc, dict) and isinstance(sc.get("result"), str):
            return sc["result"]
        texts = [c.get("text", "") for c in resp.get("content") or [] if isinstance(c, dict)]
        if texts:
            return "\n".join(texts)
    return str(resp)


def response_line(name, resp):
    text = mcp_text(resp)
    if name == VISION_TOOL:
        r = resp if isinstance(resp, dict) and ("items" in resp or "error" in resp) else _tool_dict(resp)
        if r.get("error"):
            return f"　↳ 판별 실패 ({r['error']})"
        items = r.get("items", [])
        line = f"　↳ 물건 {len(items)}종류 찾음" + (" (가려진 물건이 더 있을 수 있음)" if r.get("more_items_hidden") else "")
        for it in items:
            cnt = f" ×{it['count']}" if (it.get("count") or 1) > 1 else ""
            line += (f"\n　　· {it.get('item', '?')}{cnt} / {it.get('material', '?')}"
                     f" / 상태 {it.get('condition', '?')} / 확신 {it.get('confidence', '?')}")
        if r.get("ask_user"):
            line += "\n　↳ 🙋 **코드가 확인 질문을 만듦** → 사용자 답을 기다림"
        line += "\n　↳ 🗑️ 사진 파일 삭제"
        return line
    if name == "search_recycling_docs":
        docs = (resp or {}).get("documents", []) if isinstance(resp, dict) else []
        titles = ", ".join(f"[{d.get('region')}] {d.get('title')}" for d in docs[:2])
        return f"　↳ 문서 {len(docs)}개 찾음: {titles} …"
    if name == "search_many_items":
        res = (resp or {}).get("results", []) if isinstance(resp, dict) else []
        return "\n".join(f"　↳ {r.get('item')}: {(r.get('documents') or [{}])[0].get('title', '문서 없음')}" for r in res) or "　↳ 결과 없음"
    if name == BIN_TOOL:
        if "[안전장치]" in text:
            return "　↳ 🛡️ **안전장치가 막음**: 문서상 의류수거함에 넣어도 된다고 확인되지 않음"
        if "[사진 확인 전]" in text:
            return "　↳ 🛡️ **안전장치가 막음**: 사용자가 사진 속 물건을 확인하기 전"
        if "먼저 search_recycling_docs" in text or "물건 이름(item)" in text or "먼저 identify_item" in text:
            return "　↳ 🛡️ **안전장치가 막음**: 순서가 맞지 않음 (문서 검색·사진 판별 먼저)"
        n = len(re.findall(r"^\d+\. ", text, re.M))
        return f"　↳ 수거함 {n}곳 (거리는 Python 계산)" if n else "　↳ 결과: " + text[:80].replace("\n", " ")
    return "　↳ 완료"


def state_lines(delta):
    lines = []
    if "bin_verdict" in delta:
        v = delta["bin_verdict"]
        mark = "통과 → 실행" if v == "yes" else "막음"
        lines.append(f"🛡️ **안전장치 판정** (Gemini, 답은 yes/no/unclear만): {v} → {mark}")
    if delta.get("photo_unavailable") == "off":
        lines.append("📷 사진 기능이 꺼져 있어 사진을 쓰지 않음")
    if delta.get("photo_unavailable") == "error":
        lines.append("📷 사진 판별 서버를 쓸 수 없어 사진 없이 진행 (사진 삭제)")
    return lines


def steps_md(steps):
    if not steps:
        return "_질문하면 여기에 Gemini가 고른 도구와 안전장치 결과가 순서대로 나와요._"
    return "\n\n".join(steps)


# ---------- 채팅 ----------
def read_photo(files):
    """업로드한 사진을 읽어 Gemini에 보낼 조각으로 만듦 (판별·삭제는 에이전트 쪽)"""
    if not files:
        return None, None
    path = Path(files[0] if isinstance(files[0], str) else files[0].get("path", ""))
    mime = mimetypes.guess_type(path.name)[0] or ""
    if mime == "image/jpg":
        mime = "image/jpeg"
    if mime not in MIME_OK:
        return None, "jpg, png, webp 사진만 볼 수 있어요."
    data = path.read_bytes()
    return types.Part(inline_data=types.Blob(mime_type=mime, data=data)), None


async def respond(message, history, session_id):
    text = (message or {}).get("text", "").strip()
    files = (message or {}).get("files", [])
    if not text and not files:
        yield history, gr.update(), steps_md([]), session_id
        return
    if session_id is None:
        session_id = str(uuid.uuid4())
        await runner.session_service.create_session(app_name=APP, user_id="web", session_id=session_id)

    photo, warn = read_photo(files)
    shown = []
    if files:
        shown.append({"role": "user", "content": {"path": files[0] if isinstance(files[0], str)
                                                  else files[0].get("path")}})
    if text:
        shown.append({"role": "user", "content": text})
    history = history + shown
    if warn:
        yield history + [{"role": "assistant", "content": warn}], EMPTY, steps_md([]), session_id
        return

    parts = ([photo] if photo else []) + ([types.Part(text=text)] if text else [])
    steps, count = [], 0
    waiting = {"role": "assistant", "content": "🤔 생각하는 중이에요..."}
    yield history + [waiting], EMPTY, steps_md(steps), session_id

    answer = ""
    try:
        async for ev in runner.run_async(user_id="web", session_id=session_id,
                                         new_message=types.Content(role="user", parts=parts)):
            changed = False
            for c in ev.get_function_calls() or []:
                count += 1
                steps.append(f"{count}. " + call_line(c.name, c.args or {}))
                changed = True
            delta = (ev.actions.state_delta or {}) if ev.actions else {}
            for line in state_lines(delta):
                steps.append(line)
                changed = True
            for r in ev.get_function_responses() or []:
                steps.append(response_line(r.name, r.response))
                changed = True
            if ev.is_final_response() and ev.content and ev.content.parts:
                answer = "".join(p.text or "" for p in ev.content.parts)
            if changed:
                yield history + [waiting], EMPTY, steps_md(steps), session_id
    except Exception as e:                                # 무료 한도 초과 등
        msg = str(e)
        if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
            answer = "요청이 많아 잠시 쉬어야 해요. 1분쯤 뒤에 다시 물어봐 주세요. (Gemini 무료 한도: 분당 15회)"
        else:
            answer = f"오류가 났어요: {type(e).__name__}"
        steps.append(f"⚠️ {answer}")
    if not steps:
        steps.append("도구를 부르지 않고 바로 답함")
    steps.append("✅ **답변 작성** (Gemini)")
    yield history + [{"role": "assistant", "content": answer or "(답이 비어 있어요)"}], EMPTY, \
        steps_md(steps), session_id


def new_chat():
    return [], EMPTY, steps_md([]), None


# ---------- 화면 ----------
EXAMPLES = [
    "솜이불 사당역 근처에 버리고 싶어",
    "안 입는 깨끗한 티셔츠 사당역 근처에 버리기",
    "사당역 근처 의류수거함 어디야?",
    "1인용 침대 버리는 비용",
]

THEME = gr.themes.Soft(
    primary_hue="emerald", neutral_hue="slate", radius_size="lg",
    font=[gr.themes.Font(x) for x in ("Pretendard", "Malgun Gothic", "Apple SD Gothic Neo", "sans-serif")],
)

CSS = """
.gradio-container { max-width: 1240px !important; margin: 0 auto !important; }
footer { display: none !important; }
.html-container { padding: 0 !important; }
#header { background: linear-gradient(120deg, #065f46, #0f8a63); border-radius: 18px; padding: 20px 26px; }
#header h1 { color: #fff; font-size: 1.5rem; margin: 0 0 6px; }
#header p { color: #d9f5e8; margin: 0; line-height: 1.55; }
#header .tags { margin-top: 12px; display: flex; gap: 6px; flex-wrap: wrap; }
#header .tags span { background: rgba(255,255,255,.16); color: #fff; font-size: .78rem; padding: 3px 10px; border-radius: 999px; }
#chat { border: 1px solid var(--border-color-primary); border-radius: 18px; }
#chat .message { line-height: 1.7; }
#chat img { max-height: 240px; border-radius: 12px; }
#steps { border: 1px solid var(--border-color-primary); border-radius: 18px; padding: 4px 14px; min-height: 200px; }
#steps p, #steps li { line-height: 1.6; font-size: .92rem; }
#examples { gap: 8px; }
#examples button, #clear { background: var(--background-fill-primary); color: var(--body-text-color);
  border: 1px solid var(--border-color-primary); box-shadow: none; font-weight: 400; }
#examples button { font-size: .84rem; border-radius: 14px; white-space: normal; }
#examples button:hover { border-color: #0f8a63; color: #0f8a63; }
#header, #chat, #examples, #steps { word-break: keep-all; }
#note { text-align: center; opacity: .65; font-size: .8rem; }
"""

PHOTO_NOTE = "" if PHOTO_FEATURE else "<span>사진 기능 꺼짐</span>"
HEADER = f"""
<div id="header">
  <h1>♻️ 동작구 분리배출 안내 에이전트</h1>
  <p>버리는 방법을 문서 근거와 함께 알려 주고, 의류수거함에 넣을 수 있으면 가까운 위치도 찾아 드려요.
  사진으로도 물어볼 수 있어요.</p>
  <div class="tags"><span>Google ADK</span><span>Gemini</span><span>MCP 서버 2개</span>
  <span>Azure AI Search</span><span>Azure AI Foundry</span><span>동작구·관악구 공공데이터</span>{PHOTO_NOTE}</div>
</div>
"""

PLACEHOLDER = """### 무엇을 버리시나요?
물건 이름이나 사진과 함께 가까운 장소를 알려 주시면 수거함까지 찾아 드려요."""

# 업로드 사진은 화면에 보여 주는 동안만 두고, 10분 지난 파일은 5분마다 지움
with gr.Blocks(title="동작구 분리배출 안내 에이전트", delete_cache=(300, 600)) as demo:
    session = gr.State(None)
    gr.HTML(HEADER, padding=False)
    with gr.Row(equal_height=False):
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(elem_id="chat", show_label=False, height=560,
                                 placeholder=PLACEHOLDER, buttons=["copy"])
            box = gr.MultimodalTextbox(
                show_label=False, file_types=["image"], file_count="single",
                sources=["upload"], submit_btn="전송",
                placeholder="예) 안 입는 티셔츠 신대방삼거리역 근처 어디에 버려?  (📎로 사진 첨부)")
            with gr.Row(elem_id="examples"):
                example_buttons = [gr.Button(x, size="sm") for x in EXAMPLES]
        with gr.Column(scale=2):
            with gr.Accordion("🧭 에이전트가 한 일 (이번 답)", open=True):
                steps = gr.Markdown(steps_md([]), elem_id="steps")
            clear = gr.Button("새 대화", size="sm", elem_id="clear")
            gr.HTML('<div id="note">AI 답변은 틀릴 수 있어요. 정확한 기준과 금액은 동작구청에서 확인하세요.</div>')

    outs = [chatbot, box, steps, session]
    box.submit(respond, inputs=[box, chatbot, session], outputs=outs)
    for b in example_buttons:
        b.click(lambda x: {"text": x, "files": []}, inputs=b, outputs=box).then(
            respond, inputs=[box, chatbot, session], outputs=outs)
    clear.click(new_chat, outputs=outs)

if __name__ == "__main__":
    demo.launch(inbrowser=True, theme=THEME, css=CSS)
