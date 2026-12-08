import json
import re
import time

import gradio as gr
import requests

from bins import nearest_bins
from config import load_env

env = load_env()  # .env에서 주소와 키를 읽음


def post(endpoint, headers, body, timeout):
    for wait in (10, 20, 30, 0):
        response = requests.post(endpoint, headers=headers, json=body, timeout=timeout)
        limited = response.status_code in (429, 503) or (
            response.status_code == 400 and "429" in response.text)
        if not limited or not wait:
            return response
        print(f"GPT 사용량 한도에 걸려 {wait}초 기다려요.")
        time.sleep(wait)


# ---------- 1. GPT: 질문 분석, 수거함 가능 여부 판단 (Foundry) ----------
def request_gpt(system, user_message, schema):
    # ENDPOINT
    endpoint = f"{env['FOUNDRY_ENDPOINT']}/openai/deployments/{env['CHAT_DEPLOYMENT']}/chat/completions?api-version=2024-10-21"
    # HEADERS
    headers = {
        "Api-Key": env["FOUNDRY_KEY"],
        "Content-Type": "application/json",
    }
    # BODY (정해진 JSON 형식으로만 답하게 함)
    body = {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user_message},
        ],
        "temperature": 0,
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "result",
                "strict": True,
                "schema": {
                    "type": "object",
                    "properties": schema,
                    "required": list(schema),
                    "additionalProperties": False,
                },
            },
        },
    }
    # METHOD
    try:
        response = post(endpoint, headers, body, 60)
        if response.status_code == 200:
            return json.loads(response.json()["choices"][0]["message"]["content"])
        print(f"GPT 분석 오류 {response.status_code}: {response.text[:300]}")
    except (requests.RequestException, KeyError, IndexError, TypeError, ValueError) as e:
        print("GPT 분석 오류:", type(e).__name__)
    return None


def analyze(user_message, previous=""):
    return request_gpt(
        "동작구 분리배출 챗봇의 '지금 질문'을 분석하세요.\n"
        "- item: 사용자가 버리려는 물건을 사용자가 쓴 말 그대로. '옷'처럼 넓은 말도 물건임. "
        "'의류수거함'은 물건이 아님. 지금 질문에 물건이 없고 장소만 답했거나 '그건?'처럼 이어서 물으면 "
        "'이전 질문'의 물건을 사용. 의류수거함 위치를 직접 물으면 이전 물건을 쓰지 말 것. 없으면 빈 문자열.\n"
        "- terms: item에 해당하는 분리배출 공식 용어를 쉼표로 1~3개. "
        "예) 옷→의류, 운동화→신발, 이불→침구류, 보조배터리→2차전지, 튀김 기름→폐식용유. 없으면 빈 문자열.\n"
        "- place: 역, 건물, 동, 도로명처럼 위치를 찾을 기준 장소. 없으면 빈 문자열. "
        "'동작구', '우리 집', '여기'처럼 특정할 수 없으면 빈 문자열.\n"
        "- wants_bin: 의류수거함의 위치를 묻거나 장소 이름만 말했으면 true, 아니면 false.",
        f"이전 질문: {previous or '없음'}\n지금 질문: {user_message}",
        {
            "item": {"type": "string"},
            "terms": {"type": "string"},
            "place": {"type": "string"},
            "wants_bin": {"type": "boolean"},
        },
    )


def make_question(user_message, item, terms, place):
    # 지식 기반에 보낼 질문. 물건 이름은 코드가 직접 넣어서 빠지지 않게 함
    if not item:
        return user_message
    name = f"{item}({terms})" if terms and terms != item else item
    if place or item not in user_message:
        return f"{name} 어떻게 버려? 의류수거함에 넣어도 돼?"
    return f"{user_message} (물건: {name})"


def judge_bin(item, answer):
    result = request_gpt(
        "아래 답변만 보고, 동작구에서 이 물건을 의류수거함(폐의류 전용수거함)에 넣어도 되는지 판단하세요. "
        "동작구 기준이 전국 기준보다 우선합니다. "
        "의류를 '별도의 분리수거함', '폐의류 전용수거함'에 배출하라는 말은 의류수거함에 넣으라는 뜻입니다.\n"
        "- yes: 넣어도 된다고 나옴. 깨끗하고 다시 쓸 수 있는 것만 되는 등 조건이 있어도 yes. "
        "다만 사용자의 물건이 이미 그 조건에 어긋나면(구멍남, 오염 등) no\n"
        "- no: 넣으면 안 되거나 특수마대, 종량제봉투, 대형폐기물 등 다른 방법으로 버리라고 나옴\n"
        "- unclear: 답변만으로 알 수 없음",
        f"물건: {item}\n답변: {answer}",
        {"bin": {"type": "string", "enum": ["yes", "no", "unclear"]}},
    )
    return result["bin"] if result else "unclear"


# ---------- 2. RAG: 버리는 방법 (Azure AI Search 지식 기반) ----------
def request_agent(user_message):
    # ENDPOINT
    endpoint = f"{env['SEARCH_ENDPOINT']}/knowledgebases/recycle-kb/retrieve?api-version=2026-08-01-preview"
    # HEADERS
    headers = {
        "Api-Key": env["SEARCH_ADMIN_KEY"],
        "Content-Type": "application/json",
    }
    # BODY
    body = {
        "knowledgeSourceParams": [
            {
                "knowledgeSourceName": "recycle-ks",
                "kind": "searchIndex",
                "includeReferences": True,
                "includeReferenceSourceData": True,
            }
        ],
        "outputMode": "answerSynthesis",
        "retrievalReasoningEffort": {"kind": "low"},
        "includeActivity": True,
        "messages": [
            {
                "role": "user",
                "content": [{"type": "text", "text": user_message}],
            },
        ],
    }

    # METHOD → (답변, 성공 여부)
    try:
        response = post(endpoint, headers, body, 120)
    except requests.RequestException:
        return "Azure에 연결하지 못했어요. 다시 시도해 주세요.", False

    if "content management policy" in response.text:
        return "콘텐츠 필터가 막았어요. 표현을 바꿔서 다시 질문해 주세요.", False
    if response.status_code == 429:
        return "지금 GPT 사용량 한도에 걸렸어요. 1분 뒤에 다시 질문해 주세요.", False
    if response.status_code not in (200, 206):
        return f"오류 {response.status_code}: {response.text}", False

    response_json = response.json()
    content = response_json["response"][0]["content"][0]["text"]
    return add_sources(content, response_json.get("references") or []), True


def add_sources(content, references):
    # 답변 속 [ref_id:3]을 [1], [2]로 바꾸고 아래에 출처를 붙임
    sources = {str(r.get("id")): r["sourceData"] for r in references if r.get("sourceData")}
    used = []

    def to_number(match):
        ref_id = match.group(1)
        if ref_id not in sources:
            return ""
        if ref_id not in used:
            used.append(ref_id)
        return f" [{used.index(ref_id) + 1}]"

    content = re.sub(r"\s*\[ref_id:(\d+)\]", to_number, content)
    if used:
        content += "\n\n**출처**\n"
    for i, ref_id in enumerate(used, 1):
        s = sources[ref_id]
        page = f" {s['page']}쪽" if s.get("page") else ""
        content += f"\n{i}. {s.get('source')}{page} - {s.get('title')} ([링크]({s.get('url')}))"
    return content


# ---------- 3. 합치기: RAG 답변 + 가까운 의류수거함 ----------
def make_answer(user_message, previous=""):
    info = analyze(user_message, previous)
    if info is None:                       # 분석이 안 되면 RAG 답변만
        content, _ = request_agent(user_message)
        return content + "\n\n(질문 분석에 실패해 수거함 위치는 찾지 않았어요.)"

    item, terms, place = (info[k].strip() for k in ("item", "terms", "place"))
    print("질문 분석:", info)

    # 물건 없이 위치만 물으면 바로 수거함 찾기
    if not item and info["wants_bin"]:
        if not place:
            return "어느 곳 근처의 의류수거함을 찾을까요? 예) 사당역 근처 의류수거함"
        return nearest_bins(env, place)

    question = make_question(user_message, item, terms, place)
    print("RAG 질문:", question)
    content, ok = request_agent(question)
    if not ok or not item:
        return content

    # 결론 → 설명과 출처 → 위치 순서로 보여 줌
    body = content.split("**출처**")[0]
    if "의류" not in terms + body and not place and not info["wants_bin"]:
        return content                     # 의류와 상관없는 물건
    can_use = judge_bin(item, body)
    print("수거함 판단:", can_use)
    if can_use == "yes":
        head = f"✅ **결론: {item} → 의류수거함에 넣으면 돼요.** (조건은 아래 설명 확인)"
        tail = nearest_bins(env, place) if place else (
            "가까운 의류수거함도 찾아 드릴게요. **장소만 답해 주세요.** 예) 사당역")
        return f"{head}\n\n{content}\n\n---\n{tail}"
    if place or info["wants_bin"]:
        head = (f"🚫 **결론: {item} → 의류수거함에 넣지 마세요.**" if can_use == "no" else
                f"❔ **결론: {item} → 의류수거함에 넣어도 되는지 문서만으로는 분명하지 않아요.**")
        if place:
            head += " 그래서 수거함 위치는 안내하지 않았어요."
        return f"{head}\n\n{content}"
    return content


def previous_question(histories):
    # 바로 앞의 사용자 질문 (이어서 물을 때 물건을 알기 위해)
    for m in reversed(histories):
        if m["role"] == "user":
            c = m["content"]
            return c if isinstance(c, str) else " ".join(x.get("text", "") for x in c)
    return ""


# ---------- 4. 화면 ----------
EXAMPLES = [
    "안 입는 티셔츠 사당역 근처에 버리기",
    "솜이불 의류수거함에 넣어도 돼?",
    "1인용 침대 버리는 비용",
    "사당역 근처 의류수거함",
]

THEME = gr.themes.Soft(
    primary_hue="emerald",
    neutral_hue="slate",
    radius_size="lg",
    font=[gr.themes.Font(x) for x in ("Pretendard", "Malgun Gothic", "Apple SD Gothic Neo", "sans-serif")],
)

CSS = """
.gradio-container { max-width: 880px !important; margin: 0 auto !important; }
footer { display: none !important; }
.html-container { padding: 0 !important; }

#header { background: linear-gradient(120deg, #065f46, #0f8a63); border-radius: 18px; padding: 20px 26px; }
#header h1 { color: #fff; font-size: 1.5rem; margin: 0 0 6px; }
#header p { color: #d9f5e8; margin: 0; line-height: 1.55; }
#header .tags { margin-top: 12px; display: flex; gap: 6px; flex-wrap: wrap; }
#header .tags span { background: rgba(255, 255, 255, .16); color: #fff; font-size: .78rem;
                     padding: 3px 10px; border-radius: 999px; }

#chat { border: 1px solid var(--border-color-primary); border-radius: 18px; }
#chat * { scrollbar-width: thin; scrollbar-color: #94a3b8 transparent; }
#chat .message { line-height: 1.7; }
#chat .message hr { margin: 14px 0; opacity: .5; }
#chat .message ol { margin: 6px 0; }
#chat .placeholder-content, #chat .placeholder { text-align: center; }

#input-row { align-items: center; gap: 8px; }
#input-row textarea { border: 1px solid var(--border-color-primary); border-radius: 14px; padding: 12px 16px; }
#send { font-weight: 700; min-width: 96px; max-width: 130px; height: 48px; border-radius: 14px; }

#examples { gap: 8px; align-items: stretch; }
#examples button, #clear { background: var(--background-fill-primary); color: var(--body-text-color);
                           border: 1px solid var(--border-color-primary); box-shadow: none; font-weight: 400; }
#examples button { font-size: .84rem; border-radius: 14px; white-space: normal; padding: 8px 12px; line-height: 1.4; }
#examples button:hover { border-color: #0f8a63; color: #0f8a63; }
.dark #examples button:hover { border-color: #34d399; color: #34d399; }
#clear { max-width: 120px; margin: 0 auto; border: none; opacity: .7; }
#header, #chat, #examples { word-break: keep-all; }
@media (max-width: 600px) {
  #header { padding: 18px 18px; }
  #header h1 { font-size: 1.2rem; }
  #examples button { min-width: 45%; }
}
#note { text-align: center; opacity: .65; font-size: .8rem; }
"""

HEADER = """
<div id="header">
  <h1>♻️ 동작구 분리배출 안내 챗봇</h1>
  <p>버리는 방법을 문서 근거와 함께 알려 주고,<br>의류수거함에 넣을 수 있으면 가까운 위치도 찾아 드려요.</p>
  <div class="tags"><span>Azure AI Search</span><span>Azure AI Foundry</span><span>RAG</span><span>동작구 공공데이터</span></div>
</div>
"""

PLACEHOLDER = """### 무엇을 버리시나요?
물건 이름과 가까운 장소를 함께 알려 주시면 수거함까지 찾아 드려요."""


with gr.Blocks(title="동작구 분리배출 안내 챗봇") as demo:

    def click_send(user_message, histories):
        print("전송 버튼 클릭됨")
        if not user_message.strip():
            yield histories, ""
            return
        previous = previous_question(histories)
        histories.append({"role": "user", "content": user_message})
        # 답변이 오기 전까지 안내 문구를 먼저 보여 줌
        yield histories + [{"role": "assistant", "content": "🔎 문서를 찾는 중이에요..."}], ""
        histories.append({"role": "assistant", "content": make_answer(user_message, previous)})
        yield histories, ""

    gr.HTML(HEADER, padding=False)
    chatbot = gr.Chatbot(
        elem_id="chat", show_label=False, height=600, placeholder=PLACEHOLDER, buttons=["copy"]
    )

    with gr.Row(elem_id="input-row"):
        input_textbox = gr.Textbox(
            show_label=False, container=False, scale=5, lines=1, max_lines=3,
            placeholder="예) 안 입는 티셔츠 신대방삼거리역 근처 어디에 버려?",
        )
        send_button = gr.Button("전송", scale=1, variant="primary", elem_id="send")

    send_button.click(
        click_send, inputs=[input_textbox, chatbot], outputs=[chatbot, input_textbox]
    )
    input_textbox.submit(
        click_send, inputs=[input_textbox, chatbot], outputs=[chatbot, input_textbox]
    )

    with gr.Row(elem_id="examples"):
        for example in EXAMPLES:
            # 예시 버튼을 누르면 바로 질문
            button = gr.Button(example, size="sm")
            button.click(
                click_send, inputs=[button, chatbot], outputs=[chatbot, input_textbox]
            )

    clear_button = gr.Button("대화 지우기", size="sm", elem_id="clear")
    clear_button.click(lambda: ([], ""), outputs=[chatbot, input_textbox])
    gr.HTML('<div id="note">AI 답변은 틀릴 수 있어요. 정확한 기준과 금액은 동작구청에서 확인하세요.</div>')

if __name__ == "__main__":
    demo.launch(inbrowser=True, theme=THEME, css=CSS)
