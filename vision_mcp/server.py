"""사진 판별 MCP 서버: 사진 속 버리려는 물건들을 목록으로 알아봄 (Azure AI Foundry gpt-4o-mini)

- 사진 파일은 에이전트가 IMAGE_DIR에 저장해 두고, 이 서버에는 사진 ID(파일 이름)만 넘김
  (사진을 글자로 바꿔 함수 인자로 넘기면 토큰 낭비가 커서)
- 결과는 정해진 JSON 형식(물건 목록)으로만 받음 → 에이전트가 목록·확신도로 '확인 질문'을 코드로 만듦
- 물건 하나만 찍어 올리는 것보다, 이사·정리 때 여러 물건을 한 번에 찍어 묻는 쓰임을 목표로 함
- 모델은 .env의 VISION_DEPLOYMENT로 바꿀 수 있음 (없으면 CHAT_DEPLOYMENT = gpt-4o-mini)

실행: python server.py   (stdio, 보통은 에이전트가 직접 띄움)
"""
import base64
import io
import json
import os
import re
import sys
import time
from pathlib import Path

import requests
from mcp.server.mcpserver import MCPServer
from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from config import load_env                                   # noqa: E402  (기존 .env 읽기)

env = load_env()
DEPLOYMENT = env.get("VISION_DEPLOYMENT") or env["CHAT_DEPLOYMENT"]
IMAGE_DIR = Path(os.getenv("RECYCLE_IMAGE_DIR") or (HERE.parent / ".image_tmp"))
ID_PATTERN = re.compile(r"^[0-9a-f]{32}\.(jpg|jpeg|png|webp)$")   # 경로 조작 방지
MAX_SIDE = 1024                                               # 큰 사진은 줄여서 보냄 (속도, 비용)

MAX_ITEMS = 12                                                # 목록이 너무 길면 확인이 어려워 잘라 냄

SYSTEM = """사진 속에서 사용자가 버리려는 물건들을 모두 찾아 목록으로 만드세요. 분리배출은 재질에 따라 방법이 달라지므로 재질을 꼭 확인하세요.
- 물건마다 items에 하나씩 적으세요. 같은 종류가 여러 개면 한 줄로 묶고 count에 개수를 적으세요(신발 한 켤레는 1).
  사용자가 무엇을 버릴지는 나중에 직접 고르므로, 가구·가전·옷·신발·상자 등 사진 속 물건을 빠짐없이 적으세요.
  의자 위, 상자 위, 다른 물건에 걸치거나 겹친 물건도 따로 적으세요. 바닥·벽·풀·나뭇가지처럼 배경인 것만 빼고,
  많으면 큰 물건부터 최대 12개.
- material에는 주된 재질을 고르세요: 유리, 투명 페트(무색 투명한 페트병), 플라스틱(유색 페트, 그 밖의 플라스틱),
  종이, 도자기(사기·자기 그릇 등), 금속, 섬유(옷, 이불, 인형 등), 가죽, 고무, 목재, 전자제품, 기타, 알 수 없음.
  여러 재질이 섞인 가구·물건은 가장 많은 재질을 고르세요.
- item은 재질이 드러나는 분리배출용 이름으로 쓰세요. 예) 유리병, 투명 페트병, 사기그릇, 종이상자, 셔츠, 가죽 구두, 고무 슬리퍼, 철제 의자
- wearable은 옷·신발·가방·이불처럼 다시 쓸 수 있는지(상태)에 따라 버리는 방법이 달라지는 물건이면 true로 하세요.
- condition: 구멍·얼룩·해진 곳이 보이면 "해짐·오염", 깨끗해 보이면 "깨끗함", 알 수 없으면 "알 수 없음".
- confidence: 무엇인지 확실하면 high, 대체로 맞으면 medium, 헷갈리면 low.
- 보이지 않는 것을 추측하지 마세요. 사람, 얼굴, 글씨 속 개인 정보 등 물건 외의 내용은 적지 마세요.
- more_items_hidden: 물건이 겹쳐 있거나 너무 많아 목록에 다 적지 못했으면 true.
- note에는 사진 전체에 대한 판단 근거를 한국어 한 문장으로 쓰세요."""

ITEM = {
    "type": "object",
    "properties": {
        "item": {"type": "string"},
        "material": {"type": "string", "enum": ["유리", "투명 페트", "플라스틱", "종이", "도자기", "금속", "섬유",
                                                "가죽", "고무", "목재", "전자제품", "기타", "알 수 없음"]},
        "count": {"type": "integer"},
        "wearable": {"type": "boolean"},
        "condition": {"type": "string", "enum": ["깨끗함", "해짐·오염", "알 수 없음"]},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
    },
    "required": ["item", "material", "count", "wearable", "condition", "confidence"],
    "additionalProperties": False,
}
SCHEMA = {
    "type": "object",
    "properties": {
        "items": {"type": "array", "items": ITEM},
        "more_items_hidden": {"type": "boolean"},
        "note": {"type": "string"},
    },
    "required": ["items", "more_items_hidden", "note"],
    "additionalProperties": False,
}


def to_data_url(path):
    """사진을 긴 변 1024px 이하 JPEG로 줄여 data URL로 만듦"""
    img = Image.open(path)
    img = img.convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def identify_file(path):
    """사진 파일 경로 → 판별 결과 dict (서버 밖에서 직접 시험할 때도 씀)"""
    url = f"{env['FOUNDRY_ENDPOINT']}/openai/deployments/{DEPLOYMENT}/chat/completions?api-version=2024-10-21"
    body = {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": [
                {"type": "text", "text": "이 사진 속 버리려는 물건들을 목록으로 알려 주세요."},
                {"type": "image_url", "image_url": {"url": to_data_url(path), "detail": "auto"}},
            ]},
        ],
        "temperature": 0,
        "response_format": {"type": "json_schema",
                            "json_schema": {"name": "item", "strict": True, "schema": SCHEMA}},
    }
    headers = {"api-key": env["FOUNDRY_KEY"], "Content-Type": "application/json"}
    start = time.time()
    for wait in (10, 20, 0):                                   # 사용량 한도(429)면 잠깐 쉬고 다시
        try:
            res = requests.post(url, headers=headers, json=body, timeout=60)
        except requests.RequestException as e:
            return {"error": "connection", "detail": type(e).__name__}
        if res.status_code == 429 and wait:
            time.sleep(wait)
            continue
        break
    if res.status_code == 429:
        return {"error": "busy"}
    # 정상 응답에도 content_filter_results 칸이 붙으므로, 실패 응답이거나 생성이 필터로 멈춘 경우만 '막힘'
    if res.status_code != 200:
        if "content management policy" in res.text or "content_filter" in res.text:
            return {"error": "filtered"}
        return {"error": f"http_{res.status_code}"}
    try:
        choice = res.json()["choices"][0]
        if choice.get("finish_reason") == "content_filter":
            return {"error": "filtered"}
        result = json.loads(choice["message"]["content"])
    except (KeyError, IndexError, ValueError, TypeError):
        return {"error": "bad_response"}
    result["items"] = result.get("items", [])[:MAX_ITEMS]
    result["model"] = DEPLOYMENT
    result["seconds"] = round(time.time() - start, 1)
    return result


server = MCPServer(name="recycle-vision",
                   instructions="사진 ID로 사진 속 버리려는 물건들을 목록으로 알아봄 (Azure gpt-4o-mini)")


@server.tool()
def identify_item(image_id: str) -> dict:
    """사용자가 올린 사진에서 버리려는 물건들을 목록으로 알아본다. 물건이 하나여도 목록으로 준다.

    Args:
        image_id: 에이전트가 저장해 둔 사진 ID (예: "3f2a...9c.jpg")

    Returns:
        items: [{item(재질이 드러나는 이름), material(재질), count(개수), wearable(옷·신발처럼 상태가 중요한지),
                 condition(깨끗함/해짐·오염/알 수 없음), confidence(high/medium/low)}] 최대 12개,
        more_items_hidden(다 적지 못했는지), note(판단 근거).
        실패하면 error: image_not_found / filtered / busy / connection / http_xxx / bad_response
    """
    if not ID_PATTERN.match(image_id or ""):
        return {"error": "image_not_found"}
    path = IMAGE_DIR / image_id
    if not path.is_file():
        return {"error": "image_not_found"}
    return identify_file(path)


if __name__ == "__main__":
    server.run("stdio")
