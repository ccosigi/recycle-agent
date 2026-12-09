"""사진 판별 MCP 서버: 사진 속 버리려는 물건을 알아봄 (Azure AI Foundry gpt-4o-mini)

- 사진 파일은 에이전트가 IMAGE_DIR에 저장해 두고, 이 서버에는 사진 ID(파일 이름)만 넘김
  (사진을 글자로 바꿔 함수 인자로 넘기면 토큰 낭비가 커서)
- 결과는 정해진 JSON 형식으로만 받음 → 에이전트가 확신도로 '확인 질문' 규칙을 코드로 걸 수 있음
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

SYSTEM = """사진 속에서 사용자가 버리려는 물건 하나를 알아보세요. 분리배출은 재질에 따라 방법이 달라지므로 재질을 꼭 확인하세요.
- material에는 물건의 주된 재질을 고르세요: 유리, 투명 페트(무색 투명한 페트병), 플라스틱(유색 페트, 그 밖의 플라스틱),
  종이, 도자기(사기·자기 그릇 등), 금속, 섬유(옷, 이불, 인형 등), 기타, 알 수 없음.
  비슷해 보여 헷갈리면(예: 도자기와 멜라민 그릇, 유리병과 투명 플라스틱병) 알 수 없음으로 하거나 confidence를 낮추세요.
- item은 재질이 드러나는 분리배출용 이름으로 쓰세요. 예) 유리병, 투명 페트병, 사기그릇, 종이책, 티셔츠, 솜이불, 곰인형
- 비슷해서 헷갈리는 물건이 있으면 candidates에 2~3개 적고 confidence를 낮추세요.
- 옷, 신발, 이불처럼 상태에 따라 버리는 방법이 달라지는 물건은 구멍, 얼룩, 해진 곳이 보이는지 확인하세요.
  상태가 보이면 condition_visible을 true로 하고 condition은 "깨끗함" 또는 "해짐·오염" 중 하나로 고르세요.
  사진으로 상태를 알 수 없을 때만 condition_visible을 false, condition을 "알 수 없음"으로 하세요.
- 사진에 물건이 여러 개이거나 무엇을 버리려는지 분명하지 않으면 is_single_item을 false로 하세요.
- 보이지 않는 것을 추측하지 말고, 모르면 confidence를 low로 하세요.
- 사람, 얼굴, 집 안 정보 등 물건 외의 내용은 적지 마세요.
- note에는 판단 근거를 한국어 한 문장으로 쓰세요."""

SCHEMA = {
    "type": "object",
    "properties": {
        "item": {"type": "string"},
        "material": {"type": "string", "enum": ["유리", "투명 페트", "플라스틱", "종이", "도자기",
                                                "금속", "섬유", "기타", "알 수 없음"]},
        "candidates": {"type": "array", "items": {"type": "string"}},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
        "condition_visible": {"type": "boolean"},
        "condition": {"type": "string", "enum": ["깨끗함", "해짐·오염", "알 수 없음"]},
        "is_single_item": {"type": "boolean"},
        "note": {"type": "string"},
    },
    "required": ["item", "material", "candidates", "confidence", "condition_visible", "condition", "is_single_item", "note"],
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
                {"type": "text", "text": "이 사진 속 버리려는 물건을 알아봐 주세요."},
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
    result["model"] = DEPLOYMENT
    result["seconds"] = round(time.time() - start, 1)
    return result


server = MCPServer(name="recycle-vision",
                   instructions="사진 ID로 사진 속 버리려는 물건을 알아봄 (Azure gpt-4o-mini)")


@server.tool()
def identify_item(image_id: str) -> dict:
    """사용자가 올린 사진에서 버리려는 물건을 알아본다.

    Args:
        image_id: 에이전트가 저장해 둔 사진 ID (예: "3f2a...9c.jpg")

    Returns:
        item(재질이 드러나는 물건 이름), material(유리/투명 페트/플라스틱/종이/도자기/금속/섬유/기타/알 수 없음),
        candidates(헷갈리는 후보), confidence(high/medium/low),
        condition_visible(상태가 보이는지), condition(깨끗함/해짐·오염/알 수 없음),
        is_single_item(물건이 하나인지), note(판단 근거).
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
