"""공통 설정: .env 읽기와 Azure AI Search 호출"""
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import requests

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(__file__).resolve().parent
API = "2024-07-01"                  # 인덱스·인덱서·검색
KB_API = "2026-08-01-preview"       # 지식 원본·지식 기반

REQUIRED = ["SEARCH_ENDPOINT", "SEARCH_ADMIN_KEY", "FOUNDRY_ENDPOINT",
            "EMBEDDING_DEPLOYMENT", "CHAT_DEPLOYMENT", "CHAT_MODEL",
            "STORAGE_CONNECTION_STRING", "STORAGE_CONTAINER"]
SECRETS = ["SEARCH_ADMIN_KEY", "STORAGE_CONNECTION_STRING", "FOUNDRY_KEY"]
FOUNDRY_DOMAINS = (".openai.azure.com", ".services.ai.azure.com", ".cognitiveservices.azure.com")


class ContentFiltered(Exception):
    """Azure OpenAI 콘텐츠 필터가 질문이나 답변을 막음"""


def load_env():
    path = BASE / ".env"
    if not path.exists():
        raise SystemExit(".env 파일이 없어요. .env.example을 .env로 복사해서 값을 채워 주세요.")
    env = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            env[key.strip()] = value.strip().strip("\"'")
    missing = [k for k in REQUIRED if not env.get(k)]
    if missing:
        raise SystemExit(f".env에 값이 비어 있어요: {', '.join(missing)}")

    env.setdefault("FOUNDRY_KEY", "")       # 비어 있으면 관리 ID 사용
    env["SEARCH_ENDPOINT"] = env["SEARCH_ENDPOINT"].rstrip("/")
    u = urlparse(env["FOUNDRY_ENDPOINT"])
    if u.scheme != "https" or not (u.hostname or "").endswith(FOUNDRY_DOMAINS):
        raise SystemExit("FOUNDRY_ENDPOINT는 https://...openai.azure.com 같은 주소여야 해요.")
    env["FOUNDRY_ENDPOINT"] = f"https://{u.hostname}"
    return env


def call(env, method, path, body=None, api=API, ok=(200, 201, 202, 204)):
    """AI Search REST 호출. 실패하면 키를 가린 오류를 보여 주고 멈춤"""
    for wait in (5, 15, 30, 0):           # 요청이 몰리면(429/503) 잠깐 쉬고 다시 시도
        try:
            res = requests.request(
                method, f"{env['SEARCH_ENDPOINT']}/{path}", params={"api-version": api},
                headers={"api-key": env["SEARCH_ADMIN_KEY"], "Content-Type": "application/json"},
                json=body, timeout=120,
            )
        except requests.RequestException as e:
            raise SystemExit(f"연결 실패 ({path}): {type(e).__name__}")
        if res.status_code not in (429, 503) or not wait:
            break
        print(f"  (요청이 몰려 {wait}초 대기)")
        time.sleep(wait)
    if res.status_code not in ok:
        if res.status_code == 400 and "content management policy" in res.text:
            raise ContentFiltered
        text = res.text
        for k in SECRETS:
            if env[k]:
                text = text.replace(env[k], "***")
        raise SystemExit(f"오류 {res.status_code} ({method} {path})\n{text}")
    return res
