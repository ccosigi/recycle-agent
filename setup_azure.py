"""Azure 리소스를 순서대로 만드는 스크립트 (여러 번 실행해도 됨)

사용법: python setup_azure.py        전체 만들기
        python setup_azure.py --kb   지식 원본·지식 기반만 다시 저장 (답변 지침을 고쳤을 때)

chunks.json → Blob 업로드 → 인덱스 → 데이터 원본 → 기술 세트 → 인덱서 실행 → 지식 원본 → 지식 기반
임베딩은 AI Search가 Foundry 모델을 호출해서 만듦
(.env의 FOUNDRY_KEY가 있으면 키, 없으면 관리 ID로 연결)
"""
import json
import sys
import time

from azure.core.exceptions import AzureError, ResourceExistsError
from azure.storage.blob import BlobServiceClient

from config import BASE, KB_API, call, load_env


def read_template(env, name):
    def fill(v):
        if isinstance(v, str):
            for k, value in env.items():
                v = v.replace("${" + k + "}", value)
            return v
        if isinstance(v, list):
            return [fill(x) for x in v]
        if isinstance(v, dict):
            filled = {k: fill(x) for k, x in v.items()}
            if filled.get("apiKey") == "":    # 키가 없으면 관리 ID로 연결
                del filled["apiKey"]
            return filled
        return v

    return fill(json.loads((BASE / "azure" / name).read_text(encoding="utf-8")))


def upload(env):
    try:
        service = BlobServiceClient.from_connection_string(env["STORAGE_CONNECTION_STRING"])
        try:
            service.create_container(env["STORAGE_CONTAINER"])   # 비공개 컨테이너
        except ResourceExistsError:
            pass
        blob = service.get_blob_client(env["STORAGE_CONTAINER"], "recycle/chunks.json")
        blob.upload_blob((BASE / "chunks.json").read_bytes(), overwrite=True)
    except (AzureError, ValueError) as e:
        raise SystemExit(f"Blob 업로드 실패: {type(e).__name__} (연결 문자열과 컨테이너 이름 확인)")


def last_run(env):
    res = call(env, "GET", "indexers/recycle-indexer/status", ok=(200, 404))
    return (res.json().get("lastResult") or {}) if res.status_code == 200 else {}


def run_indexer(env):
    before = last_run(env).get("startTime")
    created = call(env, "PUT", "indexers/recycle-indexer",
                   read_template(env, "4_indexer.json")).status_code == 201
    if not created:                       # 새로 만들면 자동 실행, 이미 있으면 직접 실행
        call(env, "POST", "indexers/recycle-indexer/run", ok=(202, 409))

    for _ in range(60):
        time.sleep(5)
        r = last_run(env)
        if r.get("startTime") and r["startTime"] != before and r.get("status") != "inProgress":
            break
    else:
        raise SystemExit("인덱서가 5분 안에 끝나지 않았어요. 포털의 인덱서 화면을 확인하세요.")

    print(f"   상태 {r['status']} / 처리 {r.get('itemsProcessed')} / 실패 {r.get('itemsFailed')}")
    for e in (r.get("errors") or [])[:3]:
        print("   오류:", e.get("errorMessage"), "/", (e.get("details") or "")[:300])
    if r["status"] != "success" or r.get("itemsFailed"):
        raise SystemExit("   인덱서 실패. FOUNDRY_KEY(또는 관리 ID 역할)와 FOUNDRY_ENDPOINT를 확인하세요.")


def check_count(env, expected):
    for _ in range(12):                   # 개수 반영에 몇 초 걸릴 수 있음
        count = int(call(env, "GET", "indexes/recycle-index/docs/$count").content.decode("utf-8-sig"))
        if count == expected:
            break
        time.sleep(5)
    print(f"   문서 {count}개 (예상 {expected}개)")
    if count != expected:
        raise SystemExit("   개수가 달라요. 포털에서 인덱스를 확인하세요.")


if __name__ == "__main__":
    env = load_env()
    if "--kb" not in sys.argv:
        expected = len(json.loads((BASE / "chunks.json").read_text(encoding="utf-8")))
        print("1. chunks.json 업로드")
        upload(env)
        print("2. 인덱스")
        call(env, "PUT", "indexes/recycle-index", read_template(env, "1_index.json"))
        print("3. 데이터 원본")
        call(env, "PUT", "datasources/recycle-datasource", read_template(env, "2_datasource.json"))
        print("4. 기술 세트 (임베딩)")
        call(env, "PUT", "skillsets/recycle-skillset", read_template(env, "3_skillset.json"))
        print("5. 인덱서 실행")
        run_indexer(env)
        check_count(env, expected)
    print("6. 지식 원본")
    call(env, "PUT", "knowledgesources/recycle-ks",
         read_template(env, "5_knowledge_source.json"), api=KB_API)
    print("7. 지식 기반")
    call(env, "PUT", "knowledgebases/recycle-kb",
         read_template(env, "6_knowledge_base.json"), api=KB_API)
    print("완료! 이제 check_search.py를 실행하세요.")
