"""검색 방식 4가지와 지식 기반 답변을 눈으로 비교

사용법: python check_search.py "솜이불 의류수거함에 넣어도 돼?"
"""
import sys
import time

from config import KB_API, ContentFiltered, call, load_env

SELECT = "id, title, region, source, page"


def search_body(mode, question, top=3):
    vector = [{"kind": "text", "text": question, "fields": "content_vector", "k": 50}]
    body = {"select": SELECT, "top": top}
    if mode != "벡터":
        body["search"] = question
    if mode != "키워드":
        body["vectorQueries"] = vector
    if mode == "하이브리드+의미":
        body |= {"queryType": "semantic", "semanticConfiguration": "recycle-semantic"}
    return body


MODES = ["키워드", "벡터", "하이브리드", "하이브리드+의미"]


def search(env, mode, question, top=3):
    res = call(env, "POST", "indexes/recycle-index/docs/search", search_body(mode, question, top))
    return res.json()["value"]


def ask(env, question):
    """지식 기반에 질문 → (답변, 근거 목록)"""
    res = call(env, "POST", "knowledgebases/recycle-kb/retrieve", {
        "messages": [{"role": "user", "content": [{"type": "text", "text": question}]}],
        "outputMode": "answerSynthesis",
        "retrievalReasoningEffort": {"kind": "low"},
        "includeActivity": True,
        "knowledgeSourceParams": [{
            "knowledgeSourceName": "recycle-ks",
            "kind": "searchIndex",
            "includeReferences": True,
            "includeReferenceSourceData": True,
        }],
    }, api=KB_API, ok=(200, 206))
    data = res.json()
    return data["response"][0]["content"][0]["text"], data.get("references") or []


if __name__ == "__main__":
    env = load_env()
    question = " ".join(sys.argv[1:]) or "솜이불 의류수거함에 넣어도 돼?"
    print("질문:", question)
    for mode in MODES:
        print(f"\n[{mode}]")
        for i, v in enumerate(search(env, mode, question), 1):
            print(f"  {i}. ({v['region']}) {v['title']}  {v['id']}")

    print("\n[지식 기반 답변]")
    start = time.time()
    try:
        answer, references = ask(env, question)
    except ContentFiltered:
        raise SystemExit("콘텐츠 필터가 막았어요. 표현을 바꿔서 다시 질문해 보세요.")
    print(answer)
    print(f"({time.time() - start:.1f}초)")
    for r in references:
        d = r.get("sourceData") or {}
        if f"[ref_id:{r.get('id')}]" in answer:
            page = f" {d['page']}쪽" if d.get("page") else ""
            print(f"  [ref_id:{r['id']}] {d.get('source')}{page} - {d.get('title')}\n    {d.get('url')}")
