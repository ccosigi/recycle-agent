"""검색 방식 4가지를 질문 30개로 비교

사용법: python evaluate.py             검색 정확도만 (GPT 호출 없음)
        python evaluate.py --answers   지식 기반 답변 30개를 처음부터 저장
        python evaluate.py --resume    멈춘 곳부터 이어서

Hit@1    : 1등이 정답 문서인 비율
Hit@3    : 3등 안에 정답 문서가 하나라도 있는 비율
MRR      : 정답이 처음 나온 순위의 역수 평균 (10등 밖이면 0)
Recall@5 : 정답 문서 중 5등 안에 들어온 비율의 평균
"""
import csv
import json
import sys
import time

from check_search import MODES, ask, search
from config import BASE, ContentFiltered, load_env

REFUSALS = ["확인할 수 없", "알 수 없", "찾을 수 없", "정보가 없", "제공할 수 없",
            "제공하지 않", "포함되어 있지 않", "나와 있지 않", "답변할 수 없", "답할 수 없"]


def score(ranked, relevant):
    """검색 결과 id 순서와 정답 id 목록 → 점수 4개"""
    first = next((i for i, x in enumerate(ranked[:10], 1) if x in relevant), None)
    return {
        "Hit@1": float(first == 1),
        "Hit@3": float(bool(first and first <= 3)),
        "MRR": 1 / first if first else 0.0,
        "Recall@5": len(set(ranked[:5]) & set(relevant)) / len(relevant),
    }


def save_csv(name, rows):
    # 엑셀에서 한글이 깨지지 않게 utf-8-sig로 저장
    with open(BASE / name, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def check_answer(q, answer):
    """자동 1차 채점. 최종 판단은 사람이 해야 함"""
    refused = any(x in answer for x in REFUSALS)
    if not q["answerable"]:
        return "거절함" if refused else "거절 안 함(확인 필요)"
    missing = [k for k in q["keywords"] if k not in answer]
    if missing:
        return f"빠진 말: {', '.join(missing)}"
    return "일부 거절(확인 필요)" if refused else "통과"


def evaluate_search(env, questions):
    detail, summary = [], []
    for mode in MODES:
        scores = []
        for q in questions:
            ranked = [v["id"] for v in search(env, mode, q["question"], top=10)]
            s = score(ranked, q["relevant"])
            scores.append(s)
            detail.append({"방식": mode, "번호": q["no"], "질문": q["question"],
                           "정답": " ".join(q["relevant"]), "검색 상위 5": " ".join(ranked[:5]), **s})
        summary.append({"방식": mode, **{k: round(sum(s[k] for s in scores) / len(scores), 3)
                                         for k in scores[0]}})
        print(f"  {mode} 완료")
    return summary, detail


def evaluate_answers(env, questions, resume):
    rows, path = [], BASE / "eval_answers.csv"
    if resume and path.exists():
        with open(path, encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
    done = {r["질문"] for r in rows}
    todo = [q for q in questions if q["question"] not in done]
    print(f"답변 평가: {len(todo)}개 (이미 끝난 {len(done)}개 제외)")
    for q in todo:
        start = time.time()
        try:
            answer, _ = ask(env, q["question"])
            result = check_answer(q, answer)
        except ContentFiltered:
            answer, result = "", "콘텐츠 필터 차단"
        sec = round(time.time() - start, 1)
        rows.append({"번호": q["no"], "질문": q["question"], "답이 있는 질문": q["answerable"],
                     "초": sec, "자동 채점": result, "사람 채점": "", "답변": answer})
        save_csv(path.name, rows)         # 한 문제 끝날 때마다 저장
        print(f"  {q['no']:2d}. {sec:5.1f}초  {result}")
    if rows:
        avg = sum(float(r["초"]) for r in rows) / len(rows)
        print(f"평균 {avg:.1f}초 / 통과 {sum(r['자동 채점'] == '통과' for r in rows)} / "
              f"거절함 {sum(r['자동 채점'] == '거절함' for r in rows)} / "
              f"필터 차단 {sum(r['자동 채점'] == '콘텐츠 필터 차단' for r in rows)} / 전체 {len(rows)}")
    print("저장: eval_answers.csv ('사람 채점' 칸을 직접 채우세요)")


if __name__ == "__main__":
    env = load_env()
    questions = json.loads((BASE / "eval_questions.json").read_text(encoding="utf-8"))
    answerable = [q for q in questions if q["answerable"]]

    if "--answers" in sys.argv or "--resume" in sys.argv:
        evaluate_answers(env, questions, "--resume" in sys.argv)
        raise SystemExit

    print(f"검색 평가: 답이 있는 질문 {len(answerable)}개 x 방식 {len(MODES)}가지")
    summary, detail = evaluate_search(env, answerable)
    save_csv("eval_summary.csv", summary)
    save_csv("eval_detail.csv", detail)

    print(f"\n{'Hit@1':>7}{'Hit@3':>7}{'MRR':>7}{'Recall@5':>10}  방식")
    for r in summary:
        print(f"{r['Hit@1']:7.3f}{r['Hit@3']:7.3f}{r['MRR']:7.3f}{r['Recall@5']:10.3f}  {r['방식']}")
    print("\n저장: eval_summary.csv, eval_detail.csv")
