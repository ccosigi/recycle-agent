"""분리배출 문서를 RAG용 청크(chunks.json)로 만드는 스크립트. 표준 라이브러리만 사용.

입력
  docs/byeolpyo1_2026_raw.txt : 별표 1 PDF에서 뽑은 글자 (pdftotext -raw)
  docs/dongjak_*.html         : 동작구청 페이지 (없으면 처음 한 번 내려받음)
출력
  chunks.json                 : 청크 목록

청크 기준: 글자 수가 아니라 '세부품목 1개 = 청크 1개'
"""
import html
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE = Path(__file__).resolve().parent
DOCS = BASE / "docs"

LAW_SOURCE = "재활용가능자원의 분리수거 등에 관한 지침 [별표 1] (기후에너지환경부훈령 제18호)"
LAW_URL = "https://news.seoul.go.kr/env/?p=558699"
DONGJAK = "https://www.dongjak.go.kr/portal"


# ===== 1. 별표 1 =====
# PDF 줄바꿈 때문에 단어가 끊긴 곳을 이어 줌
JOIN = [
    ("비닐포 장지", "비닐포장지"), ("종이와 분리 되지", "종이와 분리되지"),
    ("반듯 하게", "반듯하게"), ("종이 호일", "종이호일"), ("처 리등", "처리 등"),
    ("살충 제용기", "살충제용기"), ("폴리 에틸렌테레프탈 레이트", "폴리에틸렌테레프탈레이트"),
    ("폴리에틸렌테레 프탈레이트", "폴리에틸렌테레프탈레이트"), ("(PET) 병", "(PET)병"),
    ("부착 된", "부착된"), ("지 자체", "지자체"), ("봉제 인형", "봉제인형"),
    ("분리 할 수", "분리할 수"), ("1 회용비 닐봉투", "1회용 비닐봉투"),
    ("1 회용", "1회용"), ("발 포스티렌", "발포스티렌"), ("합성 수지포장재", "합성수지포장재"),
    ("골프가 방", "골프가방"), ("달린 가 방", "달린 가방"), ("산 화은", "산화은"),
    ("수거 에 배출", "수거에 배출"), ("전용수 거함", "전용수거함"), ("경 우", "경우"),
    ("판 매업자", "판매업자"), ("폐 기물", "폐기물"), ("운영 하는", "운영하는"),
    ("러 닝머신", "러닝머신"), ("전기정 수기", "전기정수기"), ("전 자레인지", "전자레인지"),
    ("형 광등", "형광등"), ("전기 손난로", "전기손난로"), ("해당 하지", "해당하지"),
    ("( L E D )", "(LED)"), ("통 하여", "통하여"), ("설 치", "설치"), ("시행지 침", "시행지침"),
    ("실태 를", "실태를"), ("1 차", "1차"), ("2 차", "2차"),
    ("빨대, 비닐등종이팩과다른재질은제거한후배출", "빨대, 비닐 등 종이팩과 다른 재질은 제거한 후 배출"),
    ("소주, 맥주등빈용기보증금대상유리병은소매점", "소주, 맥주 등 빈용기보증금 대상 유리병은 소매점"),
    ("무인회수기등반납처에반납시보증금환급", "무인회수기 등 반납처에 반납시 보증금 환급"),
    ("들어간유리제품", "들어간 유리제품"),
]
CATEGORY = r"[가나다라마바사아자차카타파]"


def reflow(text):
    """잘게 쪼개진 줄을 '품목 / · 세부품목 / - 배출요령 / ※ 참고' 줄로 다시 묶음"""
    lines = [x.strip() for x in text.split("\n") if x.strip()]
    out = []
    for i, line in enumerate(lines):
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        is_category = re.fullmatch(CATEGORY, line) and nxt.startswith(".")
        if is_category or re.match(r"^[-·※@]", line) or not out:
            out.append(line)
        elif re.match(r"^[,.:)]", line):
            out[-1] += line
        elif out[-1][-1] in "(-·":
            out[-1] += line
        else:
            out[-1] += " " + line
    text = "\n".join(out)
    # 한 줄에 붙어 나온 칸을 나눔
    text = re.sub(rf"(?<=배출) (?={CATEGORY}\. )", "\n", text)
    text = re.sub(rf"(?m)^({CATEGORY}\.[^\n]*?) +· *(?=\S)", r"\1\n·", text)
    text = text.replace("카. 전기·전자제품·대형", "카. 전기·전자제품\n·대형")
    text = text.replace("아. 발포 합성수지·스티로폼", "아. 발포 합성수지\n·스티로폼")
    text = re.sub(r"(?<=[가-힣)]) ?-(?=[가-힣])", "\n-", text)
    text = re.sub(r"(?<=[가-힣)]) - (?=[가-힣])", "\n- ", text)
    return text


def clean(s):
    s = re.sub(r"\s+", " ", s).strip()
    s = s.replace("( L E D )", "(LED)").replace("(P E T)", "(PET)").replace("본체 + 모니터", "본체+모니터")
    s = re.sub(r"\s+([,.)」])", r"\1", s)
    s = re.sub(r"([(「])\s+", r"\1", s)
    s = re.sub(r"(?<=[가-힣A-Z])\s+\(", "(", s)
    if not s.startswith("·"):
        s = re.sub(r"\s*([ㆍ․·])\s*(?=\S)", r"\1", s)
    s = re.sub(r"(?<=[)」]) (?=(을|를|은|는|의)(\s|$))", "", s)
    s = re.sub(r"\)(?=등)", ") ", s)
    s = re.sub(r"(?<=[A-Z]) (?=(는|가)\s)", "", s)
    for a, b in JOIN:
        s = s.replace(a, b)
    return re.sub(r"^([-·※])\s*", r"\1 ", s)


def law_chunks():
    pages = (DOCS / "byeolpyo1_2026_raw.txt").read_text(encoding="utf-8").split("\f")
    chunks, notes = [], []

    def parse(page_numbers, section):
        marked = []
        for p in page_numbers:
            t = pages[p - 1]
            t = re.sub(r"품목 세부품목 배\s*출\s*요\s*령", "", t)
            # 표 아래 '비고'는 따로 청크로 만듦
            m = re.search(r"비고\s*1\s*\..*?수거체계 유지", t, re.S)
            if m:
                notes.append((section, p, m.group(0)))
                t = t[: m.start()] + t[m.end():]
            marked.append(f"@P{p}\n{t}")
        category, subs, content, page, start = "", [], [], page_numbers[0], None

        def flush():
            nonlocal subs, content, start
            if content:
                chunks.append({"section": section, "category": category,
                               "subs": subs, "content": content, "page": start})
            elif subs and chunks and chunks[-1]["category"] == category:
                chunks[-1]["subs"] += subs      # 배출요령 칸을 같이 쓰는 세부품목
            subs, content, start = [], [], None

        for line in reflow("\n".join(marked)).split("\n"):
            m = re.match(r"^@P(\d+)\s*(.*)", line)
            if m:                                # 쪽이 바뀌면 앞 문장을 이어 감
                page = int(m.group(1))
                if not m.group(2):
                    continue
                line = m.group(2)
                if not re.match(rf"^([-·※]|{CATEGORY}\.)", line):
                    if content:
                        content[-1] += " " + line
                    continue
            m = re.match(rf"^({CATEGORY})\. ?(.*)", line)
            if m:
                flush()
                category = m.group(2)
            elif line.startswith("·"):
                if content:
                    flush()
                subs.append(line[1:].strip())
                start = start or page
            elif line.startswith(("-", "※")):
                content.append(line)
                start = start or page
        flush()

    parse([1, 2, 3, 4, 5], "1. 품목별 배출")
    parse([8], "3. 기타 재활용가능자원")

    result = []
    for c in chunks:
        category = clean(c["category"])
        item = " / ".join(clean(s) for s in c["subs"])
        body = "\n".join(clean(x) for x in c["content"])
        result.append({
            "title": f"{category} - {item}",
            "category": category,
            "content": f"[전국 기준] 품목: {category} / 세부품목: {item}\n{body}",
            "page": c["page"],
        })
    for section, page, text in notes:
        body = clean(re.sub(r"\s+", " ", text))
        result.append({
            "title": f"{section} 비고",
            "category": "비고",
            "content": f"[전국 기준] {section} 비고\n{body}",
            "page": page,
        })
    for i, r in enumerate(result, 1):
        r.update(id=f"law-{i:03d}", region="전국", doc_type="지침", source=LAW_SOURCE,
                 url=LAW_URL, effective_date="2026-01-01", updated_date="")
    return result


# ===== 2. 동작구청 =====
def get_page(name, url):
    path = DOCS / f"dongjak_{name}.html"
    if not path.exists():
        with urllib.request.urlopen(url, timeout=30) as r:
            path.write_bytes(r.read())
        time.sleep(0.4)
    return path.read_text(encoding="utf-8", errors="replace")


def text_of(fragment):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", fragment))).strip()


def page_lines(page):
    page = re.sub(r"(?s)<!--.*?-->|<(script|style).*?</\1>", "", page)
    page = re.sub(r"<(br|/p|/li|/tr|/td|/th|/h\d|/div|/dd)[^>]*>", "\n", page)
    page = html.unescape(re.sub(r"<[^>]+>", "", page))
    return [y for y in (re.sub(r"\s+", " ", x).strip() for x in page.split("\n")) if y]


def updated_date(page):
    m = re.search(r"최종업데이트.*?(\d{4})년\s*(\d+)월\s*(\d+)일", page, re.S)
    return f"{m[1]}-{int(m[2]):02d}-{int(m[3]):02d}" if m else ""


def dongjak_chunks():
    result = []

    def add(prefix, title, category, body, source, url, date):
        n = sum(r["id"].startswith(prefix) for r in result) + 1
        result.append({
            "title": title, "category": category,
            "content": f"[동작구 기준] {title}\n{body}", "page": 0,
            "id": f"{prefix}-{n:03d}", "region": "동작구", "doc_type": "구청 안내",
            "source": source, "url": url, "effective_date": "", "updated_date": date,
        })

    # 2-1. 생활쓰레기 배출
    url = f"{DONGJAK}/main/contents.do?menuNo=200589"
    page = get_page("200589", url)
    lines, date, src = page_lines(page), updated_date(page), "동작구청 생활쓰레기 배출"

    def pick(*keys):
        found = []
        for k in keys:
            hit = [x for x in lines if k in x]
            if not hit:
                raise SystemExit(f"동작구 페이지에서 '{k}' 문장을 못 찾음 (페이지가 바뀐 듯)")
            found.append(hit[0])
        return "\n".join(found)

    add("dj", "침구류(이불, 베개 등)·재사용불가 헌옷·솜인형 배출", "침구·의류",
        pick("침구류"), src, url, date)
    add("dj", "특수마대(PP마대 20ℓ)에 버리는 품목", "특수마대",
        pick("특수 생활폐기물 봉투", "예) 소량의 목재", "특수마대에 들어가지 않는", "특수마대 배출 후"),
        src, url, date)
    add("dj", "배출 시간과 장소", "배출 방법",
        pick("17:00", "목,일요일만 배출", "내 집앞"), src, url, date)
    add("dj", "일반쓰레기·음식물·재활용·대형폐기물 배출 방법", "배출 방법",
        pick("- 일반쓰레기", "- 음식물쓰레기", "- 재활용가능 폐기물", "- 대형생활폐기물"),
        src, url, date)
    for row in re.findall(r"(?s)<tr.*?</tr>", page):
        cells = [text_of(x) for x in re.findall(r"(?s)<t[dh].*?</t[dh]>", row)]
        if cells and cells[0].startswith("특수마대"):
            price = [c for c in cells[1:] if c not in ("-", "")]
            if len(price) != 1:
                raise SystemExit(f"특수마대 가격 칸이 예상과 다름: {cells}")
            add("dj", "특수마대(PP마대) 가격", "요금", f"특수마대(PP마대) 20ℓ: {price[0]}원",
                src, url, date)

    # 2-2. 재활용 배출
    url = f"{DONGJAK}/main/contents.do?menuNo=200592"
    page = get_page("200592", url)
    lines, date, src = page_lines(page), updated_date(page), "동작구청 재활용 폐기물 배출"
    table = re.search(r"(?s)품목별 분리배출 요령</caption>.*?<tbody>(.*?)</tbody>", page)[1]
    names = ["재활용품", "재활용이 안되는 품목", "PP마대(특수마대)에 배출하는 품목"]
    for name, cell in zip(names, re.findall(r"(?s)<td>(.*?)</td>", table), strict=True):
        items = [text_of(x) for x in re.findall(r"(?s)<li>(.*?)</li>", cell)]
        add("dj", name, "분리배출", "\n".join(f"- {x}" for x in items), src, url, date)
    add("dj", "의류·폐형광등·폐건전지 배출", "의류",
        pick("의류는 별도의 분리수거함"), src, url, date)
    add("dj", "폐가전제품 배출", "가전", pick("소형가전 :", "대형가전 :"), src, url, date)

    # 2-3. 대형폐기물 수수료 (같은 품목은 규격별로 묶음)
    url = f"{DONGJAK}/wste/wsteInfo/list.do?menuNo=200737"
    rows = {}
    for p in range(1, 21):
        page = get_page(f"fee_{p:02d}", f"{url}&pageIndex={p}")
        for row in re.findall(r"(?s)<tr.*?</tr>", page):
            cells = [text_of(x) for x in re.findall(r"(?s)<td.*?</td>", row)]
            if len(cells) == 4 and cells[0].isdigit():
                rows[int(cells[0])] = cells[1:]
    if sorted(rows) != list(range(1, len(rows) + 1)):
        raise SystemExit("수수료표 번호가 빠져 있음")
    by_item = {}
    for no in sorted(rows):
        item, size, fee = rows[no]
        won = f"{int(re.sub(r'[^0-9]', '', fee)):,}원"
        by_item.setdefault(item, []).append(f"- {size or '규격 구분 없음'}: {won}")
    for item, fees in by_item.items():
        add("fee", f"{item} 대형폐기물 수수료", "대형폐기물 수수료", "\n".join(fees),
            "동작구청 대형생활폐기물 품목별 수수료", url, "")
    return result, len(rows)


if __name__ == "__main__":
    law = law_chunks()
    dongjak, fee_rows = dongjak_chunks()
    chunks = law + dongjak
    ids = [c["id"] for c in chunks]
    assert len(ids) == len(set(ids)), "id 중복"
    keys = ["id", "title", "category", "content", "region", "doc_type", "source",
            "url", "page", "effective_date", "updated_date"]
    chunks = [{k: c[k] for k in keys} for c in chunks]
    (BASE / "chunks.json").write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2), encoding="utf-8")
    fee = sum(c["id"].startswith("fee") for c in chunks)
    print(f"별표 1: {len(law)}개 / 동작구 안내: {len(dongjak) - fee}개 / "
          f"수수료: {fee}개 (원본 {fee_rows}줄) / 합계 {len(chunks)}개")
