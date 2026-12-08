"""서울 의류수거함 위치 MCP 서버 (동작구 + 관악구)

에이전트 코드 밖으로 '가까운 수거함 찾기'를 떼어 낸 것. MCP 규칙을 아는 AI는 누구든 이 도구를 꽂아 쓸 수 있음.
- 데이터: data/ 폴더의 구별 CSV를 읽어 한 가지 형식(구, 동, 주소, 위도, 경도, 기준일)으로 합침
- 구를 늘리려면: CSV를 data/에 넣고 아래 SOURCES에 한 줄 추가 (에이전트 코드는 그대로)
- 장소 → 좌표는 카카오 로컬 API, 거리는 Python으로 계산 (AI가 추측하지 않음)

실행: python server.py   (stdio 방식, 보통은 에이전트가 직접 띄움)
"""
import csv
import io
import math
import os
from collections import defaultdict
from pathlib import Path

import requests
from mcp.server.mcpserver import MCPServer

HERE = Path(__file__).resolve().parent
NEAR_COUNT, MAX_DISTANCE = 5, 2000

# (구, 파일, 기준일, 칸 이름: 동, 주소, 위도, 경도)
SOURCES = [
    ("동작구", "dongjak_20260108.csv", "2026-01-08", ("행정동", "주소", "위도", "경도")),
    ("관악구", "gwanak_20210121.csv", "2021-01-21", ("의류수거함", "위치", "위도", "경도")),
]


def read_csv(path):
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp949"):
        try:
            return list(csv.DictReader(io.StringIO(raw.decode(enc))))
        except UnicodeDecodeError:
            continue
    raise ValueError(f"인코딩을 알 수 없음: {path.name}")


def load_bins():
    bins = []
    for district, name, date, (c_dong, c_addr, c_lat, c_lon) in SOURCES:
        by_coord = defaultdict(set)
        rows = []
        for r in read_csv(HERE / "data" / name):
            try:
                coord = (float(r[c_lat]), float(r[c_lon]))
            except (TypeError, ValueError):
                continue
            dong = r[c_dong].split("-")[0].strip()          # 관악구는 '낙성대동-1' 형식
            addr = r[c_addr].strip()
            rows.append((district, dong, addr, coord, date))
            by_coord[coord].add(addr)
        # 서로 다른 주소 3개 이상이 좌표 하나를 같이 쓰면 좌표를 믿을 수 없어서 제외 (기존 bins.py와 같은 규칙)
        bins += [b for b in rows if len(by_coord[b[3]]) < 3]
    return bins


BINS = load_bins()
DISTRICTS = sorted({b[0] for b in BINS})


def kakao_key():
    key = os.getenv("KAKAO_KEY")
    if key:
        return key
    env = HERE.parent / ".env"                                # 기존 실습 폴더의 .env
    for line in env.read_text(encoding="utf-8-sig").splitlines():
        if line.strip().startswith("KAKAO_KEY="):
            return line.split("=", 1)[1].strip().strip("\"'")
    raise RuntimeError("KAKAO_KEY가 없습니다.")


def find_place(name):
    headers = {"Authorization": f"KakaoAK {kakao_key()}"}
    for kind in ("keyword", "address"):
        res = requests.get(f"https://dapi.kakao.com/v2/local/search/{kind}.json",
                           headers=headers, params={"query": name}, timeout=10)
        res.raise_for_status()
        docs = [d for d in res.json().get("documents", []) if d.get("address_name", "").startswith("서울")]
        if docs:
            return docs[0]
    return None


def distance_m(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371000 * math.asin(math.sqrt(a))


server = MCPServer(name="seoul-clothing-bins",
                   instructions=f"서울 의류수거함 위치 찾기. 지금 데이터가 있는 구: {', '.join(DISTRICTS)}")


@server.tool()
def find_nearest_clothing_bins(place: str, item: str) -> str:
    """장소 근처(2km 안)의 서울 의류수거함을 가까운 순서로 최대 5곳 찾는다. 거리는 직선거리.
    지금 데이터가 있는 구: 동작구, 관악구. 문서에서 그 물건을 의류수거함에 넣어도 된다고 확인된 경우에만 부른다.

    Args:
        place: 기준 장소. 역, 건물, 동, 도로명 주소. 예) "서울대입구역"
        item: 버리려는 물건 이름. 물건 없이 수거함 위치만 물었으면 빈 문자열 "" (에이전트의 안전장치가 확인용으로 씀)
    """
    try:
        p = find_place(place)
    except Exception as e:                                    # 키를 노출하지 않음
        return f"장소를 찾지 못했어요 (카카오 연결 오류: {type(e).__name__})."
    if not p:
        return f"'{place}'을(를) 서울에서 찾지 못했어요. 장소 이름이나 주소를 더 정확히 적어 주세요."
    lat, lon = float(p["y"]), float(p["x"])
    title = p.get("place_name") or p.get("address_name")
    place_gu = next((w for w in p.get("address_name", "").split() if w.endswith("구")), "")
    ranked = sorted((round(distance_m(lat, lon, *b[3])), b) for b in BINS)
    near = [(d, b) for d, b in ranked if d <= MAX_DISTANCE][:NEAR_COUNT]
    if not near:
        if place_gu and place_gu not in DISTRICTS:
            return (f"**{title}**({place_gu})의 의류수거함 위치 데이터는 아직 없어요. "
                    f"지금 데이터가 있는 구: {', '.join(DISTRICTS)}")
        return f"**{title}** {MAX_DISTANCE}m 안에는 의류수거함 데이터가 없어요."
    lines = [f"📍 **{title}에서 가까운 의류수거함** (직선거리)\n"]
    lines += [f"{i}. {b[2]} ({b[0]} {b[1]}) - 약 {d}m" for i, (d, b) in enumerate(near, 1)]
    dates = sorted({f"{b[0]} {b[4]}" for _, b in near})
    lines.append(f"\n(위치 데이터 기준일: {', '.join(dates)})")
    if place_gu and place_gu not in DISTRICTS:
        lines.append(f"참고: {place_gu}의 수거함 데이터는 없어서, 데이터가 있는 가까운 구의 수거함만 보여 드려요.")
    return "\n".join(lines)


if __name__ == "__main__":
    server.run("stdio")
