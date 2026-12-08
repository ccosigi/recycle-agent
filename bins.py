"""가까운 의류수거함 찾기: 카카오(장소 → 좌표) + AI Search(수거함 좌표) + 거리 계산"""
import math
from collections import defaultdict

import requests

NEAR_COUNT = 5                           # 가까운 곳 몇 개를 보여 줄지
MAX_DISTANCE = 2000                      # 이 거리(m)보다 멀면 안 보여 줌
_bins = None


class BinError(Exception):
    """채팅창에 그대로 보여 줄 오류"""


def find_place(env, name):
    key = env.get("KAKAO_KEY")
    if not key:
        raise BinError("위치를 찾으려면 .env에 KAKAO_KEY(카카오 REST API 키)가 필요해요.")
    # 장소 이름으로 먼저 찾고(동작구 중심 6km 안), 없으면 주소로 찾음
    searches = [
        ("keyword", {"query": name, "x": "126.945", "y": "37.497", "radius": 6000}),
        ("address", {"query": name}),
    ]
    for kind, params in searches:
        try:
            res = requests.get(
                f"https://dapi.kakao.com/v2/local/search/{kind}.json",
                headers={"Authorization": f"KakaoAK {key}"}, params=params, timeout=10,
            )
        except requests.RequestException:
            raise BinError("카카오에 연결하지 못했어요.")
        if res.status_code != 200:
            raise BinError(f"카카오 오류 {res.status_code}: {res.text.replace(key, '***')}")
        documents = res.json().get("documents", [])
        if documents:
            return documents
    return []


def load_bins(env):
    """처음 만든 clothing-index에서 수거함 416건을 가져옴 (한 번만)"""
    global _bins
    if _bins is not None:
        return _bins
    try:
        res = requests.post(
            f"{env['SEARCH_ENDPOINT']}/indexes/clothing-index/docs/search?api-version=2024-07-01",
            headers={"Api-Key": env["SEARCH_ADMIN_KEY"], "Content-Type": "application/json"},
            json={"search": "*", "select": "dong, address, latitude, longitude", "top": 1000},
            timeout=30,
        )
    except requests.RequestException:
        raise BinError("AI Search에 연결하지 못했어요.")
    if res.status_code != 200:
        raise BinError(f"의류수거함 데이터를 읽지 못했어요. AI Search 오류 {res.status_code}")

    by_address, by_coord = {}, defaultdict(set)
    for v in res.json()["value"]:
        try:
            coord = (float(v["latitude"]), float(v["longitude"]))
        except (TypeError, ValueError):
            continue
        address = (v["address"] or "").strip()
        by_address[address] = (v["dong"] or "동 정보 없음", address, coord)
        by_coord[coord].add(address)
    # 서로 다른 주소 3개 이상이 좌표 하나를 같이 쓰면 좌표를 믿을 수 없어서 제외
    _bins = [b for b in by_address.values() if len(by_coord[b[2]]) < 3]
    return _bins


def distance_m(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (
        math.sin((p2 - p1) / 2) ** 2
        + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    )
    return 2 * 6371000 * math.asin(math.sqrt(a))


def nearest_bins(env, place_name):
    """장소 이름 → 가까운 의류수거함 안내문"""
    try:
        places = find_place(env, place_name)
        if not places:
            return f"'{place_name}'을(를) 찾지 못했어요. 장소 이름이나 주소를 더 정확히 적어 주세요."
        place = places[0]
        lat, lon = float(place["y"]), float(place["x"])      # 카카오: x=경도, y=위도
        title = place.get("place_name") or place.get("address_name")
        ranked = sorted(
            (round(distance_m(lat, lon, *coord)), dong, address)
            for dong, address, coord in load_bins(env)
        )
    except BinError as e:
        return str(e)

    near = [r for r in ranked if r[0] <= MAX_DISTANCE][:NEAR_COUNT]
    if not near:
        return f"**{title}** {MAX_DISTANCE}m 안에는 동작구 의류수거함이 없어요."
    lines = [f"📍 **{title}에서 가까운 의류수거함** (직선거리)\n"]
    lines += [f"{i}. {address} ({dong}) - 약 {d}m" for i, (d, dong, address) in enumerate(near, 1)]
    return "\n".join(lines)
