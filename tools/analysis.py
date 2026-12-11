"""데이터 분석 도구 3개: find_stations, station_flow, trip_estimate.

모든 도구는 dict를 돌려준다. 입력이 틀리면 {"error": "..."}를 돌려주고 예외를 던지지 않는다
(에이전트가 오류를 관찰로 받아 다음 행동을 정할 수 있게).
"""
import math
from functools import lru_cache

import numpy as np
import pandas as pd

from .data import MIN_RECORDS, count_days, load_rentals, load_stations, nfc

DAY_TYPES = ("평일", "주말")


# ---------------------------------------------------------------- 공통 계산
def haversine_m(lat1, lon1, lat2, lon2):
    """두 지점 사이 거리(m). NumPy 배열도 받는다."""
    r = 6_371_000
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dlmb = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def overtime_fee(minutes: float, base_minutes: int, unit_minutes: int, unit_fee: int) -> int:
    """초과요금 = ceil((이용시간 - 기본시간) / 초과단위) x 단위요금. 기본시간 이내면 0원."""
    over = minutes - base_minutes
    if over <= 0:
        return 0
    return math.ceil(over / unit_minutes) * unit_fee


def _check_ids(station_ids):
    if isinstance(station_ids, (str, int)):
        station_ids = [station_ids]
    if not station_ids or len(station_ids) > 10:
        return None, "station_ids는 1~10개의 대여소 번호 목록이어야 합니다."
    ids = [str(int(str(s).strip())) if str(s).strip().isdigit() else str(s).strip() for s in station_ids]
    known = set(load_stations()["station_id"])
    bad = [i for i in ids if i not in known]
    if bad:
        return None, f"존재하지 않는 대여소 번호: {bad}. find_stations로 번호를 먼저 찾으세요."
    return ids, None


# ---------------------------------------------------------------- 도구 1
def find_stations(query: str, radius_m: int = 500) -> dict:
    """이름(일부)으로 대여소를 찾고, 첫 번째 결과 주변 radius_m 안의 대여소를 거리순으로 돌려준다."""
    if not isinstance(query, str) or not query.strip() or len(query) > 50:
        return {"error": "query는 1~50자의 대여소 이름 또는 지명이어야 합니다."}
    try:
        radius_m = int(radius_m)
    except (TypeError, ValueError):
        return {"error": "radius_m은 숫자여야 합니다."}
    if not 100 <= radius_m <= 2000:
        return {"error": "radius_m은 100~2000 사이여야 합니다."}

    st = load_stations()
    q = nfc(query.strip()).replace(" ", "")
    hit = st[st["station_name"].str.replace(" ", "", regex=False).str.contains(q, regex=False)]
    if hit.empty:
        return {"query": query, "matches": [], "message": f"'{query}'이(가) 들어간 대여소가 없습니다."}

    rentals = load_rentals()
    counts = rentals["rent_station_id"].value_counts()
    center = hit.iloc[0]
    dist = haversine_m(center["lat"], center["lon"], st["lat"].to_numpy(), st["lon"].to_numpy())
    near = st.assign(distance_m=np.round(dist).astype(int))
    near = near[near["distance_m"] <= radius_m].sort_values("distance_m")

    def rows(df):
        return [
            {
                "station_id": r.station_id,
                "station_name": r.station_name,
                "distance_m": int(getattr(r, "distance_m", 0)),
                "docks": int(r.docks),
                "rent_records": int(counts.get(r.station_id, 0)),
                "full_data": bool(r.is_core),
            }
            for r in df.itertuples()
        ]

    return {
        "query": query,
        "matches": rows(hit.assign(distance_m=0).head(10)),
        "center": center["station_name"],
        "radius_m": radius_m,
        "nearby": rows(near.head(15)),
        "note": "full_data=False인 대여소는 이 지역과 오간 기록만 있어 재고 흐름 분석에 쓸 수 없습니다.",
    }


# ---------------------------------------------------------------- 도구 2
CUM_ORDER = list(range(5, 24)) + list(range(0, 5))  # 새벽 5시부터 누적(밤사이 재배치 가정)


def _station_hourly(sid: str, day_type: str):
    """대여소 하나의 시간대별 평균 대여·반납·순유출·누적 순유출(하루 평균)."""
    d = load_rentals()
    n_days = count_days(day_type)
    rents = d[(d["rent_station_id"] == sid) & (d["rent_day_type"] == day_type)]
    returns = d[(d["return_station_id"] == sid) & (d["return_day_type"] == day_type)]
    r_h = rents.groupby("rent_hour").size().reindex(range(24), fill_value=0) / n_days
    t_h = returns.groupby("return_hour").size().reindex(range(24), fill_value=0) / n_days
    net = r_h - t_h
    cum = net.reindex(CUM_ORDER).cumsum().reindex(range(24))
    return r_h, t_h, net, cum, len(rents) + len(returns)


@lru_cache(maxsize=4)
def _core_cum_ratio(day_type: str) -> pd.DataFrame:
    """분석 범위 안 대여소 전체의 (누적 순유출 ÷ 거치대 수) 표. 행=대여소, 열=시."""
    st = load_stations()
    rows = {}
    for r in st[st["is_core"]].itertuples():
        _, _, _, cum, total = _station_hourly(r.station_id, day_type)
        if total >= MIN_RECORDS:
            rows[r.station_id] = (cum / max(int(r.docks), 1)).values
    return pd.DataFrame.from_dict(rows, orient="index", columns=range(24))


def relative_risk(sid: str, day_type: str, hour: int) -> tuple[str, float]:
    """같은 생활권 대여소끼리 비교한 순위로 위험 등급을 정한다.

    누적 순유출÷거치대 값이 생활권 대여소 중 상위 25%면 '바닥 위험',
    하위 25%면 '만차 위험', 나머지는 '보통'. (시작 재고를 모르므로 절대 기준 대신 상대 비교)
    """
    table = _core_cum_ratio(day_type)
    col = table[hour]
    pct = float((col < col[sid]).mean() + 0.5 * (col == col[sid]).mean())
    if pct >= 0.75:
        return "바닥 위험", pct
    if pct <= 0.25:
        return "만차 위험", pct
    return "보통", pct


def station_flow(station_ids, day_type: str = "평일", hour: int | None = None) -> dict:
    """대여소별 시간대 평균 대여·반납·순유출(대여-반납)과, 그 시각의 상대 위험 등급."""
    ids, err = _check_ids(station_ids)
    if err:
        return {"error": err}
    if day_type not in DAY_TYPES:
        return {"error": "day_type은 '평일' 또는 '주말'이어야 합니다."}
    if hour is not None:
        try:
            hour = int(hour)
        except (TypeError, ValueError):
            return {"error": "hour는 0~23 정수여야 합니다."}
        if not 0 <= hour <= 23:
            return {"error": "hour는 0~23 정수여야 합니다."}

    st = load_stations().set_index("station_id")
    n_days = count_days(day_type)
    out = []
    for sid in ids:
        info = st.loc[sid]
        if not info["is_core"]:
            out.append({"station_id": sid, "station_name": info["station_name"],
                        "error": "이 대여소는 전체 기록이 없어 재고 흐름을 판단할 수 없습니다(분석 범위 밖)."})
            continue
        r_h, t_h, net, cum, total = _station_hourly(sid, day_type)
        if total < MIN_RECORDS:
            out.append({"station_id": sid, "station_name": info["station_name"],
                        "error": f"{day_type} 기록이 {total}건뿐이라 판단하기 어렵습니다."})
            continue
        hourly = pd.DataFrame({
            "hour": range(24),
            "avg_rent": r_h.round(2).values,
            "avg_return": t_h.round(2).values,
            "net_out": net.round(2).values,
            "cum_net_out": cum.round(2).values,
        })
        item = {
            "station_id": sid,
            "station_name": info["station_name"],
            "docks": int(info["docks"]),
            "day_type": day_type,
            "days_in_data": n_days,
            "records": total,
            "hourly": hourly.to_dict("records"),
        }
        if hour is not None:
            ratio = float(cum[hour]) / max(int(info["docks"]), 1)
            risk, pct = relative_risk(sid, day_type, hour)
            item["at_hour"] = {
                "hour": hour,
                "avg_rent": round(float(r_h[hour]), 2),
                "avg_return": round(float(t_h[hour]), 2),
                "cum_net_out": round(float(cum[hour]), 2),
                "cum_ratio_to_docks": round(ratio, 2),
                "rank_pct_in_area": round(pct, 2),
                "risk": risk,
            }
        out.append(item)
    return {"stations": out,
            "risk_rule": ("생활권 대여소 "
                          f"{len(_core_cum_ratio(day_type))}곳 중 누적 순유출÷거치대 순위: 상위 25% 바닥 위험, "
                          "하위 25% 만차 위험. 2026년 5~6월 평균이라 오늘의 실제 재고와 다를 수 있음")}


# ---------------------------------------------------------------- 도구 3
def trip_records(f: str, t: str, day_type: str | None = None, hour: int | None = None):
    """출발→도착 구간 기록을 조건(요일 구분, 시각 ±1시간)으로 좁힌다.
    좁힌 기록이 MIN_RECORDS건 미만이면 전체 기간 기록을 쓴다. (기록 DataFrame, 범위 설명)을 돌려준다.
    trip_estimate와 draw_chart가 같은 기록을 쓰도록 한곳에 둔다."""
    d = load_rentals()
    trips = d[(d["rent_station_id"] == f) & (d["return_station_id"] == t)]
    scope = "전체 기간"
    narrowed = trips
    if day_type:
        narrowed = narrowed[narrowed["rent_day_type"] == day_type]
    if hour is not None:
        narrowed = narrowed[(narrowed["rent_hour"] - hour).abs() <= 1]
    if day_type or hour is not None:
        if len(narrowed) >= MIN_RECORDS:
            trips, scope = narrowed, f"{day_type or ''} {'' if hour is None else f'{hour}시 전후 1시간'}".strip()
        else:
            scope = f"조건에 맞는 기록이 {len(narrowed)}건뿐이라 전체 기간 기록 사용"
    return trips, scope


def trip_estimate(from_id, to_id, base_minutes: int, unit_minutes: int, unit_fee: int,
                  day_type: str | None = None, hour: int | None = None) -> dict:
    """출발→도착 대여소 구간의 실제 이동시간 통계와 이용권 초과 확률·예상 초과요금.

    base_minutes, unit_minutes, unit_fee는 규정 문서(search_docs)에서 찾은 값을 넣는다.
    """
    ids, err = _check_ids([from_id, to_id])
    if err:
        return {"error": err}
    try:
        base_minutes, unit_minutes, unit_fee = int(base_minutes), int(unit_minutes), int(unit_fee)
    except (TypeError, ValueError):
        return {"error": "base_minutes, unit_minutes, unit_fee는 정수여야 합니다."}
    if not 5 <= base_minutes <= 600:
        return {"error": "base_minutes(이용권 기본 시간)는 5~600분이어야 합니다."}
    if not 1 <= unit_minutes <= 60:
        return {"error": "unit_minutes(초과 단위)는 1~60분이어야 합니다."}
    if not 0 <= unit_fee <= 10_000:
        return {"error": "unit_fee(단위 요금)는 0~10,000원이어야 합니다."}
    if day_type is not None and day_type not in DAY_TYPES:
        return {"error": "day_type은 '평일', '주말' 또는 생략이어야 합니다."}
    if hour is not None:
        try:
            hour = int(hour)
        except (TypeError, ValueError):
            return {"error": "hour는 0~23 정수여야 합니다."}
        if not 0 <= hour <= 23:
            return {"error": "hour는 0~23 정수여야 합니다."}

    f, t = ids
    trips, scope = trip_records(f, t, day_type, hour)

    st = load_stations().set_index("station_id")
    base = {"from": st.loc[f, "station_name"], "to": st.loc[t, "station_name"], "scope": scope}
    n = len(trips)
    if n < MIN_RECORDS:
        return {**base, "records": n,
                "message": f"이 구간 기록이 {n}건뿐이라 이동시간을 판단하기 어렵습니다."}

    m = trips["minutes"].to_numpy()
    fees = np.array([overtime_fee(x, base_minutes, unit_minutes, unit_fee) for x in m])
    p90 = float(np.percentile(m, 90))
    return {
        **base,
        "records": n,
        "mean_min": round(float(m.mean()), 1),
        "median_min": float(np.median(m)),
        "p90_min": round(p90, 1),
        "max_min": int(m.max()),
        "mean_distance_m": round(float(trips["meters"].mean()), 0),
        "pass_minutes": base_minutes,
        "over_rate": round(float((m > base_minutes).mean()), 3),
        "fee_at_p90": overtime_fee(p90, base_minutes, unit_minutes, unit_fee),
        "mean_fee": round(float(fees.mean()), 1),
        "rule_used": f"{base_minutes}분 초과 시 {unit_minutes}분마다 {unit_fee}원",
    }
