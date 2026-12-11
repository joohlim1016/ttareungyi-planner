"""차트 도구: draw_chart.

차트 자체는 화면(app.py)이 Altair로 그린다. 이 도구는 차트에 쓸 표(데이터)를 코드로 계산해 돌려주고,
에이전트에게는 짧은 요약만 관찰로 준다.
"""
import numpy as np

from .analysis import DAY_TYPES, _check_ids, station_flow, trip_records
from .data import MIN_RECORDS, load_stations

KINDS = ("station_flow", "trip_minutes")


def draw_chart(kind: str, station_ids=None, day_type: str | None = None, from_id=None, to_id=None,
               pass_minutes: int | None = None, hour: int | None = None) -> dict:
    """kind="station_flow": 대여소별 시간대 순유출(대여-반납) 꺾은선 (station_ids, day_type 필요)
    kind="trip_minutes": 출발→도착 구간 이동시간 분포 막대 (from_id, to_id, 선택: pass_minutes, day_type, hour)
    trip_minutes는 trip_estimate와 같은 조건으로 기록을 골라, 답의 숫자와 차트의 건수가 맞게 한다."""
    if kind not in KINDS:
        return {"error": f"kind는 {KINDS} 중 하나여야 합니다."}

    if day_type is not None and day_type not in DAY_TYPES:
        return {"error": "day_type은 '평일', '주말' 또는 생략이어야 합니다."}
    if hour is not None:
        try:
            hour = int(hour)
        except (TypeError, ValueError):
            return {"error": "hour는 0~23 정수여야 합니다."}
        if not 0 <= hour <= 23:
            return {"error": "hour는 0~23 정수여야 합니다."}

    if kind == "station_flow":
        day_type = day_type or "평일"
        r = station_flow(station_ids, day_type)
        if "error" in r:
            return r
        rows = []
        for s in r["stations"]:
            if "error" in s:
                continue
            for h in s["hourly"]:
                rows.append({"hour": h["hour"], "station": s["station_name"],
                             "net_out": h["net_out"], "avg_rent": h["avg_rent"], "avg_return": h["avg_return"]})
        if not rows:
            return {"error": "그릴 수 있는 대여소가 없습니다(기록 부족 또는 분석 범위 밖)."}
        names = sorted({x["station"] for x in rows})
        return {
            "chart": {"type": "line", "title": f"{day_type} 시간대별 순유출(대여-반납, 하루 평균)",
                      "x": "hour", "y": "net_out", "color": "station", "data": rows},
            "summary": f"{', '.join(names)}의 {day_type} 시간대별 순유출 차트를 화면에 표시함. 양수=자전거가 빠져나감.",
        }

    ids, err = _check_ids([from_id, to_id])
    if err:
        return {"error": err}
    trips, scope = trip_records(ids[0], ids[1], day_type, hour)
    m = trips["minutes"].to_numpy()
    if len(m) < MIN_RECORDS:
        return {"error": f"이 구간 기록이 {len(m)}건뿐이라 차트를 그리기 어렵습니다."}
    edges = np.arange(0, max(int(m.max()) + 10, 70), 5)
    counts, _ = np.histogram(m, bins=edges)
    rows = [{"minutes": f"{int(a)}~{int(a) + 4}", "start": int(a), "end": int(a) + 5, "count": int(c)}
            for a, c in zip(edges[:-1], counts) if c > 0 or a <= (pass_minutes or 60)]
    st = load_stations().set_index("station_id")
    title = f"{st.loc[ids[0], 'station_name']} → {st.loc[ids[1], 'station_name']} 이동시간 분포 ({scope}, {len(m)}건)"
    return {
        "chart": {"type": "bar", "title": title, "x": "start", "y": "count", "data": rows,
                  "rule_x": pass_minutes},
        "summary": f"{title} 차트를 화면에 표시함." + (f" 기준선 {pass_minutes}분." if pass_minutes else ""),
    }
