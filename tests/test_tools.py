"""도구 테스트. 실행: python -m pytest -q"""
import pandas as pd
import pytest

from tools.analysis import (find_stations, haversine_m, overtime_fee, station_flow,
                            trip_estimate)
from tools.data import load_rentals


# ---- 초과요금: 손계산 값과 비교 (규정: 60분 초과 시 5분마다 200원)
@pytest.mark.parametrize("minutes,expected", [
    (30, 0), (60, 0), (61, 200), (65, 200), (66, 400), (67, 400), (120, 2400),
])
def test_overtime_fee_hand_calc(minutes, expected):
    assert overtime_fee(minutes, 60, 5, 200) == expected


def test_overtime_fee_two_hour_pass():
    assert overtime_fee(125, 120, 5, 200) == 200
    assert overtime_fee(120, 120, 5, 200) == 0


def test_haversine_known_distance():
    # 위도 0.001도 ≈ 111m
    d = haversine_m(37.0, 127.0, 37.001, 127.0)
    assert 110 < d < 112


# ---- find_stations
def test_find_stations_returns_nearby_sorted():
    r = find_stations("한성대입구", 400)
    assert r["matches"]
    dists = [s["distance_m"] for s in r["nearby"]]
    assert dists == sorted(dists)
    assert all(d <= 400 for d in dists)


@pytest.mark.parametrize("q,radius", [("", 500), ("한성대", 50), ("한성대", 5000), ("한성대", "abc")])
def test_find_stations_rejects_bad_input(q, radius):
    assert "error" in find_stations(q, radius)


def test_find_stations_no_match():
    r = find_stations("존재하지않는대여소", 500)
    assert r["matches"] == []


# ---- station_flow
def test_station_flow_matches_pandas_count():
    """도구가 낸 평균 대여 수 = 직접 센 건수 ÷ 평일 수."""
    r = station_flow(["1306"], "평일", 8)
    s = r["stations"][0]
    d = load_rentals()
    manual = ((d["rent_station_id"] == "1306") & (d["rent_day_type"] == "평일") & (d["rent_hour"] == 8)).sum()
    assert s["at_hour"]["avg_rent"] == round(manual / s["days_in_data"], 2)
    assert s["at_hour"]["risk"] in {"바닥 위험", "만차 위험", "보통"}


def test_station_flow_rejects_unknown_id_and_bad_hour():
    assert "error" in station_flow(["999999"], "평일", 8)
    assert "error" in station_flow(["1306"], "평일", 25)
    assert "error" in station_flow(["1306"], "토요일", 8)


def test_station_flow_refuses_partial_station():
    # 성북동 치안센터 앞(1364)은 키워드 밖이라 전체 기록이 없다
    s = station_flow(["1364"], "평일", 8)["stations"][0]
    assert "error" in s


# ---- trip_estimate
def test_trip_estimate_values_match_manual():
    r = trip_estimate("3421", "1306", 60, 5, 200)
    d = load_rentals()
    m = d[(d["rent_station_id"] == "3421") & (d["return_station_id"] == "1306")]["minutes"]
    assert r["records"] == len(m)
    assert r["mean_min"] == round(m.mean(), 1)
    assert r["over_rate"] == round((m > 60).mean(), 3)


def test_trip_estimate_insufficient_data():
    # 기록이 없는 구간: 혜화역 1번출구 → 돈암동부센트레빌상가(4428)
    r = trip_estimate("3421", "4428", 60, 5, 200)
    if r.get("records", 0) < 5:
        assert "판단하기 어렵습니다" in r["message"]


@pytest.mark.parametrize("args", [
    ("3421", "1306", 0, 5, 200),        # 기본시간 범위 밖
    ("3421", "1306", 60, 0, 200),       # 초과 단위 0
    ("3421", "1306", 60, 5, -100),      # 음수 요금
    ("3421", "1306", "육십", 5, 200),   # 숫자 아님
    ("3421", "0", 60, 5, 200),          # 없는 대여소
])
def test_trip_estimate_rejects_bad_input(args):
    assert "error" in trip_estimate(*args)


def test_relative_risk_matches_rank():
    """상대 위험 등급: 생활권 순위 상위 25% 바닥, 하위 25% 만차."""
    from tools.analysis import _core_cum_ratio
    table = _core_cum_ratio("평일")
    col = table[22]
    top, bottom = col.idxmax(), col.idxmin()
    r = station_flow([top, bottom], "평일", 22)["stations"]
    assert r[0]["at_hour"]["risk"] == "바닥 위험"
    assert r[1]["at_hour"]["risk"] == "만차 위험"


def test_photo_check_hansung_exit7_at_22():
    """12/8(화) 22:03 앱 캡처에서 한성대7번출구 앞은 0대였다. 분석도 바닥 위험이어야 한다."""
    s = station_flow(["1343"], "평일", 22)["stations"][0]
    assert s["at_hour"]["risk"] == "바닥 위험"
