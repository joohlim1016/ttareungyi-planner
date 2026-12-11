"""테스트 시나리오 기대값을 앱 도구와 별개로 Pandas로 직접 계산한다(엑셀 손계산 대용).
실행: python scripts/expected_values.py"""
import math
import pandas as pd
import numpy as np

HOLIDAYS = {"2026-05-05", "2026-05-25", "2026-06-03", "2026-06-06"}
d = pd.read_csv("data/rentals_area.csv", dtype=str)
for c in ("rent_station_id", "return_station_id"):
    d[c] = pd.to_numeric(d[c]).astype("Int64").astype(str)
d["rent_time"] = pd.to_datetime(d["rent_time"])
d["minutes"] = pd.to_numeric(d["minutes"])
weekday = (d["rent_time"].dt.weekday < 5) & ~d["rent_time"].dt.strftime("%Y-%m-%d").isin(HOLIDAYS)


def fee(m, base, unit=5, won=200):
    return 0 if m <= base else math.ceil((m - base) / unit) * won


def route(a, b, base, hour=None):
    x = d[(d.rent_station_id == a) & (d.return_station_id == b)]
    if hour is not None:
        y = x[weekday.loc[x.index] & ((x.rent_time.dt.hour - hour).abs() <= 1)]
        x = y if len(y) >= 5 else x
    m = x["minutes"].to_numpy()
    if len(m) < 5:
        return f"{a}->{b}: {len(m)}건 (판단 어려움)"
    p90 = np.percentile(m, 90)
    return (f"{a}->{b}: {len(m)}건, 평균 {m.mean():.1f}분, 90% {p90:.1f}분, "
            f"{base}분 초과 비율 {(m > base).mean():.3f}, 90% 값 초과요금 {fee(p90, base)}원")


print("1 정상:", route("1302", "3421", 60, 8))
print("2 복합:", route("1306", "3421", 120, 18), "|", route("1306", "341", 120, 18), "|", route("1306", "340", 120, 18))
print("3 불가: 4시간(240분) 초과 시 도난 간주 / 1시간권 300분 이용 시 초과요금(참고)", fee(300, 60), "원")
print("4 부족:", route("1305", "341", 60))
