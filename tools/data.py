"""데이터 불러오기와 공통 설정. 모든 도구가 이 모듈을 통해 같은 데이터를 쓴다."""
from functools import lru_cache
from pathlib import Path
import unicodedata

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# 전처리할 때 쓴 키워드. 이름에 이 단어가 들어간 대여소는 '모든' 대여·반납 기록이 데이터에 있다.
# 나머지 대여소는 이 지역과 오간 기록만 있으므로 재고 흐름 분석에는 쓰지 않는다.
CORE_KEYWORDS = ["한성대", "혜화", "돈암", "성북구청", "성신여대"]

# 2026년 5~6월 공휴일 (주말과 같은 이용 패턴으로 본다)
HOLIDAYS = {"2026-05-05", "2026-05-25", "2026-06-03", "2026-06-06"}

MIN_RECORDS = 5  # 이보다 기록이 적으면 "판단하기 어렵다"고 답한다


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", str(s))


def _norm_id(s: pd.Series) -> pd.Series:
    """'03421', '3421.0' 같은 번호를 '3421'로 맞춘다."""
    return pd.to_numeric(s, errors="coerce").astype("Int64").astype(str)


@lru_cache(maxsize=1)
def load_stations() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "stations.csv", dtype={"station_id": str})
    df["station_id"] = _norm_id(df["station_id"])
    df["station_name"] = df["station_name"].map(nfc)
    df["is_core"] = df["station_name"].apply(lambda n: any(k in n for k in CORE_KEYWORDS))
    return df


@lru_cache(maxsize=1)
def load_rentals() -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / "rentals_area.csv", dtype=str)
    for c in ("rent_station_id", "return_station_id"):
        df[c] = _norm_id(df[c])
    df["rent_time"] = pd.to_datetime(df["rent_time"])
    df["return_time"] = pd.to_datetime(df["return_time"])
    df["minutes"] = pd.to_numeric(df["minutes"])
    df["meters"] = pd.to_numeric(df["meters"])
    df["rent_date"] = df["rent_time"].dt.strftime("%Y-%m-%d")
    df["return_date"] = df["return_time"].dt.strftime("%Y-%m-%d")
    df["rent_hour"] = df["rent_time"].dt.hour
    df["return_hour"] = df["return_time"].dt.hour
    df["rent_day_type"] = df["rent_time"].apply(day_type)
    df["return_day_type"] = df["return_time"].apply(day_type)
    return df


def day_type(ts: pd.Timestamp) -> str:
    if ts.weekday() >= 5 or ts.strftime("%Y-%m-%d") in HOLIDAYS:
        return "주말"
    return "평일"


def count_days(kind: str) -> int:
    """데이터 기간(5/1~6/30) 중 평일 또는 주말·공휴일 날짜 수."""
    days = pd.date_range("2026-05-01", "2026-06-30", freq="D")
    return sum(day_type(d) == kind for d in days)
