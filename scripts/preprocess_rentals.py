"""따릉이 대여이력 원본 CSV(수백 MB)를 우리 생활권 대여소만 남긴 작은 CSV로 줄인다.

사용법 (원본 CSV를 raw/ 폴더에 넣은 뒤):
    python scripts/preprocess_rentals.py raw/*.csv --keyword 신촌 --keyword 연세 --out data/rentals_area.csv
    python scripts/preprocess_rentals.py raw/*.csv --ids 101,102,103 --out data/rentals_area.csv

- 대여 또는 반납 대여소 이름에 키워드가 들어가거나, 번호가 --ids에 있는 기록만 남긴다.
- 생년·성별 등 필요 없는 열은 지운다(공개 전 점검).
- 원본은 연도마다 열 이름이 조금씩 달라서, 아래 CANDIDATES에서 알맞은 이름을 찾아 표준 이름으로 바꾼다.
  못 찾으면 원본 열 목록을 출력하고 멈추니, 그 이름을 CANDIDATES에 추가하면 된다.
"""
import argparse
import sys

import pandas as pd

# 표준 이름: 원본에서 나올 수 있는 이름들 (공백 차이는 자동으로 무시)
CANDIDATES = {
    "rent_time": ["대여일시", "대여 일시"],
    "rent_station_id": ["대여대여소번호", "대여 대여소번호", "대여소번호"],
    "rent_station_name": ["대여대여소명", "대여 대여소명", "대여소명"],
    "return_time": ["반납일시", "반납 일시"],
    "return_station_id": ["반납대여소번호", "반납 대여소번호"],
    "return_station_name": ["반납대여소명", "반납 대여소명"],
    "minutes": ["이용시간(분)", "이용시간", "이용 시간"],
    "meters": ["이용거리(M)", "이용거리", "이용 거리"],
}


def norm(s: str) -> str:
    return str(s).replace(" ", "").replace("'", "").replace('"', "").strip()


def read_chunks(path: str, chunksize: int = 300_000):
    """큰 파일을 30만 줄씩 나눠 읽는다(메모리 절약). 인코딩은 CP949 → UTF-8 순서로 시도."""
    for enc in ("cp949", "utf-8-sig"):
        try:
            with open(path, encoding=enc) as fh:
                fh.read(1_000_000)
            return pd.read_csv(path, encoding=enc, dtype=str, chunksize=chunksize, encoding_errors="replace")
        except UnicodeDecodeError:
            continue
    raise ValueError(f"인코딩을 알 수 없음: {path}")


def standardize(df: pd.DataFrame, path: str) -> pd.DataFrame:
    by_norm = {norm(c): c for c in df.columns}
    rename = {}
    for std, names in CANDIDATES.items():
        hit = next((by_norm[norm(n)] for n in names if norm(n) in by_norm), None)
        if hit is None:
            sys.exit(f"[{path}] '{std}' 열을 찾지 못함. 원본 열: {list(df.columns)}")
        rename[hit] = std
    return df[list(rename)].rename(columns=rename)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--keyword", action="append", default=[], help="대여소 이름에 들어갈 단어 (여러 번 가능)")
    ap.add_argument("--ids", default="", help="대여소 번호, 쉼표로 구분")
    ap.add_argument("--out", default="data/rentals_area.csv")
    a = ap.parse_args()
    ids = {i.strip() for i in a.ids.split(",") if i.strip()}
    if not a.keyword and not ids:
        sys.exit("--keyword 또는 --ids 중 하나는 필요합니다.")

    parts = []
    for f in a.files:
        total, kept_n = 0, 0
        for chunk in read_chunks(f):
            df = standardize(chunk, f)
            for c in ("rent_station_id", "return_station_id", "rent_station_name", "return_station_name"):
                df[c] = df[c].astype(str).str.strip().str.strip("'\"")
            mask = pd.Series(False, index=df.index)
            for kw in a.keyword:
                mask |= df["rent_station_name"].str.contains(kw, na=False)
                mask |= df["return_station_name"].str.contains(kw, na=False)
            if ids:
                mask |= df["rent_station_id"].isin(ids) | df["return_station_id"].isin(ids)
            kept = df[mask].copy()
            total += len(df)
            kept_n += len(kept)
            parts.append(kept)
            print(f"  {f}: {total:,}줄 읽음, {kept_n:,}건 남김", end="\r")
        print(f"\n{f}: {total:,}건 중 {kept_n:,}건 남김")

    out = pd.concat(parts, ignore_index=True)
    out["rent_time"] = pd.to_datetime(out["rent_time"].str.strip("'\""), errors="coerce")
    out["return_time"] = pd.to_datetime(out["return_time"].str.strip("'\""), errors="coerce")
    out["minutes"] = pd.to_numeric(out["minutes"], errors="coerce")
    out["meters"] = pd.to_numeric(out["meters"], errors="coerce")
    before = len(out)
    out = out.dropna(subset=["rent_time", "minutes"])
    out = out[(out["minutes"] > 0) & (out["minutes"] <= 600)]
    print(f"시간 오류·이상값 {before - len(out):,}건 제외")

    out.to_csv(a.out, index=False, encoding="utf-8-sig")
    mb = out.memory_usage(deep=True).sum() / 1e6
    print(f"저장: {a.out}  ({len(out):,}건, 메모리 약 {mb:.1f}MB, 대여소 {out['rent_station_id'].nunique()}곳)")
    print("파일이 20MB를 넘으면 키워드를 줄이거나 기간을 줄이세요.")


if __name__ == "__main__":
    main()
