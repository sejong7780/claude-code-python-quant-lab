"""KOSPI/KOSDAQ 일봉 데이터 수집 + Parquet 캐시.

- 종목 목록: FinanceDataReader (KRX 상장 목록)
- 개별 주가: FinanceDataReader (네이버 금융, 수정주가)
- 지수:     NAVER:KOSPI / NAVER:KOSDAQ

KRX 정보데이터시스템이 로그인을 요구하게 되면서 pykrx는 사용할 수 없어 네이버 데이터를 씁니다.
네이버 일봉에는 거래대금이 없으므로 거래대금은 '종가 x 거래량'으로 근사합니다.
"""
from __future__ import annotations

import re
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, time as dtime
from pathlib import Path
from zoneinfo import ZoneInfo

import FinanceDataReader as fdr
import pandas as pd
import requests

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data" / "krx"
FIELDS = ["Open", "High", "Low", "Close", "Volume"]
KST = ZoneInfo("Asia/Seoul")


def _drop_incomplete_today(df: pd.DataFrame) -> pd.DataFrame:
    """장 마감(15:40) 전이면 오늘 날짜의 미완성 봉을 제거."""
    now = datetime.now(KST)
    if now.time() < dtime(15, 40):
        df = df[df.index.normalize() < pd.Timestamp(now.date())]
    return df


def load_listing(refresh: bool = False) -> pd.DataFrame:
    path = CACHE / "listing.parquet"
    if path.exists() and not refresh:
        return pd.read_parquet(path)
    CACHE.mkdir(parents=True, exist_ok=True)
    listing = pd.concat([fdr.StockListing("KOSPI"), fdr.StockListing("KOSDAQ")])
    listing = listing[["Code", "Name", "Market", "Dept"]].reset_index(drop=True)
    listing["Mkt"] = listing["Market"].str.startswith("KOSDAQ").map({True: "KOSDAQ", False: "KOSPI"})
    listing.to_parquet(path)
    return listing


NAVER_CHART = "https://fchart.stock.naver.com/sise.nhn"
_local = threading.local()


def _session() -> requests.Session:
    if not hasattr(_local, "s"):
        _local.s = requests.Session()
        _local.s.headers["User-Agent"] = "Mozilla/5.0"
    return _local.s


def _fetch(code: str, start: str) -> pd.DataFrame | None:
    """네이버 차트 일봉(수정주가). FinanceDataReader와 같은 소스지만 타임아웃/기간 제한을 둠."""
    count = int((pd.Timestamp.now() - pd.Timestamp(start)).days * 0.7) + 30
    params = {"symbol": code, "timeframe": "day", "count": count, "requestType": 0}
    for attempt in range(3):
        try:
            r = _session().get(NAVER_CHART, params=params, timeout=10)
            r.raise_for_status()
            rows = [x.split("|") for x in re.findall(r'data="([^"]+)"', r.text)]
            if not rows:
                return None
            df = pd.DataFrame(rows, columns=["Date"] + FIELDS)
            df["Date"] = pd.to_datetime(df["Date"], format="%Y%m%d")
            df = df.set_index("Date")[FIELDS].astype("float64")
            df = df[df.index >= pd.Timestamp(start)]
            df["Code"] = code
            return df
        except Exception:
            time.sleep(1 + attempt)
    return None


def load_prices(start: str, refresh: bool = False, workers: int = 6) -> pd.DataFrame:
    """전 종목 일봉(long format: Date index, Code 컬럼)."""
    path = CACHE / "prices.parquet"
    if path.exists() and not refresh:
        df = pd.read_parquet(path)
        if df.index.min() <= pd.Timestamp(start) + pd.Timedelta(days=7):
            return df
    listing = load_listing(refresh=refresh)
    codes = listing["Code"].tolist()
    print(f"[데이터] {len(codes):,}개 종목 일봉 다운로드 중 (최초 1회, 수 분 소요)...")
    frames, done = [], 0
    with ThreadPoolExecutor(workers) as ex:
        for df in ex.map(lambda c: _fetch(c, start), codes):
            done += 1
            if df is not None:
                frames.append(df)
            if done % 300 == 0 or done == len(codes):
                print(f"  {done:,}/{len(codes):,}", flush=True)
    print(f"  수신 성공 {len(frames):,}종목", flush=True)
    prices = _drop_incomplete_today(pd.concat(frames))
    prices.index.name = "Date"
    prices.to_parquet(path)
    return prices


def load_index(start: str, refresh: bool = False) -> pd.DataFrame:
    """KOSPI/KOSDAQ 지수 종가 (컬럼: KOSPI, KOSDAQ)."""
    path = CACHE / "index.parquet"
    if path.exists() and not refresh:
        df = pd.read_parquet(path)
        if df.index.min() <= pd.Timestamp(start) + pd.Timedelta(days=7):
            return df
    CACHE.mkdir(parents=True, exist_ok=True)
    idx = pd.DataFrame({
        "KOSPI": fdr.DataReader("NAVER:KOSPI", start)["Close"],
        "KOSDAQ": fdr.DataReader("NAVER:KOSDAQ", start)["Close"],
    })
    idx = _drop_incomplete_today(idx)
    idx.index.name = "Date"
    idx.to_parquet(path)
    return idx
