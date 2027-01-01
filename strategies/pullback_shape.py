"""모양 기준 눌림목 백테스트 (전 종목, 저장된 일봉 사용).

신호 (당일 종가까지의 정보만 사용)
  0. 당일 거래대금(종가 x 거래량) 100억 원 이상, 거래일 120일 이상, 우선주·스팩 제외
  1. 20일 평균 > 60일 평균, 종가 > 60일 평균
  2. 최근 20일 종가 고점 대비 -20% ~ -5%
  3. 고점 뒤 2거래일 이상, 고점 뒤 평균 거래량 < 고점까지의 평균 거래량
  4. 종가가 20일 평균의 -3% ~ +5%

체결
  매수: 신호 다음 거래일 시가 (거래정지거나 상한가로 시작하면 사지 않음)
  매도: 손절 -7% (시가가 더 낮으면 시가) 또는 20거래일째 종가

주의
  - 현재 상장 종목만 있어 생존 편향이 있다.
  - 관리·환기종목 여부는 현재 값뿐이라 과거에 적용하면 미래 정보가 된다. 그래서 제외하지 않는다.

실행: uv run python strategies/pullback_shape.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "krx"
RESULTS = ROOT / "results"

MIN_VALUE = 100e8
MIN_BARS = 120
LOOKBACK = 20
HOLD = 20
STOP = -0.07
SLOTS = 10
FEE = 0.00015
TAX = 0.0020
SLIP = 0.0010
BUY_COST = 1 + FEE + SLIP
SELL_COST = 1 - FEE - TAX - SLIP


def features(g: pd.DataFrame) -> pd.DataFrame:
    """한 종목의 거래된 일봉(날짜순) → 날짜별 거래대금 조건(liquid)과 눌림목 신호(signal)."""
    c, v = g["Close"], g["Volume"]
    n = len(g)
    out = pd.DataFrame({"liquid": False, "signal": False}, index=g.index)
    if n < MIN_BARS:
        return out
    m20, m60 = c.rolling(20).mean().to_numpy(), c.rolling(60).mean().to_numpy()
    ca, va = c.to_numpy(), v.to_numpy()
    win = np.lib.stride_tricks.sliding_window_view(ca, LOOKBACK)
    end = np.arange(LOOKBACK - 1, n)
    first = end - LOOKBACK + 1
    peak = first + win.argmax(axis=1)
    cum = np.concatenate([[0.0], va.cumsum()])
    after = end - peak
    vol_up = (cum[peak + 1] - cum[first]) / (peak - first + 1)
    vol_down = (cum[end + 1] - cum[peak + 1]) / np.where(after > 0, after, 1)
    x = ca[end]
    drop = x / ca[peak] - 1
    gap = x / m20[end] - 1
    with np.errstate(invalid="ignore"):
        shape = ((m20[end] > m60[end]) & (x > m60[end])
                 & (drop >= -0.20) & (drop <= -0.05)
                 & (after >= 2) & (vol_down < vol_up)
                 & (gap >= -0.03) & (gap <= 0.05))
    liquid = (ca * va >= MIN_VALUE) & (np.arange(n) >= MIN_BARS - 1)
    sig = np.zeros(n, bool)
    sig[end] = shape
    out["liquid"], out["signal"] = liquid, sig & liquid
    return out


def exit_trade(o, h, l, c, i: int, hold: int, stop: float | None):
    """i번째 봉 시가에 산 거래의 (매도 봉, 매도가, 사유). 자료가 모자라면 None."""
    buy = o[i]
    last = i + hold - 1
    for j in range(i, min(last, len(c) - 1) + 1):
        if stop is not None:
            limit = buy * (1 + stop)
            if j > i and o[j] <= limit:
                return j, o[j], "손절(갭)"
            if l[j] <= limit:
                return j, limit, "손절"
    return (last, c[last], "기간") if last < len(c) else None


def collect(prices: pd.DataFrame, rules: dict[str, tuple[int, float | None]]) -> pd.DataFrame:
    """거래대금 조건을 만족한 모든 (종목, 날짜)의 규칙별 순수익률. signal 열로 눌림목을 구분."""
    calendar = np.sort(prices.index.unique())
    next_day = dict(zip(calendar[:-1], calendar[1:]))
    rows = []
    for code, g in prices.groupby("Code", sort=False):
        g = g[(g["Volume"] > 0) & (g["Open"] > 0)].sort_index()
        f = features(g)
        idx = np.flatnonzero(f["liquid"].to_numpy())
        if not len(idx):
            continue
        d = g.index.to_numpy()
        o, h, l, c = (g[k].to_numpy() for k in ("Open", "High", "Low", "Close"))
        value, sig = c * g["Volume"].to_numpy(), f["signal"].to_numpy()
        for t in idx:
            i = t + 1
            if i >= len(g) or d[i] != next_day.get(d[t]) or o[i] >= c[t] * 1.295:
                continue
            row = {"code": code, "date": d[t], "entry": d[i], "buy": o[i],
                   "value": value[t], "signal": sig[t]}
            for name, (hold, stop) in rules.items():
                r = exit_trade(o, h, l, c, i, hold, stop)
                if r:
                    row[name] = (r[1] * SELL_COST) / (o[i] * BUY_COST) - 1
                    if name == "기본":
                        row |= {"exit": d[r[0]], "sell": r[1], "reason": r[2]}
            rows.append(row)
    return pd.DataFrame(rows)


def excess_test(t: pd.DataFrame, col: str, hold: int) -> dict:
    """같은 날 전체 종목 평균을 뺀 초과수익. 날짜별 평균에 Newey-West(HAC) 표준오차 적용."""
    x = t.dropna(subset=[col])
    base = x.groupby("date")[col].mean()
    s = x[x["signal"]]
    daily = s.groupby("date")[col].mean()
    diff = (daily - base.reindex(daily.index)) * 100
    fit = sm.OLS(diff.to_numpy(), np.ones(len(diff))).fit(cov_type="HAC", cov_kwds={"maxlags": hold})
    lo, hi = fit.conf_int()[0]
    return {"거래": len(s), "신호일": len(daily), "평균%": s[col].mean() * 100, "중앙값%": s[col].median() * 100,
            "승률%": (s[col] > 0).mean() * 100, "날짜평균%": daily.mean() * 100,
            "같은날 전체%": base.reindex(daily.index).mean() * 100,
            "초과%p": diff.mean(), "95%하한": lo, "95%상한": hi, "p값": fit.pvalues[0]}


def portfolio(prices: pd.DataFrame, trades: pd.DataFrame, slots: int = SLOTS) -> tuple[pd.Series, pd.DataFrame]:
    """최대 slots종목, 거래대금 큰 순. 매일 종가로 평가. 판 자리는 다음 거래일부터 사용."""
    close = prices[prices["Volume"] > 0].pivot_table(index="Date", columns="Code", values="Close").ffill()
    t = trades[trades["signal"] & trades["기본"].notna()].sort_values(["entry", "value"], ascending=[True, False])
    by_entry = {d: g for d, g in t.groupby("entry")}
    cash, equity, held, used, curve = 1.0, 1.0, {}, [], {}
    for d in close.index[close.index >= t["entry"].min()]:
        for r in by_entry.get(d, t.iloc[:0]).itertuples():
            if len(held) >= slots:
                break
            if r.code in held:
                continue
            money = min(equity / slots, cash)
            held[r.code] = (money / (r.buy * BUY_COST), r)
            cash -= money
            used.append(r.Index)
        for code in [k for k, (_, r) in held.items() if r.exit == d]:
            n, r = held.pop(code)
            cash += n * r.sell * SELL_COST
        equity = cash + sum(n * close.at[d, k] for k, (n, _) in held.items())
        curve[d] = equity
    return pd.Series(curve), t.loc[used]


def perf(e: pd.Series) -> dict:
    r = e.pct_change().dropna()
    years = (e.index[-1] - e.index[0]).days / 365.25
    total = e.iloc[-1] / e.iloc[0]
    return {"총수익%": (total - 1) * 100, "CAGR%": (total ** (1 / years) - 1) * 100,
            "MDD%": (e / e.cummax() - 1).min() * 100, "샤프": r.mean() / r.std() * np.sqrt(252)}


RULES = {"기본": (HOLD, STOP), "5일": (5, None), "10일": (10, None), "20일": (20, None)}


def main() -> None:
    pd.set_option("display.width", 220, "display.max_columns", 30, "display.unicode.east_asian_width", True)
    listing = pd.read_parquet(DATA / "listing.parquet").set_index("Code")
    ok = listing.index[listing.index.str.endswith("0") & ~listing["Name"].str.contains("스팩")]
    prices = pd.read_parquet(DATA / "prices.parquet")
    prices = prices[prices["Code"].isin(ok)]
    prices.index.name = "Date"
    t = collect(prices, RULES)
    s = t[t["signal"]]
    print(f"자료 {prices.index.min():%Y-%m-%d} ~ {prices.index.max():%Y-%m-%d}, {prices['Code'].nunique():,}종목")
    print(f"신호 {len(s):,}건, {s['date'].min():%Y-%m-%d} ~ {s['date'].max():%Y-%m-%d}\n")

    print("== 신호별 순수익률과 같은 날 전체 종목 대비 초과수익 ==")
    print(pd.DataFrame({k: excess_test(t, k, v[0]) for k, v in RULES.items()}).T.round(3).to_string(), "\n")

    mid = s["date"].min() + (s["date"].max() - s["date"].min()) / 2
    print(f"== 기본 규칙, 기간 나누기 (경계 {mid:%Y-%m-%d}) ==")
    parts = {"앞": t[t["date"] <= mid], "뒤": t[t["date"] > mid]}
    parts |= {str(y): g for y, g in t.groupby(t["date"].dt.year)}
    print(pd.DataFrame({k: excess_test(g, "기본", HOLD) for k, g in parts.items()}).T.round(3).to_string(), "\n")

    curve, used = portfolio(prices, t)
    index = pd.read_parquet(DATA / "index.parquet").reindex(curve.index).ffill()
    print(f"== 포트폴리오 ({SLOTS}종목, {curve.index[0]:%Y-%m-%d} ~ {curve.index[-1]:%Y-%m-%d}) ==")
    print(pd.DataFrame({"눌림목": perf(curve), "KOSPI": perf(index["KOSPI"]), "KOSDAQ": perf(index["KOSDAQ"])}).T.round(2).to_string())
    print(f"체결 {len(used)}건, 승률 {(used['기본'] > 0).mean() * 100:.1f}%, 평균 {used['기본'].mean() * 100:.2f}%, "
          f"사유 {used['reason'].value_counts().to_dict()}")

    RESULTS.mkdir(exist_ok=True)
    out = used.join(listing["Name"], on="code")
    out.to_csv(RESULTS / "pullback_shape_trades.csv", index=False, encoding="utf-8-sig")
    curve.rename("equity").to_csv(RESULTS / "pullback_shape_equity.csv", encoding="utf-8-sig")


if __name__ == "__main__":
    main()
