"""젠포트 조건식 → 파이썬 백테스트.

매수 조건 (A and B and C and D, 당일 종가 기준으로 판단 → 다음 거래일 주문)
  A: 비율내림차순(이동평균(거래대금, 20일)) > 90
  B: 변화율_기간(종가, 7일)
     - (2*MA10(KOSPI 하락종목수) / MA10(KOSPI 상승종목수)) * 변화율_기간(KOSPI, 7일)
     - (2*MA10(KOSDAQ 하락종목수) / MA10(KOSDAQ 상승종목수)) * 변화율_기간(KOSDAQ, 7일)
     >= 0
  C: 변화율_기간(이동평균(종가, 7일)) >= 1
  D: 이동평균(종가, 5일) > 이동평균(종가, 20일)

매수 우선순위 (안정형): 비율내림차순(이격도 20일) + 비율내림차순(이격도 5일)

분할 매수 (다음 거래일 지정가, 당일 미체결분 취소)
  전일종가 -1.5% : 40%
  전일종가 -1.8% : 60%

실행:
  uv run python strategies/genport_strategy.py                 # 기본 백테스트
  uv run python strategies/genport_strategy.py --refresh       # 데이터 새로 받기
  uv run python strategies/genport_strategy.py --start 2024-01-01 --max-pos 5
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from krx_data import load_index, load_listing, load_prices

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

# ───────────────────────── 설정 ─────────────────────────
INITIAL_CASH = 100_000_000      # 초기 자금 (원)
MAX_POSITIONS = 10              # 최대 보유 종목 수 (종목당 자금 = 평가금액 / 이 값)

# 매수 조건
A_RANK_MIN = 90                 # A: 비율내림차순 > 90 = 거래대금 20일 평균 하위 10%
C_ROC_PERIOD = 1                # C: 기간 미지정 → 1일 변화율로 가정 (젠포트 설정에 맞게 수정)
C_MIN = 1.0                     # C: 7일 이평 변화율 >= 1%

# 매수 우선순위: True = 점수가 큰 종목 우선 (= 이격도가 낮은 종목 우선)
PRIORITY_DESC = True

# 분할 매수: (전일종가 대비 %, 비중)
SPLIT_BUYS = [(-1.5, 0.40), (-1.8, 0.60)]

# 매도 조건 — 원본 조건식에 없어서 임시값입니다. 실제 젠포트 매도 설정으로 바꾸세요.
TAKE_PROFIT = 7.0               # 목표가 +7% (None이면 미사용)
STOP_LOSS = -5.0                # 손절가 -5% (None이면 미사용)
MAX_HOLD_DAYS = 10              # 최대 보유일 (도달 시 종가 매도)

# 거래 비용
BUY_FEE = 0.00015               # 매수 수수료 0.015%
SELL_FEE = 0.00015              # 매도 수수료 0.015%
SELL_TAX = 0.0020               # 증권거래세 0.20%
# ────────────────────────────────────────────────────────


def tick_size(price: float) -> int:
    """KRX 호가 단위 (2023년 이후 KOSPI/KOSDAQ 공통)."""
    for limit, tick in ((2_000, 1), (5_000, 5), (20_000, 10), (50_000, 50),
                        (200_000, 100), (500_000, 500)):
        if price < limit:
            return tick
    return 1_000


def floor_tick(price: float) -> float:
    t = tick_size(price)
    return math.floor(price / t) * t


def pct_rank_desc(df: pd.DataFrame) -> pd.DataFrame:
    """젠포트 비율내림차순: 내림차순 정렬 후 맨 앞(최대값) 0점, 맨 뒤(최소값) 100점."""
    r = df.rank(axis=1, ascending=False)
    n = df.notna().sum(axis=1)
    return r.sub(1).div(n - 1, axis=0) * 100


@dataclass
class Panels:
    open: pd.DataFrame
    high: pd.DataFrame
    low: pd.DataFrame
    close: pd.DataFrame
    volume: pd.DataFrame


def build_panels(prices: pd.DataFrame) -> Panels:
    wide = {f: prices.pivot_table(index="Date", columns="Code", values=f) for f in
            ["Open", "High", "Low", "Close", "Volume"]}
    return Panels(wide["Open"], wide["High"], wide["Low"], wide["Close"], wide["Volume"])


def market_breadth(p: Panels, listing: pd.DataFrame) -> pd.DataFrame:
    """시장별 상승/하락 종목 수 (보유 데이터 전 종목 기준으로 집계)."""
    c = p.close
    traded = p.volume > 0
    up = (c > c.shift(1)) & traded
    down = (c < c.shift(1)) & traded
    mkt = listing.set_index("Code")["Mkt"].reindex(c.columns)
    out = {}
    for m in ("KOSPI", "KOSDAQ"):
        cols = mkt.index[mkt == m]
        out[f"{m}_up"] = up[cols].sum(axis=1)
        out[f"{m}_down"] = down[cols].sum(axis=1)
    return pd.DataFrame(out)


def compute_signals(p: Panels, listing: pd.DataFrame, index: pd.DataFrame):
    c, v = p.close, p.volume

    # 투자 대상: 보통주, 스팩/관리종목/투자주의환기종목 제외
    lst = listing.set_index("Code")
    ok = (lst.index.str.endswith("0")
          & ~lst["Name"].str.contains("스팩")
          & ~lst["Dept"].fillna("").str.contains("관리|환기|SPAC"))
    universe = c.columns.isin(lst.index[ok])
    tradable = (v > 0) & c.notna()
    tradable.loc[:, ~universe] = False

    # A: 비율내림차순(거래대금 20일 평균) > 90 → 거래대금 하위 10% (투자 대상 종목 안에서 순위)
    #    거래대금은 종가 x 거래량으로 근사
    amount_ma20 = (c * v).rolling(20).mean().where(tradable)
    cond_a = pct_rank_desc(amount_ma20) > A_RANK_MIN

    # B: 종목 7일 수익률 - 시장 보정항(KOSPI, KOSDAQ) >= 0
    br = market_breadth(p, listing).reindex(c.index)
    idx = index.reindex(c.index).ffill()
    term = pd.Series(0.0, index=c.index)
    for m in ("KOSPI", "KOSDAQ"):
        ratio = 2 * br[f"{m}_down"].rolling(10).mean() / br[f"{m}_up"].rolling(10).mean()
        term += ratio * idx[m].pct_change(7) * 100
    cond_b = (c.pct_change(7) * 100).sub(term, axis=0) >= 0

    # C: 7일 이동평균의 변화율 >= 1%
    cond_c = c.rolling(7).mean().pct_change(C_ROC_PERIOD) * 100 >= C_MIN

    # D: 5일 이평 > 20일 이평
    ma5, ma20 = c.rolling(5).mean(), c.rolling(20).mean()
    cond_d = ma5 > ma20

    signal = cond_a & cond_b & cond_c & cond_d & tradable

    # 우선순위: 비율내림차순(이격도20) + 비율내림차순(이격도5)
    disp20 = (c / ma20 * 100).where(tradable)
    disp5 = (c / ma5 * 100).where(tradable)
    score = pct_rank_desc(disp20) + pct_rank_desc(disp5)
    return signal, score


def backtest(p: Panels, signal: pd.DataFrame, score: pd.DataFrame, start: str):
    dates = p.close.index
    codes = p.close.columns
    O, H, L, C, V = (x.to_numpy() for x in (p.open, p.high, p.low, p.close, p.volume))
    C_ffill = p.close.ffill().to_numpy()
    sig, sc = signal.to_numpy(), score.to_numpy()

    i0 = int(dates.searchsorted(pd.Timestamp(start)))
    i0 = max(i0, 1)
    cash = float(INITIAL_CASH)
    positions: dict[int, dict] = {}   # col -> {shares, avg, entry, held}
    equity_hist, trades = [], []
    equity_prev = cash

    for i in range(i0, len(dates)):
        d = dates[i]

        # 1) 매도: 전일까지 매수한 종목만 (당일 매수분은 다음 날부터 매도 판단)
        for j in list(positions):
            pos = positions[j]
            if not (V[i, j] > 0):
                continue                      # 거래정지
            pos["held"] += 1
            o, h, l, cl = O[i, j], H[i, j], L[i, j], C[i, j]
            tp = pos["avg"] * (1 + TAKE_PROFIT / 100) if TAKE_PROFIT is not None else None
            sl = pos["avg"] * (1 + STOP_LOSS / 100) if STOP_LOSS is not None else None
            px, reason = None, None
            if sl is not None and o <= sl:
                px, reason = o, "손절(갭)"
            elif tp is not None and o >= tp:
                px, reason = o, "익절(갭)"
            elif sl is not None and l <= sl:         # 같은 날 둘 다 닿으면 손절 우선(보수적)
                px, reason = sl, "손절"
            elif tp is not None and h >= tp:
                px, reason = tp, "익절"
            elif pos["held"] >= MAX_HOLD_DAYS:
                px, reason = cl, "보유기간"
            if px is None:
                continue
            proceeds = pos["shares"] * px * (1 - SELL_FEE - SELL_TAX)
            cost = pos["shares"] * pos["avg"] * (1 + BUY_FEE)
            cash += proceeds
            trades.append({"code": codes[j], "entry": dates[pos["entry"]], "exit": d,
                           "shares": pos["shares"], "avg_buy": round(pos["avg"], 1),
                           "sell": px, "return_%": (proceeds / cost - 1) * 100,
                           "days": pos["held"], "reason": reason})
            del positions[j]

        # 2) 매수: 전일 신호 종목을 우선순위대로, 빈 슬롯만큼 분할 지정가 주문
        free = MAX_POSITIONS - len(positions)
        if free > 0:
            cand = np.where(sig[i - 1])[0]
            cand = [j for j in cand if j not in positions]
            cand.sort(key=lambda j: sc[i - 1, j], reverse=PRIORITY_DESC)
            budget = equity_prev / MAX_POSITIONS
            for j in cand[:free]:
                if not (V[i, j] > 0):
                    continue
                prev_close = C[i - 1, j]
                shares_tot, cost_tot = 0, 0.0
                for pct, w in SPLIT_BUYS:
                    limit = floor_tick(prev_close * (1 + pct / 100))
                    if O[i, j] <= limit:
                        px = O[i, j]                  # 시가가 지정가 아래 → 시가 체결
                    elif L[i, j] <= limit:
                        px = limit
                    else:
                        continue
                    n = int(min(budget * w, cash) // (px * (1 + BUY_FEE)))
                    if n <= 0:
                        continue
                    cash -= n * px * (1 + BUY_FEE)
                    shares_tot += n
                    cost_tot += n * px
                if shares_tot:
                    positions[j] = {"shares": shares_tot, "avg": cost_tot / shares_tot,
                                    "entry": i, "held": 0}

        # 3) 평가
        equity = cash + sum(pos["shares"] * C_ffill[i, j] for j, pos in positions.items())
        equity_hist.append((d, equity, len(positions)))
        equity_prev = equity

    eq = pd.DataFrame(equity_hist, columns=["Date", "equity", "n_pos"]).set_index("Date")
    return eq, pd.DataFrame(trades)


def summarize(eq: pd.DataFrame, trades: pd.DataFrame, kospi: pd.Series) -> None:
    e = eq["equity"]
    years = (e.index[-1] - e.index[0]).days / 365.25
    ret = e.pct_change().dropna()
    dd = e / e.cummax() - 1
    k = kospi.reindex(e.index).ffill()
    rows = {
        "기간": f"{e.index[0].date()} ~ {e.index[-1].date()}",
        "최종 자산": f"{e.iloc[-1]:,.0f}원",
        "총 수익률": f"{(e.iloc[-1] / e.iloc[0] - 1) * 100:.1f}%",
        "CAGR": f"{((e.iloc[-1] / e.iloc[0]) ** (1 / years) - 1) * 100:.1f}%",
        "MDD": f"{dd.min() * 100:.1f}%",
        "샤프 지수": f"{ret.mean() / ret.std() * np.sqrt(252):.2f}",
        "KOSPI 수익률": f"{(k.iloc[-1] / k.iloc[0] - 1) * 100:.1f}%",
        "평균 보유 종목 수": f"{eq['n_pos'].mean():.1f}",
    }
    if len(trades):
        rows |= {
            "거래 수": f"{len(trades)}회",
            "승률": f"{(trades['return_%'] > 0).mean() * 100:.1f}%",
            "평균 거래 수익률": f"{trades['return_%'].mean():.2f}%",
            "평균 보유일": f"{trades['days'].mean():.1f}일",
            "매도 사유": ", ".join(f"{r} {n}" for r, n in trades["reason"].value_counts().items()),
        }
    print("\n" + "=" * 60 + "\n 백테스트 결과\n" + "=" * 60)
    for key, val in rows.items():
        print(f"{key:<12} {val}")


def plot(eq: pd.DataFrame, kospi: pd.Series, kosdaq: pd.Series, path: Path) -> None:
    plt.rcParams["font.family"] = "AppleGothic"
    plt.rcParams["axes.unicode_minus"] = False
    e = eq["equity"] / eq["equity"].iloc[0] * 100
    k = kospi.reindex(e.index).ffill()
    q = kosdaq.reindex(e.index).ffill()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [3, 1]})
    ax1.plot(e, label="전략", lw=1.6)
    ax1.plot(k / k.iloc[0] * 100, label="KOSPI", lw=1, alpha=0.7)
    ax1.plot(q / q.iloc[0] * 100, label="KOSDAQ", lw=1, alpha=0.7)
    ax1.set_title("젠포트 전략 백테스트 (시작 = 100)")
    ax1.legend()
    ax1.grid(alpha=0.3)
    dd = (eq["equity"] / eq["equity"].cummax() - 1) * 100
    ax2.fill_between(dd.index, dd, 0, alpha=0.4, color="tab:red")
    ax2.set_ylabel("낙폭 %")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)


def next_day_orders(p: Panels, signal: pd.DataFrame, score: pd.DataFrame,
                    listing: pd.DataFrame) -> None:
    """마지막 거래일 신호 → 다음 거래일 분할 매수 주문표."""
    d = signal.index[-1]
    s = signal.loc[d]
    picks = score.loc[d][s[s].index].sort_values(ascending=not PRIORITY_DESC).head(MAX_POSITIONS)
    names = listing.set_index("Code")["Name"]
    print("\n" + "=" * 60 + f"\n {d.date()} 종가 기준 신호 → 다음 거래일 주문 후보 "
          f"({int(s.sum())}종목 중 상위 {len(picks)})\n" + "=" * 60)
    if picks.empty:
        print("신호 종목 없음")
        return
    rows = []
    for code, val in picks.items():
        pc = p.close.at[d, code]
        row = {"종목코드": code, "종목명": names.get(code, ""), "점수": round(val, 1), "전일종가": int(pc)}
        for pct, w in SPLIT_BUYS:
            row[f"{pct}% ({int(w * 100)}%)"] = int(floor_tick(pc * (1 + pct / 100)))
        rows.append(row)
    print(pd.DataFrame(rows).to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2023-01-01", help="백테스트 시작일")
    ap.add_argument("--refresh", action="store_true", help="데이터 새로 다운로드")
    ap.add_argument("--max-pos", type=int, default=None, help="최대 보유 종목 수")
    args = ap.parse_args()

    global MAX_POSITIONS
    if args.max_pos:
        MAX_POSITIONS = args.max_pos

    data_start = (pd.Timestamp(args.start) - pd.DateOffset(months=3)).strftime("%Y-%m-%d")
    listing = load_listing(refresh=args.refresh)
    prices = load_prices(data_start, refresh=args.refresh)
    index = load_index(data_start, refresh=args.refresh)

    p = build_panels(prices)
    print(f"[데이터] {p.close.shape[1]:,}종목, {p.close.index[0].date()} ~ {p.close.index[-1].date()}")
    signal, score = compute_signals(p, listing, index)
    eq, trades = backtest(p, signal, score, args.start)

    summarize(eq, trades, index["KOSPI"])
    RESULTS.mkdir(exist_ok=True)
    plot(eq, index["KOSPI"], index["KOSDAQ"], RESULTS / "genport_equity.png")
    if len(trades):
        names = listing.set_index("Code")["Name"]
        trades.insert(1, "name", trades["code"].map(names))
        trades.round(2).to_csv(RESULTS / "genport_trades.csv", index=False, encoding="utf-8-sig")
    print(f"\n차트: {RESULTS / 'genport_equity.png'}\n거래내역: {RESULTS / 'genport_trades.csv'}")
    next_day_orders(p, signal, score, listing)


if __name__ == "__main__":
    main()
