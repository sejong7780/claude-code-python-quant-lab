"""이동평균 교차(SMA Cross) 샘플 백테스트.

1) backtesting.py 로 단일 전략 실행 + HTML 차트 저장
2) vectorbt 로 단기/장기 이동평균 조합 전체를 한 번에 최적화
"""
import time
from pathlib import Path

import pandas as pd
import vectorbt as vbt
import yfinance as yf
from backtesting import Backtest, Strategy
from backtesting.lib import crossover
from backtesting.test import SMA, GOOG

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
TICKER = "SPY"


def load_data(ticker: str = TICKER) -> pd.DataFrame:
    """yfinance에서 일봉을 받아 Parquet로 캐시. 실패하면 내장 GOOG 데이터 사용."""
    path = DATA / f"{ticker}.parquet"
    if path.exists():
        return pd.read_parquet(path)
    try:
        df = yf.download(ticker, start="2010-01-01", auto_adjust=True, progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
        if df.empty:
            raise ValueError("empty download")
        df.to_parquet(path)
        return df
    except Exception as e:
        print(f"[경고] {ticker} 다운로드 실패({e}) → 내장 GOOG 샘플 데이터 사용")
        return GOOG


class SmaCross(Strategy):
    n1 = 20
    n2 = 60

    def init(self):
        self.sma1 = self.I(SMA, self.data.Close, self.n1)
        self.sma2 = self.I(SMA, self.data.Close, self.n2)

    def next(self):
        if crossover(self.sma1, self.sma2):
            self.position.close()
            self.buy()
        elif crossover(self.sma2, self.sma1):
            self.position.close()


def run_backtesting_py(df: pd.DataFrame) -> None:
    print("=" * 60, "\n[1] backtesting.py — SMA(20) / SMA(60) 교차\n" + "=" * 60)
    bt = Backtest(df, SmaCross, cash=100_000, commission=0.001, finalize_trades=True)
    stats = bt.run()
    keys = ["Start", "End", "Return [%]", "Buy & Hold Return [%]", "CAGR [%]",
            "Sharpe Ratio", "Max. Drawdown [%]", "# Trades", "Win Rate [%]"]
    print(stats[keys].to_string())
    out = RESULTS / "sma_cross.html"
    bt.plot(filename=str(out), open_browser=False)
    print(f"\n차트 저장: {out}")


def run_vectorbt_sweep(df: pd.DataFrame) -> None:
    print("\n" + "=" * 60, "\n[2] vectorbt — 이동평균 조합 전체 최적화\n" + "=" * 60)
    close = df["Close"]
    windows = list(range(5, 201, 5))  # 5~200일, 40개 값

    t0 = time.perf_counter()
    fast, slow = vbt.MA.run_combs(close, window=windows, r=2, short_names=["fast", "slow"])
    entries = fast.ma_crossed_above(slow)
    exits = fast.ma_crossed_below(slow)
    pf = vbt.Portfolio.from_signals(close, entries, exits, fees=0.001, freq="1D")
    returns = pf.total_return()
    elapsed = time.perf_counter() - t0

    print(f"테스트한 조합 수: {len(returns):,}개 / 소요 시간: {elapsed:.2f}초")
    top = (returns * 100).sort_values(ascending=False).head(5).round(1)
    top.name = "Total Return [%]"
    print("\n수익률 상위 5개 조합 (fast, slow):")
    print(top.to_string())
    bh = (close.iloc[-1] / close.iloc[0] - 1) * 100
    print(f"\n참고 — 단순 보유(Buy & Hold) 수익률: {bh:.1f}%")


if __name__ == "__main__":
    df = load_data()
    print(f"데이터: {len(df):,}개 일봉 ({df.index[0].date()} ~ {df.index[-1].date()})\n")
    run_backtesting_py(df)
    run_vectorbt_sweep(df)
