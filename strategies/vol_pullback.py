"""거래량 급증 후 눌림목 매수 (키움 조건식 → 파이썬) 전 종목 백테스트.

매수 조건 (A and B and C and D, 당일 종가 판단 → 당일 종가 매수 가정)
  A: 5일선 < 20일선  그리고  20일선 > 120일선     (주가이평배열)
  B: 종가 > 120일선                               (주가이평비교)
  C: 최근 10봉(0~9봉 전) 안에 거래량이 전봉의 5배(500%) 이상인 날 1회 이상
  D: 최근 4봉(0~3봉 전) 안에 전봉보다 종가가 낮은 봉이 2개 이상 (--d-exact 이면 정확히 2개)

매도는 strategies/sell_rules.py 의 SellConfig 로 비교합니다.
  ① 책 기본값: 목표 20%, 손절 7%, 고점대비 7% 추적, 5·20일 데드크로스, 40일
  ⑥ 손절 7% + 보유 40일
  ⑦ 손절 7% + 고점대비 10% 추적 (기간 제한 없음)

포트폴리오: 동시에 최대 N종목(슬롯), 매수일 순서대로 빈 슬롯에 배정, 슬롯마다 복리.
같은 날 후보가 슬롯보다 많으면 거래대금(20일 평균)이 큰 종목부터 채웁니다.

주의
  - 종목 목록이 현재 상장 종목이라 상장폐지 종목이 빠져 있습니다(생존 편향 → 결과가 좋게 나옴).
  - 비용: 편도 수수료 0.1% + 슬리피지 0.3% (sell_rules 기본값, 거래세 포함 수준으로 보수적).

실행:
  uv run python strategies/vol_pullback.py
  uv run python strategies/vol_pullback.py --min-value 1e9 --slots 10
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path.home() / "Claude outputs" / "samsung"))   # sell_rules.py 원본 위치
sys.path.insert(0, str(Path(__file__).resolve().parent))                # strategies/ 에 복사본이 있으면 우선
from sell_rules import SellConfig, simulate  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "krx"
RESULTS = ROOT / "results"

CONFIGS = {
    # ①은 매수 조건 A(5일선 < 20일선)와 매도 신호(5일선 < 20일선)가 같아 대부분 다음 날 바로 팔림 → 이 전략에는 맞지 않음
    "① 책 기본값(목20 손7 추7 MA)": SellConfig(),
    "⑥ 손절7 + 40일": SellConfig(take_profit=9.9, trailing=None, technique=None),
    "⑦ 손절7 + 추적10": SellConfig(take_profit=9.9, trailing=0.10, technique=None, max_hold=9999),
}


def momentum_signal(g: pd.DataFrame, next_day: bool = False) -> pd.Series:
    """모멘텀 버전: 상승 추세(종가 > 120일선, 20일선 > 120일선)에서
    거래량이 전봉의 5배 이상이고 양봉(종가 > 전일 종가, 종가 > 시가)인 날.
    상한가(+29% 이상)로 마감한 날은 종가에 살 수 없으므로 제외.
    next_day=True 이면 신호 다음 날 종가에 매수."""
    c, o, v = g["close"], g["open"], g["volume"]
    m20, m120 = c.rolling(20).mean(), c.rolling(120).mean()
    prev_v = v.shift(1)
    spike = (v / prev_v.where(prev_v > 0)) >= 5
    chg = c / c.shift(1) - 1
    sig = (c > m120) & (m20 > m120) & spike & (chg > 0) & (c > o) & (chg < 0.29)
    return sig.shift(1, fill_value=False) if next_day else sig


def buy_signal(g: pd.DataFrame, d_exact: bool = False, only_ab: bool = False, mode: str = "pullback") -> pd.Series:
    if mode != "pullback":
        return momentum_signal(g, next_day=(mode == "spike-next"))
    c, v = g["close"], g["volume"]
    m5, m20, m120 = c.rolling(5).mean(), c.rolling(20).mean(), c.rolling(120).mean()
    a = (m5 < m20) & (m20 > m120)
    b = c > m120
    prev_v = v.shift(1)
    spike = (v / prev_v.where(prev_v > 0)) >= 5
    cc = spike.astype(int).rolling(10).max() == 1
    downs = (c < c.shift(1)).astype(int).rolling(4).sum()
    d = downs == 2 if d_exact else downs >= 2
    return a & b if only_ab else a & b & cc & d


def load() -> tuple[pd.DataFrame, pd.DataFrame]:
    p = pd.read_parquet(DATA / "prices.parquet").reset_index()
    p.columns = [str(x).lower() for x in p.columns]
    p = p[(p["open"] > 0) & (p["high"] >= p["low"]) & (p["volume"] > 0)]
    names = pd.read_parquet(DATA / "listing.parquet").set_index("Code")[["Name", "Market"]]
    return p.sort_values(["code", "date"]), names


def run_trades(p: pd.DataFrame, cfg: SellConfig, min_value: float, d_exact: bool,
               only_ab: bool = False, mode: str = "pullback") -> pd.DataFrame:
    out = []
    for code, g in p.groupby("code", sort=False):
        g = g.reset_index(drop=True)
        if len(g) < 130:
            continue
        sig = buy_signal(g, d_exact, only_ab, mode)
        value20 = (g["close"] * g["volume"]).rolling(20).mean()
        sig &= value20 >= min_value
        entries = list(np.flatnonzero(sig.to_numpy()))
        if not entries:
            continue
        t = simulate(g, entries, cfg)
        if t.empty:
            continue
        t["거래대금20"] = value20.iloc[t["매수일"]].to_numpy()
        t["매수일"] = g["date"].iloc[t["매수일"]].to_numpy()
        t["매도일"] = g["date"].iloc[t["매도일"]].to_numpy()
        t.insert(0, "code", code)
        out.append(t)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def portfolio(trades: pd.DataFrame, slots: int) -> tuple[pd.DataFrame, pd.Series]:
    """빈 슬롯에 매수일 순으로 배정. 슬롯별 복리, 전체 = 슬롯 평균 (매도일 기준 실현 손익)."""
    t = trades.sort_values(["매수일", "거래대금20"], ascending=[True, False])
    free_at = [pd.Timestamp.min] * slots
    taken = []
    for row in t.itertuples():
        for s in range(slots):
            if free_at[s] <= row.매수일:
                free_at[s] = row.매도일
                taken.append((row.Index, s))
                break
    idx, slot = zip(*taken) if taken else ((), ())
    pt = t.loc[list(idx)].copy()
    pt["slot"] = slot
    pt = pt.sort_values("매도일")
    eq = np.ones(slots)
    curve = {}
    for row in pt.itertuples():
        eq[row.slot] *= 1 + row.수익률 / 100
        curve[row.매도일] = eq.mean()
    return pt, pd.Series(curve)


def stats(t: pd.DataFrame) -> dict:
    r = t["수익률"] / 100
    w, l = r[r > 0], r[r <= 0]
    return {"거래": len(r), "승률(%)": round((r > 0).mean() * 100, 1),
            "평균(%)": round(r.mean() * 100, 2), "중앙값(%)": round(r.median() * 100, 2),
            "손익비": round(w.mean() / abs(l.mean()), 2) if len(w) and len(l) else np.nan,
            "평균보유일": round(t["보유일"].mean(), 1)}


def pstats(curve: pd.Series, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    if curve.empty:
        return {}
    years = (end - start).days / 365.25
    total = curve.iloc[-1]
    return {"누적(%)": round((total - 1) * 100, 1),
            "연복리(%)": round((total ** (1 / years) - 1) * 100, 1),
            "최대낙폭(%)": round((curve / curve.cummax().clip(lower=1) - 1).min() * 100, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slots", type=int, default=10)
    ap.add_argument("--min-value", type=float, default=0, help="20일 평균 거래대금 하한(원)")
    ap.add_argument("--d-exact", action="store_true", help="D를 '정확히 2봉 하락'으로")
    ap.add_argument("--only-ab", action="store_true", help="대조군: A·B만 (거래량 급증 C, 눌림 D 제외)")
    ap.add_argument("--mode", choices=["pullback", "spike", "spike-next"], default="pullback",
                    help="pullback=원래 눌림목, spike=거래량 급증 당일 종가 매수, spike-next=다음 날 종가 매수")
    args = ap.parse_args()
    pd.set_option("display.unicode.east_asian_width", True, "display.width", 200, "display.max_columns", 20)

    p, names = load()
    start, end = p["date"].min() + pd.Timedelta(days=180), p["date"].max()   # 120일선 준비 기간 제외
    print(f"{p['code'].nunique()}종목, {p['date'].min():%Y-%m-%d} ~ {end:%Y-%m-%d}, "
          f"거래대금 하한 {args.min_value / 1e8:.0f}억, 슬롯 {args.slots}, 모드 {args.mode}"
          f"{'' if args.mode != 'pullback' else ', D ' + ('=2' if args.d_exact else '>=2')}\n")

    rows, prows, saved = {}, {}, None
    for name, cfg in CONFIGS.items():
        t = run_trades(p, cfg, args.min_value, args.d_exact, args.only_ab, args.mode)
        rows[name] = stats(t)
        pt, curve = portfolio(t, args.slots)
        prows[name] = {"채택 거래": len(pt), **pstats(curve, start, end)}
        if saved is None:
            saved = t
        t["연도"] = t["매수일"].dt.year
        rows[name]["연도별 평균(%)"] = " ".join(f"{y}:{v:+.1f}" for y, v in t.groupby("연도")["수익률"].mean().items())
        if name.startswith("⑦"):
            print("⑦ 매도 사유별\n", t.groupby("사유")["수익률"].agg(["size", "mean"]).round(2).to_string(), "\n")
            pt = pt.join(names, on="code")
            RESULTS.mkdir(exist_ok=True)
            pt.to_csv(RESULTS / "vol_pullback_trades.csv", index=False, encoding="utf-8-sig")

    print("== 신호 전체 (종목별 독립, 모든 신호 거래) ==")
    print(pd.DataFrame(rows).T.to_string(), "\n")
    print(f"== 포트폴리오 ({args.slots}슬롯, {start:%Y-%m-%d} 이후) ==")
    print(pd.DataFrame(prows).T.to_string())
    print(f"\n⑦ 포트폴리오 거래 내역 → {RESULTS / 'vol_pullback_trades.csv'}")


if __name__ == "__main__":
    main()
