# Claude Code × Python 퀀트 실험 환경

Claude Code와 함께 국내 주식(KOSPI/KOSDAQ) 전략을 파이썬으로 옮겨 백테스트하고, 증권사 API로 주문까지 실험하는 환경입니다.

## 구성

| 경로 | 내용 |
|---|---|
| `strategies/krx_data.py` | KOSPI/KOSDAQ 일봉 수집(FinanceDataReader) + Parquet 캐시 |
| `strategies/sma_cross.py` | 이동평균 교차 샘플 (backtesting.py 단일 실행, vectorbt 파라미터 최적화) |
| `strategies/vol_pullback.py` | 거래량 급증 후 눌림목 매수 (키움 조건식 → 파이썬) 전 종목 백테스트 |
| `strategies/genport_strategy.py` | 젠포트 조건식 → 파이썬 백테스트 |
| `trading/kiwoom_buy.py` | 키움 REST API 매수 주문 (기본 모의투자, 실전은 `--live` + 확인 입력) |
| `docs/` | 국내 증권사 API 비교, uv 의존성 관리 정리 |
| `data/` | 가격 데이터 캐시 (Parquet) |
| `results/` | 백테스트 결과 (리포트, 거래 내역, 차트) |

## 시작하기

[uv](https://docs.astral.sh/uv/)가 필요합니다.

```bash
uv sync                                  # .venv 생성 + 의존성 설치 (uv.lock 기준)
uv run python strategies/sma_cross.py    # 샘플 백테스트
```

pip만 쓴다면 `pip install -r requirements.txt` (uv.lock에서 export한 파일).

## 키움 REST API 주문

```bash
cp .env.example .env                     # 모의투자 앱키/시크릿 입력
uv run python trading/kiwoom_buy.py --qty 1 --dry-run   # 요청 내용만 확인
uv run python trading/kiwoom_buy.py --qty 1             # 모의투자 시장가 1주 (기본 종목 043260)
```

`.env`는 git에 올라가지 않습니다. API 키를 코드나 커밋에 넣지 마세요.

> 이 저장소의 코드는 실험용이며 투자 권유가 아닙니다. 실전 주문 전 반드시 모의투자로 검증하세요.
