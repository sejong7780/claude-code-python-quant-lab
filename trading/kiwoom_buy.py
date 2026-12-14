"""키움증권 REST API로 국내 주식 매수 주문을 넣는 스크립트 (기본 종목: 성호전자 043260).

기본은 모의투자 서버(mockapi.kiwoom.com)로 보낸다. 실전 주문은 --live 를 주고
터미널에서 확인 문구를 직접 입력해야만 나간다.

환경변수 (프로젝트 루트의 .env 파일에 적어도 됨):
    KIWOOM_APPKEY / KIWOOM_SECRETKEY            모의투자용 앱키·시크릿
    KIWOOM_LIVE_APPKEY / KIWOOM_LIVE_SECRETKEY  실전용 앱키·시크릿 (--live 일 때)

사용 예:
    uv run python trading/kiwoom_buy.py --qty 1 --dry-run          # 요청 내용만 출력
    uv run python trading/kiwoom_buy.py --qty 1                    # 모의투자 시장가 1주
    uv run python trading/kiwoom_buy.py --qty 10 --price 20000     # 모의투자 지정가
    uv run python trading/kiwoom_buy.py --qty 1 --live             # 실전 (확인 입력 필요)

참고: API 스펙은 공식 문서가 아닌 2차 자료(블로그·오픈소스 클라이언트) 기준이다.
처음에는 반드시 모의투자로 응답을 확인할 것.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import requests

REAL_URL = "https://api.kiwoom.com"
MOCK_URL = "https://mockapi.kiwoom.com"

TOKEN_PATH = "/oauth2/token"
ORDER_PATH = "/api/dostk/ordr"
API_ID_BUY = "kt10000"

TRDE_TP_LIMIT = "0"   # 보통(지정가)
TRDE_TP_MARKET = "3"  # 시장가

DEFAULT_CODE = "043260"  # 성호전자 (코스닥)
TIMEOUT = 10


class KiwoomError(RuntimeError):
    pass


def load_dotenv(path: Path) -> None:
    """간단한 .env 로더: KEY=VALUE 줄만 읽고, 이미 설정된 환경변수는 덮어쓰지 않는다."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _check(resp: requests.Response, what: str) -> dict:
    try:
        data = resp.json()
    except ValueError:
        raise KiwoomError(f"{what} 실패: HTTP {resp.status_code} {resp.text[:300]}") from None
    # 키움은 오류도 HTTP 200으로 돌려줄 수 있어 return_code를 반드시 본다 (0 = 성공)
    code = data.get("return_code")
    if resp.status_code != 200 or (code is not None and int(code) != 0):
        raise KiwoomError(
            f"{what} 실패: HTTP {resp.status_code}, return_code={code}, "
            f"return_msg={data.get('return_msg')}"
        )
    return data


def issue_token(base_url: str, appkey: str, secretkey: str) -> str:
    resp = requests.post(
        base_url + TOKEN_PATH,
        headers={"Content-Type": "application/json;charset=UTF-8"},
        json={"grant_type": "client_credentials", "appkey": appkey, "secretkey": secretkey},
        timeout=TIMEOUT,
    )
    data = _check(resp, "토큰 발급")
    token = data.get("token") or data.get("access_token")
    if not token:
        raise KiwoomError(f"토큰 발급 응답에 token 필드가 없음: {list(data)}")
    return token


def build_order_body(code: str, qty: int, price: int | None, exchange: str) -> dict:
    return {
        "dmst_stex_tp": exchange,
        "stk_cd": code,
        "ord_qty": str(qty),
        "ord_uv": "" if price is None else str(price),
        "trde_tp": TRDE_TP_MARKET if price is None else TRDE_TP_LIMIT,
        "cond_uv": "",
    }


def place_buy_order(base_url: str, token: str, body: dict) -> dict:
    resp = requests.post(
        base_url + ORDER_PATH,
        headers={
            "Content-Type": "application/json;charset=UTF-8",
            "authorization": f"Bearer {token}",
            "api-id": API_ID_BUY,
            "cont-yn": "N",
            "next-key": "",
        },
        json=body,
        timeout=TIMEOUT,
    )
    return _check(resp, "매수 주문")


def confirm_live(body: dict) -> bool:
    kind = "시장가" if body["trde_tp"] == TRDE_TP_MARKET else f"지정가 {int(body['ord_uv']):,}원"
    print("\n" + "=" * 50)
    print("  [실전 주문] 실제 계좌에서 매수가 체결될 수 있습니다.")
    print(f"  종목 {body['stk_cd']} / {body['ord_qty']}주 / {kind} / {body['dmst_stex_tp']}")
    print("=" * 50)
    answer = input(f"진행하려면 종목코드 '{body['stk_cd']}'를 그대로 입력하세요: ").strip()
    return answer == body["stk_cd"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="키움 REST API 주식 매수 주문")
    p.add_argument("--code", default=DEFAULT_CODE, help="종목코드 6자리 (기본: 043260 성호전자)")
    p.add_argument("--qty", type=int, required=True, help="주문 수량(주)")
    p.add_argument("--price", type=int, help="지정가(원). 생략하면 시장가")
    p.add_argument("--exchange", default="KRX", choices=["KRX", "NXT", "SOR"], help="거래소 구분")
    p.add_argument("--live", action="store_true", help="실전 서버로 주문 (기본은 모의투자)")
    p.add_argument("--dry-run", action="store_true", help="요청 내용만 출력하고 보내지 않음")
    args = p.parse_args(argv)

    if not (args.code.isdigit() and len(args.code) == 6):
        p.error("--code 는 6자리 숫자여야 합니다 (앞자리 0 포함)")
    if args.qty <= 0:
        p.error("--qty 는 1 이상이어야 합니다")
    if args.price is not None and args.price <= 0:
        p.error("--price 는 1 이상이어야 합니다")
    if not args.live and args.exchange != "KRX":
        p.error("모의투자는 KRX만 지원합니다")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")

    base_url = REAL_URL if args.live else MOCK_URL
    prefix = "KIWOOM_LIVE_" if args.live else "KIWOOM_"
    body = build_order_body(args.code, args.qty, args.price, args.exchange)

    print(f"서버: {base_url} ({'실전' if args.live else '모의투자'})")
    print("주문 요청:", json.dumps(body, ensure_ascii=False))

    if args.dry_run:
        print("--dry-run: 주문을 보내지 않았습니다.")
        return 0

    appkey = os.environ.get(prefix + "APPKEY")
    secretkey = os.environ.get(prefix + "SECRETKEY")
    if not appkey or not secretkey:
        print(f"오류: 환경변수 {prefix}APPKEY / {prefix}SECRETKEY 가 없습니다 (.env 확인).", file=sys.stderr)
        return 2

    if args.live and not confirm_live(body):
        print("취소했습니다. 주문을 보내지 않았습니다.")
        return 1

    try:
        token = issue_token(base_url, appkey, secretkey)
        result = place_buy_order(base_url, token, body)
    except (KiwoomError, requests.RequestException) as e:
        print(f"오류: {e}", file=sys.stderr)
        return 1

    # return_code 0 은 '주문 접수'이지 '체결'이 아니다. 체결 여부는 별도 조회 필요.
    print(f"주문 접수 완료: 주문번호 {result.get('ord_no')} ({result.get('return_msg')})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
