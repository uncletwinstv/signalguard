"""
universe.py — 4대 시장 400+ 종목 유니버스 자동 로더
- 미국 S&P 100 (100종목)
- 한국 KOSPI 시가총액 상위 100종목 (*.KS)
- 한국 KOSDAQ 시가총액 상위 100종목 (*.KQ)
- 업비트(Upbit) KRW 마켓 24시간 거래대금 상위 100종목 (KRW-*)
"""

import requests
from datetime import datetime, timedelta

try:
    from pykrx import stock as krx
except ImportError:
    krx = None

# S&P 100 구성 종목 (100개)
SP100_TICKERS = [
    "AAPL", "ABBV", "ABT", "ACN", "ADBE", "AIG", "AMD", "AMGN", "AMT", "AMZN",
    "AVGO", "AXP", "BA", "BAC", "BK", "BKNG", "BLK", "BMY", "BRK-B", "C",
    "CAT", "CHTR", "CL", "CMCSA", "COF", "COP", "COST", "CRM", "CSCO", "CVS",
    "CVX", "DE", "DHR", "DIS", "DUK", "EMR", "FDX", "GD", "GE", "GILD",
    "GM", "GOOG", "GOOGL", "GS", "HD", "HON", "IBM", "INTC", "INTU", "ISRG",
    "JNJ", "JPM", "KO", "LIN", "LLY", "LMT", "LOW", "MA", "MCD", "MDLZ",
    "MDT", "MET", "META", "MMM", "MO", "MRK", "MS", "MSFT", "NEE", "NFLX",
    "NKE", "NOW", "NVDA", "ORCL", "PEP", "PFE", "PG", "PLTR", "PM", "PYPL",
    "QCOM", "RTX", "SBUX", "SCHW", "SO", "SPG", "T", "TGT", "TMO", "TMUS",
    "TSLA", "TXN", "UNH", "UNP", "UPS", "USB", "V", "VZ", "WFC", "WMT", "XOM",
]

# pykrx 미설치/오프라인 시 코스피·코스닥 핵심 대체 리스트
FALLBACK_KOSPI = [
    "005930.KS", "000660.KS", "373220.KS", "207940.KS", "005380.KS",
    "000270.KS", "068270.KS", "105560.KS", "035420.KS", "005490.KS",
    "055550.KS", "012330.KS", "028260.KS", "035720.KS", "051910.KS",
    "006400.KS", "032830.KS", "086790.KS", "000810.KS", "003670.KS",
]
FALLBACK_KOSDAQ = [
    "196170.KQ", "247540.KQ", "086520.KQ", "028300.KQ", "058470.KQ",
    "277810.KQ", "214150.KQ", "000250.KQ", "293490.KQ", "035900.KQ",
    "041510.KQ", "263750.KQ", "145020.KQ", "039030.KQ", "066970.KQ",
]


def get_sp100(limit: int = 100) -> list[dict]:
    return [{"symbol": t, "name": t, "market": "SP100", "asset_type": "stock"} for t in SP100_TICKERS[:limit]]


def _get_krx_top(market: str, limit: int = 100) -> list[dict]:
    suffix = ".KS" if market == "KOSPI" else ".KQ"
    if krx is not None:
        # 최근 영업일 탐색 (최대 7일 전까지)
        for delta in range(0, 8):
            dt = (datetime.now() - timedelta(days=delta)).strftime("%Y%m%d")
            try:
                cap = krx.get_market_cap_by_ticker(dt, market=market)
                if cap is not None and not cap.empty and cap["시가총액"].sum() > 0:
                    top_codes = cap.sort_values("시가총액", ascending=False).head(limit).index.tolist()
                    items = []
                    for code in top_codes:
                        try:
                            name = krx.get_market_ticker_name(code)
                        except Exception:
                            name = code
                        items.append({
                            "symbol": f"{code}{suffix}",
                            "name": name,
                            "market": market,
                            "asset_type": "stock",
                        })
                    return items
            except Exception:
                continue

    fb = FALLBACK_KOSPI if market == "KOSPI" else FALLBACK_KOSDAQ
    return [{"symbol": s, "name": s, "market": market, "asset_type": "stock"} for s in fb[:limit]]


def get_kospi_top(limit: int = 100) -> list[dict]:
    return _get_krx_top("KOSPI", limit)


def get_kosdaq_top(limit: int = 100) -> list[dict]:
    return _get_krx_top("KOSDAQ", limit)


def get_upbit_top_krw(limit: int = 100) -> list[dict]:
    """업비트 공식 REST API로 KRW 마켓 24시간 거래대금 상위 100개 자동 로드"""
    try:
        r = requests.get("https://api.upbit.com/v1/market/all?isDetails=false", timeout=10)
        r.raise_for_status()
        krw_markets = [m for m in r.json() if m["market"].startswith("KRW-")]
        name_map = {m["market"]: m.get("korean_name", m["market"]) for m in krw_markets}
        codes = [m["market"] for m in krw_markets]

        # 24시간 거래대금 순 정렬 (100개씩 배치 조회)
        tickers = []
        for i in range(0, len(codes), 100):
            chunk = ",".join(codes[i:i + 100])
            tr = requests.get(f"https://api.upbit.com/v1/ticker?markets={chunk}", timeout=10)
            tr.raise_for_status()
            tickers.extend(tr.json())

        tickers.sort(key=lambda x: float(x.get("acc_trade_price_24h", 0)), reverse=True)
        top = tickers[:limit]
        return [
            {
                "symbol": t["market"],
                "name": name_map.get(t["market"], t["market"]),
                "market": "UPBIT",
                "asset_type": "crypto",
            }
            for t in top
        ]
    except Exception:
        fallback = ["KRW-BTC", "KRW-ETH", "KRW-XRP", "KRW-SOL", "KRW-DOGE", "KRW-ADA", "KRW-SUI", "KRW-AVAX"]
        return [{"symbol": s, "name": s.replace("KRW-", ""), "market": "UPBIT", "asset_type": "crypto"} for s in fallback]


def load_full_universe(per_market: int = 100) -> dict:
    """4개 시장 각 100개(총 400개) 유니버스 로드"""
    return {
        "SP100": get_sp100(per_market),
        "KOSPI": get_kospi_top(per_market),
        "KOSDAQ": get_kosdaq_top(per_market),
        "UPBIT": get_upbit_top_krw(per_market),
    }


if __name__ == "__main__":
    u = load_full_universe(100)
    for m, items in u.items():
        print(f"{m}: {len(items)}종목 (예: {[x['symbol'] for x in items[:3]]})")
