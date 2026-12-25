"""
scanner.py — 400+ 종목(S&P100 · KOSPI100 · KOSDAQ100 · 업비트100) 자동 스캐너
- 전체 종목을 스캔해 '오늘의 매수 추천 TOP'을 자동 발굴
- portfolio.json에 등록된 보유 종목의 '매도 / 익절 / 손절 타이밍' 자동 감시
- 상위 추천/경보 종목에만 뉴스 + Gemini AI 근거 리포트를 붙여 텔레그램 알림 발송
- 웹 대시보드에서 바로 열 수 있는 scan_feed.json 생성

실행 예시:
  python scanner.py --per-market 100 --top-k 5 --dry-run
  python scanner.py --per-market 100 --top-k 5
"""

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import pandas as pd
import requests
import yfinance as yf

from analyzer import RULES, calculate_indicators, fetch_macro_indicators
from news_ai_bot import fetch_google_news, generate_ai_briefing, send_telegram_message
from universe import load_full_universe


def fetch_upbit_daily_ohlcv(market: str, count: int = 200) -> pd.DataFrame:
    """업비트 공식 REST API로 KRW 마켓 일봉 OHLCV 수집 (인증키 불필요)"""
    url = f"https://api.upbit.com/v1/candles/days?market={market}&count={count}"
    resp = requests.get(url, headers={"Accept": "application/json"}, timeout=10)
    resp.raise_for_status()
    rows = resp.json()
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["Date"] = pd.to_datetime(df["candle_date_time_utc"])
    df = df.rename(columns={
        "opening_price": "Open",
        "high_price": "High",
        "low_price": "Low",
        "trade_price": "Close",
        "candle_acc_trade_volume": "Volume",
    })
    df = df.sort_values("Date").set_index("Date")[["Open", "High", "Low", "Close", "Volume"]].astype(float)
    return df


def fetch_stock_batch_ohlcv(symbols: list[str]) -> dict[str, pd.DataFrame]:
    """yfinance 배치 다운로드로 100개 주식 일봉을 빠르게 수집"""
    result = {}
    chunk_size = 40
    for i in range(0, len(symbols), chunk_size):
        chunk = symbols[i:i + chunk_size]
        try:
            raw = yf.download(
                chunk,
                period="1y",
                interval="1d",
                group_by="ticker",
                threads=True,
                progress=False,
            )
            if raw.empty:
                continue
            if len(chunk) == 1:
                tk = chunk[0]
                df = raw[["Open", "High", "Low", "Close", "Volume"]].dropna()
                if len(df) >= 120:
                    result[tk] = df
            else:
                for tk in chunk:
                    if tk in raw.columns.get_level_values(0):
                        df = raw[tk][["Open", "High", "Low", "Close", "Volume"]].dropna()
                        if len(df) >= 120:
                            result[tk] = df
        except Exception:
            continue
    return result


def evaluate_ticker(item: dict, df: pd.DataFrame, macro: dict) -> dict | None:
    """단일 종목 매수 점수 + 매도/과열 시그널 평가"""
    if df is None or len(df) < 120:
        return None
    cfg = RULES[item["asset_type"]]
    try:
        ind = calculate_indicators(df, cfg)
    except Exception:
        return None

    curr = ind["current_price"]
    entry_1 = ind["bb_lower"] if ind["bb_lower"] < curr else round(curr * 0.96, 2)
    entry_2 = round(entry_1 * (1 - cfg["split_drop"]), 2)
    stop_loss = round(max(entry_2 - cfg["atr_stop_mult"] * ind["atr_14"], 0.01), 2)
    target_1 = max(ind["swing_high_60"], round(entry_1 * 1.15, 2))
    rr_e1 = round((target_1 - entry_1) / max(entry_1 - stop_loss, 0.01), 2)
    rr_now = round(max(target_1 - curr, 0) / max(curr - stop_loss, 0.01), 2)

    acc_cnt = ind["accumulation"]["count"]
    overbought_checks = [
        ind["bb_pct_b"] >= 95,
        ind["stoch_k"] >= 88,
        ind["cci_20"] >= 140,
        ind["rsi_14"] >= 75,
    ]
    overbought_cnt = sum(overbought_checks)

    # 종합 매수 점수 (0~100)
    buy_score = 40
    if ind["above_long_ma"]:
        buy_score += 18
    buy_score += acc_cnt * 9
    if rr_e1 >= 2.0:
        buy_score += 10
    if ind["rsi_14"] <= cfg["pullback_rsi"] and ind["above_long_ma"]:
        buy_score += 12
    if (not ind["above_long_ma"]) and ind["panic_score"] == "4/4":
        buy_score += 22
    if macro["exit_warnings"] >= 2:
        buy_score -= 18
    buy_score = max(0, min(100, buy_score))

    # 권장 보유 기간 및 매수 사유 요약
    if ind["above_long_ma"] and acc_cnt >= 3:
        horizon = "1년 보유 (상승 추세 + 매집 포착)"
        buy_reason = f"{cfg['long_ma']}일선 위 상승 추세 + 매집 증거 {acc_cnt}/4 충족 (OBV {ind['accumulation']['obv_60d_change_pct']:+.1f}%, 거래량비 {ind['accumulation']['volume_asymmetry_ratio']}x)"
    elif ind["above_long_ma"] and ind["rsi_14"] <= cfg["pullback_rsi"]:
        horizon = "1달 보유 (상승장 눌림목 스윙)"
        buy_reason = f"{cfg['long_ma']}일선 지지 + 단기 과열 해소(RSI {ind['rsi_14']}), 손익비 1:{rr_e1}"
    elif (not ind["above_long_ma"]) and ind["panic_score"] == "4/4":
        horizon = "1주일 단타 (하락장 극단 패닉 반등)"
        buy_reason = f"4대 과매도 지표 동시 충족(RSI {ind['rsi_14']}, CCI {ind['cci_20']}), 단기 기술적 반등 구간"
    else:
        horizon = "관망"
        buy_reason = "손익비·추세 조건 대기 중"

    # 매도 / 과열 시그널 판정
    sell_reasons = []
    if overbought_cnt >= 3:
        sell_reasons.append(f"단기 과열 {overbought_cnt}/4 (RSI {ind['rsi_14']}, %B {ind['bb_pct_b']}) → 분할 익절 권장")
    if not ind["above_long_ma"] and ind["weekly_20ma_slope"] < -2.0:
        sell_reasons.append(f"{cfg['long_ma']}일선 하회 및 주봉 추세 하락({ind['weekly_20ma_slope']}%) → 비중 축소")

    return {
        "ticker": item["symbol"],
        "name": item["name"],
        "market": item["market"],
        "asset_type": item["asset_type"],
        "current_price": curr,
        "verdict_score": buy_score,
        "auto_horizon_suggestion": horizon,
        "buy_reason_short": buy_reason,
        "sell_reasons": sell_reasons,
        "overbought_score": f"{overbought_cnt}/4",
        "macro_filter": macro,
        "trend_regime": {
            "above_long_ma": ind["above_long_ma"],
            "long_ma_name": f"{cfg['long_ma']}일선",
            "long_ma_value": ind["long_ma_value"],
            "weekly_20ma_slope": f"{ind['weekly_20ma_slope']:+.2f}%",
            "regime": "상승 추세" if ind["above_long_ma"] else "하락 추세",
            "rsi_14": ind["rsi_14"],
            "bb_pct_b": ind["bb_pct_b"],
            "panic_score": ind["panic_score"],
        },
        "accumulation_evidence": ind["accumulation"],
        "risk_plan": {
            "entry_1": entry_1,
            "entry_2": entry_2,
            "stop_loss": stop_loss,
            "target_1": target_1,
            "rr_ratio_at_entry1": rr_e1,
            "rr_ratio_now": rr_now,
            "atr_14": ind["atr_14"],
            "max_position_pct": cfg["max_weight"],
        },
    }


def check_portfolio_sells(portfolio_path: str, scanned_map: dict) -> list[dict]:
    """보유 종목(portfolio.json)의 익절·손절 매도 타이밍 검사"""
    try:
        with open(portfolio_path, "r", encoding="utf-8") as f:
            holdings = json.load(f)
    except Exception:
        return []

    alerts = []
    for h in holdings:
        tk = h["symbol"]
        avg_price = float(h.get("avg_price", 0))
        rec = scanned_map.get(tk)
        if not rec:
            continue
        curr = rec["current_price"]
        pnl_pct = round((curr / avg_price - 1) * 100, 2) if avg_price > 0 else 0.0
        reasons = list(rec["sell_reasons"])

        if curr <= rec["risk_plan"]["stop_loss"]:
            reasons.insert(0, f"ATR 최종 손절가({rec['risk_plan']['stop_loss']}) 이탈 → 즉시 손절")
        elif avg_price > 0 and pnl_pct >= 20.0 and rec["trend_regime"]["rsi_14"] >= 70:
            reasons.append(f"수익률 {pnl_pct:+.1f}% + RSI 과열 → 최소 30~50% 분할 익절 권장")
        elif avg_price > 0 and pnl_pct <= -12.0 and not rec["trend_regime"]["above_long_ma"]:
            reasons.append(f"손실 {pnl_pct:.1f}% + 장기 추세 이탈 → 물타기 금지 및 리스크 정리")

        if reasons:
            alerts.append({
                "ticker": tk,
                "name": h.get("name", rec["name"]),
                "market": rec["market"],
                "avg_price": avg_price,
                "current_price": curr,
                "pnl_pct": pnl_pct,
                "sell_reasons": reasons,
                "action": "즉시 손절 경고" if any("손절" in r for r in reasons) else "분할 익절 / 비중 축소",
            })
    return alerts


def run_full_scan(per_market: int = 100, top_k: int = 5, portfolio_path: str = "portfolio.json", dry_run: bool = False) -> dict:
    """4대 시장(400+ 종목) 전체 스캔 → 매수 추천 TOP + 매도 경보 생성 + 알림"""
    print(f"[1/4] 4대 시장 유니버스 로드 중 (시장별 최대 {per_market}종목)...")
    universe = load_full_universe(per_market)
    total_count = sum(len(v) for v in universe.values())
    print(f"      총 {total_count}종목 로드 완료: " + ", ".join(f"{k}={len(v)}" for k, v in universe.items()))

    print("[2/4] 거시 방어 프레임 수집 중...")
    stock_macro = fetch_macro_indicators("stock")
    crypto_macro = fetch_macro_indicators("crypto", "BTC/USDT")

    print("[3/4] 전체 종목 시세 수집 및 매수/매도 신호 스캔 중...")
    all_results = []

    # 주식 3개 시장(S&P100, KOSPI, KOSDAQ) 배치 스캔
    for mkt in ["SP100", "KOSPI", "KOSDAQ"]:
        items = universe[mkt]
        ohlcv_map = fetch_stock_batch_ohlcv([x["symbol"] for x in items])
        for item in items:
            res = evaluate_ticker(item, ohlcv_map.get(item["symbol"]), stock_macro)
            if res:
                all_results.append(res)

    # 업비트 KRW 마켓 상위 100개 병렬 스캔 (초당 요청 제한 준수)
    def scan_upbit_one(item):
        time.sleep(0.12)
        try:
            df = fetch_upbit_daily_ohlcv(item["symbol"], count=200)
            return evaluate_ticker(item, df, crypto_macro)
        except Exception:
            return None

    with ThreadPoolExecutor(max_workers=5) as ex:
        futures = [ex.submit(scan_upbit_one, item) for item in universe["UPBIT"]]
        for f in as_completed(futures):
            res = f.result()
            if res:
                all_results.append(res)

    scanned_map = {r["ticker"]: r for r in all_results}

    # 매수 추천 후보 필터링 (관망 제외, 점수순 정렬)
    buy_candidates = [
        r for r in all_results
        if r["auto_horizon_suggestion"] != "관망" and r["verdict_score"] >= 65
    ]
    buy_candidates.sort(key=lambda x: (x["verdict_score"], x["risk_plan"]["rr_ratio_at_entry1"]), reverse=True)
    top_buys = buy_candidates[:top_k]

    # 보유 종목 매도 경보 검사
    sell_alerts = check_portfolio_sells(portfolio_path, scanned_map)

    print(f"[4/4] 스캔 완료: 분석 {len(all_results)}종목 | 매수 추천 {len(top_buys)}건 | 보유 매도 경보 {len(sell_alerts)}건")

    # 상위 매수 추천 종목에 뉴스 + Gemini AI 근거 리포트 생성
    for rec in top_buys:
        rec["recent_news_summary"] = fetch_google_news(f"{rec['name']} {rec['ticker']}")
        rec["ai_briefing"] = generate_ai_briefing(rec)

    feed = {
        "scan_time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "universe_counts": {k: len(v) for k, v in universe.items()},
        "analyzed_count": len(all_results),
        "top_buy_recommendations": top_buys,
        "portfolio_sell_alerts": sell_alerts,
    }

    with open("scan_feed.json", "w", encoding="utf-8") as f:
        json.dump(feed, f, indent=2, ensure_ascii=False)

    # 텔레그램 종합 알림 메시지 작성
    lines = [
        f"📡 [SignalGuard 자동 스캔 리포트]",
        f"대상: S&P100 · KOSPI · KOSDAQ · 업비트 (총 {len(all_results)}종목 분석)",
        "",
        f"🟢 오늘의 매수 추천 TOP {len(top_buys)}",
    ]
    if not top_buys:
        lines.append("- 현재 조건을 통과한 매수 추천 종목이 없습니다. (현금 사수 구간)")
    else:
        for idx, b in enumerate(top_buys, 1):
            lines.append(
                f"{idx}. [{b['market']}] {b['name']} ({b['ticker']}) | 점수 {b['verdict_score']}\n"
                f"   · 권장 기간: {b['auto_horizon_suggestion']}\n"
                f"   · 이유: {b['buy_reason_short']}\n"
                f"   · 진입 {b['risk_plan']['entry_1']} / 손절 {b['risk_plan']['stop_loss']} / 목표 {b['risk_plan']['target_1']} (손익비 1:{b['risk_plan']['rr_ratio_at_entry1']})"
            )

    lines.append("")
    lines.append(f"🔴 보유 종목 매도 · 익절 경보 ({len(sell_alerts)}건)")
    if not sell_alerts:
        lines.append("- 현재 보유 종목 중 매도/손절 경보가 없습니다.")
    else:
        for s in sell_alerts:
            lines.append(
                f"- [{s['market']}] {s['name']} ({s['ticker']}) | {s['action']} (수익률 {s['pnl_pct']:+.1f}%)\n"
                f"  · 매도 이유: {' / '.join(s['sell_reasons'])}"
            )

    summary_msg = "\n".join(lines)
    print("\n" + summary_msg + "\n")

    if not dry_run:
        send_telegram_message(summary_msg)
        # 상위 1~2개 종목의 상세 AI 브리핑도 별도 발송
        for b in top_buys[:2]:
            send_telegram_message(f"📊 [상세 AI 근거 리포트: {b['name']}]\n\n{b['ai_briefing']}")

    return feed


def main():
    parser = argparse.ArgumentParser(description="400+ 종목 자동 스캐너 및 매수/매도 추천 알림")
    parser.add_argument("--per-market", type=int, default=100, help="시장별 스캔 종목 수 (기본 100)")
    parser.add_argument("--top-k", type=int, default=5, help="매수 추천 상위 종목 수 (기본 5)")
    parser.add_argument("--portfolio", default="portfolio.json", help="보유 종목 파일 경로")
    parser.add_argument("--dry-run", action="store_true", help="텔레그램 발송 없이 콘솔 출력 및 JSON 저장만")
    args = parser.parse_args()

    run_full_scan(args.per_market, args.top_k, args.portfolio, args.dry_run)


if __name__ == "__main__":
    main()
