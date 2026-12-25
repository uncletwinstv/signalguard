"""
backtest.py — 주식 · 암호화폐 5년 과거 데이터 백테스트 검증 엔진
매집 + 추세 필터 + ATR 손절 규칙이 단순 보유(Buy & Hold) 대비
최대낙폭(MDD)과 손익비를 얼마나 개선하는지 검증합니다.

실행 예시:
  python backtest.py --symbol NVDA --type stock --years 5
  python backtest.py --symbol BTC/USDT --type crypto --years 5
"""

import argparse
import json
import numpy as np
import pandas as pd
import yfinance as yf
from analyzer import RULES

try:
    import ccxt
except ImportError:
    ccxt = None


def load_history(symbol: str, asset_type: str, years: int = 5) -> pd.DataFrame:
    if asset_type == "stock":
        df = yf.download(symbol, period=f"{years}y", interval="1d", progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return df[["Open", "High", "Low", "Close", "Volume"]].dropna().copy()

    if ccxt is None:
        raise ImportError("`pip install ccxt`를 먼저 설치하세요.")
    exchange = ccxt.binance({"enableRateLimit": True})
    since = exchange.milliseconds() - years * 365 * 24 * 60 * 60 * 1000
    all_bars = []
    while True:
        bars = exchange.fetch_ohlcv(symbol, timeframe="1d", since=since, limit=1000)
        if not bars:
            break
        all_bars.extend(bars)
        if len(bars) < 1000:
            break
        since = bars[-1][0] + 86400000
    df = pd.DataFrame(all_bars, columns=["Timestamp", "Open", "High", "Low", "Close", "Volume"])
    df["Date"] = pd.to_datetime(df["Timestamp"], unit="ms")
    return df.drop_duplicates("Date").set_index("Date")[["Open", "High", "Low", "Close", "Volume"]].astype(float)


def run_backtest(
    symbol: str,
    asset_type: str = "stock",
    years: int = 5,
    initial_capital: float = 10000.0,
    fee_rate: float = 0.001,
) -> dict:
    cfg = RULES[asset_type]
    df = load_history(symbol, asset_type, years)

    close, high, low, vol = df["Close"], df["High"], df["Low"], df["Volume"]
    df["ma20"] = close.rolling(20).mean()
    df["ma60"] = close.rolling(60).mean()
    df["long_ma"] = close.rolling(cfg["long_ma"]).mean()

    std20 = close.rolling(20).std()
    df["bb_lower"] = df["ma20"] - 2 * std20
    df["bb_width"] = (4 * std20) / df["ma20"]

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi"] = 100 - (100 / (1 + gain / loss.replace(0, np.nan)))

    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs(),
    ], axis=1).max(axis=1)
    df["atr"] = tr.rolling(14).mean()
    df["obv"] = (np.sign(close.diff()).fillna(0) * vol).cumsum()

    df = df.dropna().copy()

    cash = initial_capital
    shares = 0.0
    entry_price = 0.0
    stop_price = 0.0
    highest_since_entry = 0.0
    trades = []
    equity_curve = []

    for i in range(60, len(df)):
        row = df.iloc[i]
        date_str = str(df.index[i].date())
        price = float(row["Close"])

        # 보유 중 청산 체크 (ATR 손절 또는 고점 대비 트레일링 스탑)
        if shares > 0:
            highest_since_entry = max(highest_since_entry, float(row["High"]))
            trailing_stop = highest_since_entry - (cfg["atr_stop_mult"] * 1.6 * float(row["atr"]))
            active_stop = max(stop_price, trailing_stop)

            if price <= active_stop:
                proceeds = shares * price * (1 - fee_rate)
                pnl_pct = (price / entry_price - 1) * 100
                trades.append({
                    "exit_date": date_str,
                    "entry_price": round(entry_price, 2),
                    "exit_price": round(price, 2),
                    "pnl_pct": round(pnl_pct, 2),
                    "reason": "트레일링 익절" if pnl_pct > 0 else "ATR 손절",
                })
                cash = proceeds
                shares = 0.0

        # 미보유 시 진입 체크 (상승 추세 + 눌림목 또는 매집 조건)
        else:
            above_trend = price > float(row["long_ma"])
            obv_up = float(row["obv"]) > float(df["obv"].iloc[i - 30])
            pullback_entry = above_trend and float(row["rsi"]) <= cfg["pullback_rsi"]
            acc_entry = above_trend and obv_up and (float(row["bb_width"]) <= float(df["bb_width"].iloc[i - 60:i].quantile(0.25)))

            if pullback_entry or acc_entry:
                entry_price = price
                stop_price = price - cfg["atr_stop_mult"] * float(row["atr"])
                highest_since_entry = price
                shares = (cash * (1 - fee_rate)) / price
                cash = 0.0

        total_equity = cash + shares * price
        equity_curve.append({"date": date_str, "equity": round(total_equity, 2)})

    # 최종 청산 평가
    final_equity = equity_curve[-1]["equity"] if equity_curve else initial_capital
    eq_series = pd.Series([p["equity"] for p in equity_curve])
    running_max = eq_series.cummax()
    mdd_pct = float(((eq_series / running_max) - 1).min() * 100)

    bnh_return_pct = float((df["Close"].iloc[-1] / df["Close"].iloc[60] - 1) * 100)
    bnh_series = df["Close"].iloc[60:]
    bnh_mdd_pct = float(((bnh_series / bnh_series.cummax()) - 1).min() * 100)

    strat_return_pct = (final_equity / initial_capital - 1) * 100
    wins = [t for t in trades if t["pnl_pct"] > 0]
    win_rate = round(len(wins) / len(trades) * 100, 1) if trades else 0.0

    return {
        "symbol": symbol,
        "asset_type": asset_type,
        "period_years": years,
        "strategy_return_pct": round(strat_return_pct, 2),
        "buy_and_hold_return_pct": round(bnh_return_pct, 2),
        "strategy_mdd_pct": round(mdd_pct, 2),
        "buy_and_hold_mdd_pct": round(bnh_mdd_pct, 2),
        "total_trades": len(trades),
        "win_rate_pct": win_rate,
        "recent_trades": trades[-10:],
    }


def main():
    parser = argparse.ArgumentParser(description="5년 과거 데이터 백테스트 검증")
    parser.add_argument("--symbol", default="NVDA", help="종목 코드")
    parser.add_argument("--type", choices=["stock", "crypto"], default="stock")
    parser.add_argument("--years", type=int, default=5)
    parser.add_argument("--out", default="backtest_result.json")
    args = parser.parse_args()

    res = run_backtest(args.symbol, args.type, args.years)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
