"""
analyzer.py — 주식 · 암호화폐 맞춤 분석 및 매집 탐지 엔진
실행 예시:
  python analyzer.py --symbol NVDA --type stock
  python analyzer.py --symbol BTC/USDT --type crypto
"""

import argparse
import json
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import yfinance as yf

try:
    import ccxt
except ImportError:
    ccxt = None

# 자산군별 맞춤 규칙 프로필
RULES = {
    "stock": {
        "long_ma": 100,           # 상승/하락 추세 기준선 (일봉 100일선)
        "split_drop": 0.10,       # 1차 대비 2차 분할 간격 (-10%)
        "atr_stop_mult": 1.5,     # 손절 버퍼 (1.5 ATR)
        "ma_converge_tol": 0.035, # 20일·60일 이평 수렴 허용폭 (3.5%)
        "max_weight": 15,         # 단일 종목 최대 비중 (%)
        "panic_rsi": 28,
        "pullback_rsi": 38,
    },
    "crypto": {
        "long_ma": 200,           # 상승/하락 추세 기준선 (일봉 200일선)
        "split_drop": 0.18,       # 변동성 반영 분할 간격 (-18%)
        "atr_stop_mult": 2.5,     # 꼬리 털기 방어 손절 버퍼 (2.5 ATR)
        "ma_converge_tol": 0.06,  # 이평 수렴 허용폭 (6.0%)
        "max_weight": 8,          # 단일 코인 최대 비중 (%)
        "panic_rsi": 25,
        "pullback_rsi": 35,
    },
}


def fetch_ohlcv(symbol: str, asset_type: str = "stock") -> pd.DataFrame:
    """주식(yfinance) 또는 암호화폐(ccxt Binance) 일봉 OHLCV 수집"""
    if asset_type == "stock":
        df = yf.download(symbol, period="2y", interval="1d", progress=False)
        if df.empty:
            raise ValueError(f"데이터를 불러올 수 없습니다: {symbol}")
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna().copy()
        df.index = pd.to_datetime(df.index)
        return df

    if ccxt is None:
        raise ImportError("암호화폐 데이터 수집을 위해 `pip install ccxt`를 실행하세요.")

    exchange = ccxt.binance({"enableRateLimit": True})
    bars = exchange.fetch_ohlcv(symbol, timeframe="1d", limit=500)
    df = pd.DataFrame(bars, columns=["Timestamp", "Open", "High", "Low", "Close", "Volume"])
    df["Date"] = pd.to_datetime(df["Timestamp"], unit="ms")
    df = df.set_index("Date")[["Open", "High", "Low", "Close", "Volume"]].astype(float)
    return df


def fetch_macro_indicators(asset_type: str = "stock", symbol: str = "BTC/USDT") -> dict:
    """거시경제 방어 프레임 지표 수집 (VIX, DXY, US10Y, 코인 펀딩비)"""
    macro = {
        "vix": None,
        "dxy": None,
        "us10y": None,
        "funding_rate_annual": None,
        "exit_warnings": 0,
        "status": "정상 (분할 진입 허용)",
        "cash_target_pct": 25,
    }

    tickers = {"vix": "^VIX", "dxy": "DX-Y.NYB", "us10y": "^TNX"}
    for key, tk in tickers.items():
        try:
            hist = yf.Ticker(tk).history(period="5d")
            if not hist.empty:
                macro[key] = round(float(hist["Close"].iloc[-1]), 2)
        except Exception:
            macro[key] = None

    if asset_type == "crypto" and ccxt is not None:
        try:
            futures = ccxt.binanceusdm({"enableRateLimit": True})
            funding = futures.fetch_funding_rate(symbol)
            rate_8h = float(funding.get("fundingRate", 0.0))
            macro["funding_rate_annual"] = round(rate_8h * 3 * 365 * 100, 2)
        except Exception:
            macro["funding_rate_annual"] = None

    warnings = 0
    if macro["vix"] is not None and macro["vix"] >= 22:
        warnings += 1
    if macro["dxy"] is not None and macro["dxy"] >= 106:
        warnings += 1
    if macro["us10y"] is not None and macro["us10y"] >= 4.8:
        warnings += 1
    if macro["funding_rate_annual"] is not None and macro["funding_rate_annual"] >= 30:
        warnings += 1

    macro["exit_warnings"] = warnings
    if warnings >= 2:
        macro["status"] = f"탈출 {warnings}/4 경고 · 현금 사수 (물타기 금지)"
        macro["cash_target_pct"] = 50
    elif warnings == 1:
        macro["status"] = "주의 1/4 · 보수적 분할 진입"
        macro["cash_target_pct"] = 35
    return macro


def calculate_indicators(df: pd.DataFrame, cfg: dict) -> dict:
    """기술적 지표 + 차트 매집 4가지 증거 계산"""
    close, high, low, open_, vol = df["Close"], df["High"], df["Low"], df["Open"], df["Volume"]

    ma20 = close.rolling(20).mean()
    ma60 = close.rolling(60).mean()
    long_ma = close.rolling(cfg["long_ma"]).mean()

    weekly_close = close.resample("W").last()
    w20 = weekly_close.rolling(20).mean()
    w20_slope = ((w20.iloc[-1] / w20.iloc[-4]) - 1) * 100 if len(w20.dropna()) >= 4 else 0.0

    std20 = close.rolling(20).std()
    bb_upper = ma20 + 2 * std20
    bb_lower = ma20 - 2 * std20
    bb_width = (bb_upper - bb_lower) / ma20
    pct_b = (close - bb_lower) / (bb_upper - bb_lower).replace(0, np.nan) * 100

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rsi = 100 - (100 / (1 + gain / loss.replace(0, np.nan)))

    low14 = low.rolling(14).min()
    high14 = high.rolling(14).max()
    stoch_k = (close - low14) / (high14 - low14).replace(0, np.nan) * 100

    tp = (high + low + close) / 3
    tp_ma = tp.rolling(20).mean()
    md = tp.rolling(20).apply(lambda x: np.mean(np.abs(x - np.mean(x))), raw=True)
    cci = (tp - tp_ma) / (0.015 * md.replace(0, np.nan))

    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(14).mean()

    obv = (np.sign(close.diff()).fillna(0) * vol).cumsum()

    price_60d_chg = float((close.iloc[-1] / close.iloc[-60] - 1) * 100)
    obv_base = abs(float(obv.iloc[-60])) or 1.0
    obv_60d_chg = float((obv.iloc[-1] - obv.iloc[-60]) / obv_base * 100)
    ev_obv_div = bool((-12 <= price_60d_chg <= 12) and (obv.iloc[-1] > obv.iloc[-60]))

    bb_pct_rank = float((bb_width.iloc[-120:] < bb_width.iloc[-1]).mean() * 100)
    ev_bb_squeeze = bool(bb_pct_rank <= 15)

    recent20 = df.iloc[-20:]
    up_vol = recent20.loc[recent20["Close"] > recent20["Open"], "Volume"].mean()
    dn_vol = recent20.loc[recent20["Close"] <= recent20["Open"], "Volume"].mean()
    vol_ratio = float(up_vol / dn_vol) if (dn_vol and not np.isnan(dn_vol) and dn_vol > 0) else 1.0
    ev_vol_asym = bool(vol_ratio >= 1.5)

    higher_low = bool(low.iloc[-20:].min() > low.iloc[-60:-20].min())
    ma_converged = bool(abs(ma20.iloc[-1] - ma60.iloc[-1]) / close.iloc[-1] <= cfg["ma_converge_tol"])
    ev_structure = bool(higher_low and ma_converged)

    acc_count = sum([ev_obv_div, ev_bb_squeeze, ev_vol_asym, ev_structure])

    panic_checks = [
        bool(pct_b.iloc[-1] <= 5),
        bool(stoch_k.iloc[-1] <= 15),
        bool(cci.iloc[-1] <= -130),
        bool(rsi.iloc[-1] <= cfg["panic_rsi"]),
    ]

    return {
        "current_price": round(float(close.iloc[-1]), 2),
        "long_ma_value": round(float(long_ma.iloc[-1]), 2),
        "above_long_ma": bool(close.iloc[-1] > long_ma.iloc[-1]),
        "weekly_20ma_slope": round(float(w20_slope), 2),
        "rsi_14": round(float(rsi.iloc[-1]), 1),
        "stoch_k": round(float(stoch_k.iloc[-1]), 1),
        "cci_20": round(float(cci.iloc[-1]), 1),
        "bb_pct_b": round(float(pct_b.iloc[-1]), 1),
        "bb_lower": round(float(bb_lower.iloc[-1]), 2),
        "atr_14": round(float(atr.iloc[-1]), 2),
        "swing_high_60": round(float(high.iloc[-60:].max()), 2),
        "panic_score": f"{sum(panic_checks)}/4",
        "accumulation": {
            "score": f"{acc_count}/4",
            "count": acc_count,
            "obv_divergence": ev_obv_div,
            "obv_60d_change_pct": round(obv_60d_chg, 1),
            "bb_squeeze": ev_bb_squeeze,
            "bb_width_percentile": round(bb_pct_rank, 1),
            "volume_asymmetry_ratio": round(vol_ratio, 2),
            "higher_low_and_ma_converge": ev_structure,
        },
    }


def analyze_asset(symbol: str, asset_type: str = "stock") -> dict:
    """단일 종목 종합 분석 JSON 생성"""
    cfg = RULES[asset_type]
    df = fetch_ohlcv(symbol, asset_type)
    ind = calculate_indicators(df, cfg)
    macro = fetch_macro_indicators(asset_type, symbol)

    curr = ind["current_price"]
    entry_1 = ind["bb_lower"] if ind["bb_lower"] < curr else round(curr * 0.96, 2)
    entry_2 = round(entry_1 * (1 - cfg["split_drop"]), 2)
    stop_loss = round(max(entry_2 - cfg["atr_stop_mult"] * ind["atr_14"], 0.01), 2)
    target_1 = max(ind["swing_high_60"], round(entry_1 * 1.15, 2))

    rr_e1 = round((target_1 - entry_1) / max(entry_1 - stop_loss, 0.01), 2)
    rr_now = round(max(target_1 - curr, 0) / max(curr - stop_loss, 0.01), 2)

    acc_cnt = ind["accumulation"]["count"]
    if macro["exit_warnings"] >= 2 and ind["panic_score"] != "4/4":
        horizon = "관망 · 현금 사수 (거시 경고)"
        verdict_score = 38
    elif ind["above_long_ma"] and acc_cnt >= 3:
        horizon = "1년 보유 (상승 추세 + 차트 매집 포착)"
        verdict_score = 78
    elif ind["above_long_ma"] and ind["rsi_14"] <= cfg["pullback_rsi"] and ind["bb_pct_b"] <= 20:
        horizon = "1달 보유 (상승장 눌림목 스윙)"
        verdict_score = 72
    elif (not ind["above_long_ma"]) and ind["panic_score"] == "4/4":
        horizon = "1주일 단타 (하락장 극단 패닉 반등)"
        verdict_score = 65
    else:
        horizon = "관망 (손익비 대기 구간)"
        verdict_score = 48

    max_pos = cfg["max_weight"] if macro["exit_warnings"] < 2 else round(cfg["max_weight"] * 0.5, 1)

    return {
        "ticker": symbol,
        "asset_type": asset_type,
        "as_of": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "current_price": curr,
        "verdict_score": verdict_score,
        "auto_horizon_suggestion": horizon,
        "macro_filter": macro,
        "trend_regime": {
            "above_long_ma": ind["above_long_ma"],
            "long_ma_name": f"{cfg['long_ma']}일선",
            "long_ma_value": ind["long_ma_value"],
            "weekly_20ma_slope": f"{ind['weekly_20ma_slope']:+.2f}%",
            "regime": "상승 추세" if ind["above_long_ma"] else "하락 추세",
            "rsi_14": ind["rsi_14"],
            "stoch_k": ind["stoch_k"],
            "cci_20": ind["cci_20"],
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
            "max_position_pct": max_pos,
        },
    }


def main():
    parser = argparse.ArgumentParser(description="주식/코인 맞춤 분석 엔진")
    parser.add_argument("--symbol", default="NVDA", help="종목 코드 (예: NVDA, 005930.KS, BTC/USDT)")
    parser.add_argument("--type", choices=["stock", "crypto"], default="stock", help="자산군")
    parser.add_argument("--out", default="latest_analysis.json", help="결과 JSON 저장 경로")
    args = parser.parse_args()

    result = analyze_asset(args.symbol, args.type)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"\n[저장 완료] {args.out} (웹 대시보드의 'JSON 불러오기'로 바로 열 수 있습니다.)")


if __name__ == "__main__":
    main()
