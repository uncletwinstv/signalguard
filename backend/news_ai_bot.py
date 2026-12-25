"""
news_ai_bot.py — 구글 뉴스 RSS 수집 + Gemini AI 근거 리포트 생성 + 텔레그램 알림 봇
필요 환경변수 (.env 또는 OS 환경변수):
  GEMINI_API_KEY=...
  TELEGRAM_BOT_TOKEN=...
  TELEGRAM_CHAT_ID=...

실행 예시:
  python news_ai_bot.py --symbol NVDA --type stock --query "NVIDIA AI semiconductor" --dry-run
  python news_ai_bot.py --symbol BTC/USDT --type crypto --query "Bitcoin ETF liquidity"
"""

import argparse
import json
import os
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import requests
from analyzer import analyze_asset

try:
    from google import genai
except ImportError:
    genai = None

SYSTEM_PROMPT = """당신은 팩트 기반 투자 리서치 애널리스트입니다.
반드시 입력된 JSON 데이터와 뉴스 헤드라인에 존재하는 수치만 근거로 사용하세요. 없는 주가나 지표를 지어내지 마세요.

아래 5개 항목으로 간결하고 명확한 한국어 투자 브리핑을 작성하세요.
1. [최종 판단 및 권장 보유 기간]: (관망 / 1주일 단타 / 1달 보유 / 1년 보유 / 장기 투자) 중 하나를 명시하고, 현재가 대비 손익비를 1줄 요약.
2. [거시경제 및 사회 트렌드 근거]: macro_filter와 뉴스 헤드라인을 연결해 현재 환경이 유리한지 불리한지 설명.
3. [차트 및 매집의 증거]: accumulation_evidence의 실제 수치(OBV 변화율, 볼린저 스퀴즈 백분위, 양봉/음봉 거래량 비율)를 인용해 매집 여부를 증명.
4. [실행 계획]: 1차·2차 진입가, 손절가, 목표가, 권장 최대 비중을 정리.
5. [이 시나리오가 틀리는 경우 (반대 논리)]: 매수 논리가 깨지는 리스크 2가지와 손절선 이탈 시 행동 원칙을 반드시 명시."""


def fetch_google_news(query: str, limit: int = 6) -> list[str]:
    """구글 뉴스 RSS로 최근 주요 헤드라인 수집 (API 키 불필요)"""
    encoded = urllib.parse.quote(query)
    url = f"https://news.google.com/rss/search?q={encoded}&hl=ko&gl=KR&ceid=KR:ko"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    headlines = []
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            root = ET.fromstring(resp.read())
            for item in root.findall(".//item")[:limit]:
                title = item.findtext("title", "").strip()
                pub_date = item.findtext("pubDate", "").strip()
                if title:
                    headlines.append(f"{title} ({pub_date[:16]})")
    except Exception as e:
        headlines.append(f"[뉴스 수집 경고] {e}")
    return headlines


def generate_ai_briefing(payload: dict) -> str:
    """Gemini API로 팩트 기반 설명 리포트 생성"""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or genai is None:
        return (
            f"[오프라인 요약 모드 — GEMINI_API_KEY 미설정]\n"
            f"종목: {payload['ticker']} ({payload['asset_type']})\n"
            f"현재가: {payload['current_price']} | 추천: {payload['auto_horizon_suggestion']}\n"
            f"거시 상태: {payload['macro_filter']['status']}\n"
            f"매집 점수: {payload['accumulation_evidence']['score']} "
            f"(OBV {payload['accumulation_evidence']['obv_60d_change_pct']}%, "
            f"거래량비 {payload['accumulation_evidence']['volume_asymmetry_ratio']}x)\n"
            f"1차 진입: {payload['risk_plan']['entry_1']} | "
            f"손절: {payload['risk_plan']['stop_loss']} | "
            f"목표: {payload['risk_plan']['target_1']} "
            f"(손익비 1:{payload['risk_plan']['rr_ratio_at_entry1']})"
        )

    client = genai.Client(api_key=api_key)
    user_content = (
        "아래 정량 분석 JSON과 최근 뉴스 헤드라인을 종합해 투자 브리핑을 작성해 주세요.\n\n"
        + json.dumps(payload, indent=2, ensure_ascii=False)
    )
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=user_content,
        config={"system_instruction": SYSTEM_PROMPT, "temperature": 0.3},
    )
    return response.text


def send_telegram_message(text: str) -> bool:
    """텔레그램 봇 API로 메시지 전송"""
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        print("[알림 생략] TELEGRAM_BOT_TOKEN 또는 TELEGRAM_CHAT_ID 환경변수가 없습니다.")
        return False

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    resp = requests.post(
        url,
        json={"chat_id": chat_id, "text": text[:4000]},
        timeout=15,
    )
    if resp.ok:
        print("[텔레그램 전송 성공]")
        return True
    print(f"[텔레그램 전송 실패] {resp.status_code}: {resp.text}")
    return False


def main():
    parser = argparse.ArgumentParser(description="뉴스 + Gemini AI 리포트 + 텔레그램 알림 봇")
    parser.add_argument("--symbol", default="NVDA", help="종목 코드 (예: NVDA, BTC/USDT)")
    parser.add_argument("--type", choices=["stock", "crypto"], default="stock", help="자산군")
    parser.add_argument("--query", default=None, help="뉴스 검색어 (미입력 시 종목명 사용)")
    parser.add_argument("--dry-run", action="store_true", help="텔레그램 전송 없이 콘솔에만 출력")
    args = parser.parse_args()

    analysis = analyze_asset(args.symbol, args.type)
    search_q = args.query or args.symbol.replace("/USDT", "")
    analysis["recent_news_summary"] = fetch_google_news(search_q)

    briefing = generate_ai_briefing(analysis)
    print("\n" + "=" * 60)
    print(briefing)
    print("=" * 60 + "\n")

    if not args.dry_run:
        send_telegram_message(briefing)


if __name__ == "__main__":
    main()
