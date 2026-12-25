"""
scheduler.py — 하루 2회(오전 08:30 / 오후 21:30 KST) 자동 스캔 및 알림 실행기
- 오전 08:30: 미국 증시 마감 직후 & 한국 증시 개장 전 추천·매도 경보 발송
- 오후 21:30: 미국 증시 개장 전 & 업비트 24시간 시황 점검 발송

실행:
  python scheduler.py
"""

import time
import schedule
from scanner import run_full_scan


def job_morning():
    print("[스케줄 실행] 오전 08:30 정기 스캔 시작 (미장 마감 + 국장 개장 전 + 업비트)")
    run_full_scan(per_market=100, top_k=5, portfolio_path="portfolio.json", dry_run=False)


def job_evening():
    print("[스케줄 실행] 오후 21:30 정기 스캔 시작 (미장 개장 전 + 업비트 야간 점검)")
    run_full_scan(per_market=100, top_k=5, portfolio_path="portfolio.json", dry_run=False)


def main():
    schedule.every().day.at("08:30").do(job_morning)
    schedule.every().day.at("21:30").do(job_evening)
    print("SignalGuard 하루 2회 자동 알림 스케줄러가 시작되었습니다. (08:30 / 21:30)")
    while True:
        schedule.run_pending()
        time.sleep(30)


if __name__ == "__main__":
    main()
