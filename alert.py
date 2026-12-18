import os
import time
import pandas as pd
import requests

# ===== 설정값 =====
SYMBOL = "ETHUSDT"          # 바이낸스 선물 심볼
INTERVAL = "30m"            # 타임프레임
N1, N2 = 10, 21             # WT_CROSS_LB 기본값
WT_THRESHOLD = -55.0        # 크로스 값 기준 (-55 미만)
BB_LEN, BB_MULT = 20, 2.0   # 볼린저 밴드 기본값 (20, 2)
BB_BREAK_MODE = "low"       # "low": 저가 이탈 / "close": 종가 이탈
ONLY_GOLDEN = True          # True: 상향 돌파(초록 점)만

TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]
SEND_TEST = os.environ.get("SEND_TEST", "0") == "1"

def send_telegram(msg: str):
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    requests.post(url, data={"chat_id": CHAT_ID, "text": msg}, timeout=10).raise_for_status()

def get_indicators() -> pd.DataFrame:
    url = "https://fapi.binance.com/fapi/v1/klines"
    params = {"symbol": SYMBOL, "interval": INTERVAL, "limit": 200}
    raw = requests.get(url, params=params, timeout=10).json()
    cols = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "qav", "trades", "tbbav", "tbqav", "ignore"
    ]
    df = pd.DataFrame(raw, columns=cols)
    for c in ["high", "low", "close"]:
        df[c] = df[c].astype(float)
    df["close_time"] = df["close_time"].astype(int)

    now_ms = int(time.time() * 1000)
    closed = df[df["close_time"] < now_ms].copy().reset_index(drop=True)

    ap = (closed["high"] + closed["low"] + closed["close"]) / 3.0
    esa = ap.ewm(span=N1, adjust=False).mean()
    d = (ap - esa).abs().ewm(span=N1, adjust=False).mean()
    ci = (ap - esa) / (0.015 * d)
    closed["wt1"] = ci.ewm(span=N2, adjust=False).mean()
    closed["wt2"] = closed["wt1"].rolling(4).mean()

    bb_mid = closed["close"].rolling(BB_LEN).mean()
    bb_std = closed["close"].rolling(BB_LEN).std(ddof=0)
    closed["bb_lower"] = bb_mid - BB_MULT * bb_std
    return closed

def main():
    df = get_indicators()
    prev, curr = df.iloc[-2], df.iloc[-1]

    golden = prev["wt1"] <= prev["wt2"] and curr["wt1"] > curr["wt2"]
    dead = prev["wt1"] >= prev["wt2"] and curr["wt1"] < curr["wt2"]
    cross_ok = golden if ONLY_GOLDEN else (golden or dead)
    wt_low_ok = curr["wt2"] < WT_THRESHOLD

    bb_price = prev["low"] if BB_BREAK_MODE == "low" else prev["close"]
    bb_break_ok = bb_price < prev["bb_lower"]

    if SEND_TEST:
        send_telegram(
            f"[테스트] {SYMBOL} {INTERVAL} 현재 수치\n"
            f"WT1: {curr['wt1']:.2f
