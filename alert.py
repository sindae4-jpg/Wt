import os
import time
import pandas as pd
import requests

SYMBOL = "ETHUSDT"
INTERVAL = "30m"
N1, N2 = 10, 21
WT_THRESHOLD = -55.0
BB_LEN, BB_MULT = 20, 2.0
BB_BREAK_MODE = "low"
ONLY_GOLDEN = True

TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"].strip()
CHAT_ID = os.environ["CHAT_ID"].strip()
SEND_TEST = os.environ.get("SEND_TEST", "0").strip() == "1"

def send_telegram(msg: str):
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    r = requests.post(url, data={"chat_id": CHAT_ID, "text": msg}, timeout=10)
    r.raise_for_status()

def get_indicators() -> pd.DataFrame:
    url = [https://data-api.binance.vision/api/v3/klines](https://data-api.binance.vision/api/v3/klines)"
    params = {"symbol": SYMBOL, "interval": INTERVAL, "limit": 200}
    r = requests.get(url, params=params, timeout=10)
    r.raise_for_status()
    cols = [
        "open_time", "open", "high", "low", "close", "volume",
        "close_time", "qav", "trades", "tbbav", "tbqav", "ignore"
    ]
    df = pd.DataFrame(r.json(), columns=cols)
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
            f"WT1: {curr['wt1']:.2f} / WT2: {curr['wt2']:.2f}\n"
            f"직전 BB 하단: {prev['bb_lower']:.2f} (직전 저가: {prev['low']:.2f})\n"
            f"종가: {curr['close']:.2f} | 조건 충족: {cross_ok and wt_low_ok and bb_break_ok}"
        )
        return

    if cross_ok and wt_low_ok and bb_break_ok:
        side = "상향 돌파" if golden else "하향 돌파"
        send_telegram(
            f"[{SYMBOL} {INTERVAL}] 동시 조건 충족!\n"
            f"WT Cross: {side} (WT1: {curr['wt1']:.2f} / WT2: {curr['wt2']:.2f})\n"
            f"직전 BB 하단 이탈: {bb_price:.2f} < {prev['bb_lower']:.2f}\n"
            f"마감 종가: {curr['close']:.2f}"
        )

if __name__ == "__main__":
    main()
