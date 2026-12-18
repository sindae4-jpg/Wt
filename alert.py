import os
import time
import pandas as pd
import requests

SYMBOL = "ETHUSDT"
INTERVAL = "30m"
N1, N2 = 10, 21
SHORT_LEVEL = 50.0
LONG_LEVEL = -50.0
RSI_LEN = 14

TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"].strip()
CHAT_ID = os.environ["CHAT_ID"].strip()
SEND_TEST = os.environ.get("SEND_TEST", "0").strip() == "1"

def send_telegram(msg: str):
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    r = requests.post(url, data={"chat_id": CHAT_ID, "text": msg}, timeout=10)
    r.raise_for_status()

def get_indicators() -> pd.DataFrame:
    url = "https://data-api.binance.vision/api/v3/klines"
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

    delta = closed["close"].diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    avg_gain = gain.ewm(alpha=1 / RSI_LEN, min_periods=RSI_LEN, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / RSI_LEN, min_periods=RSI_LEN, adjust=False).mean()
    closed["rsi"] = 100 - (100 / (1 + avg_gain / avg_loss))
    return closed

def main():
    df = get_indicators()
    prev, curr = df.iloc[-2], df.iloc[-1]

    golden = prev["wt1"] <= prev["wt2"] and curr["wt1"] > curr["wt2"]
    dead = prev["wt1"] >= prev["wt2"] and curr["wt1"] < curr["wt2"]

    long_signal = golden and curr["wt2"] <= LONG_LEVEL
    short_signal = dead and curr["wt2"] >= SHORT_LEVEL

    if SEND_TEST:
        send_telegram(
            f"[테스트] {SYMBOL} {INTERVAL}\n"
            f"WT1: {curr['wt1']:.2f} / WT2: {curr['wt2']:.2f}\n"
            f"RSI({RSI_LEN}): {curr['rsi']:.2f}\n"
            f"종가: {curr['close']:.2f}\n"
            f"롱: {long_signal} | 숏: {short_signal}"
        )
        return

    if long_signal:
        send_telegram(
            f"[롱 신호] {SYMBOL} {INTERVAL}\n"
            f"WT 상향 돌파 (WT1: {curr['wt1']:.2f} / WT2: {curr['wt2']:.2f})\n"
            f"RSI({RSI_LEN}): {curr['rsi']:.2f}\n"
            f"마감 종가: {curr['close']:.2f}"
        )
    elif short_signal:
        send_telegram(
            f"[숏 신호] {SYMBOL} {INTERVAL}\n"
            f"WT 하향 돌파 (WT1: {curr['wt1']:.2f} / WT2: {curr['wt2']:.2f})\n"
            f"RSI({RSI_LEN}): {curr['rsi']:.2f}\n"
            f"마감 종가: {curr['close']:.2f}"
        )

if __name__ == "__main__":
    main()
