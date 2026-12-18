import os
import time
import pandas as pd
import requests

SYMBOL = "ETHUSDT"
N1, N2 = 10, 21
RSI_LEN = 12
RSI_LONG = 25.0
RSI_SHORT = 75.0

WT_RULES = [
    {"label": "30분", "interval": "30m", "short": 50.0, "long": -50.0},
    {"label": "5분", "interval": "5m", "short": 55.0, "long": -55.0},
]

TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"].strip()
CHAT_ID = os.environ["CHAT_ID"].strip()
SEND_TEST = os.environ.get("SEND_TEST", "0").strip() == "1"

def send_telegram(msg: str):
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    r = requests.post(url, data={"chat_id": CHAT_ID, "text": msg}, timeout=10)
    r.raise_for_status()

def get_indicators(interval: str) -> tuple[pd.DataFrame, int]:
    url = "https://data-api.binance.vision/api/v3/klines"
    params = {"symbol": SYMBOL, "interval": interval, "limit": 200}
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
    return closed, now_ms

def main():
    test_lines = []

    for rule in WT_RULES:
        df, now_ms = get_indicators(rule["interval"])
        prev, curr = df.iloc[-2], df.iloc[-1]
        label = rule["label"]

        golden = prev["wt1"] <= prev["wt2"] and curr["wt1"] > curr["wt2"]
        dead = prev["wt1"] >= prev["wt2"] and curr["wt1"] < curr["wt2"]
        long_sig = dead and curr["wt2"] <= rule["long"]
        short_sig = golden and curr["wt2"] >= rule["short"]

        if SEND_TEST:
            test_lines.append(
                f"[{label}] WT1: {curr['wt1']:.2f} / WT2: {curr['wt2']:.2f} | "
                f"RSI({RSI_LEN}): {curr['rsi']:.2f} | 종가: {curr['close']:.2f}\n"
                f"롱: {long_sig} | 숏: {short_sig}"
            )
            continue

        if now_ms - int(curr["close_time"]) > 6 * 60 * 1000:
            continue

        if long_sig:
            send_telegram(
                f"[{label} 롱] {SYMBOL}\n"
                f"WT 빨콩 (WT1: {curr['wt1']:.2f} / WT2: {curr['wt2']:.2f})\n"
                f"RSI({RSI_LEN}): {curr['rsi']:.2f} | 종가: {curr['close']:.2f}"
            )
        elif short_sig:
            send_telegram(
                f"[{label} 숏] {SYMBOL}\n"
                f"WT 초록콩 (WT1: {curr['wt1']:.2f} / WT2: {curr['wt2']:.2f})\n"
                f"RSI({RSI_LEN}): {curr['rsi']:.2f} | 종가: {curr['close']:.2f}"
            )

    # 1시간봉 RSI(12) 알림
    df_1h, now_ms = get_indicators("1h")
    curr_1h = df_1h.iloc[-1]
    rsi_long_sig = curr_1h["rsi"] <= RSI_LONG
    rsi_short_sig = curr_1h["rsi"] >= RSI_SHORT

    if SEND_TEST:
        test_lines.append(
            f"[1시간 RSI({RSI_LEN})] {curr_1h['rsi']:.2f} | 종가: {curr_1h['close']:.2f}\n"
            f"롱: {rsi_long_sig} | 숏: {rsi_short_sig}"
        )
        send_telegram(f"[테스트] {SYMBOL}\n\n" + "\n\n".join(test_lines))
        return

    if now_ms - int(curr_1h["close_time"]) <= 6 * 60 * 1000:
        if rsi_long_sig:
            send_telegram(
                f"[1시간 RSI 롱] {SYMBOL}\n"
                f"RSI({RSI_LEN}): {curr_1h['rsi']:.2f} (기준 {RSI_LONG:.0f} 이하)\n"
                f"종가: {curr_1h['close']:.2f}"
            )
        elif rsi_short_sig:
            send_telegram(
                f"[1시간 RSI 숏] {SYMBOL}\n"
                f"RSI({RSI_LEN}): {curr_1h['rsi']:.2f} (기준 {RSI_SHORT:.0f} 이상)\n"
                f"종가: {curr_1h['close']:.2f}"
            )

if __name__ == "__main__":
    main()
