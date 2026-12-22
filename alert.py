import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

SYMBOL = "ETHUSDT"
N1, N2 = 10, 21
RSI_LEN = 12
RSI_LONG = 25.0
RSI_SHORT = 75.0

WT_RULES = [
    {"key": "wt_30m", "label": "30분", "interval": "30m", "short": 45.0, "long": -45.0},
    {"key": "wt_5m", "label": "5분", "interval": "5m", "short": 45.0, "long": -45.0},
]
RSI_1H_KEY = "rsi_1h"

STATE_FILE = Path("state.json")
MAX_LOOKBACK = 48
DELAY_LABEL_MIN = 6  # 6분 이상 지연 시 메시지에 (지연 X분) 표기
KST = timezone(timedelta(hours=9))

TELEGRAM_TOKEN = os.environ["TELEGRAM_TOKEN"].strip()
CHAT_ID = os.environ["CHAT_ID"].strip()
SEND_TEST = os.environ.get("SEND_TEST", "0").strip() == "1"


def load_state() -> dict:
    if not STATE_FILE.exists():
        return {}
    try:
        data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def save_state(state: dict) -> None:
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(STATE_FILE)


def fmt_kst(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000.0, tz=KST).strftime("%H:%M:%S")


def delay_tag(now_ms: int, close_time_ms: int) -> str:
    delay_min = max(0, (now_ms - close_time_ms) // 60_000)
    return f" (지연 {delay_min}분)" if delay_min >= DELAY_LABEL_MIN else ""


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


def iter_pending_indices(df: pd.DataFrame, last_close_time: int | None) -> tuple[list[int], int | None]:
    if len(df) < 2:
        return [], None

    if last_close_time is None:
        return [], int(df.iloc[-1]["close_time"])

    pending = [i for i in range(1, len(df)) if int(df.iloc[i]["close_time"]) > last_close_time]
    if len(pending) > MAX_LOOKBACK:
        pending = pending[-MAX_LOOKBACK:]
    return pending, None


def main():
    test_lines = []
    state = load_state()

    for rule in WT_RULES:
        df, now_ms = get_indicators(rule["interval"])
        if len(df) < 2:
            continue

        label = rule["label"]
        key = rule["key"]

        if SEND_TEST:
            prev, curr = df.iloc[-2], df.iloc[-1]
            golden = prev["wt1"] <= prev["wt2"] and curr["wt1"] > curr["wt2"]
            dead = prev["wt1"] >= prev["wt2"] and curr["wt1"] < curr["wt2"]
            long_sig = dead and curr["wt2"] <= rule["long"]
            short_sig = golden and curr["wt2"] >= rule["short"]
            test_lines.append(
                f"[{label}] WT1: {curr['wt1']:.2f} / WT2: {curr['wt2']:.2f} | "
                f"RSI({RSI_LEN}): {curr['rsi']:.2f} | 종가: {curr['close']:.2f}\n"
                f"롱: {long_sig} | 숏: {short_sig}"
            )
            continue

        last_ct = state.get(key)
        last_ct = int(last_ct) if last_ct is not None else None
        pending, init_ct = iter_pending_indices(df, last_ct)

        if init_ct is not None:
            state[key] = init_ct
            save_state(state)
            continue

        for i in pending:
            prev, curr = df.iloc[i - 1], df.iloc[i]
            ct = int(curr["close_time"])
            golden = prev["wt1"] <= prev["wt2"] and curr["wt1"] > curr["wt2"]
            dead = prev["wt1"] >= prev["wt2"] and curr["wt1"] < curr["wt2"]
            long_sig = dead and curr["wt2"] <= rule["long"]
            short_sig = golden and curr["wt2"] >= rule["short"]

            tag = delay_tag(now_ms, ct)
            candle_time = fmt_kst(ct)

            if long_sig:
                send_telegram(
                    f"[{label} 롱] {SYMBOL}{tag}\n"
                    f"WT 빨콩 (WT1: {curr['wt1']:.2f} / WT2: {curr['wt2']:.2f})\n"
                    f"RSI({RSI_LEN}): {curr['rsi']:.2f} | 종가: {curr['close']:.2f}\n"
                    f"마감: {candle_time} KST"
                )
            elif short_sig:
                send_telegram(
                    f"[{label} 숏] {SYMBOL}{tag}\n"
                    f"WT 초록콩 (WT1: {curr['wt1']:.2f} / WT2: {curr['wt2']:.2f})\n"
                    f"RSI({RSI_LEN}): {curr['rsi']:.2f} | 종가: {curr['close']:.2f}\n"
                    f"마감: {candle_time} KST"
                )

            state[key] = ct
            save_state(state)

    df_1h, now_ms = get_indicators("1h")
    if len(df_1h) >= 2:
        if SEND_TEST:
            curr_1h = df_1h.iloc[-1]
            rsi_long_sig = curr_1h["rsi"] <= RSI_LONG
            rsi_short_sig = curr_1h["rsi"] >= RSI_SHORT
            test_lines.append(
                f"[1시간 RSI({RSI_LEN})] {curr_1h['rsi']:.2f} | 종가: {curr_1h['close']:.2f}\n"
                f"롱: {rsi_long_sig} | 숏: {rsi_short_sig}"
            )
            send_telegram(f"[테스트] {SYMBOL}\n\n" + "\n\n".join(test_lines))
            return

        last_ct_1h = state.get(RSI_1H_KEY)
        last_ct_1h = int(last_ct_1h) if last_ct_1h is not None else None
        pending_1h, init_ct_1h = iter_pending_indices(df_1h, last_ct_1h)

        if init_ct_1h is not None:
            state[RSI_1H_KEY] = init_ct_1h
            save_state(state)
        else:
            for i in pending_1h:
                curr_1h = df_1h.iloc[i]
                ct = int(curr_1h["close_time"])
                rsi_long_sig = curr_1h["rsi"] <= RSI_LONG
                rsi_short_sig = curr_1h["rsi"] >= RSI_SHORT

                tag = delay_tag(now_ms, ct)
                candle_time = fmt_kst(ct)

                if rsi_long_sig:
                    send_telegram(
                        f"[1시간 RSI 롱] {SYMBOL}{tag}\n"
                        f"RSI({RSI_LEN}): {curr_1h['rsi']:.2f} (기준 {RSI_LONG:.0f} 이하)\n"
                        f"종가: {curr_1h['close']:.2f}\n"
                        f"마감: {candle_time} KST"
                    )
                elif rsi_short_sig:
                    send_telegram(
                        f"[1시간 RSI 숏] {SYMBOL}{tag}\n"
                        f"RSI({RSI_LEN}): {curr_1h['rsi']:.2f} (기준 {RSI_SHORT:.0f} 이상)\n"
                        f"종가: {curr_1h['close']:.2f}\n"
                        f"마감: {candle_time} KST"
                    )

                state[RSI_1H_KEY] = ct
                save_state(state)


if __name__ == "__main__":
    main()
