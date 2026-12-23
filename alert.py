import json
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

SYMBOLS = [
    {"symbol": "ETHUSDT", "price_dp": 2, "okx_inst": "ETH-USDT-SWAP"},
    {"symbol": "NVDAUSDT", "price_dp": 2, "okx_inst": "NVDA-USDT-SWAP"},
    {"symbol": "SKHYUSDT", "price_dp": 2, "okx_inst": "SKHY-USDT-SWAP"},
    {"symbol": "SANDUSDT", "price_dp": 5, "okx_inst": "SAND-USDT-SWAP"},
]

N1, N2 = 10, 21
RSI_LEN = 12
RSI_LONG = 25.0
RSI_SHORT = 75.0

WT_RULES = [
    {"key": "wt_30m", "label": "30분", "interval": "30m", "short": 45.0, "long": -45.0},
    {"key": "wt_5m", "label": "5분", "interval": "5m", "short": 45.0, "long": -45.0},
]
RSI_1H_KEY = "rsi_1h"
LEGACY_KEYS = ("wt_30m", "wt_5m", "rsi_1h")

INTERVAL_MS = {
    "5m": 5 * 60 * 1000,
    "30m": 30 * 60 * 1000,
    "1h": 60 * 60 * 1000,
}
OKX_BAR_MAP = {
    "5m": "5m",
    "30m": "30m",
    "1h": "1H",
}

BINANCE_FUTURES_ENDPOINTS = [
    "https://www.binance.com/fapi/v1/klines",
    "https://fapi.binance.com/fapi/v1/klines",
]
OKX_CANDLES_URL = "https://www.okx.com/api/v5/market/candles"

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
        if not isinstance(data, dict):
            return {}
    except (json.JSONDecodeError, OSError):
        return {}

    # 기존 단일 종목(ETHUSDT) 평면 state.json 자동 마이그레이션
    if any(k in data and isinstance(data[k], (int, float)) for k in LEGACY_KEYS):
        eth_state = data.get("ETHUSDT")
        if not isinstance(eth_state, dict):
            eth_state = {}
        for k in LEGACY_KEYS:
            if k in data and isinstance(data[k], (int, float)):
                eth_state.setdefault(k, int(data[k]))
                del data[k]
        data["ETHUSDT"] = eth_state

    return data


def save_state(state: dict) -> None:
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(STATE_FILE)


def get_sym_state(state: dict, symbol: str) -> dict:
    sym_state = state.get(symbol)
    if not isinstance(sym_state, dict):
        sym_state = {}
        state[symbol] = sym_state
    return sym_state


def fmt_kst(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000.0, tz=KST).strftime("%H:%M:%S")


def delay_tag(now_ms: int, close_time_ms: int) -> str:
    delay_min = max(0, (now_ms - close_time_ms) // 60_000)
    return f" (지연 {delay_min}분)" if delay_min >= DELAY_LABEL_MIN else ""


def send_telegram(msg: str):
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    r = requests.post(url, data={"chat_id": CHAT_ID, "text": msg}, timeout=10)
    r.raise_for_status()


def fetch_klines(sym_cfg: dict, interval: str, limit: int = 200) -> tuple[pd.DataFrame, int, str]:
    """
    1~2순위: Binance USDⓈ-M Futures (www.binance.com -> fapi.binance.com)
    3순위:   OKX USDT-SWAP (HTTP 451 등 지역 차단 시 자동 폴백)
    """
    symbol = sym_cfg["symbol"]
    errors = []

    for url in BINANCE_FUTURES_ENDPOINTS:
        try:
            r = requests.get(
                url,
                params={"symbol": symbol, "interval": interval, "limit": limit},
                timeout=10,
            )
            r.raise_for_status()
            rows = r.json()
            if not isinstance(rows, list) or not rows:
                raise ValueError("empty response")
            cols = [
                "open_time", "open", "high", "low", "close", "volume",
                "close_time", "qav", "trades", "tbbav", "tbqav", "ignore"
            ]
            df = pd.DataFrame(rows, columns=cols)
            for c in ["high", "low", "close"]:
                df[c] = df[c].astype(float)
            df["close_time"] = df["close_time"].astype(int)
            now_ms = int(time.time() * 1000)
            closed = df[df["close_time"] < now_ms].copy().reset_index(drop=True)
            return closed, now_ms, "Binance-F"
        except Exception as e:
            errors.append(f"{url}: {e}")

    # 폴백: OKX Swap
    okx_inst = sym_cfg["okx_inst"]
    bar = OKX_BAR_MAP[interval]
    step_ms = INTERVAL_MS[interval]
    try:
        r = requests.get(
            OKX_CANDLES_URL,
            params={"instId": okx_inst, "bar": bar, "limit": min(limit, 300)},
            timeout=10,
        )
        r.raise_for_status()
        payload = r.json()
        if payload.get("code") != "0" or not payload.get("data"):
            raise ValueError(f"OKX code={payload.get('code')}")
        # OKX 응답은 최신순이므로 오래된 순으로 정렬
        rows = list(reversed(payload["data"]))
        parsed = []
        for row in rows:
            open_ms = int(row[0])
            close_ms = open_ms + step_ms - 1
            confirm = str(row[8]) if len(row) > 8 else "1"
            if confirm != "1":
                continue
            parsed.append({
                "high": float(row[2]),
                "low": float(row[3]),
                "close": float(row[4]),
                "close_time": close_ms,
            })
        now_ms = int(time.time() * 1000)
        df = pd.DataFrame(parsed)
        closed = df[df["close_time"] < now_ms].copy().reset_index(drop=True)
        return closed, now_ms, "OKX-Swap"
    except Exception as e:
        errors.append(f"OKX({okx_inst}): {e}")

    raise RuntimeError(f"[{symbol} {interval}] 모든 API 조회 실패 | " + " ; ".join(errors))


def get_indicators(sym_cfg: dict, interval: str) -> tuple[pd.DataFrame, int, str]:
    closed, now_ms, source = fetch_klines(sym_cfg, interval, limit=200)
    if len(closed) < 2:
        return closed, now_ms, source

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
    return closed, now_ms, source


def iter_pending_indices(df: pd.DataFrame, last_close_time: int | None) -> tuple[list[int], int | None]:
    if len(df) < 2:
        return [], None

    if last_close_time is None:
        # 첫 실행(신규 종목 포함): 과거 폭탄 알림 방지를 위해 최신 마감 봉 1개만 기준점으로 저장
        return [], int(df.iloc[-1]["close_time"])

    pending = [i for i in range(1, len(df)) if int(df.iloc[i]["close_time"]) > last_close_time]
    if len(pending) > MAX_LOOKBACK:
        pending = pending[-MAX_LOOKBACK:]
    return pending, None


def process_symbol(sym_cfg: dict, state: dict, test_blocks: list[str]) -> None:
    symbol = sym_cfg["symbol"]
    dp = sym_cfg["price_dp"]
    sym_state = get_sym_state(state, symbol)
    sym_test_lines = []

    for rule in WT_RULES:
        df, now_ms, source = get_indicators(sym_cfg, rule["interval"])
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
            sym_test_lines.append(
                f"[{label}|{source}] WT1: {curr['wt1']:.2f} / WT2: {curr['wt2']:.2f} | "
                f"RSI({RSI_LEN}): {curr['rsi']:.2f} | 종가: {curr['close']:.{dp}f} | "
                f"롱: {long_sig} / 숏: {short_sig}"
            )
            continue

        last_ct = sym_state.get(key)
        last_ct = int(last_ct) if last_ct is not None else None
        pending, init_ct = iter_pending_indices(df, last_ct)

        if init_ct is not None:
            sym_state[key] = init_ct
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
                    f"[{label} 롱] {symbol}{tag}\n"
                    f"WT 빨콩 (WT1: {curr['wt1']:.2f} / WT2: {curr['wt2']:.2f})\n"
                    f"RSI({RSI_LEN}): {curr['rsi']:.2f} | 종가: {curr['close']:.{dp}f}\n"
                    f"마감: {candle_time} KST ({source})"
                )
            elif short_sig:
                send_telegram(
                    f"[{label} 숏] {symbol}{tag}\n"
                    f"WT 초록콩 (WT1: {curr['wt1']:.2f} / WT2: {curr['wt2']:.2f})\n"
                    f"RSI({RSI_LEN}): {curr['rsi']:.2f} | 종가: {curr['close']:.{dp}f}\n"
                    f"마감: {candle_time} KST ({source})"
                )

            sym_state[key] = ct
            save_state(state)

    # 1시간봉 RSI(12) 알림
    df_1h, now_ms, source_1h = get_indicators(sym_cfg, "1h")
    if len(df_1h) >= 2:
        if SEND_TEST:
            curr_1h = df_1h.iloc[-1]
            rsi_long_sig = curr_1h["rsi"] <= RSI_LONG
            rsi_short_sig = curr_1h["rsi"] >= RSI_SHORT
            sym_test_lines.append(
                f"[1시간 RSI({RSI_LEN})|{source_1h}] {curr_1h['rsi']:.2f} | "
                f"종가: {curr_1h['close']:.{dp}f} | 롱: {rsi_long_sig} / 숏: {rsi_short_sig}"
            )
            test_blocks.append(f"■ {symbol}\n" + "\n".join(sym_test_lines))
            return

        last_ct_1h = sym_state.get(RSI_1H_KEY)
        last_ct_1h = int(last_ct_1h) if last_ct_1h is not None else None
        pending_1h, init_ct_1h = iter_pending_indices(df_1h, last_ct_1h)

        if init_ct_1h is not None:
            sym_state[RSI_1H_KEY] = init_ct_1h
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
                        f"[1시간 RSI 롱] {symbol}{tag}\n"
                        f"RSI({RSI_LEN}): {curr_1h['rsi']:.2f} (기준 {RSI_LONG:.0f} 이하)\n"
                        f"종가: {curr_1h['close']:.{dp}f}\n"
                        f"마감: {candle_time} KST ({source_1h})"
                    )
                elif rsi_short_sig:
                    send_telegram(
                        f"[1시간 RSI 숏] {symbol}{tag}\n"
                        f"RSI({RSI_LEN}): {curr_1h['rsi']:.2f} (기준 {RSI_SHORT:.0f} 이상)\n"
                        f"종가: {curr_1h['close']:.{dp}f}\n"
                        f"마감: {candle_time} KST ({source_1h})"
                    )

                sym_state[RSI_1H_KEY] = ct
                save_state(state)


def main():
    state = load_state()
    test_blocks: list[str] = []

    for sym_cfg in SYMBOLS:
        symbol = sym_cfg["symbol"]
        try:
            process_symbol(sym_cfg, state, test_blocks)
        except Exception as e:
            print(f"[ERROR] {symbol} 처리 실패: {e}")
            if SEND_TEST:
                test_blocks.append(f"■ {symbol}\n조회 오류: {e}")

    if SEND_TEST:
        send_telegram("[테스트] 다중 종목 알림 점검\n\n" + "\n\n".join(test_blocks))


if __name__ == "__main__":
    main()
