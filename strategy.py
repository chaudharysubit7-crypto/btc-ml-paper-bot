import os
import time
from typing import Dict, Optional, Tuple
import requests
import pandas as pd

# ==========================================================
# SHARED ACCOUNT & MULTI-CANDLE DUAL-TF STRATEGY PARAMETERS
# ==========================================================
ENTRY_TIMEFRAMES = ["5m", "1m"]
TF_MINUTES_MAP = {"5m": 5, "1m": 1}

START_CAPITAL = 200.0          # Shared starting paper capital ($)
FIXED_RISK_USD = 5.0           # Fixed $5 risk per trade
DAILY_LOSS_LIMIT = 20.0        # -$20 shared max daily loss (IST day)
MAX_ACTIVE_ZONES = 3           # Last 3 unused single-use zones per (pair, tf)
QFL_RATIO = 0.89               # Grey box: 0.89 to 1.00
LEG_REV_ATR_MULT = 1.25        # Multi-candle leg reversal sensitivity

RR_TARGET = 2.0                # Fixed 1:2 RR ($10 profit target, no trailing)
MAX_OPEN_PER_STREAM = 1        # Max 1 open trade per (pair + timeframe)
MAX_OPEN_PER_PAIR = 2          # 5m + 1m dono ek saath chal sakte hain
MAX_TOTAL_OPEN_TRADES = 4      # Total max open across all 4 streams
EMA_PERIOD = 20                # 30m & 4H EMA20 trend filter

PAIRS_CONFIG = {
    "BTC/USD": {
        "code": "BTC",
        "source": "cryptocom",
        "symbols": ["BTC_USDT", "BTC_USD"],
        "tf_params": {
            "5m": {
                "min_move_body": 500.0,   # $500+ multi-candle 5m impulse
                "base_sl_pct": 0.0016,    # 0.16% base SL
                "min_sl_pct": 0.0012,     # 0.12% min SL
                "max_sl_pct": 0.0020,     # 0.20% max SL
                "sl_step": 0.0002,        # +/-0.02% step
                "max_hold_bars": 120,     # 10 hours
                "max_delay_min": 20,
            },
            "1m": {
                "min_move_body": 100.0,   # $100+ multi-candle 1m impulse
                "base_sl_pct": 0.0012,    # 0.12% base SL
                "min_sl_pct": 0.0008,     # 0.08% min SL
                "max_sl_pct": 0.0016,     # 0.16% max SL
                "sl_step": 0.0001,        # +/-0.01% step
                "max_hold_bars": 180,     # 3 hours
                "max_delay_min": 5,
            },
        },
    },
    "XAU/USD": {
        "code": "XAU",
        "source": "gold",                 # TwelveData XAU/USD -> Crypto.com PAXG_USDT -> Yahoo GC=F
        "td_symbol": "XAU/USD",
        "proxy_symbols": ["PAXG_USDT", "PAXG_USD"],
        "yahoo_symbol": "GC=F",
        "tf_params": {
            "5m": {
                "min_move_body": 5.0,     # $5.00+ (50 pips) multi-candle 5m Gold impulse
                "base_sl_pct": 0.0010,    # 0.10% base SL
                "min_sl_pct": 0.0007,     # 0.07% min SL
                "max_sl_pct": 0.0015,     # 0.15% max SL
                "sl_step": 0.0001,        # +/-0.01% step
                "max_hold_bars": 120,     # 10 hours
                "max_delay_min": 20,
            },
            "1m": {
                "min_move_body": 2.0,     # $2.00+ (20 pips) multi-candle 1m Gold impulse
                "base_sl_pct": 0.0007,    # 0.07% base SL
                "min_sl_pct": 0.0005,     # 0.05% min SL
                "max_sl_pct": 0.0012,     # 0.12% max SL
                "sl_step": 0.0001,        # +/-0.01% step
                "max_hold_bars": 180,     # 3 hours
                "max_delay_min": 5,
            },
        },
    },
}

CRYPTO_COM_URL = "https://api.crypto.com/exchange/v1/public/get-candlestick"
TWELVE_DATA_URL = "https://api.twelvedata.com/time_series"
YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"

# In-memory 30-min cache for Twelve Data 4H bars to protect free daily quota
_TD_4H_CACHE: Dict[str, Tuple[float, pd.DataFrame]] = {}


def send_telegram(message: str) -> Optional[int]:
    token = os.getenv("TELEGRAM_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        print("[WARN] TELEGRAM_TOKEN / TELEGRAM_CHAT_ID missing; alert skipped.")
        return None
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        resp = requests.post(url, json={"chat_id": chat_id, "text": message}, timeout=15)
        if resp.status_code != 200:
            print(f"[WARN] Telegram HTTP {resp.status_code}: {resp.text[:200]}")
            return None
        return resp.json().get("result", {}).get("message_id")
    except Exception as e:
        print(f"[WARN] Telegram send failed: {e}")
        return None


def upsert_live_status_message(message: str, message_id: Optional[int], mode: str = "EDIT") -> Optional[int]:
    """Updates 1 live Telegram dashboard message (mode='EDIT') or sends a new one (mode='NEW')."""
    token = os.getenv("TELEGRAM_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        return message_id

    if mode != "EDIT" or not message_id:
        new_id = send_telegram(message)
        return new_id if new_id is not None else message_id

    url = f"https://api.telegram.org/bot{token}/editMessageText"
    try:
        resp = requests.post(
            url,
            json={"chat_id": chat_id, "message_id": int(message_id), "text": message},
            timeout=15,
        )
        if resp.status_code == 200 or "message is not modified" in resp.text.lower():
            return int(message_id)
        new_id = send_telegram(message)
        return new_id if new_id is not None else message_id
    except Exception as e:
        print(f"[WARN] Telegram edit failed: {e}")
        return message_id


def _empty_df() -> pd.DataFrame:
    return pd.DataFrame(columns=["time", "open", "high", "low", "close", "volume"])


def _extract_closed_and_forming(raw_df: pd.DataFrame, tf_min: int, now_utc: pd.Timestamp) -> Tuple[pd.DataFrame, Optional[dict]]:
    if raw_df.empty:
        return _empty_df(), None
    is_closed = raw_df["time"] + pd.Timedelta(minutes=tf_min) <= now_utc
    closed_df = raw_df[is_closed].reset_index(drop=True)
    open_df = raw_df[~is_closed].reset_index(drop=True)
    forming = None
    if not open_df.empty:
        last_open = open_df.iloc[-1]
        forming = {
            "time": last_open["time"],
            "open": float(last_open["open"]),
            "high": float(last_open["high"]),
            "low": float(last_open["low"]),
            "close": float(last_open["close"]),
        }
    return closed_df, forming


def _resample_closed(src_df: pd.DataFrame, rule: str, target_min: int, src_min: int) -> pd.DataFrame:
    if src_df.empty:
        return _empty_df()
    last_close = src_df["time"].max() + pd.Timedelta(minutes=src_min)
    res = (
        src_df.set_index("time")
        .resample(rule, label="left", closed="left")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna()
        .reset_index()
    )
    return res[res["time"] + pd.Timedelta(minutes=target_min) <= last_close].reset_index(drop=True)


def _attach_htf_emas_and_atr(df_entry: pd.DataFrame, entry_min: int, df_30m: pd.DataFrame, df_4h: pd.DataFrame) -> pd.DataFrame:
    if len(df_entry) < 30 or len(df_30m) < EMA_PERIOD or len(df_4h) < EMA_PERIOD:
        return _empty_df()

    base = df_entry.sort_values("time").reset_index(drop=True).copy()

    # Wilder ATR-14 for multi-candle leg reversal threshold
    prev_close = base["close"].shift(1)
    tr = pd.concat(
        [
            base["high"] - base["low"],
            (base["high"] - prev_close).abs(),
            (base["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    base["atr_14"] = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean().bfill().fillna(0.0)

    base["bar_close_ts"] = base["time"] + pd.Timedelta(minutes=entry_min)

    h30 = df_30m.sort_values("time").copy()
    h30["ema_30m"] = h30["close"].ewm(span=EMA_PERIOD, adjust=False).mean()
    h30["htf_close_ts"] = h30["time"] + pd.Timedelta(minutes=30)

    h4 = df_4h.sort_values("time").copy()
    h4["ema_4h"] = h4["close"].ewm(span=EMA_PERIOD, adjust=False).mean()
    h4["htf_close_ts"] = h4["time"] + pd.Timedelta(minutes=240)

    out = pd.merge_asof(
        base, h30[["htf_close_ts", "ema_30m"]],
        left_on="bar_close_ts", right_on="htf_close_ts", direction="backward"
    ).drop(columns=["htf_close_ts"])

    out = pd.merge_asof(
        out, h4[["htf_close_ts", "ema_4h"]],
        left_on="bar_close_ts", right_on="htf_close_ts", direction="backward"
    ).drop(columns=["htf_close_ts", "bar_close_ts"])

    return out.dropna(subset=["ema_30m", "ema_4h"]).reset_index(drop=True)


def fetch_cryptocom_candles(instrument: str, timeframe: str, count: int = 300) -> pd.DataFrame:
    candidates = [timeframe]
    if timeframe.lower() == "4h":
        candidates = ["4h", "4H"]
    elif timeframe.lower() == "30m":
        candidates = ["30m", "30M"]
    elif timeframe.lower() == "1m":
        candidates = ["1m", "1M"]

    for tf in candidates:
        params = {"instrument_name": instrument, "timeframe": tf, "count": min(int(count), 300)}
        for attempt in range(3):
            try:
                res = requests.get(CRYPTO_COM_URL, params=params, timeout=15)
                res.raise_for_status()
                batch = res.json().get("result", {}).get("data", [])
                if batch:
                    df = pd.DataFrame(batch)
                    df["time"] = pd.to_datetime(df["t"].astype(int), unit="ms", utc=True).dt.tz_localize(None)
                    for src, dst in (("o", "open"), ("h", "high"), ("l", "low"), ("c", "close"), ("v", "volume")):
                        df[dst] = pd.to_numeric(df[src], errors="coerce").astype(float)
                    return (
                        df[["time", "open", "high", "low", "close", "volume"]]
                        .dropna()
                        .drop_duplicates(subset=["time"])
                        .sort_values("time")
                        .reset_index(drop=True)
                    )
                break
            except Exception:
                time.sleep(0.8 * (attempt + 1))
    return _empty_df()


def _fetch_cryptocom_dual_bundle(symbols: list) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Optional[dict]], str]:
    now_utc = pd.Timestamp.now(tz="UTC").tz_localize(None)
    for sym in symbols:
        raw_5m = fetch_cryptocom_candles(sym, "5m", count=300)
        raw_1m = fetch_cryptocom_candles(sym, "1m", count=300)
        if raw_5m.empty and raw_1m.empty:
            continue

        df_5m, form_5m = _extract_closed_and_forming(raw_5m, 5, now_utc)
        df_1m, form_1m = _extract_closed_and_forming(raw_1m, 1, now_utc)
        if len(df_5m) < 30 and len(df_1m) < 30:
            continue

        df_30m = fetch_cryptocom_candles(sym, "30m", count=150)
        if df_30m.empty:
            df_30m = _resample_closed(df_5m, "30min", 30, 5)
        else:
            df_30m = df_30m[df_30m["time"] + pd.Timedelta(minutes=30) <= now_utc].reset_index(drop=True)

        df_4h = fetch_cryptocom_candles(sym, "4h", count=150)
        if df_4h.empty:
            df_1h = fetch_cryptocom_candles(sym, "1h", count=300)
            df_1h = df_1h[df_1h["time"] + pd.Timedelta(minutes=60) <= now_utc].reset_index(drop=True)
            df_4h = _resample_closed(df_1h, "4h", 240, 60)
        else:
            df_4h = df_4h[df_4h["time"] + pd.Timedelta(minutes=240) <= now_utc].reset_index(drop=True)

        dfs = {
            "5m": _attach_htf_emas_and_atr(df_5m, 5, df_30m, df_4h),
            "1m": _attach_htf_emas_and_atr(df_1m, 1, df_30m, df_4h),
        }
        forming = {"5m": form_5m, "1m": form_1m}
        if (not dfs["5m"].empty) or (not dfs["1m"].empty):
            return dfs, forming, f"Crypto.com:{sym}"
    return {"5m": _empty_df(), "1m": _empty_df()}, {"5m": None, "1m": None}, "NONE"


def _fetch_twelvedata_series(symbol: str, interval: str, outputsize: int, api_key: str) -> pd.DataFrame:
    params = {
        "symbol": symbol,
        "interval": interval,
        "outputsize": outputsize,
        "timezone": "UTC",
        "apikey": api_key,
    }
    try:
        res = requests.get(TWELVE_DATA_URL, params=params, timeout=20)
        res.raise_for_status()
        payload = res.json()
        values = payload.get("values", [])
        if not values:
            print(f"[WARN] Twelve Data empty ({symbol} {interval}): {payload.get('message', '')}")
            return _empty_df()
        df = pd.DataFrame(values)
        df["time"] = pd.to_datetime(df["datetime"], utc=True).dt.tz_localize(None)
        for col in ("open", "high", "low", "close"):
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
        df["volume"] = pd.to_numeric(df.get("volume", 0.0), errors="coerce").fillna(0.0).astype(float)
        return (
            df[["time", "open", "high", "low", "close", "volume"]]
            .dropna()
            .drop_duplicates(subset=["time"])
            .sort_values("time")
            .reset_index(drop=True)
        )
    except Exception as e:
        print(f"[WARN] Twelve Data error ({symbol} {interval}): {e}")
        return _empty_df()


def _fetch_twelvedata_dual_bundle(symbol: str, api_key: str) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Optional[dict]], str]:
    now_utc = pd.Timestamp.now(tz="UTC").tz_localize(None)
    raw_1m = _fetch_twelvedata_series(symbol, "1min", 5000, api_key)
    if raw_1m.empty:
        return {"5m": _empty_df(), "1m": _empty_df()}, {"5m": None, "1m": None}, "NONE"

    df_1m, form_1m = _extract_closed_and_forming(raw_1m, 1, now_utc)
    df_5m = _resample_closed(df_1m, "5min", 5, 1)
    df_30m = _resample_closed(df_1m, "30min", 30, 1)

    now_ep = time.time()
    cached = _TD_4H_CACHE.get(symbol)
    if cached is not None and (now_ep - cached[0]) < 1800 and len(cached[1]) >= EMA_PERIOD:
        df_4h = cached[1]
    else:
        raw_4h = _fetch_twelvedata_series(symbol, "4h", 100, api_key)
        df_4h = raw_4h[raw_4h["time"] + pd.Timedelta(minutes=240) <= now_utc].reset_index(drop=True) if not raw_4h.empty else _resample_closed(df_1m, "4h", 240, 1)
        if not df_4h.empty:
            _TD_4H_CACHE[symbol] = (now_ep, df_4h)

    form_5m = form_1m
    if not df_5m.empty:
        cur_5m_start = df_5m["time"].max() + pd.Timedelta(minutes=5)
        open_1m = raw_1m[raw_1m["time"] >= cur_5m_start]
        if not open_1m.empty:
            form_5m = {
                "time": cur_5m_start,
                "open": float(open_1m.iloc[0]["open"]),
                "high": float(open_1m["high"].max()),
                "low": float(open_1m["low"].min()),
                "close": float(open_1m.iloc[-1]["close"]),
            }

    dfs = {
        "5m": _attach_htf_emas_and_atr(df_5m, 5, df_30m, df_4h).tail(300).reset_index(drop=True),
        "1m": _attach_htf_emas_and_atr(df_1m, 1, df_30m, df_4h).tail(300).reset_index(drop=True),
    }
    forming = {"5m": form_5m, "1m": form_1m}
    if (not dfs["5m"].empty) or (not dfs["1m"].empty):
        return dfs, forming, f"TwelveData:{symbol}"
    return {"5m": _empty_df(), "1m": _empty_df()}, {"5m": None, "1m": None}, "NONE"


def _fetch_yahoo_candles(symbol: str, interval: str, range_str: str) -> pd.DataFrame:
    try:
        res = requests.get(
            YAHOO_CHART_URL.format(symbol=symbol),
            params={"interval": interval, "range": range_str},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=15,
        )
        res.raise_for_status()
        chart = res.json().get("chart", {}).get("result", [])
        if not chart:
            return _empty_df()
        ts_list = chart[0].get("timestamp", [])
        quote = chart[0].get("indicators", {}).get("quote", [{}])[0]
        if not ts_list:
            return _empty_df()
        df = pd.DataFrame({
            "time": pd.to_datetime(ts_list, unit="s", utc=True).dt.tz_localize(None),
            "open": quote.get("open", []),
            "high": quote.get("high", []),
            "low": quote.get("low", []),
            "close": quote.get("close", []),
            "volume": quote.get("volume", []),
        })
        for col in ("open", "high", "low", "close"):
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0).astype(float)
        return (
            df.dropna(subset=["open", "high", "low", "close"])
            .drop_duplicates(subset=["time"])
            .sort_values("time")
            .reset_index(drop=True)
        )
    except Exception as e:
        print(f"[WARN] Yahoo fetch error ({symbol} {interval}): {e}")
        return _empty_df()


def _fetch_yahoo_gold_dual_bundle(symbol: str) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Optional[dict]], str]:
    now_utc = pd.Timestamp.now(tz="UTC").tz_localize(None)
    raw_1m = _fetch_yahoo_candles(symbol, "1m", "2d")
    raw_5m = _fetch_yahoo_candles(symbol, "5m", "5d")
    df_1h = _fetch_yahoo_candles(symbol, "60m", "1mo")
    if (raw_5m.empty and raw_1m.empty) or df_1h.empty:
        return {"5m": _empty_df(), "1m": _empty_df()}, {"5m": None, "1m": None}, "NONE"

    df_1m, form_1m = _extract_closed_and_forming(raw_1m, 1, now_utc)
    df_5m, form_5m = _extract_closed_and_forming(raw_5m, 5, now_utc)
    df_1h = df_1h[df_1h["time"] + pd.Timedelta(minutes=60) <= now_utc].reset_index(drop=True)
    df_30m = _resample_closed(df_5m, "30min", 30, 5)
    df_4h = _resample_closed(df_1h, "4h", 240, 60)

    dfs = {
        "5m": _attach_htf_emas_and_atr(df_5m, 5, df_30m, df_4h).tail(300).reset_index(drop=True),
        "1m": _attach_htf_emas_and_atr(df_1m, 1, df_30m, df_4h).tail(300).reset_index(drop=True),
    }
    forming = {"5m": form_5m, "1m": form_1m}
    if (not dfs["5m"].empty) or (not dfs["1m"].empty):
        return dfs, forming, f"Yahoo:{symbol}"
    return {"5m": _empty_df(), "1m": _empty_df()}, {"5m": None, "1m": None}, "NONE"


def fetch_dual_market_data_for_pair(pair_name: str, allow_twelvedata: bool = True) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Optional[dict]], str]:
    """Returns ({'5m': df_5m, '1m': df_1m}, {'5m': form_5m, '1m': form_1m}, feed_name)."""
    cfg = PAIRS_CONFIG[pair_name]
    if cfg["source"] == "cryptocom":
        return _fetch_cryptocom_dual_bundle(cfg["symbols"])

    td_key = os.getenv("TWELVE_DATA_API_KEY", "").strip()
    if td_key:
        if not allow_twelvedata:
            return {"5m": _empty_df(), "1m": _empty_df()}, {"5m": None, "1m": None}, "THROTTLED"
        dfs, forming, src = _fetch_twelvedata_dual_bundle(cfg["td_symbol"], td_key)
        if src != "NONE":
            return dfs, forming, src

    dfs, forming, src = _fetch_cryptocom_dual_bundle(cfg["proxy_symbols"])
    if src != "NONE":
        return dfs, forming, src

    return _fetch_yahoo_gold_dual_bundle(cfg["yahoo_symbol"])


def update_multi_candle_leg(row, leg_state: dict, min_move_body: float) -> Optional[dict]:
    """
    Tracks a multi-candle body-to-body impulse leg (first open -> last same-color close).
    Finalizes and returns a QFL 0.89-1.00 zone when the leg reverses by >= rev_th
    and total body-to-body move >= min_move_body. Zero lookahead.
    """
    o, c = float(row["open"]), float(row["close"])
    atr = float(row.get("atr_14", 0.0))
    ts_str = str(row["time"])
    b_hi, b_lo = max(o, c), min(o, c)

    if not leg_state or "active_dir" not in leg_state:
        active_dir = 1 if c >= o else -1
        leg_state.clear()
        leg_state.update({
            "active_dir": active_dir,
            "first_open": o,
            "last_same_close": c,
            "ext_body": b_hi if active_dir == 1 else b_lo,
            "start_ts": ts_str,
            "bars": 1,
        })
        return None

    rev_th = max(atr * LEG_REV_ATR_MULT, float(min_move_body) * 0.25)
    completed_zone = None

    if int(leg_state["active_dir"]) == 1:
        if c > o and c >= float(leg_state["last_same_close"]):
            leg_state["last_same_close"] = c
        if b_hi >= float(leg_state["ext_body"]):
            leg_state["ext_body"] = b_hi
        leg_state["bars"] = int(leg_state.get("bars", 1)) + 1

        if (float(leg_state["ext_body"]) - b_lo) >= rev_th:
            leg_low = float(leg_state["first_open"])
            leg_high = float(leg_state["last_same_close"])
            leg_sz = max(0.0, leg_high - leg_low)
            if leg_sz >= float(min_move_body):
                completed_zone = {
                    "created_ts": ts_str,
                    "start_ts": str(leg_state.get("start_ts", ts_str)),
                    "bars": int(leg_state["bars"]),
                    "type": "BEARISH",
                    "top": round(leg_high, 2),
                    "bottom": round(leg_low + QFL_RATIO * leg_sz, 2),
                    "move_size": round(leg_sz, 2),
                    "used": False,
                }
            # Flip into new DOWN leg
            new_start = float(leg_state["ext_body"])
            leg_state.update({
                "active_dir": -1,
                "first_open": new_start,
                "last_same_close": c if c < o else b_lo,
                "ext_body": b_lo,
                "start_ts": ts_str,
                "bars": 1,
            })
    else:
        if c < o and c <= float(leg_state["last_same_close"]):
            leg_state["last_same_close"] = c
        if b_lo <= float(leg_state["ext_body"]):
            leg_state["ext_body"] = b_lo
        leg_state["bars"] = int(leg_state.get("bars", 1)) + 1

        if (b_hi - float(leg_state["ext_body"])) >= rev_th:
            leg_high = float(leg_state["first_open"])
            leg_low = float(leg_state["last_same_close"])
            leg_sz = max(0.0, leg_high - leg_low)
            if leg_sz >= float(min_move_body):
                completed_zone = {
                    "created_ts": ts_str,
                    "start_ts": str(leg_state.get("start_ts", ts_str)),
                    "bars": int(leg_state["bars"]),
                    "type": "BULLISH",
                    "bottom": round(leg_low, 2),
                    "top": round(leg_high - QFL_RATIO * leg_sz, 2),
                    "move_size": round(leg_sz, 2),
                    "used": False,
                }
            # Flip into new UP leg
            new_start = float(leg_state["ext_body"])
            leg_state.update({
                "active_dir": 1,
                "first_open": new_start,
                "last_same_close": c if c > o else b_hi,
                "ext_body": b_hi,
                "start_ts": ts_str,
                "bars": 1,
            })

    return completed_zone


def check_signal_on_bar(row, prev_row, active_zones: list) -> Tuple[Optional[str], Optional[dict]]:
    """Checks 30m+4H EMA20 trend + opposite-color engulfing + unused QFL zone touch."""
    close = float(row["close"])
    open_ = float(row["open"])
    high = float(row["high"])
    low = float(row["low"])
    p_open = float(prev_row["open"])
    p_close = float(prev_row["close"])
    bar_ts_str = str(row["time"])

    trend_bull = (close > float(row["ema_30m"])) and (close > float(row["ema_4h"]))
    trend_bear = (close < float(row["ema_30m"])) and (close < float(row["ema_4h"]))

    bull_engulf = (
        (p_close < p_open)
        and (close > open_)
        and (close >= p_open)
        and (open_ <= p_close)
    )
    bear_engulf = (
        (p_close > p_open)
        and (close < open_)
        and (close <= p_open)
        and (open_ >= p_close)
    )

    for z in active_zones:
        if z.get("used", False):
            continue
        if z.get("created_ts", "") >= bar_ts_str:
            continue

        touches_qfl = (high >= float(z["bottom"])) and (low <= float(z["top"]))
        if not touches_qfl:
            continue

        if z["type"] == "BULLISH" and bull_engulf and trend_bull:
            return "BUY", z
        if z["type"] == "BEARISH" and bear_engulf and trend_bear:
            return "SELL", z

    return None, None
