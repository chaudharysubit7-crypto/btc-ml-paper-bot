import os
import re
import json
import time
import random
import string
from typing import Dict, Optional, Tuple
import requests
import pandas as pd
import websocket

# ==========================================================
# SHARED ACCOUNT & COPY-MATCH DUAL-TF STRATEGY PARAMETERS
# ==========================================================
ENTRY_TIMEFRAMES = ["5m", "1m"]
TF_MINUTES_MAP = {"5m": 5, "1m": 1}

START_CAPITAL = 200.0          # Shared starting paper capital ($)
FIXED_RISK_USD = 5.0           # Fixed $5 risk per trade
DAILY_LOSS_LIMIT = 20.0        # -$20 shared max daily loss (IST day)

MAX_REF_MOVES = 3              # Last 3 Supply (S) + Last 3 Demand (D) moves per (pair, tf)
QFL_MIN = 0.89                 # Copy-match grey box start (89%)
QFL_MAX = 1.00                 # Copy-match grey box end (100%)
WICK_TOL = 0.03                # Max 3% wick sweep tolerance beyond 100% (close must hold box)
LEG_REV_ATR_MULT = 1.25        # Multi-candle leg reversal sensitivity

# 4 Confirmation Pattern Thresholds (calibrated to your chart screenshots)
MIN_OPP_BODY_MULT = 1.50       # Bullish (R->G) & Bearish (G->R) Engulfing: body2 >= 1.5x body1
MIN_SAME_BODY_MULT = 1.50      # Positive (G->G) & Negative (R->R) Engulfing: body2 >= 1.5x body1
MIN_ENGULF_BODY_RATIO = 0.45   # Candle 2 body / total range >= 45% (filters weak wick/doji noise)
ENGULF_GAP_TOL_PCT = 0.10      # 10% of body1 open tolerance for minor broker/tick offset

RR_TARGET = 2.0                # Fixed 1:2 RR ($10 profit target, no trailing)
MAX_OPEN_PER_STREAM = 1        # Max 1 open trade per (pair + timeframe)
MAX_OPEN_PER_PAIR = 2          # 5m + 1m dono ek saath chal sakte hain
MAX_TOTAL_OPEN_TRADES = 4      # Total max open across all 4 streams
EMA_PERIOD = 20                # 30m & 4H EMA20 trend filter

ENABLE_FALLBACK_FEED = os.getenv("ENABLE_FALLBACK_FEED", "1") == "1"

PAIRS_CONFIG = {
    "BTC/USD": {
        "code": "BTC",
        "aliases": ("BTC/USD", "CRYPTO:BTCUSD", "BTC_USDT"),
        "source": "coinbase",
        "cb_product": "BTC-USD",
        "tv_symbols": ["COINBASE:BTCUSD"],
        "fallback_symbols": ["BTC_USDT", "BTC_USD"],
        "tf_params": {
            "5m": {
                "min_move_body": 398.0,   # $398+ (1m $199 ka exact double)
                "base_sl_pct": 0.0016,
                "min_sl_pct": 0.0012,
                "max_sl_pct": 0.0020,
                "sl_step": 0.0002,
                "max_hold_bars": 120,
                "max_delay_min": 20,
            },
            "1m": {
                "min_move_body": 199.0,   # $199+ (1m screenshot ke mutabik)
                "base_sl_pct": 0.0012,
                "min_sl_pct": 0.0008,
                "max_sl_pct": 0.0016,
                "sl_step": 0.0001,
                "max_hold_bars": 180,
                "max_delay_min": 5,
            },
        },
    },
    "XAU/USD": {
        "code": "XAU",
        "aliases": ("XAU/USD", "FOREXCOM:XAUUSD"),
        "source": "gold_spot",
        "td_symbol": "XAU/USD",
        "tv_symbols": ["OANDA:XAUUSD", "FOREXCOM:XAUUSD", "TVC:GOLD"],
        "fallback_symbols": ["PAXG_USDT", "PAXG_USD"],
        "yahoo_symbol": "GC=F",
        "tf_params": {
            "5m": {
                "min_move_body": 8.138,   # $8.138+ (1m $4.069 ka exact double)
                "base_sl_pct": 0.0010,
                "min_sl_pct": 0.0007,
                "max_sl_pct": 0.0015,
                "sl_step": 0.0001,
                "max_hold_bars": 120,
                "max_delay_min": 20,
            },
            "1m": {
                "min_move_body": 4.069,   # $4.069+ (1m screenshot ke mutabik)
                "base_sl_pct": 0.0007,
                "min_sl_pct": 0.0005,
                "max_sl_pct": 0.0012,
                "sl_step": 0.0001,
                "max_hold_bars": 180,
                "max_delay_min": 5,
            },
        },
    },
}

COINBASE_URL = "https://api.exchange.coinbase.com/products/{product}/candles"
TV_WS_URL = "wss://data.tradingview.com/socket.io/websocket"
CRYPTO_COM_URL = "https://api.crypto.com/exchange/v1/public/get-candlestick"
TWELVE_DATA_URL = "https://api.twelvedata.com/time_series"
YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"

_HTF_CACHE: Dict[Tuple, Tuple[float, pd.DataFrame]] = {}
_LAST_FEED_NOTE: Dict[str, str] = {}


def get_last_feed_note(pair_name: str) -> str:
    return _LAST_FEED_NOTE.get(pair_name, "OK")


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


def _split_closed_and_forming(raw_df: pd.DataFrame, tf_min: int, now_utc: pd.Timestamp) -> Tuple[pd.DataFrame, Optional[dict]]:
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

    for htf, mins, col in ((df_30m, 30, "ema_30m"), (df_4h, 240, "ema_4h")):
        h = htf.sort_values("time").copy()
        h[col] = h["close"].ewm(span=EMA_PERIOD, adjust=False).mean()
        h["htf_close_ts"] = h["time"] + pd.Timedelta(minutes=mins)
        base = pd.merge_asof(
            base, h[["htf_close_ts", col]],
            left_on="bar_close_ts", right_on="htf_close_ts", direction="backward"
        ).drop(columns=["htf_close_ts"])

    return base.drop(columns=["bar_close_ts"]).dropna(subset=["ema_30m", "ema_4h"]).reset_index(drop=True)


# ==========================================================
# BTC PRIMARY: COINBASE EXCHANGE REST API (60s, 300s, 3600s)
# ==========================================================
def fetch_coinbase_candles(product_id: str, granularity_sec: int) -> Tuple[pd.DataFrame, str]:
    url = COINBASE_URL.format(product=product_id)
    headers = {"User-Agent": "Mozilla/5.0"}
    last_err = ""
    for att in range(3):
        try:
            r = requests.get(url, params={"granularity": int(granularity_sec)}, headers=headers, timeout=12)
            if r.status_code != 200:
                last_err = f"HTTP {r.status_code}: {r.text[:80]}"
                time.sleep(0.5 * (att + 1))
                continue
            data = r.json()
            if not isinstance(data, list) or not data:
                last_err = "Empty candle list"
                break
            df = pd.DataFrame(data, columns=["t", "low", "high", "open", "close", "volume"])
            df["time"] = pd.to_datetime(pd.to_numeric(df["t"], errors="coerce"), unit="s", utc=True).dt.tz_localize(None)
            for col in ("open", "high", "low", "close", "volume"):
                df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
            df = (
                df[["time", "open", "high", "low", "close", "volume"]]
                .dropna()
                .drop_duplicates(subset=["time"], keep="last")
                .sort_values("time")
                .reset_index(drop=True)
            )
            return df, ""
        except Exception as e:
            last_err = str(e)[:100]
            time.sleep(0.6 * (att + 1))
    return _empty_df(), last_err


def _fetch_coinbase_dual_bundle(product_id: str) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Optional[dict]], str, str]:
    now_utc = pd.Timestamp.now(tz="UTC").tz_localize(None)
    raw_5m, e5 = fetch_coinbase_candles(product_id, 300)
    raw_1m, e1 = fetch_coinbase_candles(product_id, 60)
    if raw_5m.empty and raw_1m.empty:
        return {"5m": _empty_df(), "1m": _empty_df()}, {"5m": None, "1m": None}, "NONE", f"Coinbase err: {e5 or e1}"

    df_5m, form_5m = _split_closed_and_forming(raw_5m, 5, now_utc)
    df_1m, form_1m = _split_closed_and_forming(raw_1m, 1, now_utc)

    df_30m = _resample_closed(df_5m, "30min", 30, 5)
    key = ("coinbase", product_id, "1h")
    now_ep = time.time()
    cached = _HTF_CACHE.get(key)
    if cached is not None and (now_ep - cached[0]) < 600 and len(cached[1]) >= 80:
        df_1h = cached[1]
    else:
        raw_1h, eh = fetch_coinbase_candles(product_id, 3600)
        if not raw_1h.empty:
            df_1h = raw_1h[raw_1h["time"] + pd.Timedelta(minutes=60) <= now_utc].reset_index(drop=True)
            _HTF_CACHE[key] = (now_ep, df_1h)
        elif cached is not None:
            df_1h = cached[1]
        else:
            return {"5m": _empty_df(), "1m": _empty_df()}, {"5m": None, "1m": None}, "NONE", f"Coinbase 1h err: {eh}"

    df_4h = _resample_closed(df_1h, "4h", 240, 60)
    dfs = {
        "5m": _attach_htf_emas_and_atr(df_5m, 5, df_30m, df_4h),
        "1m": _attach_htf_emas_and_atr(df_1m, 1, df_30m, df_4h),
    }
    forming = {"5m": form_5m, "1m": form_1m}
    if (not dfs["5m"].empty) or (not dfs["1m"].empty):
        return dfs, forming, f"Coinbase:{product_id}", "OK"
    return {"5m": _empty_df(), "1m": _empty_df()}, {"5m": None, "1m": None}, "NONE", "Coinbase insufficient HTF bars"


# ==========================================================
# GOLD SPOT PRIMARY (OANDA/FOREXCOM/TVC) + BTC TV BACKUP
# ==========================================================
def _tv_wrap(payload: str) -> str:
    return f"~m~{len(payload)}~m~{payload}"


def _tv_msg(func: str, params: list) -> str:
    return _tv_wrap(json.dumps({"m": func, "p": params}, separators=(",", ":")))


def fetch_tradingview_ohlcv(tv_symbol: str, tv_interval: str = "5", n_bars: int = 300, timeout_sec: int = 12) -> Tuple[pd.DataFrame, str]:
    ws = None
    try:
        ws = websocket.create_connection(
            TV_WS_URL,
            timeout=timeout_sec,
            header={
                "Origin": "https://www.tradingview.com",
                "User-Agent": "Mozilla/5.0",
            },
        )
        cs = "cs_" + "".join(random.choices(string.ascii_lowercase, k=12))
        sym_cfg = json.dumps({"symbol": tv_symbol, "adjustment": "splits"}, separators=(",", ":"))

        ws.send(_tv_msg("set_auth_token", ["unauthorized_user_token"]))
        ws.send(_tv_msg("chart_create_session", [cs, ""]))
        ws.send(_tv_msg("resolve_symbol", [cs, "symbol_1", f"={sym_cfg}"]))
        ws.send(_tv_msg("create_series", [cs, "s1", "s1", "symbol_1", str(tv_interval), int(n_bars)]))
        ws.send(_tv_msg("switch_timezone", [cs, "Etc/UTC"]))

        bars = []
        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            raw = ws.recv()
            if not raw:
                break
            parts = [p for p in re.split(r"~m~\d+~m~", raw) if p]
            done = False
            for part in parts:
                if part.startswith("~h~"):
                    ws.send(_tv_wrap(part))
                    continue
                if not part.startswith("{"):
                    continue
                try:
                    msg = json.loads(part)
                except Exception:
                    continue

                m_type = msg.get("m", "")
                p_val = msg.get("p", [])
                if m_type in ("symbol_error", "series_error", "critical_error"):
                    return _empty_df(), f"TV {m_type}: {str(p_val)[:90]}"

                if m_type in ("timescale_update", "du") and len(p_val) > 1 and isinstance(p_val[1], dict):
                    s1 = p_val[1].get("s1")
                    if isinstance(s1, dict) and isinstance(s1.get("s"), list):
                        for item in s1["s"]:
                            v = item.get("v", [])
                            if len(v) >= 5 and all(x is not None for x in v[:5]):
                                vol = float(v[5]) if (len(v) > 5 and v[5] is not None) else 0.0
                                bars.append((float(v[0]), float(v[1]), float(v[2]), float(v[3]), float(v[4]), vol))

                if m_type == "series_completed" and bars:
                    done = True
            if done:
                break

        if not bars:
            return _empty_df(), f"TV timeout/no bars ({tv_symbol} {tv_interval})"

        df = pd.DataFrame(bars, columns=["t", "open", "high", "low", "close", "volume"])
        df["time"] = pd.to_datetime(df["t"], unit="s", utc=True).dt.tz_localize(None)
        df = (
            df[["time", "open", "high", "low", "close", "volume"]]
            .dropna()
            .drop_duplicates(subset=["time"], keep="last")
            .sort_values("time")
            .reset_index(drop=True)
        )
        return df, ""
    except Exception as e:
        return _empty_df(), f"TV WS err ({tv_symbol}): {str(e)[:90]}"
    finally:
        if ws is not None:
            try:
                ws.close()
            except Exception:
                pass


def _get_tv_htf_cached(tv_symbol: str, tv_interval: str, mins: int, n_bars: int, ttl_sec: int, now_utc: pd.Timestamp) -> Tuple[pd.DataFrame, str]:
    key = ("tv", tv_symbol, tv_interval)
    now_ep = time.time()
    cached = _HTF_CACHE.get(key)
    if cached is not None and (now_ep - cached[0]) < ttl_sec and len(cached[1]) >= EMA_PERIOD:
        return cached[1], ""
    raw, err = fetch_tradingview_ohlcv(tv_symbol, tv_interval, n_bars)
    if not raw.empty:
        closed = raw[raw["time"] + pd.Timedelta(minutes=mins) <= now_utc].reset_index(drop=True)
        if len(closed) >= EMA_PERIOD:
            _HTF_CACHE[key] = (now_ep, closed)
            return closed, ""
    return (cached[1] if cached is not None else _empty_df()), err


def _fetch_tv_dual_bundle(tv_symbol: str) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Optional[dict]], str, str]:
    now_utc = pd.Timestamp.now(tz="UTC").tz_localize(None)
    raw_5m, e5 = fetch_tradingview_ohlcv(tv_symbol, "5", 300)
    raw_1m, e1 = fetch_tradingview_ohlcv(tv_symbol, "1", 300)
    if raw_5m.empty and raw_1m.empty:
        return {"5m": _empty_df(), "1m": _empty_df()}, {"5m": None, "1m": None}, "NONE", (e5 or e1)

    df_5m, form_5m = _split_closed_and_forming(raw_5m, 5, now_utc)
    df_1m, form_1m = _split_closed_and_forming(raw_1m, 1, now_utc)

    df_30m, e30 = _get_tv_htf_cached(tv_symbol, "30", 30, 120, 300, now_utc)
    if len(df_30m) < EMA_PERIOD and not df_5m.empty:
        df_30m = _resample_closed(df_5m, "30min", 30, 5)
    df_4h, e4h = _get_tv_htf_cached(tv_symbol, "240", 240, 100, 900, now_utc)

    dfs = {
        "5m": _attach_htf_emas_and_atr(df_5m, 5, df_30m, df_4h),
        "1m": _attach_htf_emas_and_atr(df_1m, 1, df_30m, df_4h),
    }
    forming = {"5m": form_5m, "1m": form_1m}
    if (not dfs["5m"].empty) or (not dfs["1m"].empty):
        return dfs, forming, f"TradingView:{tv_symbol}", "OK"
    return {"5m": _empty_df(), "1m": _empty_df()}, {"5m": None, "1m": None}, "NONE", (e4h or e30 or "Insufficient TV bars")


# ==========================================================
# BACKUP FALLBACKS (TwelveData / Crypto.com / Yahoo)
# ==========================================================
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
        for attempt in range(2):
            try:
                res = requests.get(CRYPTO_COM_URL, params=params, timeout=12)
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
                time.sleep(0.5 * (attempt + 1))
    return _empty_df()


def _fetch_cryptocom_dual_fallback(symbols: list) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Optional[dict]], str]:
    now_utc = pd.Timestamp.now(tz="UTC").tz_localize(None)
    for sym in symbols:
        raw_5m = fetch_cryptocom_candles(sym, "5m", count=300)
        raw_1m = fetch_cryptocom_candles(sym, "1m", count=300)
        if raw_5m.empty and raw_1m.empty:
            continue

        df_5m, form_5m = _split_closed_and_forming(raw_5m, 5, now_utc)
        df_1m, form_1m = _split_closed_and_forming(raw_1m, 1, now_utc)
        df_30m = fetch_cryptocom_candles(sym, "30m", count=150)
        if df_30m.empty:
            df_30m = _resample_closed(df_5m, "30min", 30, 5)
        else:
            df_30m = df_30m[df_30m["time"] + pd.Timedelta(minutes=30) <= now_utc].reset_index(drop=True)

        df_4h = fetch_cryptocom_candles(sym, "4h", count=150)
        if df_4h.empty:
            df_1h = fetch_cryptocom_candles(sym, "1h", count=300)
            if not df_1h.empty:
                df_1h = df_1h[df_1h["time"] + pd.Timedelta(minutes=60) <= now_utc].reset_index(drop=True)
                df_4h = _resample_closed(df_1h, "4h", 240, 60)
        else:
            df_4h = df_4h[df_4h["time"] + pd.Timedelta(minutes=240) <= now_utc].reset_index(drop=True)

        dfs = {
            "5m": _attach_htf_emas_and_atr(df_5m, 5, df_30m, df_4h),
            "1m": _attach_htf_emas_and_atr(df_1m, 1, df_30m, df_4h),
        }
        if (not dfs["5m"].empty) or (not dfs["1m"].empty):
            return dfs, {"5m": form_5m, "1m": form_1m}, f"Fallback:Crypto.com:{sym}"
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
        res = requests.get(TWELVE_DATA_URL, params=params, timeout=18)
        res.raise_for_status()
        values = res.json().get("values", [])
        if not values:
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
    except Exception:
        return _empty_df()


def _fetch_twelvedata_dual_bundle(symbol: str, api_key: str) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Optional[dict]], str]:
    now_utc = pd.Timestamp.now(tz="UTC").tz_localize(None)
    raw_1m = _fetch_twelvedata_series(symbol, "1min", 5000, api_key)
    if raw_1m.empty:
        return {"5m": _empty_df(), "1m": _empty_df()}, {"5m": None, "1m": None}, "NONE"

    df_1m, form_1m = _split_closed_and_forming(raw_1m, 1, now_utc)
    df_5m = _resample_closed(df_1m, "5min", 5, 1)
    df_30m = _resample_closed(df_1m, "30min", 30, 1)

    key = ("twelvedata", symbol, "4h")
    now_ep = time.time()
    cached = _HTF_CACHE.get(key)
    if cached is not None and (now_ep - cached[0]) < 1800 and len(cached[1]) >= EMA_PERIOD:
        df_4h = cached[1]
    else:
        raw_4h = _fetch_twelvedata_series(symbol, "4h", 100, api_key)
        df_4h = (
            raw_4h[raw_4h["time"] + pd.Timedelta(minutes=240) <= now_utc].reset_index(drop=True)
            if not raw_4h.empty else _resample_closed(df_1m, "4h", 240, 1)
        )
        if not df_4h.empty:
            _HTF_CACHE[key] = (now_ep, df_4h)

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
    if (not dfs["5m"].empty) or (not dfs["1m"].empty):
        return dfs, {"5m": form_5m, "1m": form_1m}, f"Fallback:TwelveData:{symbol}"
    return {"5m": _empty_df(), "1m": _empty_df()}, {"5m": None, "1m": None}, "NONE"


def _fetch_yahoo_candles(symbol: str, interval: str, range_str: str) -> pd.DataFrame:
    try:
        res = requests.get(
            YAHOO_CHART_URL.format(symbol=symbol),
            params={"interval": interval, "range": range_str},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=12,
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
    except Exception:
        return _empty_df()


def _fetch_yahoo_gold_dual_fallback(symbol: str) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Optional[dict]], str]:
    now_utc = pd.Timestamp.now(tz="UTC").tz_localize(None)
    raw_1m = _fetch_yahoo_candles(symbol, "1m", "2d")
    raw_5m = _fetch_yahoo_candles(symbol, "5m", "5d")
    df_1h = _fetch_yahoo_candles(symbol, "60m", "1mo")
    if (raw_5m.empty and raw_1m.empty) or df_1h.empty:
        return {"5m": _empty_df(), "1m": _empty_df()}, {"5m": None, "1m": None}, "NONE"

    df_1m, form_1m = _split_closed_and_forming(raw_1m, 1, now_utc)
    df_5m, form_5m = _split_closed_and_forming(raw_5m, 5, now_utc)
    df_1h = df_1h[df_1h["time"] + pd.Timedelta(minutes=60) <= now_utc].reset_index(drop=True)
    df_30m = _resample_closed(df_5m, "30min", 30, 5)
    df_4h = _resample_closed(df_1h, "4h", 240, 60)

    dfs = {
        "5m": _attach_htf_emas_and_atr(df_5m, 5, df_30m, df_4h).tail(300).reset_index(drop=True),
        "1m": _attach_htf_emas_and_atr(df_1m, 1, df_30m, df_4h).tail(300).reset_index(drop=True),
    }
    if (not dfs["5m"].empty) or (not dfs["1m"].empty):
        return dfs, {"5m": form_5m, "1m": form_1m}, f"Fallback:Yahoo:{symbol}"
    return {"5m": _empty_df(), "1m": _empty_df()}, {"5m": None, "1m": None}, "NONE"


def fetch_dual_market_data_for_pair(pair_name: str, allow_twelvedata: bool = True) -> Tuple[Dict[str, pd.DataFrame], Dict[str, Optional[dict]], str]:
    cfg = PAIRS_CONFIG[pair_name]
    notes = []

    if cfg["source"] == "coinbase":
        dfs, forming, src, note = _fetch_coinbase_dual_bundle(cfg["cb_product"])
        if src != "NONE":
            _LAST_FEED_NOTE[pair_name] = "OK"
            return dfs, forming, src
        notes.append(note)

    for tv_sym in cfg.get("tv_symbols", []):
        dfs, forming, src, note = _fetch_tv_dual_bundle(tv_sym)
        if src != "NONE":
            _LAST_FEED_NOTE[pair_name] = "OK" if not notes else f"Primary skipped: {notes[0]}"
            return dfs, forming, src
        notes.append(note)

    if not ENABLE_FALLBACK_FEED:
        _LAST_FEED_NOTE[pair_name] = " | ".join(notes)[:120]
        return {"5m": _empty_df(), "1m": _empty_df()}, {"5m": None, "1m": None}, "NONE"

    if cfg["source"] == "gold_spot":
        td_key = os.getenv("TWELVE_DATA_API_KEY", "").strip()
        if td_key and allow_twelvedata:
            dfs, forming, src = _fetch_twelvedata_dual_bundle(cfg["td_symbol"], td_key)
            if src != "NONE":
                _LAST_FEED_NOTE[pair_name] = (notes[0] if notes else "Primary unavailable")[:100]
                return dfs, forming, src

    dfs, forming, src = _fetch_cryptocom_dual_fallback(cfg["fallback_symbols"])
    if src != "NONE":
        _LAST_FEED_NOTE[pair_name] = (notes[0] if notes else "Primary unavailable")[:100]
        return dfs, forming, src

    if cfg.get("yahoo_symbol"):
        dfs, forming, src = _fetch_yahoo_gold_dual_fallback(cfg["yahoo_symbol"])
        if src != "NONE":
            _LAST_FEED_NOTE[pair_name] = (notes[0] if notes else "Primary unavailable")[:100]
            return dfs, forming, src

    _LAST_FEED_NOTE[pair_name] = " | ".join(notes)[:120]
    return {"5m": _empty_df(), "1m": _empty_df()}, {"5m": None, "1m": None}, "NONE"


# ==========================================================
# 4 CONFIRMATION PATTERNS (From Your Uploaded Screenshots)
#   BUY  : BULL_ENGULF (R->G) | POSITIVE_ENGULF (G->G)
#   SELL : BEAR_ENGULF (G->R) | NEGATIVE_ENGULF (R->R)
# ==========================================================
def check_4_engulfing_patterns(po: float, pc: float, o: float, c: float, h: float, l: float, side: str) -> Tuple[Optional[str], float]:
    body1 = abs(pc - po)
    body2 = abs(c - o)
    rng2 = max(h - l, 1e-9)

    if body1 <= 1e-9 or body2 <= 1e-9:
        return None, 0.0
    if (body2 / rng2) < MIN_ENGULF_BODY_RATIO:
        return None, 0.0

    ratio = round(body2 / body1, 2)
    gap_tol = body1 * ENGULF_GAP_TOL_PCT

    if side == "BUY":
        # 1. Bullish Engulfing (Red -> Green)
        if pc < po and c > o and o <= (pc + gap_tol) and c > po and body2 >= (MIN_OPP_BODY_MULT * body1):
            return "BULL_ENGULF (R->G)", ratio
        # 2. Positive Engulfing (Green -> Green)
        if pc > po and c > o and o >= po and c > pc and body2 >= (MIN_SAME_BODY_MULT * body1):
            return "POSITIVE_ENGULF (G->G)", ratio
    elif side == "SELL":
        # 3. Bearish Engulfing (Green -> Red)
        if pc > po and c < o and o >= (pc - gap_tol) and c < po and body2 >= (MIN_OPP_BODY_MULT * body1):
            return "BEAR_ENGULF (G->R)", ratio
        # 4. Negative Engulfing (Red -> Red)
        if pc < po and c < o and o <= po and c < pc and body2 >= (MIN_SAME_BODY_MULT * body1):
            return "NEGATIVE_ENGULF (R->R)", ratio

    return None, 0.0


# ==========================================================
# MULTI-CANDLE LEG TRACKER WITH EXACT START/END PRICE & TIME
# ==========================================================
def update_multi_candle_leg(row, leg_state: dict, min_move_body: float, move_seq: dict) -> Optional[dict]:
    """
    Tracks active body-to-body directional leg (first open -> last same-color close)
    plus exact start/end candle timestamps (UTC) for IST reporting in alerts.
      - Completed UP leg   -> DEMAND move (D1, D2, ...) copied in BEAR markets for SELL
      - Completed DOWN leg -> SUPPLY move (S1, S2, ...) copied in BULL markets for BUY
    """
    o, c = float(row["open"]), float(row["close"])
    h, l = float(row["high"]), float(row["low"])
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
            "ext_body_ts": ts_str,
            "ext_wick": h if active_dir == 1 else l,
            "start_ts": ts_str,
            "end_ts": ts_str,
            "bars": 1,
        })
        return None

    rev_th = max(atr * LEG_REV_ATR_MULT, float(min_move_body) * 0.25)
    completed_move = None

    if int(leg_state["active_dir"]) == 1:
        if c > o and c >= float(leg_state["last_same_close"]):
            leg_state["last_same_close"] = c
            leg_state["end_ts"] = ts_str
        if b_hi >= float(leg_state["ext_body"]):
            leg_state["ext_body"] = b_hi
            leg_state["ext_body_ts"] = ts_str
        leg_state["ext_wick"] = max(float(leg_state.get("ext_wick", h)), h)
        leg_state["bars"] = int(leg_state.get("bars", 1)) + 1

        if (float(leg_state["ext_body"]) - b_lo) >= rev_th:
            leg_low = float(leg_state["first_open"])
            leg_high = float(leg_state["last_same_close"])
            leg_sz = max(0.0, leg_high - leg_low)
            if leg_sz >= float(min_move_body):
                move_seq["D"] = int(move_seq.get("D", 0)) + 1
                completed_move = {
                    "id": f"D{move_seq['D']}",
                    "type": "DEMAND",
                    "created_ts": ts_str,
                    "start_ts": str(leg_state.get("start_ts", ts_str)),
                    "end_ts": str(leg_state.get("end_ts", ts_str)),
                    "start_price": round(leg_low, 2),
                    "end_price": round(leg_high, 2),
                    "bars": int(leg_state["bars"]),
                    "height": round(leg_sz, 2),
                    "leg_low": round(leg_low, 2),
                    "leg_high": round(leg_high, 2),
                    "used": False,
                    "touch_alerted": False,
                    "touch_anchor_ts": "",
                    "touch_alert_ts": "",
                }
            new_start = float(leg_state["ext_body"])
            new_start_ts = str(leg_state.get("ext_body_ts", ts_str))
            leg_state.update({
                "active_dir": -1,
                "first_open": new_start,
                "last_same_close": c if c < o else b_lo,
                "ext_body": b_lo,
                "ext_body_ts": ts_str,
                "ext_wick": l,
                "start_ts": new_start_ts,
                "end_ts": ts_str,
                "bars": 1,
            })
    else:
        if c < o and c <= float(leg_state["last_same_close"]):
            leg_state["last_same_close"] = c
            leg_state["end_ts"] = ts_str
        if b_lo <= float(leg_state["ext_body"]):
            leg_state["ext_body"] = b_lo
            leg_state["ext_body_ts"] = ts_str
        leg_state["ext_wick"] = min(float(leg_state.get("ext_wick", l)), l)
        leg_state["bars"] = int(leg_state.get("bars", 1)) + 1

        if (b_hi - float(leg_state["ext_body"])) >= rev_th:
            leg_high = float(leg_state["first_open"])
            leg_low = float(leg_state["last_same_close"])
            leg_sz = max(0.0, leg_high - leg_low)
            if leg_sz >= float(min_move_body):
                move_seq["S"] = int(move_seq.get("S", 0)) + 1
                completed_move = {
                    "id": f"S{move_seq['S']}",
                    "type": "SUPPLY",
                    "created_ts": ts_str,
                    "start_ts": str(leg_state.get("start_ts", ts_str)),
                    "end_ts": str(leg_state.get("end_ts", ts_str)),
                    "start_price": round(leg_high, 2),
                    "end_price": round(leg_low, 2),
                    "bars": int(leg_state["bars"]),
                    "height": round(leg_sz, 2),
                    "leg_high": round(leg_high, 2),
                    "leg_low": round(leg_low, 2),
                    "used": False,
                    "touch_alerted": False,
                    "touch_anchor_ts": "",
                    "touch_alert_ts": "",
                }
            new_start = float(leg_state["ext_body"])
            new_start_ts = str(leg_state.get("ext_body_ts", ts_str))
            leg_state.update({
                "active_dir": 1,
                "first_open": new_start,
                "last_same_close": c if c > o else b_hi,
                "ext_body": b_hi,
                "ext_body_ts": ts_str,
                "ext_wick": h,
                "start_ts": new_start_ts,
                "end_ts": ts_str,
                "bars": 1,
            })

    return completed_move


# ==========================================================
# COPY-MATCH ENGINE:
#   BULL trend -> Copy SUPPLY (down leg) on DN pullback -> BUY
#   BEAR trend -> Copy DEMAND (up leg)   on UP pullback -> SELL
# ==========================================================
def match_copy_zone(
    moves: list,
    leg_state: dict,
    side: str,
    probe_px: float,
    close_px: float,
    bar_ts_str: str,
    require_hold: bool = True,
    ignore_touch_alerted: bool = False,
) -> Optional[dict]:
    if not moves or not leg_state or "active_dir" not in leg_state:
        return None

    is_buy = (side == "BUY")
    active_dir = int(leg_state["active_dir"])
    if (is_buy and active_dir != -1) or ((not is_buy) and active_dir != 1):
        return None

    anchor = float(leg_state["first_open"])
    anchor_ts = str(leg_state.get("start_ts", ""))
    ext_wick = float(leg_state.get("ext_wick", probe_px))

    if is_buy:
        cur_wick = min(ext_wick, float(probe_px))
        dist = anchor - cur_wick
    else:
        cur_wick = max(ext_wick, float(probe_px))
        dist = cur_wick - anchor

    if dist <= 0:
        return None

    max_ratio = QFL_MAX + WICK_TOL
    bar_dt = pd.to_datetime(bar_ts_str)
    best = None
    best_score = 999.0

    for m in reversed(moves):
        if m.get("used", False):
            continue
        if ignore_touch_alerted and m.get("touch_alerted", False) and m.get("touch_anchor_ts", "") == anchor_ts:
            continue
        if pd.to_datetime(m.get("created_ts", "")) >= bar_dt:
            continue

        ref_h = float(m.get("height", 0.0))
        if ref_h <= 0:
            continue

        ratio = dist / ref_h
        if not (QFL_MIN <= ratio <= max_ratio):
            continue

        if is_buy:
            z_top = anchor - QFL_MIN * ref_h
            z_bot = anchor - QFL_MAX * ref_h
            sweep_bot = anchor - max_ratio * ref_h
            probe_ok = (float(probe_px) <= z_top) and (float(probe_px) >= sweep_bot)
            hold_ok = (float(close_px) >= z_bot) if require_hold else True
        else:
            z_bot = anchor + QFL_MIN * ref_h
            z_top = anchor + QFL_MAX * ref_h
            sweep_top = anchor + max_ratio * ref_h
            probe_ok = (float(probe_px) >= z_bot) and (float(probe_px) <= sweep_top)
            hold_ok = (float(close_px) <= z_top) if require_hold else True

        if probe_ok and hold_ok:
            score = abs(ratio - 1.0)
            if score < best_score:
                best_score = score
                start_px = float(m.get("start_price", m.get("leg_high", 0.0) if is_buy else m.get("leg_low", 0.0)))
                end_px = float(m.get("end_price", m.get("leg_low", 0.0) if is_buy else m.get("leg_high", 0.0)))
                best = {
                    "move_obj": m,
                    "id": str(m.get("id", "")),
                    "move_type": str(m.get("type", "SUPPLY" if is_buy else "DEMAND")),
                    "side": side,
                    "move_size": round(ref_h, 2),
                    "bars": int(m.get("bars", 1)),
                    "start_price": round(start_px, 2),
                    "end_price": round(end_px, 2),
                    "start_ts": str(m.get("start_ts", "")),
                    "end_ts": str(m.get("end_ts", "")),
                    "anchor": round(anchor, 2),
                    "anchor_ts": anchor_ts,
                    "bottom": round(z_bot, 2),
                    "top": round(z_top, 2),
                    "ratio": round(ratio, 3),
                }

    return best


def get_active_copy_preview(tst: dict, trend_lbl: str) -> str:
    leg = tst.get("leg_state", {})
    if not leg or "active_dir" not in leg:
        return "--"
    active_dir = int(leg["active_dir"])
    anchor = float(leg["first_open"])
    anchor_ts = str(leg.get("start_ts", ""))
    ext_wick = float(leg.get("ext_wick", anchor))

    if trend_lbl == "BULL":
        if active_dir != -1:
            return "Wait DN pullback"
        moves = [m for m in tst.get("supply_moves", []) if not m.get("used", False)]
        if not moves:
            return "No Supply(S)"
        for m in reversed(moves):
            if m.get("touch_alerted", False) and m.get("touch_anchor_ts", "") == anchor_ts:
                rh = float(m["height"])
                return f"ON ZONE BUY {m['id']} {anchor - QFL_MAX * rh:.1f}-{anchor - QFL_MIN * rh:.1f}"
        valid = []
        for m in moves:
            rh = float(m["height"])
            if ext_wick >= anchor - (QFL_MAX + WICK_TOL) * rh:
                valid.append((abs((anchor - ext_wick) / rh - 1.0), m, rh))
        if not valid:
            return "S breached"
        valid.sort(key=lambda x: x[0])
        _, bm, brh = valid[0]
        return f"BUY {bm['id']}: {anchor - QFL_MAX * brh:.1f}-{anchor - QFL_MIN * brh:.1f}"

    if trend_lbl == "BEAR":
        if active_dir != 1:
            return "Wait UP pullback"
        moves = [m for m in tst.get("demand_moves", []) if not m.get("used", False)]
        if not moves:
            return "No Demand(D)"
        for m in reversed(moves):
            if m.get("touch_alerted", False) and m.get("touch_anchor_ts", "") == anchor_ts:
                rh = float(m["height"])
                return f"ON ZONE SELL {m['id']} {anchor + QFL_MIN * rh:.1f}-{anchor + QFL_MAX * rh:.1f}"
        valid = []
        for m in moves:
            rh = float(m["height"])
            if ext_wick <= anchor + (QFL_MAX + WICK_TOL) * rh:
                valid.append((abs((ext_wick - anchor) / rh - 1.0), m, rh))
        if not valid:
            return "D breached"
        valid.sort(key=lambda x: x[0])
        _, bm, brh = valid[0]
        return f"SELL {bm['id']}: {anchor + QFL_MIN * brh:.1f}-{anchor + QFL_MAX * brh:.1f}"

    return "MIXED (Skip)"


def check_signal_on_bar(row, prev_row, tst: dict) -> Tuple[Optional[str], Optional[dict]]:
    """
    BULL trend -> Supply Copy-Match on DN pullback + (BULL_ENGULF R->G or POSITIVE_ENGULF G->G) -> BUY
    BEAR trend -> Demand Copy-Match on UP pullback + (BEAR_ENGULF G->R or NEGATIVE_ENGULF R->R) -> SELL
    """
    close = float(row["close"])
    open_ = float(row["open"])
    high = float(row["high"])
    low = float(row["low"])
    p_open = float(prev_row["open"])
    p_close = float(prev_row["close"])
    p_high = float(prev_row["high"])
    p_low = float(prev_row["low"])
    bar_ts_str = str(row["time"])

    trend_bull = (close > float(row["ema_30m"])) and (close > float(row["ema_4h"]))
    trend_bear = (close < float(row["ema_30m"])) and (close < float(row["ema_4h"]))

    if trend_bull:
        pat_name, pat_ratio = check_4_engulfing_patterns(p_open, p_close, open_, close, high, low, "BUY")
        if not pat_name:
            return None, None
        matched = match_copy_zone(
            moves=tst.get("supply_moves", []),
            leg_state=tst.get("leg_state", {}),
            side="BUY",
            probe_px=min(low, p_low),
            close_px=close,
            bar_ts_str=bar_ts_str,
            require_hold=True,
        )
        if matched is not None:
            matched["pattern"] = pat_name
            matched["pat_ratio"] = pat_ratio
            return "BUY", matched
        return None, None

    if trend_bear:
        pat_name, pat_ratio = check_4_engulfing_patterns(p_open, p_close, open_, close, high, low, "SELL")
        if not pat_name:
            return None, None
        matched = match_copy_zone(
            moves=tst.get("demand_moves", []),
            leg_state=tst.get("leg_state", {}),
            side="SELL",
            probe_px=max(high, p_high),
            close_px=close,
            bar_ts_str=bar_ts_str,
            require_hold=True,
        )
        if matched is not None:
            matched["pattern"] = pat_name
            matched["pat_ratio"] = pat_ratio
            return "SELL", matched
        return None, None

    return None, None
