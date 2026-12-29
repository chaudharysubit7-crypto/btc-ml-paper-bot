import os
import time
from typing import Optional, Tuple
import requests
import pandas as pd

# ==========================================================
# SHARED ACCOUNT & STRATEGY PARAMETERS (BTC/USD + XAU/USD)
# ==========================================================
TIMEFRAME = "5m"
TF_MINUTES = 5

START_CAPITAL = 200.0          # Shared starting paper capital ($)
FIXED_RISK_USD = 5.0           # Fixed $5 risk per trade
DAILY_LOSS_LIMIT = 20.0        # -$20 shared max daily loss (IST day)
MAX_ACTIVE_ZONES = 3           # Last 3 unused single-use zones PER PAIR
QFL_RATIO = 0.89               # Grey box: 0.89 to 1.00

RR_TARGET = 2.0                # Fixed 1:2 RR ($10 profit target, no trailing)
MAX_HOLD_BARS = 120            # 120 x 5m = 10 hours max hold timeout
MAX_OPEN_PER_PAIR = 1          # Max 1 open trade per pair
MAX_TOTAL_OPEN_TRADES = 2      # Max 2 open trades total (BTC + XAU)
EMA_PERIOD = 20                # 30m & 4H EMA20 trend filter

PAIRS_CONFIG = {
    "BTC/USD": {
        "code": "BTC",
        "source": "cryptocom",
        "symbols": ["BTC_USDT", "BTC_USD"],
        "min_move_body": 150.0,   # $150+ 5m body impulse
        "base_sl_pct": 0.0016,    # 0.16% base SL
        "min_sl_pct": 0.0012,     # 0.12% min SL
        "max_sl_pct": 0.0020,     # 0.20% max SL
        "sl_step": 0.0002,        # +/-0.02% step
    },
    "XAU/USD": {
        "code": "XAU",
        "source": "gold",         # TwelveData XAU/USD -> Crypto.com PAXG_USDT -> Yahoo GC=F
        "td_symbol": "XAU/USD",
        "proxy_symbols": ["PAXG_USDT", "PAXG_USD"],
        "yahoo_symbol": "GC=F",
        "min_move_body": 5.0,     # $5.00+ (50 pips) 5m Gold body impulse
        "base_sl_pct": 0.0010,    # 0.10% base SL
        "min_sl_pct": 0.0007,     # 0.07% min SL
        "max_sl_pct": 0.0015,     # 0.15% max SL
        "sl_step": 0.0001,        # +/-0.01% step
    },
}

CRYPTO_COM_URL = "https://api.crypto.com/exchange/v1/public/get-candlestick"
TWELVE_DATA_URL = "https://api.twelvedata.com/time_series"
YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"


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
    """Updates a single live Telegram dashboard message (mode='EDIT') or sends a new one (mode='NEW')."""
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
        if resp.status_code == 200:
            return int(message_id)
        if "message is not modified" in resp.text.lower():
            return int(message_id)
        # Message deleted / too old -> send a fresh dashboard message
        new_id = send_telegram(message)
        return new_id if new_id is not None else message_id
    except Exception as e:
        print(f"[WARN] Telegram edit failed: {e}")
        return message_id


def _empty_df() -> pd.DataFrame:
    return pd.DataFrame(columns=["time", "open", "high", "low", "close", "volume"])


def _extract_closed_and_forming(raw_5m: pd.DataFrame, now_utc: pd.Timestamp) -> Tuple[pd.DataFrame, Optional[dict]]:
    if raw_5m.empty:
        return _empty_df(), None
    is_closed = raw_5m["time"] + pd.Timedelta(minutes=TF_MINUTES) <= now_utc
    closed_df = raw_5m[is_closed].reset_index(drop=True)
    open_df = raw_5m[~is_closed].reset_index(drop=True)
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


def _attach_htf_emas(df_5m: pd.DataFrame, df_30m: pd.DataFrame, df_4h: pd.DataFrame) -> pd.DataFrame:
    if len(df_5m) < 30 or len(df_30m) < EMA_PERIOD or len(df_4h) < EMA_PERIOD:
        return _empty_df()

    base = df_5m.sort_values("time").reset_index(drop=True).copy()
    base["bar_close_ts"] = base["time"] + pd.Timedelta(minutes=TF_MINUTES)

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


def _fetch_cryptocom_bundle(symbols: list) -> Tuple[pd.DataFrame, Optional[dict], str]:
    now_utc = pd.Timestamp.now(tz="UTC").tz_localize(None)
    for sym in symbols:
        raw_5m = fetch_cryptocom_candles(sym, TIMEFRAME, count=300)
        if raw_5m.empty:
            continue
        df_5m, forming = _extract_closed_and_forming(raw_5m, now_utc)
        if len(df_5m) < 30:
            continue

        df_30m = fetch_cryptocom_candles(sym, "30m", count=150)
        if df_30m.empty:
            df_30m = _resample_closed(df_5m, "30min", 30, TF_MINUTES)
        else:
            df_30m = df_30m[df_30m["time"] + pd.Timedelta(minutes=30) <= now_utc].reset_index(drop=True)

        df_4h = fetch_cryptocom_candles(sym, "4h", count=150)
        if df_4h.empty:
            df_1h = fetch_cryptocom_candles(sym, "1h", count=300)
            df_1h = df_1h[df_1h["time"] + pd.Timedelta(minutes=60) <= now_utc].reset_index(drop=True)
            df_4h = _resample_closed(df_1h, "4h", 240, 60)
        else:
            df_4h = df_4h[df_4h["time"] + pd.Timedelta(minutes=240) <= now_utc].reset_index(drop=True)

        merged = _attach_htf_emas(df_5m, df_30m, df_4h)
        if not merged.empty:
            return merged, forming, f"Crypto.com:{sym}"
    return _empty_df(), None, "NONE"


def _fetch_twelvedata_bundle(symbol: str, api_key: str) -> Tuple[pd.DataFrame, Optional[dict], str]:
    now_utc = pd.Timestamp.now(tz="UTC").tz_localize(None)
    params = {
        "symbol": symbol,
        "interval": "5min",
        "outputsize": 2500,
        "timezone": "UTC",
        "apikey": api_key,
    }
    try:
        res = requests.get(TWELVE_DATA_URL, params=params, timeout=20)
        res.raise_for_status()
        payload = res.json()
        values = payload.get("values", [])
        if not values:
            print(f"[WARN] Twelve Data empty for {symbol}: {payload.get('message', '')}")
            return _empty_df(), None, "NONE"

        raw_5m = pd.DataFrame(values)
        raw_5m["time"] = pd.to_datetime(raw_5m["datetime"], utc=True).dt.tz_localize(None)
        for col in ("open", "high", "low", "close"):
            raw_5m[col] = pd.to_numeric(raw_5m[col], errors="coerce").astype(float)
        raw_5m["volume"] = pd.to_numeric(raw_5m.get("volume", 0.0), errors="coerce").fillna(0.0).astype(float)
        raw_5m = (
            raw_5m[["time", "open", "high", "low", "close", "volume"]]
            .dropna()
            .drop_duplicates(subset=["time"])
            .sort_values("time")
            .reset_index(drop=True)
        )
        df_5m, forming = _extract_closed_and_forming(raw_5m, now_utc)
        if len(df_5m) < 30:
            return _empty_df(), None, "NONE"

        df_30m = _resample_closed(df_5m, "30min", 30, TF_MINUTES)
        df_4h = _resample_closed(df_5m, "4h", 240, TF_MINUTES)
        merged = _attach_htf_emas(df_5m, df_30m, df_4h)
        if not merged.empty:
            return merged.tail(300).reset_index(drop=True), forming, f"TwelveData:{symbol}"
    except Exception as e:
        print(f"[WARN] Twelve Data error ({symbol}): {e}")
    return _empty_df(), None, "NONE"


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


def _fetch_yahoo_gold_bundle(symbol: str) -> Tuple[pd.DataFrame, Optional[dict], str]:
    now_utc = pd.Timestamp.now(tz="UTC").tz_localize(None)
    raw_5m = _fetch_yahoo_candles(symbol, "5m", "5d")
    df_1h = _fetch_yahoo_candles(symbol, "60m", "1mo")
    if raw_5m.empty or df_1h.empty:
        return _empty_df(), None, "NONE"
    df_5m, forming = _extract_closed_and_forming(raw_5m, now_utc)
    df_1h = df_1h[df_1h["time"] + pd.Timedelta(minutes=60) <= now_utc].reset_index(drop=True)
    df_30m = _resample_closed(df_5m, "30min", 30, TF_MINUTES)
    df_4h = _resample_closed(df_1h, "4h", 240, 60)
    merged = _attach_htf_emas(df_5m, df_30m, df_4h)
    if not merged.empty:
        return merged.tail(300).reset_index(drop=True), forming, f"Yahoo:{symbol}"
    return _empty_df(), None, "NONE"


def fetch_market_data_for_pair(pair_name: str, allow_twelvedata: bool = True) -> Tuple[pd.DataFrame, Optional[dict], str]:
    cfg = PAIRS_CONFIG[pair_name]
    if cfg["source"] == "cryptocom":
        return _fetch_cryptocom_bundle(cfg["symbols"])

    # Gold (XAU/USD): 1. TwelveData Spot (if key set) -> 2. Crypto.com PAXG -> 3. Yahoo GC=F
    td_key = os.getenv("TWELVE_DATA_API_KEY", "").strip()
    if td_key:
        if not allow_twelvedata:
            return _empty_df(), None, "THROTTLED"
        df, forming, src = _fetch_twelvedata_bundle(cfg["td_symbol"], td_key)
        if not df.empty:
            return df, forming, src

    df, forming, src = _fetch_cryptocom_bundle(cfg["proxy_symbols"])
    if not df.empty:
        return df, forming, src

    return _fetch_yahoo_gold_bundle(cfg["yahoo_symbol"])


def detect_impulse_zone(row, min_move_body: float) -> Optional[dict]:
    """Detects body-to-body impulse candle and returns QFL 0.89-1.00 zone."""
    o, c = float(row["open"]), float(row["close"])
    body_low = min(o, c)
    body_high = max(o, c)
    body_size = body_high - body_low

    if body_size < float(min_move_body):
        return None

    if c > o:
        qfl_top = body_high
        qfl_bottom = body_low + QFL_RATIO * body_size
        zone_type = "BEARISH"
    else:
        qfl_bottom = body_low
        qfl_top = body_high - QFL_RATIO * body_size
        zone_type = "BULLISH"

    return {
        "created_ts": str(row["time"]),
        "type": zone_type,
        "top": round(qfl_top, 2),
        "bottom": round(qfl_bottom, 2),
        "move_size": round(body_size, 2),
        "used": False,
    }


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
