import os
import time
import requests
import ccxt
import numpy as np
import pandas as pd

# --- Configuration ---
SYMBOL = "BTC/USDT"
TIMEFRAME = "15m"
RR_RATIO = 2.0
SL_ATR_MULT = 1.5
ROUND_TRIP_FEE_PCT = 0.0012   # ~0.12% estimate (exchange/tier ke hisaab se badal sakta hai)
LOOKAHEAD_BARS = 48           # 15m x 48 = 12 ghante max hold time
ZONE_PCT = 0.009              # ~0.9% demand/supply zone tolerance
MIN_BODY_RATIO = 0.30         # Engulfing candle ki minimum body ratio

FEATURE_COLS = [
    "body_ratio", "upper_wick", "lower_wick", "is_bullish",
    "dist_ema20_pct", "atr_pct", "vol_ratio", "rsi_14",
    "dist_demand_pct", "dist_supply_pct", "bias_1h", "bias_4h", "hour"
]

def get_exchange():
    # KuCoin public OHLCV cloud servers par generally bina block hue kaam karta hai
    return ccxt.kucoin({"enableRateLimit": True})

def fetch_ohlcv_df(exchange, symbol, timeframe, total_candles=None, limit=1000):
    if total_candles is None:
        rows = exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
        df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        return df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)

    tf_ms = exchange.parse_timeframe(timeframe) * 1000
    since = exchange.milliseconds() - (total_candles * tf_ms)
    all_rows = []
    last_ts = 0

    while len(all_rows) < total_candles:
        rows = exchange.fetch_ohlcv(symbol, timeframe, since=since, limit=limit)
        if not rows or rows[-1][0] <= last_ts:
            break
        all_rows.extend(rows)
        last_ts = rows[-1][0]
        since = last_ts + tf_ms
        time.sleep(0.25)

    df = pd.DataFrame(all_rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    return df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)

def _htf_bias(htf_df, col_name):
    h = htf_df.copy().sort_values("timestamp")
    ema20 = h["close"].ewm(span=20, adjust=False).mean()
    ema50 = h["close"].ewm(span=50, adjust=False).mean()
    # shift(1): sirf COMPLETED higher-timeframe candle ka bias (no lookahead bias)
    h[col_name] = np.where(ema20 > ema50, 1, -1)
    h[col_name] = h[col_name].shift(1)
    return h[["timestamp", col_name]].dropna().reset_index(drop=True)

def build_features_and_signals(df, df_1h, df_4h, require_htf=True):
    d = df.copy().sort_values("timestamp").reset_index(drop=True)

    # 1. Candle structure
    d["body"] = (d["close"] - d["open"]).abs()
    d["range"] = (d["high"] - d["low"]) + 1e-9
    d["body_ratio"] = d["body"] / d["range"]
    d["upper_wick"] = (d["high"] - d[["open", "close"]].max(axis=1)) / d["range"]
    d["lower_wick"] = (d[["open", "close"]].min(axis=1) - d["low"]) / d["range"]
    d["is_bullish"] = (d["close"] > d["open"]).astype(int)

    # 2. Trend, Volatility, Volume & RSI (pure pandas)
    ema20 = d["close"].ewm(span=20, adjust=False).mean()
    d["dist_ema20_pct"] = (d["close"] - ema20) / d["close"]

    tr = pd.concat([
        d["high"] - d["low"],
        (d["high"] - d["close"].shift(1)).abs(),
        (d["low"] - d["close"].shift(1)).abs()
    ], axis=1).max(axis=1)
    d["atr"] = tr.rolling(14).mean()
    d["atr_pct"] = d["atr"] / d["close"]
    d["vol_ratio"] = d["volume"] / (d["volume"].rolling(20).mean() + 1e-9)

    delta = d["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    d["rsi_14"] = 100 - (100 / (1 + gain / (loss + 1e-9)))
    d["hour"] = d["timestamp"].dt.hour

    # 3. Rolling Demand/Supply Zones (shifted by 1 taaki current candle apna zone na banaye)
    swing_low = d["low"].rolling(48).min().shift(1)
    swing_high = d["high"].rolling(48).max().shift(1)
    d["dist_demand_pct"] = (d["low"] - swing_low) / (swing_low + 1e-9)
    d["dist_supply_pct"] = (swing_high - d["high"]) / (swing_high + 1e-9)

    near_demand = (d["low"] <= swing_low * (1 + ZONE_PCT)) & (d["low"] >= swing_low * (1 - ZONE_PCT * 0.5))
    near_supply = (d["high"] >= swing_high * (1 - ZONE_PCT)) & (d["high"] <= swing_high * (1 + ZONE_PCT * 0.5))

    # 4. Engulfing Confirmation
    po, pc = d["open"].shift(1), d["close"].shift(1)
    bull_engulf = (d["close"] > d["open"]) & (pc < po) & (d["close"] >= po) & (d["open"] <= pc) & (d["body_ratio"] >= MIN_BODY_RATIO)
    bear_engulf = (d["close"] < d["open"]) & (pc > po) & (d["close"] <= po) & (d["open"] >= pc) & (d["body_ratio"] >= MIN_BODY_RATIO)

    # 5. Completed HTF Bias merge
    d = pd.merge_asof(d, _htf_bias(df_1h, "bias_1h"), on="timestamp", direction="backward")
    d = pd.merge_asof(d, _htf_bias(df_4h, "bias_4h"), on="timestamp", direction="backward")
    d["bias_1h"] = d["bias_1h"].fillna(0).astype(int)
    d["bias_4h"] = d["bias_4h"].fillna(0).astype(int)

    # 6. Primary Strategy Signals (Apni custom strategy yahan jod sakte hain)
    if require_htf:
        d["sig_long"] = (near_demand & bull_engulf & (d["bias_1h"] == 1) & (d["bias_4h"] == 1)).astype(int)
        d["sig_short"] = (near_supply & bear_engulf & (d["bias_1h"] == -1) & (d["bias_4h"] == -1)).astype(int)
    else:
        d["sig_long"] = (near_demand & bull_engulf).astype(int)
        d["sig_short"] = (near_supply & bear_engulf).astype(int)

    return d

def calc_sl_tp(row, side, rr=RR_RATIO, sl_atr_mult=SL_ATR_MULT, fee_pct=ROUND_TRIP_FEE_PCT):
    entry = float(row["close"])
    sl_dist = max(float(sl_atr_mult * row["atr"]), entry * 0.003)  # Min 0.3% SL buffer
    if side == "LONG":
        sl, tp = entry - sl_dist, entry + rr * sl_dist
    else:
        sl, tp = entry + sl_dist, entry - rr * sl_dist
    sl_pct = sl_dist / entry
    fee_r = fee_pct / sl_pct
    return entry, sl, tp, sl_pct, fee_r

def send_telegram(msg):
    token = os.getenv("TELEGRAM_TOKEN", "")
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "")
    if not token or not chat_id:
        print("[TELEGRAM DRY-RUN]\n" + msg)
        return
    try:
        url = f"https://api.telegram.org/bot{token}/sendMessage"
        requests.post(url, json={"chat_id": chat_id, "text": msg}, timeout=10)
    except Exception as e:
        print("Telegram send error:", e)
