import os
import time
import requests
import numpy as np
import pandas as pd
import ccxt

# ==========================================================
# CORE STRATEGY & RISK SETTINGS
# ==========================================================
SYMBOL = "BTC/USD"
TIMEFRAME = "5m"
TF_MINUTES = 5

STARTING_BALANCE = 100.0
TP1_RR = 2.0                  # 1:2 RR partial booking target
TP1_CLOSE_PCT = 0.50          # TP1 par 50% book, 50% runner
TP2_RR = 3.0                  # Runner final target (1:3 RR)
BE_TRIGGER_R = 1.0            # +1.0R par SL breakeven shift
BE_LOCK_R = 0.10              # BE shift ke baad +0.10R lock
RUNNER_LOCK_R = 0.50          # TP1 ke baad runner SL +0.50R lock
LOOKAHEAD_BARS = 72           # 72 x 5m = 6 ghante max hold timeout

# Chart-based 7-Stage Lot / Risk Mode:
# "min" = lower bound ($4 at $100, $8 at $200, $30 at $1000...) [Recommended]
# "mid" = midpoint    ($6 at $100, $10 at $200, $35 at $1000...)
# "max" = upper bound ($8 at $100, $12 at $200, $40 at $1000...)
LOT_PLAN_MODE = "min"

# Body-to-Body $ Copy & QFL Settings
MIN_MOVE_USD = 120.0          # Minimum USD body-to-body leg size
QFL_MIN = 0.85                # Matched move ratio min
QFL_MAX = 1.08                # Matched move ratio max
LEG_REV_ATR_MULT = 1.25       # Leg reversal detection sensitivity
COOLDOWN_BARS = 3             # Lagatar duplicate signals rokne ke liye

# MMC 1 CP & 2 CP Confirmation Settings (MMC_CP_Confirmations.pdf)
CP1_MIN_WICK_TO_BODY = 0.75   # Rejection wick >= 0.75x candle body
CP1_MIN_WICK_PCT = 0.35       # Dominant wick >= 35% of candle range
CP1_MAX_OPP_WICK_PCT = 0.18   # Opposite wick <= 18% of candle range
CP1_MIN_BODY_PCT = 0.12       # Solid body >= 12% of range (pure doji filter)

CP2_ENGULF_MULT = 1.05        # Candle 2 body >= 1.05x Candle 1 body
CP2_MIN_BODY_PCT = 0.50       # Candle 2 solid body >= 50% of range
CP2_STRICT_WICK_BREAK = True  # True: close Candle 1 ke wick ke paar (False: body ke paar)

# Stop Loss Clamps
SL_BUFFER_ATR = 0.20
MIN_SL_PCT = 0.0025           # Min 0.25% SL distance (CoinSwitch fee guard)
MAX_SL_PCT = 0.0150           # Max 1.50% SL distance

# ==========================================================
# COINSWITCH PRO BTC FUTURES FEE SETTINGS (2026 base rates)
# ==========================================================
COINSWITCH_MAKER_FEE = 0.00024   # 0.024% per side
COINSWITCH_TAKER_FEE = 0.00065   # 0.065% per side
GST_RATE = 0.18                  # 18% GST on exchange service fees
INCLUDE_GST = True
SLIPPAGE_RT_PCT = 0.0002         # 0.02% round-trip slippage buffer (0.0 to disable)

# Options: "maker_taker" (limit entry + SL/market exit)
#          "taker_taker" (market entry + market/SL exit)
#          "maker_maker" (limit entry + limit exit)
COINSWITCH_EXEC_MODE = "maker_taker"

FEATURE_COLS = [
    "engulf_mult", "rsi_14", "body_ratio", "hour_utc",
    "squeeze_ratio", "vol_ratio", "matched_h_usd", "qfl_ratio",
    "cur_leg_bars", "bias_1h", "bias_4h", "atr_pct",
    "ema_dist_pct", "wick_ratio",
]


def get_coinswitch_rt_fee_pct(mode: str = COINSWITCH_EXEC_MODE, include_gst: bool = INCLUDE_GST) -> float:
    if mode == "taker_taker":
        base_rt = COINSWITCH_TAKER_FEE + COINSWITCH_TAKER_FEE
    elif mode == "maker_taker":
        base_rt = COINSWITCH_MAKER_FEE + COINSWITCH_TAKER_FEE
    elif mode == "maker_maker":
        base_rt = COINSWITCH_MAKER_FEE + COINSWITCH_MAKER_FEE
    else:
        raise ValueError(f"Unknown COINSWITCH_EXEC_MODE: {mode}")
    return base_rt * (1.0 + GST_RATE) if include_gst else base_rt


def calc_coinswitch_fee_r(
    entry: float,
    sl_dist: float,
    mode: str = COINSWITCH_EXEC_MODE,
    include_gst: bool = INCLUDE_GST,
    slippage_rt: float = SLIPPAGE_RT_PCT,
) -> float:
    if entry <= 0 or sl_dist <= 0:
        return 0.0
    fee_rt = get_coinswitch_rt_fee_pct(mode=mode, include_gst=include_gst)
    sl_pct = sl_dist / entry
    return (fee_rt + slippage_rt) / sl_pct


def send_telegram(message: str) -> bool:
    token = os.getenv("TELEGRAM_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        print("[WARN] TELEGRAM_TOKEN / TELEGRAM_CHAT_ID missing; message skipped.")
        return False
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        resp = requests.post(url, json={"chat_id": chat_id, "text": message}, timeout=15)
        if resp.status_code != 200:
            print(f"[WARN] Telegram HTTP {resp.status_code}: {resp.text[:200]}")
            return False
        return True
    except Exception as e:
        print(f"[WARN] Telegram send failed: {e}")
        return False


def get_exchange():
    return ccxt.coinbase({"enableRateLimit": True})


def _tf_to_ms(timeframe: str) -> int:
    unit = timeframe[-1]
    val = int(timeframe[:-1])
    mult = {"m": 60_000, "h": 3_600_000, "d": 86_400_000}
    if unit not in mult:
        raise ValueError(f"Unsupported timeframe: {timeframe}")
    return val * mult[unit]


def _empty_ohlcv_df() -> pd.DataFrame:
    return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])


def _resample_1h_to_4h(df_1h: pd.DataFrame) -> pd.DataFrame:
    if df_1h.empty:
        return _empty_ohlcv_df()
    res = (
        df_1h.set_index("timestamp")
        .resample("4h", label="left", closed="left")
        .agg({
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        })
        .dropna()
        .reset_index()
    )
    for col in ("open", "high", "low", "close", "volume"):
        res[col] = res[col].astype(float)
    return res


def fetch_ohlcv_df(ex, symbol: str, timeframe: str, total_candles: int = None, limit: int = 300) -> pd.DataFrame:
    target = int(total_candles) if total_candles is not None else int(limit)
    req_limit = min(int(limit), 300)

    # Coinbase 4h granularity error se bachne ke liye 1h se resample
    if timeframe == "4h":
        tfs = getattr(ex, "timeframes", None) or {}
        if "4h" not in tfs:
            df_1h = fetch_ohlcv_df(ex, symbol, "1h", total_candles=target * 4 + 8, limit=req_limit)
            return _resample_1h_to_4h(df_1h).tail(target).reset_index(drop=True)

    tf_ms = _tf_to_ms(timeframe)
    collected = []
    oldest_ms = None
    max_pages = (target // max(req_limit, 1)) + 5

    for page in range(max_pages):
        try:
            if oldest_ms is None:
                batch = ex.fetch_ohlcv(symbol, timeframe=timeframe, limit=min(target, req_limit))
            else:
                since = oldest_ms - req_limit * tf_ms
                batch = ex.fetch_ohlcv(symbol, timeframe=timeframe, since=since, limit=req_limit)
        except Exception as e:
            if page == 0 and timeframe == "4h":
                print(f"[WARN] Direct 4h fetch failed ({e}); resampling from 1h.")
                df_1h = fetch_ohlcv_df(ex, symbol, "1h", total_candles=target * 4 + 8, limit=req_limit)
                return _resample_1h_to_4h(df_1h).tail(target).reset_index(drop=True)
            print(f"[WARN] fetch_ohlcv {timeframe} page {page} failed: {e}")
            time.sleep(1.0)
            if page == 0:
                break
            continue

        if not batch:
            break

        if oldest_ms is not None:
            batch = [row for row in batch if row[0] < oldest_ms]
            if not batch:
                break

        collected.extend(batch)
        batch_min = min(row[0] for row in batch)
        if oldest_ms is not None and batch_min >= oldest_ms:
            break
        oldest_ms = batch_min

        if len(collected) >= target:
            break
        time.sleep(0.25)

    if not collected:
        return _empty_ohlcv_df()

    df = pd.DataFrame(collected, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True).dt.tz_localize(None)
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)
    df = df.dropna().reset_index(drop=True)
    return df.tail(target).reset_index(drop=True)


def _compute_htf_bias(htf_df: pd.DataFrame, hours: int, col_name: str) -> pd.DataFrame:
    if htf_df is None or htf_df.empty:
        return pd.DataFrame(columns=["htf_close_ts", col_name])
    h = htf_df.sort_values("timestamp").copy()
    ema20 = h["close"].ewm(span=20, adjust=False).mean()
    ema50 = h["close"].ewm(span=50, adjust=False).mean()
    h[col_name] = np.where(ema20 > ema50, 1.0, np.where(ema20 < ema50, -1.0, 0.0))
    # Sirf closed HTF candle merge karne ke liye timestamp aage shift karein (no lookahead)
    h["htf_close_ts"] = h["timestamp"] + pd.Timedelta(hours=hours)
    return h[["htf_close_ts", col_name]].sort_values("htf_close_ts").reset_index(drop=True)


def _calc_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / period, adjust=False).mean()
    rs = gain / (loss + 1e-9)
    return 100.0 - (100.0 / (1.0 + rs))


def build_features_and_signals(df: pd.DataFrame, df_1h: pd.DataFrame, df_4h: pd.DataFrame) -> pd.DataFrame:
    out = df.sort_values("timestamp").reset_index(drop=True).copy()
    for col in ("open", "high", "low", "close", "volume"):
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)

    prev_close = out["close"].shift(1)
    tr = pd.concat(
        [
            out["high"] - out["low"],
            (out["high"] - prev_close).abs(),
            (out["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr_14"] = tr.ewm(alpha=1.0 / 14.0, adjust=False).mean()
    out["rsi_14"] = _calc_rsi(out["close"], 14)

    ema20 = out["close"].ewm(span=20, adjust=False).mean()
    out["ema_dist_pct"] = (out["close"] - ema20) / (out["close"] + 1e-9)
    out["atr_pct"] = out["atr_14"] / (out["close"] + 1e-9)

    body = (out["close"] - out["open"]).abs()
    prev_body = body.shift(1)
    rng = (out["high"] - out["low"]).clip(lower=1e-9)
    upper_wick = out["high"] - np.maximum(out["open"], out["close"])
    lower_wick = np.minimum(out["open"], out["close"]) - out["low"]

    out["body_ratio"] = body / rng
    out["wick_ratio"] = (upper_wick + lower_wick) / rng
    out["engulf_mult"] = (body / (prev_body + 1e-9)).clip(upper=10.0)
    out["vol_ratio"] = (out["volume"] / (out["volume"].rolling(20, min_periods=5).mean() + 1e-9)).clip(upper=10.0)
    out["squeeze_ratio"] = (out["atr_14"] / (out["atr_14"].rolling(20, min_periods=5).mean() + 1e-9)).clip(upper=5.0)
    out["hour_utc"] = out["timestamp"].dt.hour.astype(float)

    # Higher Timeframe Bias merge (no lookahead)
    out["bar_close_ts"] = out["timestamp"] + pd.Timedelta(minutes=TF_MINUTES)
    b1h = _compute_htf_bias(df_1h, 1, "bias_1h")
    b4h = _compute_htf_bias(df_4h, 4, "bias_4h")

    if not b1h.empty:
        out = pd.merge_asof(out, b1h, left_on="bar_close_ts", right_on="htf_close_ts", direction="backward")
        out = out.drop(columns=["htf_close_ts"])
    else:
        out["bias_1h"] = 0.0

    if not b4h.empty:
        out = pd.merge_asof(out, b4h, left_on="bar_close_ts", right_on="htf_close_ts", direction="backward")
        out = out.drop(columns=["htf_close_ts"])
    else:
        out["bias_4h"] = 0.0

    out["bias_1h"] = out["bias_1h"].fillna(0.0)
    out["bias_4h"] = out["bias_4h"].fillna(0.0)

    # Body-to-Body $ Copy & Match + QFL + MMC 1 CP / 2 CP Confirmations
    opens = out["open"].to_numpy(dtype=float)
    closes = out["close"].to_numpy(dtype=float)
    highs = out["high"].to_numpy(dtype=float)
    lows = out["low"].to_numpy(dtype=float)
    atr_arr = out["atr_14"].fillna(MIN_MOVE_USD * 0.25).to_numpy(dtype=float)
    b1h_arr = out["bias_1h"].to_numpy(dtype=float)
    b4h_arr = out["bias_4h"].to_numpy(dtype=float)

    n = len(out)
    sig_long = np.zeros(n, dtype=int)
    sig_short = np.zeros(n, dtype=int)
    confirm_type = np.full(n, "", dtype=object)
    matched_h = np.zeros(n, dtype=float)
    qfl_ratio = np.zeros(n, dtype=float)
    cur_leg_bars = np.zeros(n, dtype=float)

    last_down_h = 0.0
    last_up_h = 0.0
    last_sig_long = -999
    last_sig_short = -999

    active_dir = 1 if closes[0] >= opens[0] else -1
    leg_start_body = min(opens[0], closes[0]) if active_dir == 1 else max(opens[0], closes[0])
    leg_extreme_body = max(opens[0], closes[0]) if active_dir == 1 else min(opens[0], closes[0])
    leg_start_idx = 0

    for i in range(1, n):
        o, c, h, l = opens[i], closes[i], highs[i], lows[i]
        po, pc, ph, pl = opens[i - 1], closes[i - 1], highs[i - 1], lows[i - 1]
        b_hi = max(o, c)
        b_lo = min(o, c)
        c_body = abs(c - o)
        c_rng = max(h - l, 1e-9)
        u_wick = h - b_hi
        l_wick = b_lo - l

        c_body_pct = c_body / c_rng
        u_wick_pct = u_wick / c_rng
        l_wick_pct = l_wick / c_rng

        # ---- 1 CP Confirmations (Green ya Red dono body allowed) ----
        cp1_bull = (
            (c_body_pct >= CP1_MIN_BODY_PCT)
            and (l_wick >= CP1_MIN_WICK_TO_BODY * c_body)
            and (l_wick_pct >= CP1_MIN_WICK_PCT)
            and (u_wick_pct <= CP1_MAX_OPP_WICK_PCT)
        )
        cp1_bear = (
            (c_body_pct >= CP1_MIN_BODY_PCT)
            and (u_wick >= CP1_MIN_WICK_TO_BODY * c_body)
            and (u_wick_pct >= CP1_MIN_WICK_PCT)
            and (l_wick_pct <= CP1_MAX_OPP_WICK_PCT)
        )

        # ---- 2 CP Confirmations (Candle 1 any color + strong engulf/breakout Candle 2) ----
        p_body = abs(pc - po)
        p_body_hi = max(po, pc)
        p_body_lo = min(po, pc)

        bull_break_ok = (c > ph) if CP2_STRICT_WICK_BREAK else (c > p_body_hi)
        bear_break_ok = (c < pl) if CP2_STRICT_WICK_BREAK else (c < p_body_lo)

        cp2_bull = (
            (c > o)
            and (c_body_pct >= CP2_MIN_BODY_PCT)
            and (p_body > 0.0)
            and (c_body >= CP2_ENGULF_MULT * p_body)
            and (o <= ph)
            and bull_break_ok
        )
        cp2_bear = (
            (c < o)
            and (c_body_pct >= CP2_MIN_BODY_PCT)
            and (p_body > 0.0)
            and (c_body >= CP2_ENGULF_MULT * p_body)
            and (o >= pl)
            and bear_break_ok
        )

        prev_dir = active_dir
        prev_bars = i - leg_start_idx + 1

        sig_fired = False
        if prev_dir == -1 and last_down_h >= MIN_MOVE_USD:
            drop_h = max(0.0, leg_start_body - min(leg_extreme_body, b_lo))
            ratio = drop_h / last_down_h
            matched_h[i] = last_down_h
            qfl_ratio[i] = ratio
            if (
                QFL_MIN <= ratio <= QFL_MAX
                and (cp2_bull or cp1_bull)
                and (b1h_arr[i] >= 0 or b4h_arr[i] >= 0)
                and (i - last_sig_long >= COOLDOWN_BARS)
            ):
                sig_long[i] = 1
                if cp2_bull:
                    confirm_type[i] = "2CP_BULL_G_G" if pc >= po else "2CP_BULL_R_G"
                else:
                    confirm_type[i] = "1CP_BULL_GREEN" if c >= o else "1CP_BULL_RED"
                last_sig_long = i
                sig_fired = True

        elif prev_dir == 1 and last_up_h >= MIN_MOVE_USD:
            push_h = max(0.0, max(leg_extreme_body, b_hi) - leg_start_body)
            ratio = push_h / last_up_h
            matched_h[i] = last_up_h
            qfl_ratio[i] = ratio
            if (
                QFL_MIN <= ratio <= QFL_MAX
                and (cp2_bear or cp1_bear)
                and (b1h_arr[i] <= 0 or b4h_arr[i] <= 0)
                and (i - last_sig_short >= COOLDOWN_BARS)
            ):
                sig_short[i] = 1
                if cp2_bear:
                    confirm_type[i] = "2CP_BEAR_R_R" if pc < po else "2CP_BEAR_G_R"
                else:
                    confirm_type[i] = "1CP_BEAR_RED" if c <= o else "1CP_BEAR_GREEN"
                last_sig_short = i
                sig_fired = True

        cur_leg_bars[i] = float(prev_bars)

        # Swing leg state update
        rev_thresh = max(atr_arr[i] * LEG_REV_ATR_MULT, MIN_MOVE_USD * 0.25)
        if active_dir == 1:
            if b_hi >= leg_extreme_body:
                leg_extreme_body = b_hi
            elif (leg_extreme_body - b_lo) >= rev_thresh:
                leg_size = max(0.0, leg_extreme_body - leg_start_body)
                if leg_size >= MIN_MOVE_USD:
                    last_up_h = leg_size
                active_dir = -1
                leg_start_body = leg_extreme_body
                leg_extreme_body = b_lo
                leg_start_idx = i
        else:
            if b_lo <= leg_extreme_body:
                leg_extreme_body = b_lo
            elif (b_hi - leg_extreme_body) >= rev_thresh:
                leg_size = max(0.0, leg_start_body - leg_extreme_body)
                if leg_size >= MIN_MOVE_USD:
                    last_down_h = leg_size
                active_dir = 1
                leg_start_body = leg_extreme_body
                leg_extreme_body = b_hi
                leg_start_idx = i

        if not sig_fired and matched_h[i] == 0.0:
            cur_h = abs(leg_extreme_body - leg_start_body)
            if active_dir == -1 and last_down_h >= MIN_MOVE_USD:
                matched_h[i] = last_down_h
                qfl_ratio[i] = cur_h / last_down_h
            elif active_dir == 1 and last_up_h >= MIN_MOVE_USD:
                matched_h[i] = last_up_h
                qfl_ratio[i] = cur_h / last_up_h

    out["sig_long"] = sig_long
    out["sig_short"] = sig_short
    out["confirm_type"] = confirm_type
    out["matched_h_usd"] = matched_h
    out["qfl_ratio"] = qfl_ratio
    out["cur_leg_bars"] = cur_leg_bars

    for col in FEATURE_COLS:
        out[col] = pd.to_numeric(out[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)

    return out.drop(columns=["bar_close_ts"])


def calc_sl_tp(row, prev_row, side: str):
    entry = float(row["close"])
    if entry <= 0:
        return None
    atr = float(row["atr_14"]) if "atr_14" in row and pd.notna(row["atr_14"]) else entry * 0.002
    buffer = max(atr * SL_BUFFER_ATR, entry * 0.0003)
    ctype = str(row.get("confirm_type", ""))
    is_1cp = ctype.startswith("1CP")

    # 1 CP: sirf confirmation candle ke wick par SL
    # 2 CP: dono candles (Candle 1 & Candle 2) ke extreme wick par SL
    if side == "LONG":
        ref_low = float(row["low"]) if is_1cp else min(float(row["low"]), float(prev_row["low"]))
        raw_sl = ref_low - buffer
        raw_dist = entry - raw_sl
    else:
        ref_high = float(row["high"]) if is_1cp else max(float(row["high"]), float(prev_row["high"]))
        raw_sl = ref_high + buffer
        raw_dist = raw_sl - entry

    min_dist = entry * MIN_SL_PCT
    max_dist = entry * MAX_SL_PCT
    if raw_dist <= 0 or raw_dist > max_dist:
        return None

    sl_dist = max(raw_dist, min_dist)
    if side == "LONG":
        sl = entry - sl_dist
        tp1 = entry + TP1_RR * sl_dist
        tp2 = entry + TP2_RR * sl_dist
    else:
        sl = entry + sl_dist
        tp1 = entry - TP1_RR * sl_dist
        tp2 = entry - TP2_RR * sl_dist

    fee_r = calc_coinswitch_fee_r(entry, sl_dist)
    return {
        "entry": entry,
        "sl": sl,
        "tp1": tp1,
        "tp2": tp2,
        "tp2_rr": TP2_RR,
        "sl_dist": sl_dist,
        "fee_r": fee_r,
    }


def simulate_trade_outcome(
    future: pd.DataFrame,
    side: str,
    entry: float,
    sl: float,
    tp1: float,
    tp2: float,
    sl_dist: float,
    fee_r: float,
) -> dict:
    if future.empty or sl_dist <= 0:
        return {"target_1to2": 0, "net_r": -fee_r, "status": "TIMEOUT", "max_r": 0.0}

    sl_curr = float(sl)
    be_active = False
    tp1_hit = False
    realized_r = 0.0
    rem_weight = 1.0
    max_r = 0.0
    status = "TIMEOUT"
    last_close = float(future.iloc[-1]["close"])

    for _, f in future.iterrows():
        lo, hi, cl = float(f["low"]), float(f["high"]), float(f["close"])
        last_close = cl
        fav_r = ((hi - entry) / sl_dist) if side == "LONG" else ((entry - lo) / sl_dist)
        if fav_r > max_r:
            max_r = fav_r

        # 1. Conservative SL hit check pehle
        sl_touched = (lo <= sl_curr) if side == "LONG" else (hi >= sl_curr)
        if sl_touched:
            exit_r = ((sl_curr - entry) / sl_dist) if side == "LONG" else ((entry - sl_curr) / sl_dist)
            realized_r += rem_weight * exit_r
            status = "WIN_TP1_BE" if tp1_hit else ("BE" if be_active else "LOSS")
            break

        # 2. TP2 runner hit (TP1 ke baad)
        if tp1_hit:
            tp2_touched = (hi >= tp2) if side == "LONG" else (lo <= tp2)
            if tp2_touched:
                realized_r += rem_weight * (abs(tp2 - entry) / sl_dist)
                status = "WIN_RUNNER"
                break
        else:
            # 3. TP1 (1:2) hit -> partial book + runner active
            tp1_touched = (hi >= tp1) if side == "LONG" else (lo <= tp1)
            if tp1_touched:
                tp1_hit = True
                be_active = True
                realized_r += TP1_CLOSE_PCT * TP1_RR
                rem_weight = 1.0 - TP1_CLOSE_PCT
                sl_curr = entry + RUNNER_LOCK_R * sl_dist if side == "LONG" else entry - RUNNER_LOCK_R * sl_dist
                if rem_weight <= 1e-9:
                    status = "WIN_TP1"
                    break
            # 4. Breakeven (+1.0R)
            elif not be_active and fav_r >= BE_TRIGGER_R:
                be_active = True
                sl_curr = entry + BE_LOCK_R * sl_dist if side == "LONG" else entry - BE_LOCK_R * sl_dist
    else:
        rem_r = ((last_close - entry) / sl_dist) if side == "LONG" else ((entry - last_close) / sl_dist)
        realized_r += rem_weight * rem_r
        status = "WIN_TP1_TIMEOUT" if tp1_hit else "TIMEOUT"

    net_r = realized_r - fee_r
    return {
        "target_1to2": int(tp1_hit),
        "net_r": round(net_r, 4),
        "status": status,
        "max_r": round(max_r, 4),
    }


def get_stage_plan(balance: float, mode: str = LOT_PLAN_MODE) -> dict:
    bal = max(1.0, float(balance))
    if mode not in ("min", "mid", "max"):
        raise ValueError(f"Unknown LOT_PLAN_MODE: {mode}")

    # (next_milestone_cap, stage, phase, risk_min, risk_max, lot_ref)
    stages = [
        (200.0, 1, "Seed Stage", 4.0, 8.0, "0.02 - 0.04 Lot"),
        (400.0, 2, "Foundation Phase", 8.0, 12.0, "0.04 - 0.06 Lot"),
        (1000.0, 3, "Early Scaling", 16.0, 20.0, "0.08 - 0.10 Lot"),
        (2000.0, 4, "Acceleration Phase", 30.0, 40.0, "0.15 - 0.20 Lot"),
        (5000.0, 5, "Consistent Growth", 60.0, 90.0, "0.30 - 0.45 Lot"),
        (10000.0, 6, "Professional Level", 150.0, 200.0, "0.75 - 1.00 Lot"),
        (float("inf"), 7, "Wealth Compounding", 300.0, 400.0, "1.50 - 2.00 Lot"),
    ]

    # Balance $100 se neeche girne par drawdown cap
    cap_pct = {"min": 0.04, "mid": 0.06, "max": 0.08}[mode]

    for cap, stage, phase, r_min, r_max, lot_ref in stages:
        if bal < cap:
            if mode == "min":
                raw_risk = r_min
            elif mode == "mid":
                raw_risk = (r_min + r_max) / 2.0
            else:
                raw_risk = r_max

            risk_usd = round(max(1.0, min(raw_risk, bal * cap_pct)), 2)
            eq_lot = round(risk_usd / 200.0, 2)  # 20 pips @ $10/pip equivalent
            return {
                "stage": stage,
                "phase": phase,
                "risk_usd": risk_usd,
                "risk_pct": round((risk_usd / bal) * 100.0, 2),
                "risk_range": f"${r_min:.0f}-${r_max:.0f}",
                "lot_ref": lot_ref,
                "eq_lot": eq_lot,
                "lot_mode": mode,
            }

    fallback_raw = 300.0 if mode == "min" else (350.0 if mode == "mid" else 400.0)
    risk_usd = round(max(1.0, min(fallback_raw, bal * cap_pct)), 2)
    return {
        "stage": 7,
        "phase": "Wealth Compounding",
        "risk_usd": risk_usd,
        "risk_pct": round((risk_usd / bal) * 100.0, 2),
        "risk_range": "$300-$400",
        "lot_ref": "1.50 - 2.00 Lot",
        "eq_lot": round(risk_usd / 200.0, 2),
        "lot_mode": mode,
    }
