import os
import time
from collections import deque
import requests
import numpy as np
import pandas as pd
import ccxt

# ==========================================================
# CORE STRATEGY & RISK SETTINGS (NO FEES | TREND QFL | 1CP+2CP)
# ==========================================================
SYMBOL = "BTC/USD"
TIMEFRAME = "5m"
TF_MINUTES = 5

STARTING_BALANCE = 100.0
TARGET_RR = 2.0               # 1:2 target hit hone par trail activate
TRAIL_LOCK_R = 1.80           # 1:2 touch hone par SL 1:1.8 par shift
TRAIL_AFTER_2R_GAP_R = 0.0    # 0.0 = static 1:1.8 lock | 0.2 = peak - 0.2R dynamic trail
HARD_TP_RR = None             # None = 1:1.8 trail active | 2.0 = exact 1:2 close
LOOKAHEAD_BARS = 72           # 72 x 5m = 6 ghante max hold timeout

# Chart-based 7-Stage Lot / Risk Mode:
# "min" = lower bound ($4 at $100, $8 at $200, $30 at $1000...) [Recommended]
# "mid" = midpoint    ($6 at $100, $10 at $200, $35 at $1000...)
# "max" = upper bound ($8 at $100, $12 at $200, $40 at $1000...)
LOT_PLAN_MODE = "min"

# Body-to-Body Copy & Wick-to-Zone Match Settings
MIN_MOVE_USD = 120.0          # Minimum USD body-to-body reference leg size
QFL_MIN = 0.89                # Copied zone start ratio (89% of body-to-body move)
QFL_MAX = 1.02                # Copied zone end ratio (102% of body-to-body move)
WICK_TOL_RATIO = 0.03         # Small wick sweep allowance beyond 1.02 (max 1.05)
LEG_REV_ATR_MULT = 1.25       # Leg reversal detection sensitivity
MAX_REF_MOVES = 3             # Pichli 3 Demand aur 3 Supply moves memory me
MAX_COPIES_PER_MOVE = 2       # Ek move sirf 2 baar copy/trigger hoga
COOLDOWN_BARS = 3             # Lagatar duplicate signals rokne ke liye

# Trend vs Sideways Settings (1h + 4h aligned EMA20/EMA50)
HTF_1H_FLAT_PCT = 0.0008      # 1h EMA20-EMA50 gap < 0.08% => flat/sideways
HTF_4H_FLAT_PCT = 0.0012      # 4h EMA20-EMA50 gap < 0.12% => flat/sideways
ENABLE_SIDEWAYS_CCP = False   # CcP rules confirm hone ke baad enable hoga

# MMC Confirmation Settings (2 CP Engulfing + 1 CP Rejection Candle dono ON)
ENABLE_1CP = True

CP1_MIN_WICK_TO_BODY = 0.75   # Rejection wick >= 0.75x candle body
CP1_MIN_WICK_PCT = 0.35       # Dominant wick >= 35% of candle range
CP1_MAX_OPP_WICK_PCT = 0.18   # Opposite wick <= 18% of candle range
CP1_MIN_BODY_PCT = 0.12       # Solid body >= 12% of range (pure doji filter)

CP2_ENGULF_MULT = 1.05        # Candle 2 body >= 1.05x Candle 1 body
CP2_MIN_BODY_PCT = 0.50       # Candle 2 solid body >= 50% of range
CP2_STRICT_WICK_BREAK = True  # True: close Candle 1 ke wick ke paar (False: body ke paar)

# Stop Loss Clamps (micro-SL noise aur extreme leverage se bachne ke liye)
SL_BUFFER_ATR = 0.20
MIN_SL_PCT = 0.0025           # Min 0.25% SL distance
MAX_SL_PCT = 0.0150           # Max 1.50% SL distance

FEATURE_COLS = [
    "engulf_mult", "rsi_14", "body_ratio", "hour_utc",
    "squeeze_ratio", "vol_ratio", "matched_h_usd", "qfl_ratio",
    "cur_leg_bars", "bias_1h", "bias_4h", "atr_pct",
    "ema_dist_pct", "wick_ratio",
]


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


def _compute_htf_bias(htf_df: pd.DataFrame, hours: int, col_name: str, flat_pct: float) -> pd.DataFrame:
    if htf_df is None or htf_df.empty:
        return pd.DataFrame(columns=["htf_close_ts", col_name])
    h = htf_df.sort_values("timestamp").copy()
    ema20 = h["close"].ewm(span=20, adjust=False).mean()
    ema50 = h["close"].ewm(span=50, adjust=False).mean()
    gap_pct = (ema20 - ema50).abs() / (h["close"] + 1e-9)
    h[col_name] = np.where(
        (ema20 > ema50) & (gap_pct >= flat_pct),
        1.0,
        np.where((ema20 < ema50) & (gap_pct >= flat_pct), -1.0, 0.0),
    )
    # Sirf closed HTF candle merge karne ke liye timestamp aage shift karein (no lookahead)
    h["htf_close_ts"] = h["timestamp"] + pd.Timedelta(hours=hours)
    return h[["htf_close_ts", col_name]].sort_values("htf_close_ts").reset_index(drop=True)


def _calc_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / period, adjust=False).mean()
    rs = gain / (loss + 1e-9)
    return 100.0 - (100.0 / (1.0 + rs))


def _find_zone_match(
    moves_deque,
    leg_start_body: float,
    leg_wick_extreme: float,
    probe_wick: float,
    candle_close: float,
    is_long: bool,
):
    """Pichle MAX_REF_MOVES body-to-body moves me se wick-to-zone best match dhundhe."""
    max_ratio = QFL_MAX + WICK_TOL_RATIO
    best = None
    best_score = 999.0

    for m in reversed(moves_deque):
        if m["uses"] >= MAX_COPIES_PER_MOVE:
            continue
        ref_h = m["height"]
        if ref_h <= 0.0:
            continue

        if is_long:
            # Down pullback matching a past Supply (down) move
            drop_h = leg_start_body - leg_wick_extreme
            if drop_h <= 0.0:
                continue
            zone_hi = leg_start_body - ref_h * QFL_MIN
            zone_lo = leg_start_body - ref_h * QFL_MAX
            sweep_lo = leg_start_body - ref_h * max_ratio
            ratio = drop_h / ref_h
            wick_ok = (
                (QFL_MIN <= ratio <= max_ratio)
                and (probe_wick <= zone_hi)
                and (probe_wick >= sweep_lo)
                and (candle_close >= zone_lo)
            )
        else:
            # Up pullback matching a past Demand (up) move
            push_h = leg_wick_extreme - leg_start_body
            if push_h <= 0.0:
                continue
            zone_lo = leg_start_body + ref_h * QFL_MIN
            zone_hi = leg_start_body + ref_h * QFL_MAX
            sweep_hi = leg_start_body + ref_h * max_ratio
            ratio = push_h / ref_h
            wick_ok = (
                (QFL_MIN <= ratio <= max_ratio)
                and (probe_wick >= zone_lo)
                and (probe_wick <= sweep_hi)
                and (candle_close <= zone_hi)
            )

        if wick_ok:
            score = abs(ratio - 1.0)
            if score < best_score:
                best_score = score
                best = (m, ratio, zone_lo, zone_hi)

    return best


def _peek_active_move(moves_deque, leg_start_body: float, leg_wick_extreme: float, is_long: bool):
    """Feature logging ke liye latest available move aur current wick ratio."""
    for m in reversed(moves_deque):
        if m["uses"] < MAX_COPIES_PER_MOVE and m["height"] > 0:
            dist = (leg_start_body - leg_wick_extreme) if is_long else (leg_wick_extreme - leg_start_body)
            return m["height"], max(0.0, dist) / m["height"]
    return 0.0, 0.0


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

    # Higher Timeframe Trend / Sideways Detection (no lookahead)
    out["bar_close_ts"] = out["timestamp"] + pd.Timedelta(minutes=TF_MINUTES)
    b1h = _compute_htf_bias(df_1h, 1, "bias_1h", HTF_1H_FLAT_PCT)
    b4h = _compute_htf_bias(df_4h, 4, "bias_4h", HTF_4H_FLAT_PCT)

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

    # Strict trend classification: BULLISH (+1), BEARISH (-1), SIDEWAYS (0)
    b1 = out["bias_1h"].to_numpy(dtype=float)
    b4 = out["bias_4h"].to_numpy(dtype=float)
    trend_arr = np.where((b1 == 1.0) & (b4 == 1.0), 1, np.where((b1 == -1.0) & (b4 == -1.0), -1, 0))
    out["trend_state"] = np.where(trend_arr == 1, "BULLISH", np.where(trend_arr == -1, "BEARISH", "SIDEWAYS"))

    # Body-to-Body QFL Copy (last 3 moves, max 2 copies each) + Wick Match + 2CP / Rejection 1CP
    opens = out["open"].to_numpy(dtype=float)
    closes = out["close"].to_numpy(dtype=float)
    highs = out["high"].to_numpy(dtype=float)
    lows = out["low"].to_numpy(dtype=float)
    atr_arr = out["atr_14"].fillna(MIN_MOVE_USD * 0.25).to_numpy(dtype=float)

    n = len(out)
    sig_long = np.zeros(n, dtype=int)
    sig_short = np.zeros(n, dtype=int)
    confirm_type = np.full(n, "", dtype=object)
    matched_h = np.zeros(n, dtype=float)
    qfl_ratio = np.zeros(n, dtype=float)
    cur_leg_bars = np.zeros(n, dtype=float)
    ref_move_id = np.full(n, "", dtype=object)
    ref_move_uses = np.zeros(n, dtype=int)

    recent_up_moves = deque(maxlen=MAX_REF_MOVES)     # Demand moves (body-to-body)
    recent_down_moves = deque(maxlen=MAX_REF_MOVES)   # Supply moves (body-to-body)
    up_counter = 0
    down_counter = 0
    last_sig_long = -999
    last_sig_short = -999

    active_dir = 1 if closes[0] >= opens[0] else -1
    leg_start_body = min(opens[0], closes[0]) if active_dir == 1 else max(opens[0], closes[0])
    leg_extreme_body = max(opens[0], closes[0]) if active_dir == 1 else min(opens[0], closes[0])
    leg_extreme_wick = highs[0] if active_dir == 1 else lows[0]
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

        # ---- 1 CP Rejection Candle (Green ya Red dono body allowed) ----
        cp1_bull = ENABLE_1CP and (
            (c_body_pct >= CP1_MIN_BODY_PCT)
            and (l_wick >= CP1_MIN_WICK_TO_BODY * c_body)
            and (l_wick_pct >= CP1_MIN_WICK_PCT)
            and (u_wick_pct <= CP1_MAX_OPP_WICK_PCT)
        )
        cp1_bear = ENABLE_1CP and (
            (c_body_pct >= CP1_MIN_BODY_PCT)
            and (u_wick >= CP1_MIN_WICK_TO_BODY * c_body)
            and (u_wick_pct >= CP1_MIN_WICK_PCT)
            and (l_wick_pct <= CP1_MAX_OPP_WICK_PCT)
        )

        # ---- 2 CP Engulfing / Breakout (Candle 1 any color + strong Candle 2) ----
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

        # Update current leg wick BEFORE checking zone match on candle i
        cur_wick_hi = max(leg_extreme_wick, h) if active_dir == 1 else leg_extreme_wick
        cur_wick_lo = min(leg_extreme_wick, l) if active_dir == -1 else leg_extreme_wick
        cur_leg_bars[i] = float(i - leg_start_idx + 1)
        tr_dir = int(trend_arr[i])

        sig_fired = False

        # BULLISH TREND (+1): Copy past SUPPLY (down) move -> match wick -> BUY reversal at zone
        if tr_dir == 1 and active_dir == -1 and recent_down_moves:
            has_conf = cp2_bull or cp1_bull
            if has_conf and (i - last_sig_long >= COOLDOWN_BARS):
                probe_low = min(l, pl) if cp2_bull else l
                match = _find_zone_match(
                    recent_down_moves, leg_start_body, cur_wick_lo, probe_low, c, is_long=True
                )
                if match is not None:
                    chosen, ratio, _, _ = match
                    chosen["uses"] += 1
                    sig_long[i] = 1
                    confirm_type[i] = (
                        ("2CP_BULL_G_G" if pc >= po else "2CP_BULL_R_G")
                        if cp2_bull
                        else ("1CP_BULL_GREEN" if c >= o else "1CP_BULL_RED")
                    )
                    matched_h[i] = chosen["height"]
                    qfl_ratio[i] = ratio
                    ref_move_id[i] = chosen["id"]
                    ref_move_uses[i] = chosen["uses"]
                    last_sig_long = i
                    sig_fired = True

        # BEARISH TREND (-1): Copy past DEMAND (up) move -> match wick -> SELL reversal at zone
        elif tr_dir == -1 and active_dir == 1 and recent_up_moves:
            has_conf = cp2_bear or cp1_bear
            if has_conf and (i - last_sig_short >= COOLDOWN_BARS):
                probe_high = max(h, ph) if cp2_bear else h
                match = _find_zone_match(
                    recent_up_moves, leg_start_body, cur_wick_hi, probe_high, c, is_long=False
                )
                if match is not None:
                    chosen, ratio, _, _ = match
                    chosen["uses"] += 1
                    sig_short[i] = 1
                    confirm_type[i] = (
                        ("2CP_BEAR_R_R" if pc < po else "2CP_BEAR_G_R")
                        if cp2_bear
                        else ("1CP_BEAR_RED" if c <= o else "1CP_BEAR_GREEN")
                    )
                    matched_h[i] = chosen["height"]
                    qfl_ratio[i] = ratio
                    ref_move_id[i] = chosen["id"]
                    ref_move_uses[i] = chosen["uses"]
                    last_sig_short = i
                    sig_fired = True

        # SIDEWAYS (0): Avoid by default until CcP rules are defined
        elif tr_dir == 0 and ENABLE_SIDEWAYS_CCP:
            pass

        # Fill feature columns on non-signal bars
        if not sig_fired:
            if active_dir == -1:
                mh, qr = _peek_active_move(recent_down_moves, leg_start_body, cur_wick_lo, is_long=True)
            else:
                mh, qr = _peek_active_move(recent_up_moves, leg_start_body, cur_wick_hi, is_long=False)
            matched_h[i] = mh
            qfl_ratio[i] = qr

        # Swing leg body-to-body update (reversal checked independently after signal check)
        rev_thresh = max(atr_arr[i] * LEG_REV_ATR_MULT, MIN_MOVE_USD * 0.25)
        if active_dir == 1:
            if b_hi >= leg_extreme_body:
                leg_extreme_body = b_hi
            leg_extreme_wick = max(leg_extreme_wick, h)
            if (leg_extreme_body - b_lo) >= rev_thresh:
                leg_size = max(0.0, leg_extreme_body - leg_start_body)  # BODY-TO-BODY
                if leg_size >= MIN_MOVE_USD:
                    up_counter += 1
                    recent_up_moves.append({
                        "id": f"D{up_counter}",
                        "height": leg_size,
                        "uses": 0,
                        "bar_idx": i,
                    })
                active_dir = -1
                leg_start_body = leg_extreme_body
                leg_extreme_body = b_lo
                leg_extreme_wick = l
                leg_start_idx = i
        else:
            if b_lo <= leg_extreme_body:
                leg_extreme_body = b_lo
            leg_extreme_wick = min(leg_extreme_wick, l)
            if (b_hi - leg_extreme_body) >= rev_thresh:
                leg_size = max(0.0, leg_start_body - leg_extreme_body)  # BODY-TO-BODY
                if leg_size >= MIN_MOVE_USD:
                    down_counter += 1
                    recent_down_moves.append({
                        "id": f"S{down_counter}",
                        "height": leg_size,
                        "uses": 0,
                        "bar_idx": i,
                    })
                active_dir = 1
                leg_start_body = leg_extreme_body
                leg_extreme_body = b_hi
                leg_extreme_wick = h
                leg_start_idx = i

    out["sig_long"] = sig_long
    out["sig_short"] = sig_short
    out["confirm_type"] = confirm_type
    out["matched_h_usd"] = matched_h
    out["qfl_ratio"] = qfl_ratio
    out["cur_leg_bars"] = cur_leg_bars
    out["ref_move_id"] = ref_move_id
    out["ref_move_uses"] = ref_move_uses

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

    # 1 CP Rejection: sirf confirmation candle ke wick par SL
    # 2 CP Engulfing: dono candles ke extreme wick par SL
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
        tp = entry + TARGET_RR * sl_dist
        trail_sl = entry + TRAIL_LOCK_R * sl_dist
    else:
        sl = entry + sl_dist
        tp = entry - TARGET_RR * sl_dist
        trail_sl = entry - TRAIL_LOCK_R * sl_dist

    return {
        "entry": entry,
        "sl": sl,
        "tp": tp,
        "trail_sl": trail_sl,
        "target_rr": TARGET_RR,
        "trail_lock_r": TRAIL_LOCK_R,
        "sl_dist": sl_dist,
    }


def simulate_trade_outcome(
    future: pd.DataFrame,
    side: str,
    entry: float,
    sl: float,
    sl_dist: float,
) -> dict:
    # Target 1:2 touch hone par SL 1:1.8 par trail (No Fees, No early +1R BE)
    if future.empty or sl_dist <= 0:
        return {"target_1to2": 0, "net_r": 0.0, "status": "TIMEOUT", "max_r": 0.0}

    is_long = (side == "LONG")
    sl_curr = float(sl)
    trail_active = False
    tp_hit = False
    realized_r = 0.0
    max_r = 0.0
    status = "TIMEOUT"
    last_close = float(future.iloc[-1]["close"])

    for _, f in future.iterrows():
        lo, hi, cl = float(f["low"]), float(f["high"]), float(f["close"])
        last_close = cl
        fav_r = ((hi - entry) / sl_dist) if is_long else ((entry - lo) / sl_dist)
        if fav_r > max_r:
            max_r = fav_r

        # 1. Conservative SL hit check pehle
        sl_touched = (lo <= sl_curr) if is_long else (hi >= sl_curr)
        if sl_touched:
            realized_r = ((sl_curr - entry) / sl_dist) if is_long else ((entry - sl_curr) / sl_dist)
            status = "WIN_TRAIL" if trail_active else "LOSS"
            break

        # 2. Optional hard TP close (sirf jab HARD_TP_RR set ho, jaise 2.0)
        if HARD_TP_RR is not None and fav_r >= HARD_TP_RR:
            tp_hit = True
            realized_r = float(HARD_TP_RR)
            status = "WIN_TP"
            break

        # 3. 1:2 Target touch -> SL trail to 1:1.8
        if (not trail_active) and (fav_r >= TARGET_RR):
            trail_active = True
            tp_hit = True
            lock_r = max(TRAIL_LOCK_R, fav_r - TRAIL_AFTER_2R_GAP_R) if TRAIL_AFTER_2R_GAP_R > 0 else TRAIL_LOCK_R
            new_sl = (entry + lock_r * sl_dist) if is_long else (entry - lock_r * sl_dist)
            sl_curr = max(sl_curr, new_sl) if is_long else min(sl_curr, new_sl)
            # Conservative check: agar usi candle ka close trailed SL ke neeche/upar aa jaye
            if (cl <= sl_curr) if is_long else (cl >= sl_curr):
                realized_r = ((sl_curr - entry) / sl_dist) if is_long else ((entry - sl_curr) / sl_dist)
                status = "WIN_TRAIL"
                break

        # 4. Optional dynamic trail after 1:2 (sirf jab TRAIL_AFTER_2R_GAP_R > 0 ho)
        elif trail_active and TRAIL_AFTER_2R_GAP_R > 0:
            lock_r = max(TRAIL_LOCK_R, max_r - TRAIL_AFTER_2R_GAP_R)
            new_sl = (entry + lock_r * sl_dist) if is_long else (entry - lock_r * sl_dist)
            sl_curr = max(sl_curr, new_sl) if is_long else min(sl_curr, new_sl)
            if (cl <= sl_curr) if is_long else (cl >= sl_curr):
                realized_r = ((sl_curr - entry) / sl_dist) if is_long else ((entry - sl_curr) / sl_dist)
                status = "WIN_TRAIL"
                break
    else:
        realized_r = ((last_close - entry) / sl_dist) if is_long else ((entry - last_close) / sl_dist)
        status = "WIN_TARGET_TIMEOUT" if tp_hit else "TIMEOUT"

    return {
        "target_1to2": int(tp_hit),
        "net_r": round(realized_r, 4),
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
