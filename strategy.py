import os
import time
from collections import deque
import requests
import numpy as np
import pandas as pd
import ccxt

# ==========================================================
# CORE STRATEGY SWITCHES (MATCHES QFL + CcP DASHBOARD)
# ==========================================================
STRATEGY_VERSION = "qfl_ccp_5m_v1"
SYMBOL = "BTC/USD"
TIMEFRAME = "5m"
TF_MINUTES = 5

# Options:
#   "QFL_PLUS_CCP"       -> Best Fixed 1:2 curve (All regimes, QFL confluence) [DEFAULT]
#   "QFL_PLUS_CCP_TREND" -> Highest PF / $100->End$ (QFL confluence + 1h/4h trend only)
#   "CCP_TREND_ONLY"     -> CcP breakouts in 1h/4h aligned trend
#   "QFL_ONLY"           -> Only BodyCopy/WickMatch QFL + 2CP/1CP + Trend
#   "CCP_DUAL_DIR"       -> All CcP breakouts (bull/bear/sideways)
BOT_MODE = "QFL_PLUS_CCP"

# Exit Mode:
#   "FIXED_1_2" -> Hard 1:2 close (Outlier-free smooth equity curve) [DEFAULT]
#   "TRAIL_1_8" -> 1:2 touch hone par SL static 1:1.8 par trail (no hard TP)
EXIT_MODE = "FIXED_1_2"

STARTING_BALANCE = 100.0
LOT_PLAN_MODE = "min"         # "min" ($4 @ $100) | "mid" ($6) | "max" ($8)

TARGET_RR = 2.0               # 1:2 target
TRAIL_LOCK_R = 1.80           # Used when EXIT_MODE = "TRAIL_1_8"
TRAIL_AFTER_2R_GAP_R = 0.0    # 0.0 = static 1:1.8 | 0.2 = dynamic peak - 0.2R trail
HARD_TP_RR = 2.0 if EXIT_MODE == "FIXED_1_2" else None
LOOKAHEAD_BARS = 72           # 72 x 5m = 6 ghante max hold timeout

# ML Filter Settings (Single source of truth for train_model.py & live_bot.py)
ML_THRESHOLD = 0.35
USE_ML_FILTER = False         # False = Exact raw QFL_PLUS_CCP | True = ML >= 35% gate

# Body-to-Body QFL Copy & Wick-to-Zone Match Settings
MIN_MOVE_USD = 120.0          # Minimum USD body-to-body reference leg
LEG_REV_ATR_MULT = 1.25       # Leg reversal detection sensitivity
MAX_REF_MOVES = 3             # Last 3 Demand & 3 Supply moves memory me
MAX_COPIES_PER_MOVE = 2       # Ek move sirf 2 baar copy/trigger hoga
QFL_MIN = 0.89                # Copied zone start ratio (89%)
QFL_MAX = 1.02                # Copied zone end ratio (102%)
WICK_TOL_RATIO = 0.03         # Small wick sweep allowance (max 1.05)
COOLDOWN_QFL_BARS = 3         # 15 min duplicate cooldown (QFL)

# HTF Trend / Sideways Filter (1h + 4h aligned EMA20/EMA50)
HTF_1H_FLAT_PCT = 0.0008      # 1h EMA gap < 0.08% => flat/sideways
HTF_4H_FLAT_PCT = 0.0012      # 4h EMA gap < 0.12% => flat/sideways

# MMC Confirmation Candle Settings (2CP + 1CP Rejection ON)
ENABLE_1CP = True
CP1_MIN_WICK_TO_BODY = 0.75
CP1_MIN_WICK_PCT = 0.35
CP1_MAX_OPP_WICK_PCT = 0.18
CP1_MIN_BODY_PCT = 0.12

CP2_ENGULF_MULT = 1.05
CP2_MIN_BODY_PCT = 0.50
CP2_STRICT_WICK_BREAK = True

# 5m CcP (Impulse -> CcP -> Next Move) Settings
CCP_MIN_BARS = 8              # Min pause = 8 x 5m = 40 min
CCP_MAX_BARS = 36             # Max pause = 36 x 5m = 3 hours
MAX_TRIGGERS_PER_IMP = 1      # Per side max 1 breakout per impulse
COOLDOWN_CCP_BARS = 5         # 25 min duplicate cooldown (CcP)
QFL_CONFLUENCE_LOOKBACK = 6   # Strictly backward-only (0..6 bars = 30 min, NO lookahead)

# Enabled CcP Patterns (VOLBURST_4CP OFF based on backtest loss bar)
ENABLE_ROS_SWEEP = True       # ON  (strongest + H1/H2 green)
ENABLE_PENNANT_WEDGE = True   # ON  (highest total R)
ENABLE_ARC_SIMPLE = True      # ON  (positive, small sample)
ENABLE_ELLIPSE_STRICT = True  # ON  (slightly positive)
ENABLE_VOLBURST_4CP = False   # OFF (negative in 12M backtest)

# Stop Loss Clamps (No Fees, No Early +1R BE)
SL_BUFFER_ATR = 0.20
MIN_SL_PCT = 0.0025           # Min 0.25% SL distance
MAX_SL_PCT = 0.0150           # Max 1.50% SL distance

# Optional Discipline Guards (None = disabled so signal count matches backtest)
MAX_TRADES_PER_DAY = None     # e.g., 3 to cap daily TAKE trades
DAILY_MAX_LOSS_R = None       # e.g., 2.0 to pause for rest of IST day after -2R

FEATURE_COLS = [
    "engulf_mult", "rsi_14", "body_ratio", "hour_utc",
    "squeeze_ratio", "vol_ratio", "matched_h_usd", "qfl_ratio",
    "cur_leg_bars", "bias_1h", "bias_4h", "atr_pct",
    "ema_dist_pct", "wick_ratio", "pause_bars", "is_qfl_touch",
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
    h["htf_close_ts"] = h["timestamp"] + pd.Timedelta(hours=hours)
    return h[["htf_close_ts", col_name]].sort_values("htf_close_ts").reset_index(drop=True)


def _calc_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / period, adjust=False).mean()
    rs = gain / (loss + 1e-9)
    return 100.0 - (100.0 / (1.0 + rs))


def _find_qfl_zone_match(moves_deque, leg_start_body, leg_wick_ext, probe_wick, candle_close, is_long):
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
            drop_h = leg_start_body - leg_wick_ext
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
            push_h = leg_wick_ext - leg_start_body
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
                best = (m, ratio)
    return best


def _peek_active_move(moves_deque, leg_start_body, leg_wick_ext, is_long):
    for m in reversed(moves_deque):
        if m["uses"] < MAX_COPIES_PER_MOVE and m["height"] > 0.0:
            dist = (leg_start_body - leg_wick_ext) if is_long else (leg_wick_ext - leg_start_body)
            return m["height"], max(0.0, dist) / m["height"]
    return 0.0, 0.0


def _detect_qfl_pass(opens, closes, highs, lows, atrs, trend_arr):
    n = len(closes)
    q_long = np.zeros(n, dtype=int)
    q_short = np.zeros(n, dtype=int)
    q_ctype = np.full(n, "", dtype=object)
    q_mh = np.zeros(n, dtype=float)
    q_qr = np.zeros(n, dtype=float)
    q_leg_bars = np.zeros(n, dtype=float)
    q_ref_id = np.full(n, "", dtype=object)
    q_ref_uses = np.zeros(n, dtype=int)
    q_sl_long = np.zeros(n, dtype=float)
    q_sl_short = np.zeros(n, dtype=float)

    recent_up = deque(maxlen=MAX_REF_MOVES)
    recent_down = deque(maxlen=MAX_REF_MOVES)
    up_cnt = down_cnt = 0
    last_sig_l = last_sig_s = -999

    active_dir = 1 if closes[0] >= opens[0] else -1
    leg_start_body = min(opens[0], closes[0]) if active_dir == 1 else max(opens[0], closes[0])
    leg_ext_body = max(opens[0], closes[0]) if active_dir == 1 else min(opens[0], closes[0])
    leg_ext_wick = highs[0] if active_dir == 1 else lows[0]
    leg_start_idx = 0

    for i in range(1, n):
        o, c, h, l = opens[i], closes[i], highs[i], lows[i]
        po, pc, ph, pl = opens[i - 1], closes[i - 1], highs[i - 1], lows[i - 1]
        b_hi, b_lo = max(o, c), min(o, c)
        c_body = abs(c - o)
        c_rng = max(h - l, 1e-9)
        u_wick = h - b_hi
        l_wick = b_lo - l
        c_body_pct = c_body / c_rng
        u_wick_pct = u_wick / c_rng
        l_wick_pct = l_wick / c_rng

        cp1_bull = ENABLE_1CP and (
            c_body_pct >= CP1_MIN_BODY_PCT
            and l_wick >= CP1_MIN_WICK_TO_BODY * c_body
            and l_wick_pct >= CP1_MIN_WICK_PCT
            and u_wick_pct <= CP1_MAX_OPP_WICK_PCT
        )
        cp1_bear = ENABLE_1CP and (
            c_body_pct >= CP1_MIN_BODY_PCT
            and u_wick >= CP1_MIN_WICK_TO_BODY * c_body
            and u_wick_pct >= CP1_MIN_WICK_PCT
            and l_wick_pct <= CP1_MAX_OPP_WICK_PCT
        )

        p_body = abs(pc - po)
        bull_brk = (c > ph) if CP2_STRICT_WICK_BREAK else (c > max(po, pc))
        bear_brk = (c < pl) if CP2_STRICT_WICK_BREAK else (c < min(po, pc))
        cp2_bull = (
            c > o
            and c_body_pct >= CP2_MIN_BODY_PCT
            and p_body > 0.0
            and c_body >= CP2_ENGULF_MULT * p_body
            and o <= ph
            and bull_brk
        )
        cp2_bear = (
            c < o
            and c_body_pct >= CP2_MIN_BODY_PCT
            and p_body > 0.0
            and c_body >= CP2_ENGULF_MULT * p_body
            and o >= pl
            and bear_brk
        )

        cur_wick_hi = max(leg_ext_wick, h) if active_dir == 1 else leg_ext_wick
        cur_wick_lo = min(leg_ext_wick, l) if active_dir == -1 else leg_ext_wick
        q_leg_bars[i] = float(i - leg_start_idx + 1)
        tr_dir = int(trend_arr[i])
        sig_fired = False
        buf = max(atrs[i] * SL_BUFFER_ATR, c * 0.0003)

        if tr_dir == 1 and active_dir == -1 and recent_down and (cp2_bull or cp1_bull) and (i - last_sig_l >= COOLDOWN_QFL_BARS):
            probe_low = min(l, pl) if cp2_bull else l
            match = _find_qfl_zone_match(recent_down, leg_start_body, cur_wick_lo, probe_low, c, is_long=True)
            if match is not None:
                chosen, ratio = match
                chosen["uses"] += 1
                ctype = (
                    ("2CP_BULL_G_G" if pc >= po else "2CP_BULL_R_G")
                    if cp2_bull
                    else ("1CP_BULL_GREEN" if c >= o else "1CP_BULL_RED")
                )
                ref_lo = l if ctype.startswith("1CP") else min(l, pl)
                q_long[i] = 1
                q_ctype[i] = ctype
                q_mh[i] = chosen["height"]
                q_qr[i] = ratio
                q_ref_id[i] = chosen["id"]
                q_ref_uses[i] = chosen["uses"]
                q_sl_long[i] = ref_lo - buf
                last_sig_l = i
                sig_fired = True

        elif tr_dir == -1 and active_dir == 1 and recent_up and (cp2_bear or cp1_bear) and (i - last_sig_s >= COOLDOWN_QFL_BARS):
            probe_high = max(h, ph) if cp2_bear else h
            match = _find_qfl_zone_match(recent_up, leg_start_body, cur_wick_hi, probe_high, c, is_long=False)
            if match is not None:
                chosen, ratio = match
                chosen["uses"] += 1
                ctype = (
                    ("2CP_BEAR_R_R" if pc < po else "2CP_BEAR_G_R")
                    if cp2_bear
                    else ("1CP_BEAR_RED" if c <= o else "1CP_BEAR_GREEN")
                )
                ref_hi = h if ctype.startswith("1CP") else max(h, ph)
                q_short[i] = 1
                q_ctype[i] = ctype
                q_mh[i] = chosen["height"]
                q_qr[i] = ratio
                q_ref_id[i] = chosen["id"]
                q_ref_uses[i] = chosen["uses"]
                q_sl_short[i] = ref_hi + buf
                last_sig_s = i
                sig_fired = True

        if not sig_fired:
            if active_dir == -1:
                mh, qr = _peek_active_move(recent_down, leg_start_body, cur_wick_lo, is_long=True)
            else:
                mh, qr = _peek_active_move(recent_up, leg_start_body, cur_wick_hi, is_long=False)
            q_mh[i] = mh
            q_qr[i] = qr

        # Swing leg body-to-body update (zero lookahead)
        rev_th = max(atrs[i] * LEG_REV_ATR_MULT, MIN_MOVE_USD * 0.25)
        if active_dir == 1:
            if b_hi >= leg_ext_body:
                leg_ext_body = b_hi
            leg_ext_wick = max(leg_ext_wick, h)
            if (leg_ext_body - b_lo) >= rev_th:
                leg_sz = max(0.0, leg_ext_body - leg_start_body)
                if leg_sz >= MIN_MOVE_USD:
                    up_cnt += 1
                    recent_up.append({"id": f"D{up_cnt}", "height": leg_sz, "uses": 0})
                active_dir = -1
                leg_start_body = leg_ext_body
                leg_ext_body = b_lo
                leg_ext_wick = l
                leg_start_idx = i
        else:
            if b_lo <= leg_ext_body:
                leg_ext_body = b_lo
            leg_ext_wick = min(leg_ext_wick, l)
            if (b_hi - leg_ext_body) >= rev_th:
                leg_sz = max(0.0, leg_start_body - leg_ext_body)
                if leg_sz >= MIN_MOVE_USD:
                    down_cnt += 1
                    recent_down.append({"id": f"S{down_cnt}", "height": leg_sz, "uses": 0})
                active_dir = 1
                leg_start_body = leg_ext_body
                leg_ext_body = b_hi
                leg_ext_wick = h
                leg_start_idx = i

    return {
        "q_long": q_long, "q_short": q_short, "q_ctype": q_ctype,
        "q_mh": q_mh, "q_qr": q_qr, "q_leg_bars": q_leg_bars,
        "q_ref_id": q_ref_id, "q_ref_uses": q_ref_uses,
        "q_sl_long": q_sl_long, "q_sl_short": q_sl_short,
    }


def _check_ccp_qfl_touch(imp, side, w_lo, w_hi, recent_up, recent_down):
    ref_list = recent_down if side == "LONG" else recent_up
    if not ref_list:
        return False, 0.0, 0.0
    if side == "LONG":
        base_body = imp["end_body"] if imp["dir"] == 1 else imp["start_body"]
        dist = base_body - w_lo
    else:
        base_body = imp["end_body"] if imp["dir"] == -1 else imp["start_body"]
        dist = w_hi - base_body
    if dist <= 0.0:
        return False, 0.0, 0.0
    for ref_h in reversed(ref_list):
        if ref_h <= 0.0:
            continue
        ratio = dist / ref_h
        if QFL_MIN <= ratio <= (QFL_MAX + WICK_TOL_RATIO):
            return True, ratio, ref_h
    return False, 0.0, 0.0


def _detect_ccp_pass(opens, closes, highs, lows, vols, atrs, trend_arr, qfl_res):
    n = len(closes)
    c_long = np.zeros(n, dtype=int)
    c_short = np.zeros(n, dtype=int)
    c_pat_l = np.full(n, "", dtype=object)
    c_pat_s = np.full(n, "", dtype=object)
    c_pause_l = np.zeros(n, dtype=float)
    c_pause_s = np.zeros(n, dtype=float)
    c_qfl_touch_l = np.zeros(n, dtype=int)
    c_qfl_touch_s = np.zeros(n, dtype=int)
    c_qfl_conf_l = np.zeros(n, dtype=int)
    c_qfl_conf_s = np.zeros(n, dtype=int)
    c_mh_l = np.zeros(n, dtype=float)
    c_mh_s = np.zeros(n, dtype=float)
    c_qr_l = np.zeros(n, dtype=float)
    c_qr_s = np.zeros(n, dtype=float)
    c_sl_l = np.zeros(n, dtype=float)
    c_sl_s = np.zeros(n, dtype=float)
    c_cvr_l = np.full(n, "", dtype=object)
    c_cvr_s = np.full(n, "", dtype=object)

    q_long_arr = qfl_res["q_long"]
    q_short_arr = qfl_res["q_short"]
    q_mh_arr = qfl_res["q_mh"]
    q_qr_arr = qfl_res["q_qr"]

    recent_up = deque(maxlen=MAX_REF_MOVES)
    recent_down = deque(maxlen=MAX_REF_MOVES)
    last_imp = None
    last_sig_l = last_sig_s = -999

    active_dir = 1 if closes[0] >= opens[0] else -1
    leg_start_body = min(opens[0], closes[0]) if active_dir == 1 else max(opens[0], closes[0])
    leg_ext_body = max(opens[0], closes[0]) if active_dir == 1 else min(opens[0], closes[0])
    leg_ext_idx = 0

    for i in range(12, n):
        o, c, h, l = opens[i], closes[i], highs[i], lows[i]
        b_hi, b_lo = max(o, c), min(o, c)
        c_body = abs(c - o)
        c_rng = max(h - l, 1e-9)
        c_body_pct = c_body / c_rng

        if last_imp is not None and c_body_pct >= 0.45 and c_body >= 0.55 * atrs[i]:
            s = last_imp["ext_idx"]
            L = i - s
            if CCP_MIN_BARS <= L <= CCP_MAX_BARS:
                w_h = highs[s:i]
                w_l = lows[s:i]
                w_c = closes[s:i]
                w_span = w_h.max() - w_l.min()
                if 0.15 * last_imp["height"] <= w_span <= 1.20 * last_imp["height"]:
                    k = max(2, L // 3)
                    hi1, lo1 = w_h[:k].max(), w_l[:k].min()
                    hi2, lo2 = w_h[k:2 * k].max(), w_l[k:2 * k].min()
                    hi3, lo3 = w_h[2 * k:].max(), w_l[2 * k:].min()
                    span1, span2, span3 = hi1 - lo1, hi2 - lo2, hi3 - lo3
                    prev_tip_hi = w_h[max(0, L - k - 1):L - 1].max()
                    prev_tip_lo = w_l[max(0, L - k - 1):L - 1].min()
                    prev_cl = w_c[-1]

                    found_bull = []
                    found_bear = []

                    # (A) Pennant / Wedge / Triangle + ROS False Sweep
                    if span1 > 0.0 and span3 <= span1 * 0.78:
                        sweep_len = max(3, k)
                        prior_l = w_l[:L - sweep_len].min() if L > sweep_len else lo1
                        prior_h = w_h[:L - sweep_len].max() if L > sweep_len else hi1
                        if c > o and c > hi3 and prev_cl <= prev_tip_hi:
                            is_ros = (w_l[-sweep_len:].min() < prior_l)
                            if is_ros and ENABLE_ROS_SWEEP:
                                found_bull.append("ROS_SWEEP")
                            elif (not is_ros) and ENABLE_PENNANT_WEDGE:
                                found_bull.append("PENNANT_WEDGE")
                        if c < o and c < lo3 and prev_cl >= prev_tip_lo:
                            is_ros = (w_h[-sweep_len:].max() > prior_h)
                            if is_ros and ENABLE_ROS_SWEEP:
                                found_bear.append("ROS_SWEEP")
                            elif (not is_ros) and ENABLE_PENNANT_WEDGE:
                                found_bear.append("PENNANT_WEDGE")

                    # (B) Strict Bending Ellipse (expand -> widest middle -> squeeze tip)
                    if ENABLE_ELLIPSE_STRICT and L >= 10 and span1 > 0.0 and span2 >= span1 * 1.18 and span3 <= span2 * 0.65:
                        if c > o and c > hi3 and prev_cl <= prev_tip_hi:
                            found_bull.append("ELLIPSE_STRICT")
                        if c < o and c < lo3 and prev_cl >= prev_tip_lo:
                            found_bear.append("ELLIPSE_STRICT")

                    # (C) Simple Bending Curved Arc (bowl / dome)
                    if ENABLE_ARC_SIMPLE and L >= 10 and w_span > 0.0:
                        if (lo2 < lo1 and lo2 < lo3 and (lo3 - lo2) >= 0.20 * w_span
                                and hi3 <= max(hi1, hi2) * 1.001 and c > o and c > hi3 and prev_cl <= prev_tip_hi):
                            found_bull.append("ARC_SIMPLE")
                        if (hi2 > hi1 and hi2 > hi3 and (hi2 - hi3) >= 0.20 * w_span
                                and lo3 >= min(lo1, lo2) * 0.999 and c < o and c < lo3 and prev_cl >= prev_tip_lo):
                            found_bear.append("ARC_SIMPLE")

                    # (D) Volume Burst + 4CP (disabled by default; red bar in 12M backtest)
                    if ENABLE_VOLBURST_4CP and L >= 8 and i >= s + 7:
                        base_vol = vols[s:i - 3]
                        med_vol = float(np.median(base_vol)) if len(base_vol) else 0.0
                        burst_ok = (med_vol > 0.0) and (vols[max(s, i - 5):i + 1].max() >= 1.80 * med_vol)
                        if burst_ok:
                            c3, o3 = closes[i - 3], opens[i - 3]
                            c2, o2 = closes[i - 2], opens[i - 2]
                            c1, o1 = closes[i - 1], opens[i - 1]
                            base_lo = lows[s:i - 3].min()
                            base_hi = highs[s:i - 3].max()
                            base_sp = max(base_hi - base_lo, 1e-9)
                            b_prev = abs(c1 - o1)
                            if (c3 < o3 and c2 < o2 and c1 > o1 and c > o
                                    and c > c1 and c > max(o2, o3) and c_body >= 0.90 * b_prev
                                    and lows[i - 3:i + 1].min() <= base_lo + 0.35 * base_sp):
                                found_bull.append("VOLBURST_4CP")
                            if (c3 > o3 and c2 > o2 and c1 < o1 and c < o
                                    and c < c1 and c < min(o2, o3) and c_body >= 0.90 * b_prev
                                    and highs[i - 3:i + 1].max() >= base_hi - 0.35 * base_sp):
                                found_bear.append("VOLBURST_4CP")

                    for side, plist in (("LONG", found_bull), ("SHORT", found_bear)):
                        if not plist:
                            continue
                        is_long = (side == "LONG")
                        if is_long and (last_imp["used_l"] >= MAX_TRIGGERS_PER_IMP or i - last_sig_l < COOLDOWN_CCP_BARS):
                            continue
                        if (not is_long) and (last_imp["used_s"] >= MAX_TRIGGERS_PER_IMP or i - last_sig_s < COOLDOWN_CCP_BARS):
                            continue

                        sl_win = 4 if "VOLBURST_4CP" in plist else min(L + 1, max(5, k + 1))
                        buf = max(atrs[i] * SL_BUFFER_ATR, c * 0.0003)
                        raw_sl = (lows[i - sl_win + 1:i + 1].min() - buf) if is_long else (highs[i - sl_win + 1:i + 1].max() + buf)
                        raw_dist = (c - raw_sl) if is_long else (raw_sl - c)
                        if raw_dist <= 0.0 or raw_dist > c * MAX_SL_PCT:
                            continue

                        qfl_ok, qfl_rat, qfl_h = _check_ccp_qfl_touch(
                            last_imp, side, min(w_l.min(), l), max(w_h.max(), h), recent_up, recent_down
                        )
                        # Strictly backward-only QFL signal confluence (zero lookahead)
                        lo_idx = max(0, i - QFL_CONFLUENCE_LOOKBACK)
                        q_slice = q_long_arr[lo_idx:i + 1] if is_long else q_short_arr[lo_idx:i + 1]
                        near_hits = np.where(q_slice == 1)[0]
                        near_ok = (len(near_hits) > 0)
                        if (not qfl_ok) and near_ok:
                            hit_i = lo_idx + int(near_hits[-1])
                            qfl_h = float(q_mh_arr[hit_i])
                            qfl_rat = float(q_qr_arr[hit_i])

                        cont_rev = "CONT" if ((last_imp["dir"] == 1 and is_long) or (last_imp["dir"] == -1 and not is_long)) else "REV"
                        if is_long:
                            last_imp["used_l"] += 1
                            last_sig_l = i
                            c_long[i] = 1
                            c_pat_l[i] = plist[0]
                            c_pause_l[i] = float(L)
                            c_qfl_touch_l[i] = int(qfl_ok)
                            c_qfl_conf_l[i] = int(qfl_ok or near_ok)
                            c_mh_l[i] = qfl_h
                            c_qr_l[i] = qfl_rat
                            c_sl_l[i] = raw_sl
                            c_cvr_l[i] = cont_rev
                        else:
                            last_imp["used_s"] += 1
                            last_sig_s = i
                            c_short[i] = 1
                            c_pat_s[i] = plist[0]
                            c_pause_s[i] = float(L)
                            c_qfl_touch_s[i] = int(qfl_ok)
                            c_qfl_conf_s[i] = int(qfl_ok or near_ok)
                            c_mh_s[i] = qfl_h
                            c_qr_s[i] = qfl_rat
                            c_sl_s[i] = raw_sl
                            c_cvr_s[i] = cont_rev

        # Swing leg body-to-body update (zero lookahead)
        rev_th = max(atrs[i] * LEG_REV_ATR_MULT, MIN_MOVE_USD * 0.25)
        if active_dir == 1:
            if b_hi >= leg_ext_body:
                leg_ext_body = b_hi
                leg_ext_idx = i
            elif (leg_ext_body - b_lo) >= rev_th:
                leg_sz = max(0.0, leg_ext_body - leg_start_body)
                if leg_sz >= MIN_MOVE_USD:
                    recent_up.append(leg_sz)
                    last_imp = {
                        "dir": 1, "start_body": leg_start_body,
                        "end_body": leg_ext_body, "ext_idx": leg_ext_idx,
                        "height": leg_sz, "used_l": 0, "used_s": 0,
                    }
                active_dir = -1
                leg_start_body = leg_ext_body
                leg_ext_body = b_lo
                leg_ext_idx = i
        else:
            if b_lo <= leg_ext_body:
                leg_ext_body = b_lo
                leg_ext_idx = i
            elif (b_hi - leg_ext_body) >= rev_th:
                leg_sz = max(0.0, leg_start_body - leg_ext_body)
                if leg_sz >= MIN_MOVE_USD:
                    recent_down.append(leg_sz)
                    last_imp = {
                        "dir": -1, "start_body": leg_start_body,
                        "end_body": leg_ext_body, "ext_idx": leg_ext_idx,
                        "height": leg_sz, "used_l": 0, "used_s": 0,
                    }
                active_dir = 1
                leg_start_body = leg_ext_body
                leg_ext_body = b_hi
                leg_ext_idx = i

    return {
        "c_long": c_long, "c_short": c_short, "c_pat_l": c_pat_l, "c_pat_s": c_pat_s,
        "c_pause_l": c_pause_l, "c_pause_s": c_pause_s,
        "c_qfl_touch_l": c_qfl_touch_l, "c_qfl_touch_s": c_qfl_touch_s,
        "c_qfl_conf_l": c_qfl_conf_l, "c_qfl_conf_s": c_qfl_conf_s,
        "c_mh_l": c_mh_l, "c_mh_s": c_mh_s, "c_qr_l": c_qr_l, "c_qr_s": c_qr_s,
        "c_sl_l": c_sl_l, "c_sl_s": c_sl_s, "c_cvr_l": c_cvr_l, "c_cvr_s": c_cvr_s,
    }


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

    # Higher Timeframe Trend / Sideways Detection (zero lookahead)
    out["bar_close_ts"] = out["timestamp"] + pd.Timedelta(minutes=TF_MINUTES)
    b1h = _compute_htf_bias(df_1h, 1, "bias_1h", HTF_1H_FLAT_PCT)
    b4h = _compute_htf_bias(df_4h, 4, "bias_4h", HTF_4H_FLAT_PCT)

    if not b1h.empty:
        out = pd.merge_asof(out, b1h, left_on="bar_close_ts", right_on="htf_close_ts", direction="backward").drop(columns=["htf_close_ts"])
    else:
        out["bias_1h"] = 0.0

    if not b4h.empty:
        out = pd.merge_asof(out, b4h, left_on="bar_close_ts", right_on="htf_close_ts", direction="backward").drop(columns=["htf_close_ts"])
    else:
        out["bias_4h"] = 0.0

    out["bias_1h"] = out["bias_1h"].fillna(0.0)
    out["bias_4h"] = out["bias_4h"].fillna(0.0)

    b1 = out["bias_1h"].to_numpy(dtype=float)
    b4 = out["bias_4h"].to_numpy(dtype=float)
    trend_arr = np.where((b1 == 1.0) & (b4 == 1.0), 1, np.where((b1 == -1.0) & (b4 == -1.0), -1, 0))
    out["trend_state"] = np.where(trend_arr == 1, "BULLISH", np.where(trend_arr == -1, "BEARISH", "SIDEWAYS"))

    opens = out["open"].to_numpy(dtype=float)
    closes = out["close"].to_numpy(dtype=float)
    highs = out["high"].to_numpy(dtype=float)
    lows = out["low"].to_numpy(dtype=float)
    vols = out["volume"].to_numpy(dtype=float)
    atrs = out["atr_14"].fillna(MIN_MOVE_USD * 0.25).to_numpy(dtype=float)

    qfl_res = _detect_qfl_pass(opens, closes, highs, lows, atrs, trend_arr)
    ccp_res = _detect_ccp_pass(opens, closes, highs, lows, vols, atrs, trend_arr, qfl_res)

    n = len(out)
    sig_long = np.zeros(n, dtype=int)
    sig_short = np.zeros(n, dtype=int)
    confirm_type = np.full(n, "", dtype=object)
    source_engine = np.full(n, "", dtype=object)
    matched_h = np.array(qfl_res["q_mh"], dtype=float)
    qfl_ratio = np.array(qfl_res["q_qr"], dtype=float)
    cur_leg_bars = np.array(qfl_res["q_leg_bars"], dtype=float)
    ref_move_id = np.array(qfl_res["q_ref_id"], dtype=object)
    ref_move_uses = np.array(qfl_res["q_ref_uses"], dtype=int)
    pause_bars = np.zeros(n, dtype=float)
    is_qfl_touch = np.zeros(n, dtype=float)
    cont_vs_rev = np.full(n, "", dtype=object)
    sl_ref_long = np.zeros(n, dtype=float)
    sl_ref_short = np.zeros(n, dtype=float)

    for i in range(n):
        tr_dir = int(trend_arr[i])
        if BOT_MODE == "QFL_ONLY":
            if qfl_res["q_long"][i] == 1:
                sig_long[i] = 1
                confirm_type[i] = qfl_res["q_ctype"][i]
                source_engine[i] = "QFL"
                sl_ref_long[i] = qfl_res["q_sl_long"][i]
                is_qfl_touch[i] = 1.0
            elif qfl_res["q_short"][i] == 1:
                sig_short[i] = 1
                confirm_type[i] = qfl_res["q_ctype"][i]
                source_engine[i] = "QFL"
                sl_ref_short[i] = qfl_res["q_sl_short"][i]
                is_qfl_touch[i] = 1.0
            continue

        # CcP-based modes (QFL_PLUS_CCP, QFL_PLUS_CCP_TREND, CCP_TREND_ONLY, CCP_DUAL_DIR)
        l_ok = (ccp_res["c_long"][i] == 1)
        s_ok = (ccp_res["c_short"][i] == 1)

        if BOT_MODE == "QFL_PLUS_CCP":
            l_ok = l_ok and (ccp_res["c_qfl_conf_l"][i] == 1)
            s_ok = s_ok and (ccp_res["c_qfl_conf_s"][i] == 1)
            src_tag = "QFL+CcP"
        elif BOT_MODE == "QFL_PLUS_CCP_TREND":
            l_ok = l_ok and (ccp_res["c_qfl_conf_l"][i] == 1) and (tr_dir == 1)
            s_ok = s_ok and (ccp_res["c_qfl_conf_s"][i] == 1) and (tr_dir == -1)
            src_tag = "QFL+CcP(T)"
        elif BOT_MODE == "CCP_TREND_ONLY":
            l_ok = l_ok and (tr_dir == 1)
            s_ok = s_ok and (tr_dir == -1)
            src_tag = "CcP(T)"
        elif BOT_MODE == "CCP_DUAL_DIR":
            src_tag = "CcP(All)"
        else:
            raise ValueError(f"Unknown BOT_MODE: {BOT_MODE}")

        if l_ok:
            sig_long[i] = 1
            confirm_type[i] = ccp_res["c_pat_l"][i]
            source_engine[i] = src_tag
            pause_bars[i] = ccp_res["c_pause_l"][i]
            is_qfl_touch[i] = float(ccp_res["c_qfl_touch_l"][i])
            cont_vs_rev[i] = ccp_res["c_cvr_l"][i]
            sl_ref_long[i] = ccp_res["c_sl_l"][i]
            if ccp_res["c_mh_l"][i] > 0.0:
                matched_h[i] = ccp_res["c_mh_l"][i]
                qfl_ratio[i] = ccp_res["c_qr_l"][i]
        elif s_ok:
            sig_short[i] = 1
            confirm_type[i] = ccp_res["c_pat_s"][i]
            source_engine[i] = src_tag
            pause_bars[i] = ccp_res["c_pause_s"][i]
            is_qfl_touch[i] = float(ccp_res["c_qfl_touch_s"][i])
            cont_vs_rev[i] = ccp_res["c_cvr_s"][i]
            sl_ref_short[i] = ccp_res["c_sl_s"][i]
            if ccp_res["c_mh_s"][i] > 0.0:
                matched_h[i] = ccp_res["c_mh_s"][i]
                qfl_ratio[i] = ccp_res["c_qr_s"][i]

    out["sig_long"] = sig_long
    out["sig_short"] = sig_short
    out["confirm_type"] = confirm_type
    out["source_engine"] = source_engine
    out["matched_h_usd"] = matched_h
    out["qfl_ratio"] = qfl_ratio
    out["cur_leg_bars"] = cur_leg_bars
    out["ref_move_id"] = ref_move_id
    out["ref_move_uses"] = ref_move_uses
    out["pause_bars"] = pause_bars
    out["is_qfl_touch"] = is_qfl_touch
    out["cont_vs_rev"] = cont_vs_rev
    out["sl_ref_long"] = sl_ref_long
    out["sl_ref_short"] = sl_ref_short

    for col in FEATURE_COLS:
        out[col] = pd.to_numeric(out[col], errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0.0)

    return out.drop(columns=["bar_close_ts"])


def calc_sl_tp(row, prev_row, side: str):
    entry = float(row["close"])
    if entry <= 0.0:
        return None
    atr = float(row["atr_14"]) if "atr_14" in row and pd.notna(row["atr_14"]) else entry * 0.002
    buffer = max(atr * SL_BUFFER_ATR, entry * 0.0003)

    if side == "LONG":
        pre_sl = float(row.get("sl_ref_long", 0.0))
        if pre_sl > 0.0:
            raw_sl = pre_sl
        else:
            is_1cp = str(row.get("confirm_type", "")).startswith("1CP")
            ref_low = float(row["low"]) if is_1cp else min(float(row["low"]), float(prev_row["low"]))
            raw_sl = ref_low - buffer
        raw_dist = entry - raw_sl
    else:
        pre_sl = float(row.get("sl_ref_short", 0.0))
        if pre_sl > 0.0:
            raw_sl = pre_sl
        else:
            is_1cp = str(row.get("confirm_type", "")).startswith("1CP")
            ref_high = float(row["high"]) if is_1cp else max(float(row["high"]), float(prev_row["high"]))
            raw_sl = ref_high + buffer
        raw_dist = raw_sl - entry

    min_dist = entry * MIN_SL_PCT
    max_dist = entry * MAX_SL_PCT
    if raw_dist <= 0.0 or raw_dist > max_dist:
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
    # Pure price-action R (No Fees, No early +1R BE)
    if future.empty or sl_dist <= 0.0:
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
        if (lo <= sl_curr) if is_long else (hi >= sl_curr):
            realized_r = ((sl_curr - entry) / sl_dist) if is_long else ((entry - sl_curr) / sl_dist)
            status = "WIN_TRAIL" if trail_active else "LOSS"
            break

        # 2. Hard Fixed TP close (default EXIT_MODE = "FIXED_1_2")
        if HARD_TP_RR is not None and fav_r >= HARD_TP_RR:
            tp_hit = True
            realized_r = float(HARD_TP_RR)
            status = "WIN_TP"
            break

        # 3. 1:2 touch -> SL trail to 1:1.8 (when EXIT_MODE = "TRAIL_1_8")
        if (not trail_active) and (fav_r >= TARGET_RR):
            trail_active = True
            tp_hit = True
            lock_r = max(TRAIL_LOCK_R, fav_r - TRAIL_AFTER_2R_GAP_R) if TRAIL_AFTER_2R_GAP_R > 0 else TRAIL_LOCK_R
            new_sl = (entry + lock_r * sl_dist) if is_long else (entry - lock_r * sl_dist)
            sl_curr = max(sl_curr, new_sl) if is_long else min(sl_curr, new_sl)
            if (cl <= sl_curr) if is_long else (cl >= sl_curr):
                realized_r = ((sl_curr - entry) / sl_dist) if is_long else ((entry - sl_curr) / sl_dist)
                status = "WIN_TRAIL"
                break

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

    stages = [
        (200.0, 1, "Seed Stage", 4.0, 8.0, "0.02 - 0.04 Lot"),
        (400.0, 2, "Foundation Phase", 8.0, 12.0, "0.04 - 0.06 Lot"),
        (1000.0, 3, "Early Scaling", 16.0, 20.0, "0.08 - 0.10 Lot"),
        (2000.0, 4, "Acceleration Phase", 30.0, 40.0, "0.15 - 0.20 Lot"),
        (5000.0, 5, "Consistent Growth", 60.0, 90.0, "0.30 - 0.45 Lot"),
        (10000.0, 6, "Professional Level", 150.0, 200.0, "0.75 - 1.00 Lot"),
        (float("inf"), 7, "Wealth Compounding", 300.0, 400.0, "1.50 - 2.00 Lot"),
    ]
    cap_pct = {"min": 0.04, "mid": 0.06, "max": 0.08}[mode]

    for cap, stage, phase, r_min, r_max, lot_ref in stages:
        if bal < cap:
            raw_risk = r_min if mode == "min" else ((r_min + r_max) / 2.0 if mode == "mid" else r_max)
            risk_usd = round(max(1.0, min(raw_risk, bal * cap_pct)), 2)
            return {
                "stage": stage,
                "phase": phase,
                "risk_usd": risk_usd,
                "risk_pct": round((risk_usd / bal) * 100.0, 2),
                "risk_range": f"${r_min:.0f}-${r_max:.0f}",
                "lot_ref": lot_ref,
                "eq_lot": round(risk_usd / 200.0, 2),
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
