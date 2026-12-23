import os
import time
import requests
import ccxt
import numpy as np
import pandas as pd

# ==========================================================
# MAIN CONFIG (Coinbase BTC/USD 5m - Dollar Point Mode)
# ==========================================================
EXCHANGE_ID = "coinbase"
SYMBOL = "BTC/USD"
TIMEFRAME = "5m"
TF_MINUTES = 5

# Move Copy & Match + QFL Zone (Body-to-Body, exact USD points)
QFL_START = 0.89                 # 0.89 se QFL Zone start
QFL_END = 1.02                   # Minor 2% edge overshoot cover karne ke liye
MAX_ZONE_USES = 2                # Ek copied move max 2 signals dega
ZONE_COOLDOWN_BARS = 3           # 3 x 5m = 15 min cooldown
MAX_MOVE_AGE_BARS = 576          # 48 ghante (576 x 5m) ke andar ke moves match karein
MIN_MOVE_USD = 200.0             # Noise filter ($) - bade moves ke liye 400-600 USD try karein
MIN_MOVE_ATR_MULT = 2.0          # Move kam se kam 2x ATR ka hona chahiye
REVERSAL_FRAC = 0.35             # Pichla leg khatam maanne ke liye 35% pullback (0.30 bhi try kar sakte hain)
KEEP_LAST_MOVES = 16
REQUIRE_CUR_LEG_HEALTHY = False  # True karenge toh sirf healthy current move allow hoga

# Risk-Reward: 1:2 + Breakeven + Beyond 1:2 Runner
BE_TRIGGER_R = 1.0               # +1.0R touch hote hi SL -> Breakeven
BE_LOCK_R = 0.0                  # 0.0 = exact Entry (0.1 karenge toh halka fee cushion)
TP1_RR = 2.0                     # Core target: fixed 1:2 RR
TP1_CLOSE_PCT = 0.50             # 1:2 par 50% book (+1R locked), 50% runner chalta rahega
RUNNER_LOCK_R = 0.0              # TP1 ke baad runner SL (0.0R BE ya +1.0R set kar sakte hain)
DEFAULT_RUNNER_RR = 4.0          # Agar aage koi Reversal Area na mile toh 1:4 runner TP2
MAX_RUNNER_RR = 7.0              # Wazir cap (1:7 max runner TP2)
LOOKAHEAD_BARS = 144             # 5m x 144 = 12 ghante max virtual hold time

# SL & Fee Safety (5m BTC/USD)
SL_BUFFER_USD = 15.0             # Confirmation wick se $15 bahar SL
MIN_SL_USD = 120.0               # Fee impact control rakhne ke liye min SL ($)
MAX_SL_USD = 1000.0              # Abnormal news spike candle skip ($)
ROUND_TRIP_FEE_PCT = 0.0008      # ~0.08% estimate (apne actual Coinbase fee tier se match karein)

# 7-Stage Plan
STARTING_BALANCE = 100.0
USE_CONSERVATIVE_STAGE_RISK = True  # True = range ka lower $ risk (safe start)

STAGE_PLAN = [
    {"stage": 1, "min_bal": 0,     "max_bal": 200,   "label": "$100",            "lot_ref": "0.02 - 0.04", "risk_usd": (4.0, 8.0),     "pct": (0.04, 0.08), "phase": "Seed Stage"},
    {"stage": 2, "min_bal": 200,   "max_bal": 400,   "label": "$200 - $300",     "lot_ref": "0.04 - 0.06", "risk_usd": (8.0, 12.0),    "pct": (0.04, 0.04), "phase": "Foundation Phase"},
    {"stage": 3, "min_bal": 400,   "max_bal": 1000,  "label": "$400 - $500",     "lot_ref": "0.08 - 0.10", "risk_usd": (16.0, 20.0),   "pct": (0.04, 0.04), "phase": "Early Scaling"},
    {"stage": 4, "min_bal": 1000,  "max_bal": 2000,  "label": "$1,000",          "lot_ref": "0.15 - 0.20", "risk_usd": (30.0, 40.0),   "pct": (0.03, 0.04), "phase": "Acceleration Phase"},
    {"stage": 5, "min_bal": 2000,  "max_bal": 5000,  "label": "$2,000 - $3,000", "lot_ref": "0.30 - 0.45", "risk_usd": (60.0, 90.0),   "pct": (0.03, 0.03), "phase": "Consistent Growth"},
    {"stage": 6, "min_bal": 5000,  "max_bal": 10000, "label": "$5,000",          "lot_ref": "0.75 - 1.00", "risk_usd": (150.0, 200.0), "pct": (0.03, 0.04), "phase": "Professional Level"},
    {"stage": 7, "min_bal": 10000, "max_bal": 1e12,  "label": "$10,000+",        "lot_ref": "1.50 - 2.00", "risk_usd": (300.0, 400.0), "pct": (0.03, 0.04), "phase": "Wealth Compounding"},
]

# ML Model Features (Core + QFL + Rattrap + TBC + Volume + HTF)
FEATURE_COLS = [
    # Copy & Match + QFL Core
    "qfl_ratio", "matched_h_usd", "match_err_pct", "zone_uses",
    "qfl_to_tfl_ratio", "cur_leg_bars", "cur_leg_healthy",
    # Confirmations & Rattrap
    "is_rattrap", "is_after_effect", "is_tonbo_3cp", "is_2cp_engulf",
    "is_1cp_hammer", "is_liq_sweep", "confirm_count",
    # Candle Anatomy
    "body_ratio", "engulf_mult", "upper_wick", "lower_wick", "is_bullish",
    # Rest Core Context (TBC, Squeeze, Vol Burst, HTF, Session)
    "tbc_curve", "squeeze_ratio", "vol_ratio", "vol_burst",
    "bos_choch_dir", "dist_ema20_pct", "atr_usd", "atr_pct", "rsi_14",
    "bias_30m", "bias_1h", "bias_4h", "hour_utc",
]


def get_stage_plan(balance):
    bal = max(float(balance), 0.0)
    chosen = STAGE_PLAN[0]
    for st in STAGE_PLAN:
        if st["min_bal"] <= bal < st["max_bal"]:
            chosen = st
            break
    lo_r, hi_r = chosen["risk_usd"]
    lo_p, _ = chosen["pct"]
    if chosen["stage"] == 7:
        risk_usd = max(lo_r, round(bal * lo_p, 2))
    else:
        risk_usd = lo_r if USE_CONSERVATIVE_STAGE_RISK else round((lo_r + hi_r) / 2.0, 2)
    return {
        "stage": chosen["stage"],
        "phase": chosen["phase"],
        "label": chosen["label"],
        "lot_ref": chosen["lot_ref"],
        "risk_usd": round(float(risk_usd), 2),
    }


def get_exchange():
    return getattr(ccxt, EXCHANGE_ID)({"enableRateLimit": True})


def _safe_fetch(exchange, symbol, timeframe, since=None, limit=300):
    for attempt in range(3):
        try:
            if since is not None:
                return exchange.fetch_ohlcv(symbol, timeframe, since=since, limit=limit)
            return exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
        except Exception as e:
            if attempt == 2:
                print(f"[WARN] fetch_ohlcv failed ({timeframe}): {e}")
                return []
            time.sleep(1.5 * (attempt + 1))
    return []


def fetch_ohlcv_df(exchange, symbol, timeframe, total_candles=None, limit=300):
    if total_candles is None:
        rows = _safe_fetch(exchange, symbol, timeframe, limit=limit)
        if not rows:
            return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
        df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        return df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)

    tf_ms = exchange.parse_timeframe(timeframe) * 1000
    since = exchange.milliseconds() - (total_candles * tf_ms)
    all_rows, last_ts = [], 0
    max_iters = int(total_candles / limit) + 25

    for _ in range(max_iters):
        rows = _safe_fetch(exchange, symbol, timeframe, since=since, limit=limit)
        if not rows:
            break
        new_rows = [r for r in rows if r[0] > last_ts]
        if not new_rows:
            break
        all_rows.extend(new_rows)
        last_ts = new_rows[-1][0]
        since = last_ts + tf_ms
        if len(all_rows) >= total_candles:
            break
        time.sleep(0.15)

    if not all_rows:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
    df = pd.DataFrame(all_rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    return df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)


def _htf_bias(htf_df, col_name):
    if htf_df is None or htf_df.empty or len(htf_df) < 10:
        return pd.DataFrame(columns=["timestamp", col_name])
    h = htf_df.copy().sort_values("timestamp")
    ema20 = h["close"].ewm(span=20, adjust=False).mean()
    ema50 = h["close"].ewm(span=50, adjust=False).mean()
    # shift(1): sirf COMPLETED HTF candle ka bias (no lookahead)
    h[col_name] = np.where(ema20 > ema50, 1, -1)
    h[col_name] = h[col_name].shift(1)
    return h[["timestamp", col_name]].dropna().reset_index(drop=True)


def _compute_tbc_curve(closes, window=20):
    """Rolling 2nd-order polynomial curvature (TBC bending slope acceleration)."""
    n = len(closes)
    out = np.zeros(n)
    x = np.arange(window, dtype=float)
    x = x - x.mean()
    x2 = x ** 2
    denom = np.sum((x2 - x2.mean()) ** 2) + 1e-9
    xc = x2 - x2.mean()
    for i in range(window - 1, n):
        y = closes[i - window + 1 : i + 1]
        y_norm = (y - y.mean()) / (np.std(y) + 1e-9)
        out[i] = float(np.dot(xc, y_norm) / denom)
    return out


def _detect_healthy_move_flag(i, is_green, is_red, b_size, up=True):
    """3 lagataar same color YA small-same + big-same + small-opposite."""
    if i < 2:
        return False
    if up:
        three_same = bool(is_green[i] and is_green[i - 1] and is_green[i - 2])
        sandwich = (
            bool(is_green[i - 2] and is_green[i - 1] and is_red[i])
            and b_size[i - 1] > max(b_size[i - 2], b_size[i]) * 1.15
            and b_size[i - 2] <= b_size[i - 1] * 0.75
            and b_size[i] <= b_size[i - 1] * 0.65
        )
        return three_same or sandwich
    else:
        three_same = bool(is_red[i] and is_red[i - 1] and is_red[i - 2])
        sandwich = (
            bool(is_red[i - 2] and is_red[i - 1] and is_green[i])
            and b_size[i - 1] > max(b_size[i - 2], b_size[i]) * 1.15
            and b_size[i - 2] <= b_size[i - 1] * 0.75
            and b_size[i] <= b_size[i - 1] * 0.65
        )
        return three_same or sandwich


def build_features_and_signals(df, df_1h=None, df_4h=None):
    d = df.copy().sort_values("timestamp").reset_index(drop=True)
    n = len(d)
    if n < 60:
        return d

    opens = d["open"].values.astype(float)
    highs = d["high"].values.astype(float)
    lows = d["low"].values.astype(float)
    closes = d["close"].values.astype(float)
    b_high = np.maximum(opens, closes)
    b_low = np.minimum(opens, closes)
    b_size = np.abs(closes - opens)
    is_green = closes > opens
    is_red = closes < opens

    # 1. Candle Structure
    d["body"] = b_size
    d["range"] = (highs - lows) + 1e-9
    d["body_ratio"] = d["body"] / d["range"]
    d["upper_wick"] = (highs - b_high) / d["range"]
    d["lower_wick"] = (b_low - lows) / d["range"]
    d["is_bullish"] = is_green.astype(int)
    prev_body = pd.Series(b_size).shift(1).values
    d["engulf_mult"] = np.clip(b_size / (prev_body + 1e-9), 0.0, 10.0)

    # 2. Volatility, Trend, Volume Burst, Squeeze, RSI
    ema20 = d["close"].ewm(span=20, adjust=False).mean()
    d["dist_ema20_pct"] = (d["close"] - ema20) / d["close"]

    tr = pd.concat([
        d["high"] - d["low"],
        (d["high"] - d["close"].shift(1)).abs(),
        (d["low"] - d["close"].shift(1)).abs(),
    ], axis=1).max(axis=1)
    d["atr_usd"] = tr.rolling(14).mean().bfill()
    d["atr_pct"] = d["atr_usd"] / d["close"]
    atr_arr = d["atr_usd"].values

    d["vol_ratio"] = d["volume"] / (d["volume"].rolling(20).mean() + 1e-9)
    d["vol_burst"] = ((d["vol_ratio"] >= 1.8) & (d["body_ratio"] >= 0.55)).astype(int)

    # Squeeze / Bubble compression (recent 12-bar=1h range vs prior 48-bar=4h range)
    r12 = d["high"].rolling(12).max() - d["low"].rolling(12).min()
    r48 = (d["high"].rolling(48).max() - d["low"].rolling(48).min()) + 1e-9
    d["squeeze_ratio"] = (r12 / r48).fillna(1.0)

    # TBC Trend Bending curvature
    d["tbc_curve"] = _compute_tbc_curve(closes, window=20)

    delta = d["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    d["rsi_14"] = (100 - (100 / (1 + gain / (loss + 1e-9)))).fillna(50.0)
    d["hour_utc"] = d["timestamp"].dt.hour

    # Minor BOS / CHOCH proxy (strictly shifted)
    prev_sh = d["high"].rolling(20).max().shift(1)
    prev_sl = d["low"].rolling(20).min().shift(1)
    bos_raw = np.where(d["close"] > prev_sh, 1, np.where(d["close"] < prev_sl, -1, 0))
    d["bos_choch_dir"] = pd.Series(bos_raw).replace(0, np.nan).ffill().fillna(0).astype(int)

    # 3. Direct & Indirect Confirmation Signals
    po = d["open"].shift(1).values
    pc = d["close"].shift(1).values
    br = d["body_ratio"].values
    uw = d["upper_wick"].values
    lw = d["lower_wick"].values
    em = d["engulf_mult"].values

    # 1 CP: Hammer / Shooting Star (color-agnostic)
    cp1_buy = (lw >= 0.55) & (uw <= 0.30) & (lw >= 2.0 * br)
    cp1_sell = (uw >= 0.55) & (lw <= 0.30) & (uw >= 2.0 * br)

    # 2 CP: Engulfing (1.1x - 3.5x multiplier)
    cp2_buy = is_green & (pc < po) & (closes >= po) & (opens <= pc) & (br >= 0.30) & (em >= 1.1) & (em <= 3.5)
    cp2_sell = is_red & (pc > po) & (closes <= po) & (opens >= pc) & (br >= 0.30) & (em >= 1.1) & (em <= 3.5)

    # TONBO + 3CP
    is_tonbo = (br <= 0.22) & (d["range"].values >= 0.5 * atr_arr)
    tonbo_prev = np.roll(is_tonbo, 1)
    tonbo_prev[0] = False
    mid_prev2 = (np.roll(opens, 2) + np.roll(closes, 2)) / 2.0
    tonbo_3cp_buy = tonbo_prev & is_green & (closes > np.maximum(np.roll(highs, 1), mid_prev2))
    tonbo_3cp_sell = tonbo_prev & is_red & (closes < np.minimum(np.roll(lows, 1), mid_prev2))
    tonbo_3cp_buy[:2] = False
    tonbo_3cp_sell[:2] = False

    # MMC - RATTRAP (Fake breakout/breakdown of 1h box -> snap back inside)
    box_hi = d["high"].rolling(12).max().shift(2).values
    box_lo = d["low"].rolling(12).min().shift(2).values
    prev_lo = np.roll(lows, 1)
    prev_hi = np.roll(highs, 1)
    rattrap_bull = (
        ~np.isnan(box_lo)
        & ((lows < box_lo) | (prev_lo < box_lo))
        & (closes > box_lo)
        & is_green
        & (br >= 0.35)
    )
    rattrap_bear = (
        ~np.isnan(box_hi)
        & ((highs > box_hi) | (prev_hi > box_hi))
        & (closes < box_hi)
        & is_red
        & (br >= 0.35)
    )
    rattrap_bull[:15] = False
    rattrap_bear[:15] = False

    # Internal Liquidity Sweep (30m internal swing high/low)
    int_lo = d["low"].rolling(6).min().shift(1).values
    int_hi = d["high"].rolling(6).max().shift(1).values
    liq_sweep_buy = ~np.isnan(int_lo) & (lows < int_lo) & (closes > int_lo) & is_green
    liq_sweep_sell = ~np.isnan(int_hi) & (highs > int_hi) & (closes < int_hi) & is_red

    # Indirect: After Effects (pichle 1-4 bars mein opposite confirmation fail hona)
    after_eff_buy = np.zeros(n, dtype=bool)
    after_eff_sell = np.zeros(n, dtype=bool)
    for i in range(5, n):
        for k in range(i - 4, i):
            if (cp1_sell[k] or cp2_sell[k]) and closes[i] > highs[k] and is_green[i] and br[i] >= 0.40:
                after_eff_buy[i] = True
                break
        for k in range(i - 4, i):
            if (cp1_buy[k] or cp2_buy[k]) and closes[i] < lows[k] and is_red[i] and br[i] >= 0.40:
                after_eff_sell[i] = True
                break

    # 4. Higher Timeframe Bias: 30m (resampled), 1h, 4h (strictly shifted completed bars)
    df_30m = (
        d.set_index("timestamp")[["open", "high", "low", "close", "volume"]]
        .resample("30min")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
        .dropna()
        .reset_index()
    )
    d = pd.merge_asof(d, _htf_bias(df_30m, "bias_30m"), on="timestamp", direction="backward")
    if df_1h is not None and not df_1h.empty:
        d = pd.merge_asof(d, _htf_bias(df_1h, "bias_1h"), on="timestamp", direction="backward")
    else:
        d["bias_1h"] = d["bias_30m"]
    if df_4h is not None and not df_4h.empty:
        d = pd.merge_asof(d, _htf_bias(df_4h, "bias_4h"), on="timestamp", direction="backward")
    else:
        d["bias_4h"] = d["bias_1h"]
    for c in ["bias_30m", "bias_1h", "bias_4h"]:
        d[c] = d[c].fillna(0).astype(int)

    # 5. CORE ENGINE: Body-to-Body Healthy Move Copy & Match (Dollar Points) + QFL 0.89-1.02
    sig_long = np.zeros(n, dtype=int)
    sig_short = np.zeros(n, dtype=int)
    qfl_ratio_arr = np.zeros(n)
    matched_h_arr = np.zeros(n)
    match_err_arr = np.zeros(n)
    zone_uses_arr = np.zeros(n, dtype=int)
    qfl_tfl_arr = np.ones(n)
    cur_leg_bars_arr = np.zeros(n, dtype=int)
    cur_leg_healthy_arr = np.zeros(n, dtype=int)
    qfl_bot_arr = np.zeros(n)
    qfl_top_arr = np.zeros(n)
    confirm_type_arr = [""] * n
    is_rattrap_arr = np.zeros(n, dtype=int)
    is_ae_arr = np.zeros(n, dtype=int)
    is_tonbo_arr = np.zeros(n, dtype=int)
    is_2cp_arr = np.zeros(n, dtype=int)
    is_1cp_arr = np.zeros(n, dtype=int)
    is_liq_arr = np.zeros(n, dtype=int)
    conf_cnt_arr = np.zeros(n, dtype=int)
    rev_res_arr = np.zeros(n)   # Nearest prior completed UP move top (for LONG TP2)
    rev_sup_arr = np.zeros(n)   # Nearest prior completed DOWN move bottom (for SHORT TP2)

    completed_demand = []  # Healthy UP moves (copy -> SHORT)
    completed_supply = []  # Healthy DOWN moves (copy -> LONG)

    leg_dir = 1 if closes[1] >= closes[0] else -1
    leg_start_idx = 0
    leg_start_body = b_low[0] if leg_dir == 1 else b_high[0]
    leg_ext_idx = 1
    leg_ext_body = b_high[1] if leg_dir == 1 else b_low[1]
    leg_tfl_start = lows[0] if leg_dir == 1 else highs[0]
    leg_tfl_ext = highs[1] if leg_dir == 1 else lows[1]
    leg_healthy = False

    def _pick_confirm(side, i):
        if side == "LONG":
            flags = [
                ("RATTRAP", bool(rattrap_bull[i])),
                ("AFTER_EFFECT", bool(after_eff_buy[i])),
                ("TONBO_3CP", bool(tonbo_3cp_buy[i])),
                ("2CP_ENGULF", bool(cp2_buy[i])),
                ("1CP_HAMMER", bool(cp1_buy[i])),
                ("LIQ_SWEEP", bool(liq_sweep_buy[i])),
            ]
        else:
            flags = [
                ("RATTRAP", bool(rattrap_bear[i])),
                ("AFTER_EFFECT", bool(after_eff_sell[i])),
                ("TONBO_3CP", bool(tonbo_3cp_sell[i])),
                ("2CP_ENGULF", bool(cp2_sell[i])),
                ("1CP_HAMMER", bool(cp1_sell[i])),
                ("LIQ_SWEEP", bool(liq_sweep_sell[i])),
            ]
        return [name for name, ok in flags if ok]

    for i in range(2, n):
        min_move = max(MIN_MOVE_USD, MIN_MOVE_ATR_MULT * atr_arr[i])

        # Record nearest prior completed reversal levels (strictly past)
        hi_cands = [m["end_body"] for m in completed_demand if m["end_body"] > closes[i] + 2.0 * atr_arr[i]]
        lo_cands = [m["end_body"] for m in completed_supply if m["end_body"] < closes[i] - 2.0 * atr_arr[i]]
        rev_res_arr[i] = min(hi_cands) if hi_cands else 0.0
        rev_sup_arr[i] = max(lo_cands) if lo_cands else 0.0

        if leg_dir == 1:
            if b_high[i] >= leg_ext_body:
                leg_ext_body = b_high[i]
                leg_ext_idx = i
            if highs[i] > leg_tfl_ext:
                leg_tfl_ext = highs[i]
            if _detect_healthy_move_flag(i, is_green, is_red, b_size, up=True):
                leg_healthy = True

            cur_span = max(0.0, leg_ext_body - leg_start_body)
            tfl_span = max(1e-9, leg_tfl_ext - leg_tfl_start)
            cur_leg_bars_arr[i] = i - leg_start_idx
            cur_leg_healthy_arr[i] = int(leg_healthy)
            qfl_tfl_arr[i] = min(1.0, cur_span / tfl_span)

            # Match with previous HEALTHY Demand moves -> SHORT Setup
            if cur_span >= min_move * 0.80 and (not REQUIRE_CUR_LEG_HEALTHY or leg_healthy):
                best_pm, best_ratio, best_err = None, 0.0, 999.0
                for pm in completed_demand:
                    if i - pm["end_idx"] > MAX_MOVE_AGE_BARS or pm["uses"] >= MAX_ZONE_USES:
                        continue
                    ratio = cur_span / (pm["height"] + 1e-9)
                    if (
                        QFL_START <= ratio <= QFL_END
                        and closes[i] >= leg_start_body + 0.65 * pm["height"]
                        and closes[i] <= leg_start_body + 1.05 * pm["height"]
                    ):
                        err = abs(ratio - 0.95)
                        if err < best_err:
                            best_pm, best_ratio, best_err = pm, ratio, err

                if best_pm is not None:
                    qfl_ratio_arr[i] = best_ratio
                    matched_h_arr[i] = best_pm["height"]
                    match_err_arr[i] = abs(best_ratio - 1.0)
                    zone_uses_arr[i] = best_pm["uses"]
                    qfl_bot_arr[i] = leg_start_body + QFL_START * best_pm["height"]
                    qfl_top_arr[i] = leg_start_body + 1.00 * best_pm["height"]

                    active_confs = _pick_confirm("SHORT", i)
                    if active_confs and (i - best_pm["last_sig_idx"] >= ZONE_COOLDOWN_BARS):
                        sig_short[i] = 1
                        confirm_type_arr[i] = "+".join(active_confs[:2])
                        is_rattrap_arr[i] = int("RATTRAP" in active_confs)
                        is_ae_arr[i] = int("AFTER_EFFECT" in active_confs)
                        is_tonbo_arr[i] = int("TONBO_3CP" in active_confs)
                        is_2cp_arr[i] = int("2CP_ENGULF" in active_confs)
                        is_1cp_arr[i] = int("1CP_HAMMER" in active_confs)
                        is_liq_arr[i] = int("LIQ_SWEEP" in active_confs)
                        conf_cnt_arr[i] = len(active_confs)
                        best_pm["uses"] += 1
                        best_pm["last_sig_idx"] = i

            # Leg reversal check (Demand -> Supply)
            pullback = leg_ext_body - b_low[i]
            three_red = i >= 2 and is_red[i] and is_red[i - 1] and is_red[i - 2]
            if cur_span >= min_move and (
                (i - leg_ext_idx >= 2 and pullback >= REVERSAL_FRAC * cur_span)
                or (three_red and pullback >= 0.25 * cur_span)
            ):
                if leg_healthy and (leg_ext_idx - leg_start_idx >= 3):
                    completed_demand.append({
                        "start_idx": leg_start_idx, "end_idx": leg_ext_idx,
                        "start_body": leg_start_body, "end_body": leg_ext_body,
                        "height": cur_span, "uses": 0, "last_sig_idx": -999,
                    })
                    completed_demand = completed_demand[-KEEP_LAST_MOVES:]
                leg_dir = -1
                leg_start_idx = leg_ext_idx
                leg_start_body = leg_ext_body
                leg_tfl_start = leg_tfl_ext
                leg_ext_idx = i
                leg_ext_body = b_low[i]
                leg_tfl_ext = lows[i]
                leg_healthy = False

        else:  # leg_dir == -1 (Supply / DOWN leg)
            if b_low[i] <= leg_ext_body:
                leg_ext_body = b_low[i]
                leg_ext_idx = i
            if lows[i] < leg_tfl_ext:
                leg_tfl_ext = lows[i]
            if _detect_healthy_move_flag(i, is_green, is_red, b_size, up=False):
                leg_healthy = True

            cur_span = max(0.0, leg_start_body - leg_ext_body)
            tfl_span = max(1e-9, leg_tfl_start - leg_tfl_ext)
            cur_leg_bars_arr[i] = i - leg_start_idx
            cur_leg_healthy_arr[i] = int(leg_healthy)
            qfl_tfl_arr[i] = min(1.0, cur_span / tfl_span)

            # Match with previous HEALTHY Supply moves -> LONG Setup
            if cur_span >= min_move * 0.80 and (not REQUIRE_CUR_LEG_HEALTHY or leg_healthy):
                best_pm, best_ratio, best_err = None, 0.0, 999.0
                for pm in completed_supply:
                    if i - pm["end_idx"] > MAX_MOVE_AGE_BARS or pm["uses"] >= MAX_ZONE_USES:
                        continue
                    ratio = cur_span / (pm["height"] + 1e-9)
                    if (
                        QFL_START <= ratio <= QFL_END
                        and closes[i] <= leg_start_body - 0.65 * pm["height"]
                        and closes[i] >= leg_start_body - 1.05 * pm["height"]
                    ):
                        err = abs(ratio - 0.95)
                        if err < best_err:
                            best_pm, best_ratio, best_err = pm, ratio, err

                if best_pm is not None:
                    qfl_ratio_arr[i] = best_ratio
                    matched_h_arr[i] = best_pm["height"]
                    match_err_arr[i] = abs(best_ratio - 1.0)
                    zone_uses_arr[i] = best_pm["uses"]
                    qfl_top_arr[i] = leg_start_body - QFL_START * best_pm["height"]
                    qfl_bot_arr[i] = leg_start_body - 1.00 * best_pm["height"]

                    active_confs = _pick_confirm("LONG", i)
                    if active_confs and (i - best_pm["last_sig_idx"] >= ZONE_COOLDOWN_BARS):
                        sig_long[i] = 1
                        confirm_type_arr[i] = "+".join(active_confs[:2])
                        is_rattrap_arr[i] = int("RATTRAP" in active_confs)
                        is_ae_arr[i] = int("AFTER_EFFECT" in active_confs)
                        is_tonbo_arr[i] = int("TONBO_3CP" in active_confs)
                        is_2cp_arr[i] = int("2CP_ENGULF" in active_confs)
                        is_1cp_arr[i] = int("1CP_HAMMER" in active_confs)
                        is_liq_arr[i] = int("LIQ_SWEEP" in active_confs)
                        conf_cnt_arr[i] = len(active_confs)
                        best_pm["uses"] += 1
                        best_pm["last_sig_idx"] = i

            # Leg reversal check (Supply -> Demand)
            rebound = b_high[i] - leg_ext_body
            three_green = i >= 2 and is_green[i] and is_green[i - 1] and is_green[i - 2]
            if cur_span >= min_move and (
                (i - leg_ext_idx >= 2 and rebound >= REVERSAL_FRAC * cur_span)
                or (three_green and rebound >= 0.25 * cur_span)
            ):
                if leg_healthy and (leg_ext_idx - leg_start_idx >= 3):
                    completed_supply.append({
                        "start_idx": leg_start_idx, "end_idx": leg_ext_idx,
                        "start_body": leg_start_body, "end_body": leg_ext_body,
                        "height": cur_span, "uses": 0, "last_sig_idx": -999,
                    })
                    completed_supply = completed_supply[-KEEP_LAST_MOVES:]
                leg_dir = 1
                leg_start_idx = leg_ext_idx
                leg_start_body = leg_ext_body
                leg_tfl_start = leg_tfl_ext
                leg_ext_idx = i
                leg_ext_body = b_high[i]
                leg_tfl_ext = highs[i]
                leg_healthy = False

    d["sig_long"] = sig_long
    d["sig_short"] = sig_short
    d["qfl_ratio"] = qfl_ratio_arr
    d["matched_h_usd"] = matched_h_arr
    d["match_err_pct"] = match_err_arr
    d["zone_uses"] = zone_uses_arr
    d["qfl_to_tfl_ratio"] = qfl_tfl_arr
    d["cur_leg_bars"] = cur_leg_bars_arr
    d["cur_leg_healthy"] = cur_leg_healthy_arr
    d["qfl_bot"] = qfl_bot_arr
    d["qfl_top"] = qfl_top_arr
    d["confirm_type"] = confirm_type_arr
    d["is_rattrap"] = is_rattrap_arr
    d["is_after_effect"] = is_ae_arr
    d["is_tonbo_3cp"] = is_tonbo_arr
    d["is_2cp_engulf"] = is_2cp_arr
    d["is_1cp_hammer"] = is_1cp_arr
    d["is_liq_sweep"] = is_liq_arr
    d["confirm_count"] = conf_cnt_arr
    d["rev_res_usd"] = rev_res_arr
    d["rev_sup_usd"] = rev_sup_arr
    return d


def calc_sl_tp(row, prev_row, side):
    """Confirmation close par entry, wick ke bahar SL, 1:2 TP1 + Reversal Area TP2."""
    entry = float(row["close"])
    atr = float(row["atr_usd"])
    buf = max(SL_BUFFER_USD, 0.15 * atr)
    two_bar_conf = any(
        tag in str(row.get("confirm_type", ""))
        for tag in ("2CP_ENGULF", "TONBO_3CP", "RATTRAP", "AFTER_EFFECT")
    )

    if side == "LONG":
        wick_lo = min(float(row["low"]), float(prev_row["low"])) if two_bar_conf else float(row["low"])
        sl_dist = max(entry - (wick_lo - buf), MIN_SL_USD)
        if sl_dist > MAX_SL_USD:
            return None
        sl = entry - sl_dist
        tp1 = entry + TP1_RR * sl_dist
        rev_target = float(row.get("rev_res_usd", 0.0))
        if rev_target >= entry + 2.3 * sl_dist:
            tp2 = min(rev_target, entry + MAX_RUNNER_RR * sl_dist)
        else:
            tp2 = entry + DEFAULT_RUNNER_RR * sl_dist
    else:
        wick_hi = max(float(row["high"]), float(prev_row["high"])) if two_bar_conf else float(row["high"])
        sl_dist = max((wick_hi + buf) - entry, MIN_SL_USD)
        if sl_dist > MAX_SL_USD:
            return None
        sl = entry + sl_dist
        tp1 = entry - TP1_RR * sl_dist
        rev_target = float(row.get("rev_sup_usd", 0.0))
        if 0 < rev_target <= entry - 2.3 * sl_dist:
            tp2 = max(rev_target, entry - MAX_RUNNER_RR * sl_dist)
        else:
            tp2 = entry - DEFAULT_RUNNER_RR * sl_dist

    fee_r = (ROUND_TRIP_FEE_PCT * entry) / sl_dist
    tp2_rr = abs(tp2 - entry) / sl_dist
    return {
        "entry": entry, "sl": sl, "tp1": tp1, "tp2": tp2,
        "sl_dist": sl_dist, "tp2_rr": tp2_rr, "fee_r": fee_r,
    }


def simulate_trade_outcome(future_df, side, entry, sl, tp1, tp2, sl_dist, fee_r):
    """Conservative bar-by-bar simulation: SL check hamesha pehle (no optimistic bias)."""
    sl_curr = sl
    be_active = False
    tp1_hit = False
    realized_r = 0.0
    rem_weight = 1.0
    max_r = 0.0

    for _, f in future_df.iterrows():
        lo, hi = float(f["low"]), float(f["high"])
        fav_r = ((hi - entry) / sl_dist) if side == "LONG" else ((entry - lo) / sl_dist)
        if fav_r > max_r:
            max_r = fav_r

        # 1. Conservative SL hit check pehle
        sl_touched = (lo <= sl_curr) if side == "LONG" else (hi >= sl_curr)
        if sl_touched:
            exit_r = ((sl_curr - entry) / sl_dist) if side == "LONG" else ((entry - sl_curr) / sl_dist)
            realized_r += rem_weight * exit_r
            status = "WIN_TP1_BE" if tp1_hit else ("BE" if be_active else "LOSS")
            return {
                "status": status, "tp1_hit": int(tp1_hit), "be_active": int(be_active),
                "max_r": max_r, "net_r": realized_r - fee_r, "target_1to2": int(tp1_hit),
            }

        # 2. TP2 runner hit (TP1 ke baad ki candles par hi check hoga)
        if tp1_hit:
            tp2_touched = (hi >= tp2) if side == "LONG" else (lo <= tp2)
            if tp2_touched:
                realized_r += rem_weight * (abs(tp2 - entry) / sl_dist)
                return {
                    "status": "WIN_RUNNER", "tp1_hit": 1, "be_active": 1,
                    "max_r": max_r, "net_r": realized_r - fee_r, "target_1to2": 1,
                }
        else:
            # 3. TP1 (fixed 1:2 RR) check
            tp1_touched = (hi >= tp1) if side == "LONG" else (lo <= tp1)
            if tp1_touched:
                tp1_hit = True
                be_active = True
                realized_r += TP1_CLOSE_PCT * TP1_RR
                rem_weight = 1.0 - TP1_CLOSE_PCT
                sl_curr = entry + RUNNER_LOCK_R * sl_dist if side == "LONG" else entry - RUNNER_LOCK_R * sl_dist
                if rem_weight <= 1e-9:
                    return {
                        "status": "WIN_TP1", "tp1_hit": 1, "be_active": 1,
                        "max_r": max_r, "net_r": realized_r - fee_r, "target_1to2": 1,
                    }
            # 4. Breakeven trigger (+1.0R touch -> SL at Entry)
            elif not be_active and fav_r >= BE_TRIGGER_R:
                be_active = True
                sl_curr = entry + BE_LOCK_R * sl_dist if side == "LONG" else entry - BE_LOCK_R * sl_dist

    last_cl = float(future_df.iloc[-1]["close"])
    rem_r = ((last_cl - entry) / sl_dist) if side == "LONG" else ((entry - last_cl) / sl_dist)
    realized_r += rem_weight * rem_r
    status = "WIN_TP1_TIMEOUT" if tp1_hit else "TIMEOUT"
    return {
        "status": status, "tp1_hit": int(tp1_hit), "be_active": int(be_active),
        "max_r": max_r, "net_r": realized_r - fee_r, "target_1to2": int(tp1_hit),
    }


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
