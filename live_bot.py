import os
import json
import joblib
import pandas as pd

from datetime import datetime, timezone, timedelta
from strategy import (
    STRATEGY_VERSION, SYMBOL, TIMEFRAME, TF_MINUTES, BOT_MODE, EXIT_MODE,
    TARGET_RR, TRAIL_LOCK_R, TRAIL_AFTER_2R_GAP_R, HARD_TP_RR,
    LOOKAHEAD_BARS, FEATURE_COLS, STARTING_BALANCE,
    ML_THRESHOLD, USE_ML_FILTER, MAX_TRADES_PER_DAY, DAILY_MAX_LOSS_R,
    get_exchange, fetch_ohlcv_df, build_features_and_signals,
    calc_sl_tp, get_stage_plan, send_telegram
)

MAX_OPEN_TRADES = 1
MAX_CATCHUP_BARS = 24
MAX_ENTRY_DELAY_MIN = 20

STORAGE_DIR = os.getenv("BOT_STORAGE_DIR", ".")
os.makedirs(STORAGE_DIR, exist_ok=True)
TRADES_FILE = os.path.join(STORAGE_DIR, "trades_log_5m.csv")
STATE_FILE = os.path.join(STORAGE_DIR, "state_5m.json")
META_FILE = os.path.join(STORAGE_DIR, "model_meta_5m.json")

COLS = [
    "id", "entry_time", "last_bar_ts", "side", "source_engine",
    "trend_state", "confirm_type", "cont_vs_rev", "pause_bars",
    "is_qfl_touch", "ref_move_id", "ref_move_uses",
    "entry", "sl", "sl_curr", "tp", "trail_sl", "sl_dist",
    "qfl_ratio", "matched_h_usd", "confidence", "decision",
    "stage", "risk_usd", "btc_qty",
    "trail_active", "tp_hit", "max_r",
    "status", "exit_time", "exit_price", "net_r", "pnl_usd", "bars_held"
]
STR_COLS = [
    "id", "entry_time", "last_bar_ts", "side", "source_engine",
    "trend_state", "confirm_type", "cont_vs_rev", "ref_move_id",
    "decision", "status", "exit_time"
]


def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r") as f:
            st = json.load(f)
            st.setdefault("is_connected", True)
            return st
    return {
        "last_checked_ts": "",
        "last_report_date": "",
        "balance": STARTING_BALANCE,
        "is_connected": True,
    }


def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)


def notify_disconnect(state, reason):
    if state.get("is_connected", True):
        now_ist = (datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)).strftime("%Y-%m-%d %H:%M IST")
        send_telegram(f"BOT DISCONNECTED ({now_ist}) - {SYMBOL} {TIMEFRAME}\nReason: {reason}")
        state["is_connected"] = False
        save_state(state)


def notify_reconnect_if_needed(state):
    if not state.get("is_connected", True):
        now_ist = (datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)).strftime("%Y-%m-%d %H:%M IST")
        send_telegram(f"BOT RECONNECTED ({now_ist}) - {SYMBOL} {TIMEFRAME}\nLive scanning resumed.")
        state["is_connected"] = True


def load_trades():
    if os.path.exists(TRADES_FILE) and os.path.getsize(TRADES_FILE) > 0:
        df = pd.read_csv(TRADES_FILE)
        for c in COLS:
            if c not in df.columns:
                df[c] = "" if c in STR_COLS else 0.0
        for c in STR_COLS:
            df[c] = df[c].fillna("").astype(str)
        for c in COLS:
            if c not in STR_COLS:
                df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
        return df[COLS]
    return pd.DataFrame(columns=COLS)


def load_models():
    version_ok = False
    if os.path.exists(META_FILE):
        try:
            with open(META_FILE, "r") as f:
                meta = json.load(f)
            version_ok = (meta.get("strategy_version") == STRATEGY_VERSION)
        except Exception:
            version_ok = False

    if not version_ok:
        print(f"[INFO] model_meta_5m.json version mismatch (expected {STRATEGY_VERSION}); old models skipped until retrain.")
        return {}

    models = {}
    for side in ("long", "short"):
        path = os.path.join(STORAGE_DIR, f"model_{side}_5m.pkl")
        if os.path.exists(path):
            try:
                m = joblib.load(path)
                if getattr(m, "n_features_in_", -1) == len(FEATURE_COLS):
                    models[side] = m
                else:
                    print(f"[INFO] {path} feature count mismatch; skipped.")
            except Exception as e:
                print(f"[WARN] Could not load {path}: {e}")
    return models


def _check_daily_guards(trades, bar_ts):
    if MAX_TRADES_PER_DAY is None and DAILY_MAX_LOSS_R is None:
        return True
    if trades.empty:
        return True
    ist_day = (bar_ts + pd.Timedelta(hours=5, minutes=30)).strftime("%Y-%m-%d")
    take_df = trades[trades["decision"] == "TAKE"]
    if take_df.empty:
        return True
    entry_dts = pd.to_datetime(take_df["entry_time"], errors="coerce")
    same_day = take_df[(entry_dts + pd.Timedelta(hours=5, minutes=30)).dt.strftime("%Y-%m-%d") == ist_day]
    if MAX_TRADES_PER_DAY is not None and len(same_day) >= MAX_TRADES_PER_DAY:
        return False
    if DAILY_MAX_LOSS_R is not None:
        closed_day = same_day[same_day["status"] != "OPEN"]
        if not closed_day.empty and float(closed_day["net_r"].sum()) <= -abs(DAILY_MAX_LOSS_R):
            return False
    return True


def update_open_trades(trades, closed_df, state):
    if trades.empty:
        return trades
    for idx, t in trades.iterrows():
        if t["status"] != "OPEN":
            continue
        last_seen = pd.to_datetime(t["last_bar_ts"])
        future = closed_df[closed_df["timestamp"] > last_seen]
        if future.empty:
            continue

        side = t["side"]
        is_long = (side == "LONG")
        entry = float(t["entry"])
        sl_curr = float(t["sl_curr"])
        sl_dist = float(t["sl_dist"])
        tp = float(t["tp"])
        if tp <= 0.0 and sl_dist > 0.0:
            tp = (entry + TARGET_RR * sl_dist) if is_long else (entry - TARGET_RR * sl_dist)
        risk_usd = float(t["risk_usd"])
        trail_active = bool(int(t["trail_active"]))
        tp_hit = bool(int(t["tp_hit"]))
        max_r = float(t["max_r"])
        bars_held = int(t["bars_held"])
        is_take = (t["decision"] == "TAKE")

        closed_now = False
        status = "OPEN"
        realized_r = 0.0
        exit_price = 0.0
        exit_time = ""

        for _, f in future.iterrows():
            ts_str = str(f["timestamp"])
            lo, hi, cl = float(f["low"]), float(f["high"]), float(f["close"])
            bars_held += 1
            fav_r = ((hi - entry) / sl_dist) if is_long else ((entry - lo) / sl_dist)
            if fav_r > max_r:
                max_r = fav_r

            # 1. Conservative SL hit check pehle
            if (lo <= sl_curr) if is_long else (hi >= sl_curr):
                realized_r = ((sl_curr - entry) / sl_dist) if is_long else ((entry - sl_curr) / sl_dist)
                status = "WIN_TRAIL" if trail_active else "LOSS"
                exit_price, exit_time = sl_curr, ts_str
                closed_now = True
                break

            # 2. Hard Fixed 1:2 Close (default EXIT_MODE = "FIXED_1_2")
            if HARD_TP_RR is not None and fav_r >= HARD_TP_RR:
                tp_hit = True
                realized_r = float(HARD_TP_RR)
                status = "WIN_TP"
                exit_price = (entry + HARD_TP_RR * sl_dist) if is_long else (entry - HARD_TP_RR * sl_dist)
                exit_time = ts_str
                closed_now = True
                break

            # 3. 1:2 touch -> SL trail to 1:1.8 (when EXIT_MODE = "TRAIL_1_8")
            if (not trail_active) and (fav_r >= TARGET_RR):
                trail_active = True
                tp_hit = True
                lock_r = max(TRAIL_LOCK_R, fav_r - TRAIL_AFTER_2R_GAP_R) if TRAIL_AFTER_2R_GAP_R > 0 else TRAIL_LOCK_R
                new_sl = (entry + lock_r * sl_dist) if is_long else (entry - lock_r * sl_dist)
                sl_curr = max(sl_curr, new_sl) if is_long else min(sl_curr, new_sl)
                if is_take:
                    send_telegram(
                        f"TARGET 1:{TARGET_RR:.0f} HIT - {SYMBOL} {TIMEFRAME} {side}\n"
                        f"TP Zone {tp:.2f} reached! SL trailed to 1:{lock_r:.2f} ({sl_curr:.2f})\n"
                        f"Entry: {entry:.2f} | Profit locked"
                    )
                if (cl <= sl_curr) if is_long else (cl >= sl_curr):
                    realized_r = ((sl_curr - entry) / sl_dist) if is_long else ((entry - sl_curr) / sl_dist)
                    status = "WIN_TRAIL"
                    exit_price, exit_time = sl_curr, ts_str
                    closed_now = True
                    break

            elif trail_active and TRAIL_AFTER_2R_GAP_R > 0:
                lock_r = max(TRAIL_LOCK_R, max_r - TRAIL_AFTER_2R_GAP_R)
                new_sl = (entry + lock_r * sl_dist) if is_long else (entry - lock_r * sl_dist)
                if (is_long and new_sl > sl_curr + 0.01) or ((not is_long) and new_sl < sl_curr - 0.01):
                    sl_curr = new_sl
                    if is_take:
                        send_telegram(
                            f"SL TRAILED UP - {SYMBOL} {TIMEFRAME} {side}\n"
                            f"New SL: {sl_curr:.2f} (1:{lock_r:.2f} locked | Peak: {max_r:.2f}R)"
                        )
                if (cl <= sl_curr) if is_long else (cl >= sl_curr):
                    realized_r = ((sl_curr - entry) / sl_dist) if is_long else ((entry - sl_curr) / sl_dist)
                    status = "WIN_TRAIL"
                    exit_price, exit_time = sl_curr, ts_str
                    closed_now = True
                    break

            if bars_held >= LOOKAHEAD_BARS:
                realized_r = ((cl - entry) / sl_dist) if is_long else ((entry - cl) / sl_dist)
                status = "WIN_TARGET_TIMEOUT" if tp_hit else "TIMEOUT"
                exit_price, exit_time = cl, ts_str
                closed_now = True
                break

            trades.at[idx, "last_bar_ts"] = ts_str

        trades.at[idx, "sl_curr"] = round(sl_curr, 2)
        trades.at[idx, "trail_active"] = int(trail_active)
        trades.at[idx, "tp_hit"] = int(tp_hit)
        trades.at[idx, "max_r"] = round(max_r, 3)
        trades.at[idx, "bars_held"] = bars_held

        if closed_now:
            net_r = realized_r  # Pure price-action R (no fees)
            pnl_usd = net_r * risk_usd
            trades.at[idx, "status"] = status
            trades.at[idx, "exit_time"] = exit_time
            trades.at[idx, "exit_price"] = round(exit_price, 2)
            trades.at[idx, "net_r"] = round(net_r, 3)
            trades.at[idx, "pnl_usd"] = round(pnl_usd, 2)

            if is_take:
                old_stage = get_stage_plan(state["balance"])["stage"]
                state["balance"] = round(max(1.0, float(state["balance"]) + pnl_usd), 2)
                new_st = get_stage_plan(state["balance"])
                promo = ""
                if new_st["stage"] > old_stage:
                    promo = f"\nMILESTONE UP! Stage {old_stage} -> Stage {new_st['stage']} ({new_st['phase']})"
                send_telegram(
                    f"PAPER RESULT [{status}] - {SYMBOL} {TIMEFRAME} {side}\n"
                    f"Setup: {t['source_engine']} | {t['confirm_type']}\n"
                    f"Entry: {entry:.2f} -> Exit: {exit_price:.2f} | Max Seen: {max_r:.2f}R\n"
                    f"Result (No Fee): {net_r:+.2f}R ({pnl_usd:+.2f} USD)\n"
                    f"Balance: ${state['balance']:.2f} | Stage {new_st['stage']} ({new_st['phase']}) [{new_st['lot_mode']}]{promo}"
                )
    return trades


def format_stats(label, sub):
    if sub.empty:
        return f"{label}: 0 closed"
    closed = sub[sub["status"] != "OPEN"]
    if closed.empty:
        return f"{label}: 0 closed"
    cnt = len(closed)
    tp_hits = int((closed["tp_hit"].astype(int) == 1).sum())
    losses = int((closed["status"] == "LOSS").sum())
    net_r = float(closed["net_r"].astype(float).sum())
    return (
        f"{label}: {cnt} tr | 1:{TARGET_RR:.0f}+={tp_hits} ({tp_hits/cnt*100:.1f}%) | "
        f"L={losses} | Total={net_r:+.2f}R"
    )


def main():
    state = load_state()
    trades = load_trades()
    models = load_models()

    try:
        ex = get_exchange()
        df = fetch_ohlcv_df(ex, SYMBOL, TIMEFRAME, total_candles=1200, limit=300)
        if len(df) < 120:
            notify_disconnect(state, f"Exchange returned only {len(df)} bars")
            return

        df_1h = fetch_ohlcv_df(ex, SYMBOL, "1h", limit=150)
        df_4h = fetch_ohlcv_df(ex, SYMBOL, "4h", limit=150)
        if len(df_1h) < 30 or len(df_4h) < 15:
            notify_disconnect(state, f"Insufficient HTF candles (1h={len(df_1h)}, 4h={len(df_4h)})")
            return

        full = build_features_and_signals(df, df_1h, df_4h)

        now_utc = pd.Timestamp.now(tz="UTC").tz_localize(None)
        closed_df = (
            full[full["timestamp"] + pd.Timedelta(minutes=TF_MINUTES) <= now_utc]
            .reset_index(drop=True)
        )
        if len(closed_df) < 80:
            notify_disconnect(state, "Not enough closed candles received")
            return

        notify_reconnect_if_needed(state)
        trades = update_open_trades(trades, closed_df, state)

        last_checked_str = state.get("last_checked_ts", "")
        is_first_run = (not last_checked_str)
        if is_first_run:
            candidate_positions = [len(closed_df) - 1]
        else:
            last_checked_dt = pd.to_datetime(last_checked_str)
            mask = closed_df["timestamp"] > last_checked_dt
            candidate_positions = [int(i) for i in closed_df.index[mask].tolist()]
            if len(candidate_positions) > MAX_CATCHUP_BARS:
                candidate_positions = candidate_positions[-MAX_CATCHUP_BARS:]

        new_signals_count = 0
        for pos in candidate_positions:
            if pos < 1:
                continue
            row = closed_df.iloc[pos]
            prev_row = closed_df.iloc[pos - 1]
            bar_ts = row["timestamp"]
            bar_ts_str = str(bar_ts)
            age_min = (now_utc - (bar_ts + pd.Timedelta(minutes=TF_MINUTES))).total_seconds() / 60.0

            side = "LONG" if row["sig_long"] == 1 else ("SHORT" if row["sig_short"] == 1 else None)
            if side:
                plan = calc_sl_tp(row, prev_row, side)
                if plan is not None:
                    open_take_cnt = (
                        int(((trades["status"] == "OPEN") & (trades["decision"] == "TAKE")).sum())
                        if not trades.empty else 0
                    )
                    m = models.get(side.lower())
                    if m is not None:
                        X_live = closed_df.iloc[[pos]][FEATURE_COLS]
                        conf = float(m.predict_proba(X_live)[0][1])
                        ml_ok = (conf >= ML_THRESHOLD) if USE_ML_FILTER else True
                        mode_tag = f"ML {conf*100:.1f}% ({'GATE ON' if USE_ML_FILTER else 'log only'})"
                    else:
                        conf = 0.0
                        ml_ok = True
                        mode_tag = "RAW (no active ML filter)"

                    delay_ok = (age_min <= MAX_ENTRY_DELAY_MIN)
                    slots_ok = (open_take_cnt < MAX_OPEN_TRADES)
                    guard_ok = _check_daily_guards(trades, bar_ts)
                    decision = "TAKE" if (ml_ok and delay_ok and slots_ok and guard_ok) else "SKIP"

                    trade_id = f"{side}_{bar_ts_str.replace(' ', '_')}"
                    if trade_id not in trades["id"].values:
                        st = get_stage_plan(state["balance"])
                        btc_qty = st["risk_usd"] / plan["sl_dist"]
                        new_row = {
                            "id": trade_id, "entry_time": bar_ts_str, "last_bar_ts": bar_ts_str,
                            "side": side, "source_engine": str(row["source_engine"]),
                            "trend_state": str(row["trend_state"]),
                            "confirm_type": str(row["confirm_type"]),
                            "cont_vs_rev": str(row["cont_vs_rev"]),
                            "pause_bars": int(row["pause_bars"]),
                            "is_qfl_touch": int(row["is_qfl_touch"]),
                            "ref_move_id": str(row["ref_move_id"]),
                            "ref_move_uses": int(row["ref_move_uses"]),
                            "entry": round(plan["entry"], 2), "sl": round(plan["sl"], 2),
                            "sl_curr": round(plan["sl"], 2), "tp": round(plan["tp"], 2),
                            "trail_sl": round(plan["trail_sl"], 2), "sl_dist": round(plan["sl_dist"], 2),
                            "qfl_ratio": round(float(row["qfl_ratio"]), 4),
                            "matched_h_usd": round(float(row["matched_h_usd"]), 2),
                            "confidence": round(conf, 4), "decision": decision,
                            "stage": st["stage"], "risk_usd": st["risk_usd"],
                            "btc_qty": round(btc_qty, 5),
                            "trail_active": 0, "tp_hit": 0, "max_r": 0.0,
                            "status": "OPEN", "exit_time": "", "exit_price": 0.0,
                            "net_r": 0.0, "pnl_usd": 0.0, "bars_held": 0,
                        }
                        if trades.empty:
                            trades = pd.DataFrame([new_row], columns=COLS)
                        else:
                            trades = pd.concat([trades, pd.DataFrame([new_row], columns=COLS)], ignore_index=True)
                        new_signals_count += 1

                        if decision == "TAKE":
                            delay_note = f" | Delay: {age_min:.0f}m" if age_min >= 5 else ""
                            notional_usd = btc_qty * plan["entry"]
                            eff_lev = notional_usd / max(1.0, float(state["balance"]))
                            pause_info = f" | Pause: {int(row['pause_bars'])} bars ({row['cont_vs_rev']})" if int(row["pause_bars"]) > 0 else ""
                            qfl_info = f" | QFL: ${row['matched_h_usd']:.0f} ({row['qfl_ratio']*100:.1f}%)" if float(row["matched_h_usd"]) > 0 else ""
                            exit_line = (
                                f"Target (Fixed 1:{TARGET_RR:.0f}): {plan['tp']:.2f}"
                                if EXIT_MODE == "FIXED_1_2"
                                else f"Target (1:{TARGET_RR:.0f}): {plan['tp']:.2f} -> Trail SL (1:{TRAIL_LOCK_R:.1f}): {plan['trail_sl']:.2f}"
                            )
                            send_telegram(
                                f"PAPER TRADE [TAKE {side}] - {SYMBOL} ({TIMEFRAME}){delay_note}\n"
                                f"Candle (UTC): {bar_ts_str} | Trend: {row['trend_state']}\n"
                                f"Engine: {row['source_engine']} | Pattern: {row['confirm_type']}{pause_info}{qfl_info}\n"
                                f"Entry: {plan['entry']:.2f} | SL: {plan['sl']:.2f} (${plan['sl_dist']:.1f})\n"
                                f"{exit_line}\n"
                                f"{mode_tag} | No Fee\n"
                                f"Stage {st['stage']} ({st['phase']}) [{st['lot_mode']}] | Risk: ${st['risk_usd']:.2f} ({st['risk_pct']:.1f}%, range {st['risk_range']})\n"
                                f"Ref Lot: {st['lot_ref']} (Eq: {st['eq_lot']:.2f} lot) | BTC Qty: {btc_qty:.5f} | Notional: ${notional_usd:.0f} (~{eff_lev:.1f}x)"
                            )

            state["last_checked_ts"] = bar_ts_str

        if new_signals_count > 0:
            trades = update_open_trades(trades, closed_df, state)

        today_ist = (datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)).strftime("%Y-%m-%d")
        if is_first_run or today_ist != state.get("last_report_date", ""):
            st = get_stage_plan(state["balance"])
            open_cnt = int((trades["status"] == "OPEN").sum()) if not trades.empty else 0
            last_trend = str(closed_df.iloc[-1]["trend_state"])
            exit_lbl = f"Fixed 1:{TARGET_RR:.0f}" if EXIT_MODE == "FIXED_1_2" else f"1:{TARGET_RR:.0f}->1:{TRAIL_LOCK_R:.1f}"
            header = (
                f"MMC {TIMEFRAME} QFL+CcP CONNECTED ({today_ist} IST) - {SYMBOL}"
                if is_first_run
                else f"Daily MMC Live Report ({today_ist} IST) - {SYMBOL} {TIMEFRAME}"
            )
            report = "\n".join([
                header,
                f"Mode: {BOT_MODE} | Exit: {exit_lbl} | Trend Now: {last_trend} | Fees: OFF",
                f"ML Models: {list(models.keys()) if models else 'NONE (run Weekly Auto Retrain)'} | Gate: {'ON' if USE_ML_FILTER else 'OFF (log only)'}",
                format_stats("Raw (All)", trades),
                format_stats("Bot (TAKE)", trades[trades["decision"] == "TAKE"] if not trades.empty else trades),
                f"Open Virtual Trades: {open_cnt}",
                f"Paper Balance: ${state['balance']:.2f} | Stage {st['stage']} ({st['phase']}) [{st['lot_mode']}] | Risk: ${st['risk_usd']:.2f} ({st['risk_pct']:.1f}%, Eq: {st['eq_lot']:.2f} lot)",
            ])
            send_telegram(report)
            state["last_report_date"] = today_ist

        trades.to_csv(TRADES_FILE, index=False)
        save_state(state)

        last_close = float(closed_df.iloc[-1]["close"])
        open_all = int((trades["status"] == "OPEN").sum()) if not trades.empty else 0
        print(
            f"[{state['last_checked_ts']}] Mode={BOT_MODE} | Exit={EXIT_MODE} | Trend={closed_df.iloc[-1]['trend_state']} | "
            f"Scanned={len(candidate_positions)} | New={new_signals_count} | Close={last_close:.2f} | Open={open_all} | Bal=${state['balance']:.2f}"
        )

    except Exception as e:
        notify_disconnect(state, str(e))
        raise


if __name__ == "__main__":
    main()
