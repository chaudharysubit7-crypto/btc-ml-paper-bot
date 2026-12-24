import os
import json
import joblib
import pandas as pd

from datetime import datetime, timezone, timedelta
from strategy import (
    SYMBOL, TIMEFRAME, TF_MINUTES, TP1_RR, TP1_CLOSE_PCT, BE_TRIGGER_R, BE_LOCK_R,
    RUNNER_LOCK_R, LOOKAHEAD_BARS, FEATURE_COLS, STARTING_BALANCE,
    COINSWITCH_EXEC_MODE, get_coinswitch_rt_fee_pct,
    get_exchange, fetch_ohlcv_df, build_features_and_signals,
    calc_sl_tp, get_stage_plan, send_telegram
)

THRESHOLD = 0.52
MAX_OPEN_TRADES = 1
MAX_CATCHUP_BARS = 24
MAX_ENTRY_DELAY_MIN = 20

STORAGE_DIR = os.getenv("BOT_STORAGE_DIR", ".")
os.makedirs(STORAGE_DIR, exist_ok=True)
TRADES_FILE = os.path.join(STORAGE_DIR, "trades_log_5m.csv")
STATE_FILE = os.path.join(STORAGE_DIR, "state_5m.json")

COLS = [
    "id", "entry_time", "last_bar_ts", "side", "confirm_type",
    "entry", "sl", "sl_curr", "tp1", "tp2", "sl_dist", "fee_r",
    "qfl_ratio", "matched_h_usd", "confidence", "decision",
    "stage", "risk_usd", "btc_qty",
    "be_active", "tp1_hit", "realized_r", "rem_weight", "max_r",
    "status", "exit_time", "exit_price", "net_r", "pnl_usd", "bars_held"
]
STR_COLS = ["id", "entry_time", "last_bar_ts", "side", "confirm_type", "decision", "status", "exit_time"]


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
    models = {}
    for side in ("long", "short"):
        path = os.path.join(STORAGE_DIR, f"model_{side}_5m.pkl")
        if os.path.exists(path):
            try:
                models[side] = joblib.load(path)
            except Exception as e:
                print(f"[WARN] Could not load {path}: {e}")
    return models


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
        entry = float(t["entry"])
        sl_curr = float(t["sl_curr"])
        tp1, tp2 = float(t["tp1"]), float(t["tp2"])
        sl_dist, fee_r = float(t["sl_dist"]), float(t["fee_r"])
        risk_usd = float(t["risk_usd"])
        be_active = bool(int(t["be_active"]))
        tp1_hit = bool(int(t["tp1_hit"]))
        realized_r = float(t["realized_r"])
        rem_weight = float(t["rem_weight"])
        max_r = float(t["max_r"])
        bars_held = int(t["bars_held"])
        is_take = (t["decision"] == "TAKE")

        closed_now = False
        status = "OPEN"
        exit_price = 0.0
        exit_time = ""

        for _, f in future.iterrows():
            ts_str = str(f["timestamp"])
            lo, hi, cl = float(f["low"]), float(f["high"]), float(f["close"])
            bars_held += 1
            fav_r = ((hi - entry) / sl_dist) if side == "LONG" else ((entry - lo) / sl_dist)
            if fav_r > max_r:
                max_r = fav_r

            sl_touched = (lo <= sl_curr) if side == "LONG" else (hi >= sl_curr)
            if sl_touched:
                exit_r = ((sl_curr - entry) / sl_dist) if side == "LONG" else ((entry - sl_curr) / sl_dist)
                realized_r += rem_weight * exit_r
                status = "WIN_TP1_BE" if tp1_hit else ("BE" if be_active else "LOSS")
                exit_price, exit_time = sl_curr, ts_str
                closed_now = True
                break

            if tp1_hit:
                tp2_touched = (hi >= tp2) if side == "LONG" else (lo <= tp2)
                if tp2_touched:
                    realized_r += rem_weight * (abs(tp2 - entry) / sl_dist)
                    status = "WIN_RUNNER"
                    exit_price, exit_time = tp2, ts_str
                    closed_now = True
                    break
            else:
                tp1_touched = (hi >= tp1) if side == "LONG" else (lo <= tp1)
                if tp1_touched:
                    tp1_hit = True
                    be_active = True
                    realized_r += TP1_CLOSE_PCT * TP1_RR
                    rem_weight = 1.0 - TP1_CLOSE_PCT
                    sl_curr = entry + RUNNER_LOCK_R * sl_dist if side == "LONG" else entry - RUNNER_LOCK_R * sl_dist
                    if is_take:
                        send_telegram(
                            f"TP1 (1:2) HIT - {SYMBOL} {TIMEFRAME} {side}\n"
                            f"{int(TP1_CLOSE_PCT*100)}% booked at {tp1:.2f} (+{realized_r:.2f}R safe)\n"
                            f"Runner active toward TP2: {tp2:.2f} | Runner SL: {sl_curr:.2f}"
                        )
                    if rem_weight <= 1e-9:
                        status, exit_price, exit_time = "WIN_TP1", tp1, ts_str
                        closed_now = True
                        break
                elif not be_active and fav_r >= BE_TRIGGER_R:
                    be_active = True
                    sl_curr = entry + BE_LOCK_R * sl_dist if side == "LONG" else entry - BE_LOCK_R * sl_dist
                    if is_take:
                        send_telegram(
                            f"BREAKEVEN ACTIVE (+{BE_TRIGGER_R:.1f}R) - {SYMBOL} {TIMEFRAME} {side}\n"
                            f"SL shifted to {sl_curr:.2f} (Entry: {entry:.2f})"
                        )

            if bars_held >= LOOKAHEAD_BARS:
                rem_r = ((cl - entry) / sl_dist) if side == "LONG" else ((entry - cl) / sl_dist)
                realized_r += rem_weight * rem_r
                status = "WIN_TP1_TIMEOUT" if tp1_hit else "TIMEOUT"
                exit_price, exit_time = cl, ts_str
                closed_now = True
                break

            trades.at[idx, "last_bar_ts"] = ts_str

        trades.at[idx, "sl_curr"] = round(sl_curr, 2)
        trades.at[idx, "be_active"] = int(be_active)
        trades.at[idx, "tp1_hit"] = int(tp1_hit)
        trades.at[idx, "realized_r"] = round(realized_r, 4)
        trades.at[idx, "rem_weight"] = round(rem_weight, 4)
        trades.at[idx, "max_r"] = round(max_r, 3)
        trades.at[idx, "bars_held"] = bars_held

        if closed_now:
            net_r = realized_r - fee_r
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
                    f"Entry: {entry:.2f} -> Exit: {exit_price:.2f} | Max Seen: {max_r:.2f}R\n"
                    f"Net (CoinSwitch {COINSWITCH_EXEC_MODE} fees): {net_r:+.2f}R ({pnl_usd:+.2f} USD)\n"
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
    tp1_hits = int((closed["tp1_hit"].astype(int) == 1).sum())
    runners = int((closed["status"] == "WIN_RUNNER").sum())
    bes = int((closed["status"] == "BE").sum())
    losses = int((closed["status"] == "LOSS").sum())
    net_r = float(closed["net_r"].astype(float).sum())
    return (
        f"{label}: {cnt} tr | 1:2={tp1_hits} ({tp1_hits/cnt*100:.1f}%) | "
        f"Run={runners} | BE={bes} | L={losses} | Net={net_r:+.2f}R"
    )


def main():
    state = load_state()
    trades = load_trades()
    models = load_models()

    try:
        ex = get_exchange()
        df = fetch_ohlcv_df(ex, SYMBOL, TIMEFRAME, total_candles=900, limit=300)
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
                        ml_ok = (conf >= THRESHOLD)
                        mode_tag = f"ML {conf*100:.1f}%"
                    else:
                        conf = 0.0
                        ml_ok = True
                        mode_tag = "RAW (model missing)"

                    delay_ok = (age_min <= MAX_ENTRY_DELAY_MIN)
                    slots_ok = (open_take_cnt < MAX_OPEN_TRADES)
                    decision = "TAKE" if (ml_ok and delay_ok and slots_ok) else "SKIP"

                    trade_id = f"{side}_{bar_ts_str.replace(' ', '_')}"
                    if trade_id not in trades["id"].values:
                        st = get_stage_plan(state["balance"])
                        btc_qty = st["risk_usd"] / plan["sl_dist"]
                        new_row = {
                            "id": trade_id, "entry_time": bar_ts_str, "last_bar_ts": bar_ts_str,
                            "side": side, "confirm_type": str(row["confirm_type"]),
                            "entry": round(plan["entry"], 2), "sl": round(plan["sl"], 2),
                            "sl_curr": round(plan["sl"], 2), "tp1": round(plan["tp1"], 2),
                            "tp2": round(plan["tp2"], 2), "sl_dist": round(plan["sl_dist"], 2),
                            "fee_r": round(plan["fee_r"], 4),
                            "qfl_ratio": round(float(row["qfl_ratio"]), 4),
                            "matched_h_usd": round(float(row["matched_h_usd"]), 2),
                            "confidence": round(conf, 4), "decision": decision,
                            "stage": st["stage"], "risk_usd": st["risk_usd"],
                            "btc_qty": round(btc_qty, 5),
                            "be_active": 0, "tp1_hit": 0, "realized_r": 0.0,
                            "rem_weight": 1.0, "max_r": 0.0,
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
                            send_telegram(
                                f"PAPER TRADE [TAKE {side}] - {SYMBOL} ({TIMEFRAME}){delay_note}\n"
                                f"Candle (UTC): {bar_ts_str}\n"
                                f"Setup: {row['confirm_type']} | Matched Move: ${row['matched_h_usd']:.1f} (QFL {row['qfl_ratio']*100:.1f}%)\n"
                                f"Entry: {plan['entry']:.2f} | SL: {plan['sl']:.2f} (${plan['sl_dist']:.1f})\n"
                                f"BE Trigger (+1R) -> TP1 (1:2): {plan['tp1']:.2f} | TP2 (1:{plan['tp2_rr']:.1f}): {plan['tp2']:.2f}\n"
                                f"{mode_tag} | CoinSwitch Fee ({COINSWITCH_EXEC_MODE}): {plan['fee_r']:.2f}R\n"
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
            fee_rt_pct = get_coinswitch_rt_fee_pct() * 100.0
            header = (
                f"MMC {TIMEFRAME} GITHUB 24/7 CONNECTED ({today_ist} IST) - {SYMBOL}"
                if is_first_run
                else f"Daily MMC Live Report ({today_ist} IST) - {SYMBOL} {TIMEFRAME}"
            )
            report = "\n".join([
                header,
                f"Models: {list(models.keys()) if models else 'NONE (run Weekly Auto Retrain)'}",
                f"Fees: CoinSwitch PRO BTC Futures ({COINSWITCH_EXEC_MODE}, RT={fee_rt_pct:.4f}%)",
                format_stats("Raw (All)", trades),
                format_stats("ML (TAKE)", trades[trades["decision"] == "TAKE"] if not trades.empty else trades),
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
            f"[{state['last_checked_ts']}] Scanned={len(candidate_positions)} bars | "
            f"NewSignals={new_signals_count} | Close={last_close:.2f} | Open={open_all} | Bal=${state['balance']:.2f}"
        )

    except Exception as e:
        notify_disconnect(state, str(e))
        raise


if __name__ == "__main__":
    main()
