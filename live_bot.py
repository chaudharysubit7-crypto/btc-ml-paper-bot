import os
import json
from datetime import datetime, timezone, timedelta
import joblib
import pandas as pd

from strategy import (
    SYMBOL, TIMEFRAME, RR_RATIO, LOOKAHEAD_BARS, FEATURE_COLS,
    get_exchange, fetch_ohlcv_df, build_features_and_signals,
    calc_sl_tp, send_telegram
)

THRESHOLD = 0.55
REQUIRE_HTF = True
TRADES_FILE = "trades_log.csv"
STATE_FILE = "state.json"

COLS = [
    "id", "entry_time", "side", "entry", "sl", "tp", "sl_pct", "fee_r",
    "confidence", "decision", "status", "exit_time", "exit_price", "pnl_r"
]

def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r") as f:
            return json.load(f)
    return {"last_checked_ts": "", "last_report_date": ""}

def save_state(state):
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)

def load_trades():
    if os.path.exists(TRADES_FILE) and os.path.getsize(TRADES_FILE) > 0:
        return pd.read_csv(TRADES_FILE)
    return pd.DataFrame(columns=COLS)

def update_open_trades(trades, closed_df):
    if trades.empty:
        return trades
    for idx, t in trades.iterrows():
        if t["status"] != "OPEN":
            continue
        entry_ts = pd.to_datetime(t["entry_time"])
        future = closed_df[closed_df["timestamp"] > entry_ts]
        if future.empty:
            continue

        side = t["side"]
        entry, sl, tp = float(t["entry"]), float(t["sl"]), float(t["tp"])
        sl_pct, fee_r = float(t["sl_pct"]), float(t["fee_r"])
        status, exit_price, exit_time, pnl_r = "OPEN", None, "", 0.0

        for _, r in future.iterrows():
            if side == "LONG":
                if r["low"] <= sl:
                    status, exit_price, exit_time, pnl_r = "LOSS", sl, str(r["timestamp"]), -1.0 - fee_r
                    break
                if r["high"] >= tp:
                    status, exit_price, exit_time, pnl_r = "WIN", tp, str(r["timestamp"]), RR_RATIO - fee_r
                    break
            else:
                if r["high"] >= sl:
                    status, exit_price, exit_time, pnl_r = "LOSS", sl, str(r["timestamp"]), -1.0 - fee_r
                    break
                if r["low"] <= tp:
                    status, exit_price, exit_time, pnl_r = "WIN", tp, str(r["timestamp"]), RR_RATIO - fee_r
                    break

        if status == "OPEN" and len(future) >= LOOKAHEAD_BARS:
            last_f = future.iloc[LOOKAHEAD_BARS - 1]
            exit_price = float(last_f["close"])
            exit_time = str(last_f["timestamp"])
            raw_r = ((exit_price - entry) / (entry * sl_pct)) if side == "LONG" else ((entry - exit_price) / (entry * sl_pct))
            pnl_r = raw_r - fee_r
            status = "TIMEOUT"

        if status != "OPEN":
            trades.at[idx, "status"] = status
            trades.at[idx, "exit_time"] = exit_time
            trades.at[idx, "exit_price"] = round(exit_price, 2)
            trades.at[idx, "pnl_r"] = round(pnl_r, 3)

            if t["decision"] == "TAKE":
                icon = "WIN" if status == "WIN" else ("LOSS" if status == "LOSS" else "TIMEOUT")
                send_telegram(
                    f"PAPER RESULT [{icon}] - {SYMBOL}\n"
                    f"Side: {side} | Entry: {entry:.2f} -> Exit: {exit_price:.2f}\n"
                    f"Net Result (after est. fees): {pnl_r:+.2f}R\n"
                    f"ML Confidence tha: {float(t['confidence'])*100:.1f}%"
                )
    return trades

def format_stats(label, sub):
    closed = sub[sub["status"].isin(["WIN", "LOSS", "TIMEOUT"])]
    if closed.empty:
        return f"{label}: abhi 0 closed trades"
    wins = int((closed["status"] == "WIN").sum())
    losses = int((closed["status"] == "LOSS").sum())
    wr = wins / len(closed) * 100
    net_r = float(closed["pnl_r"].astype(float).sum())
    return f"{label}: {len(closed)} trades | {wins}W/{losses}L | WR: {wr:.1f}% | Net: {net_r:+.2f}R"

def main():
    state = load_state()
    trades = load_trades()

    ex = get_exchange()
    df = fetch_ohlcv_df(ex, SYMBOL, TIMEFRAME, limit=1000)
    df_1h = fetch_ohlcv_df(ex, SYMBOL, "1h", limit=200)
    df_4h = fetch_ohlcv_df(ex, SYMBOL, "4h", limit=200)

    full = build_features_and_signals(df, df_1h, df_4h, require_htf=REQUIRE_HTF)
    closed_df = full.iloc[:-1]  # Live unfinished candle (-1) ko exclude karein
    trades = update_open_trades(trades, closed_df)

    # Latest closed candle check
    last_row = closed_df.iloc[-1]
    last_ts = str(last_row["timestamp"])

    if last_ts != state["last_checked_ts"]:
        side = "LONG" if last_row["sig_long"] == 1 else ("SHORT" if last_row["sig_short"] == 1 else None)
        if side:
            model_path = f"model_{side.lower()}.pkl"
            conf = 0.0
            if os.path.exists(model_path):
                model = joblib.load(model_path)
                X_live = closed_df.iloc[[-1]][FEATURE_COLS]
                conf = float(model.predict_proba(X_live)[0][1])

            entry, sl, tp, sl_pct, fee_r = calc_sl_tp(last_row, side)
            decision = "TAKE" if conf >= THRESHOLD else "SKIP"
            trade_id = f"{side}_{last_ts.replace(' ', '_')}"

            if trade_id not in trades["id"].values:
                new_row = {
                    "id": trade_id, "entry_time": last_ts, "side": side,
                    "entry": round(entry, 2), "sl": round(sl, 2), "tp": round(tp, 2),
                    "sl_pct": round(sl_pct, 5), "fee_r": round(fee_r, 4),
                    "confidence": round(conf, 4), "decision": decision,
                    "status": "OPEN", "exit_time": "", "exit_price": "", "pnl_r": 0.0
                }
                trades = pd.concat([trades, pd.DataFrame([new_row])], ignore_index=True)

                if decision == "TAKE":
                    send_telegram(
                        f"PAPER TRADE ALERT [TAKE {side}] - {SYMBOL} ({TIMEFRAME})\n"
                        f"Entry: {entry:.2f}\nSL: {sl:.2f} | TP: {tp:.2f} (1:{RR_RATIO})\n"
                        f"ML Confidence: {conf*100:.1f}%\nTime (UTC): {last_ts}"
                    )
                else:
                    send_telegram(
                        f"SETUP SKIPPED [AVOID {side}] - {SYMBOL} ({TIMEFRAME})\n"
                        f"Entry: {entry:.2f} | ML Confidence: {conf*100:.1f}% (below {THRESHOLD*100:.0f}%)\n"
                        f"Shadow tracking ON hai result check karne ke liye."
                    )
        state["last_checked_ts"] = last_ts

    # Daily IST Summary Report
    today_ist = (datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)).strftime("%Y-%m-%d")
    if today_ist != state["last_report_date"]:
        open_cnt = int((trades["status"] == "OPEN").sum()) if not trades.empty else 0
        report = "\n".join([
            f"Daily Live Test Report ({today_ist} IST) - {SYMBOL}",
            format_stats("Raw Strategy (All)", trades),
            format_stats("ML Filtered (TAKE)", trades[trades["decision"] == "TAKE"] if not trades.empty else trades),
            f"Abhi Open Virtual Trades: {open_cnt}"
        ])
        send_telegram(report)
        state["last_report_date"] = today_ist

    trades.to_csv(TRADES_FILE, index=False)
    save_state(state)

if __name__ == "__main__":
    main()
