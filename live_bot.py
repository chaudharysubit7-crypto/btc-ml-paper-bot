import os
import json
from datetime import datetime, timezone, timedelta
import pandas as pd

from strategy import (
    PAIRS_CONFIG, TIMEFRAME, TF_MINUTES,
    START_CAPITAL, FIXED_RISK_USD, DAILY_LOSS_LIMIT,
    MAX_ACTIVE_ZONES, RR_TARGET, MAX_HOLD_BARS,
    MAX_OPEN_PER_PAIR, MAX_TOTAL_OPEN_TRADES,
    fetch_market_data_for_pair, detect_impulse_zone,
    check_signal_on_bar, send_telegram
)

MAX_CATCHUP_BARS = 24
MAX_ENTRY_DELAY_MIN = 20

STORAGE_DIR = os.getenv("BOT_STORAGE_DIR", ".")
os.makedirs(STORAGE_DIR, exist_ok=True)
TRADES_FILE = os.path.join(STORAGE_DIR, "trades_log_5m.csv")
STATE_FILE = os.path.join(STORAGE_DIR, "state_5m.json")

COLS = [
    "id", "pair", "feed", "entry_time", "last_bar_ts", "direction",
    "move_size_usd", "qfl_bottom", "qfl_top",
    "entry", "sl", "tp", "sl_dist", "sl_pct", "risk_usd",
    "decision", "status", "exit_time", "exit_price",
    "pnl_usd", "capital_after", "bars_held"
]
STR_COLS = [
    "id", "pair", "feed", "entry_time", "last_bar_ts",
    "direction", "decision", "status", "exit_time"
]


def utc_to_ist_date(ts: pd.Timestamp) -> str:
    return (ts + pd.Timedelta(hours=5, minutes=30)).strftime("%Y-%m-%d")


def now_ist_str() -> str:
    return (datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)).strftime("%Y-%m-%d %H:%M IST")


def _default_pair_state(cfg: dict) -> dict:
    return {
        "sl_pct": cfg["base_sl_pct"],
        "active_zones": [],
        "last_checked_ts": "",
        "last_feed": "",
        "is_connected": True,
    }


def load_state() -> dict:
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, "r") as f:
            st = json.load(f)
    else:
        st = {}

    st.setdefault("capital", START_CAPITAL)
    st.setdefault("daily_pnl", {})
    st.setdefault("last_report_date", "")
    st.setdefault("capital_alert_sent", False)
    st.setdefault("pairs", {})

    for pair_name, cfg in PAIRS_CONFIG.items():
        if pair_name not in st["pairs"] or not isinstance(st["pairs"][pair_name], dict):
            st["pairs"][pair_name] = _default_pair_state(cfg)
        else:
            pst = st["pairs"][pair_name]
            pst.setdefault("sl_pct", cfg["base_sl_pct"])
            pst.setdefault("active_zones", [])
            pst.setdefault("last_checked_ts", "")
            pst.setdefault("last_feed", "")
            pst.setdefault("is_connected", True)

    return st


def save_state(state: dict):
    if len(state.get("daily_pnl", {})) > 10:
        keys = sorted(state["daily_pnl"].keys())[-10:]
        state["daily_pnl"] = {k: state["daily_pnl"][k] for k in keys}
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)


def load_trades() -> pd.DataFrame:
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


def notify_pair_disconnect(pst: dict, pair_name: str, reason: str):
    if pst.get("is_connected", True):
        send_telegram(f"FEED DISCONNECTED ({now_ist_str()}) - {pair_name} {TIMEFRAME}\nReason: {reason}")
        pst["is_connected"] = False


def notify_pair_reconnect(pst: dict, pair_name: str, feed: str):
    if not pst.get("is_connected", True):
        send_telegram(f"FEED RECONNECTED ({now_ist_str()}) - {pair_name} {TIMEFRAME}\nFeed: {feed}")
        pst["is_connected"] = True


def add_zone_if_detected(row, active_zones: list, min_move_body: float):
    zone = detect_impulse_zone(row, min_move_body)
    if zone is None:
        return
    if any(z.get("created_ts") == zone["created_ts"] for z in active_zones):
        return
    active_zones.append(zone)
    while len(active_zones) > MAX_ACTIVE_ZONES:
        active_zones.pop(0)


def update_open_trades(trades: pd.DataFrame, closed_df: pd.DataFrame, state: dict, pair_name: str) -> pd.DataFrame:
    if trades.empty:
        return trades

    cfg = PAIRS_CONFIG[pair_name]
    pst = state["pairs"][pair_name]

    for idx, t in trades.iterrows():
        if t["status"] != "OPEN" or t["pair"] != pair_name:
            continue

        last_seen = pd.to_datetime(t["last_bar_ts"])
        future = closed_df[closed_df["time"] > last_seen]
        if future.empty:
            continue

        direction = str(t["direction"])
        is_buy = (direction == "BUY")
        entry = float(t["entry"])
        sl = float(t["sl"])
        tp = float(t["tp"])
        sl_dist = float(t["sl_dist"])
        risk_usd = float(t["risk_usd"])
        bars_held = int(t["bars_held"])
        decision = str(t["decision"])

        closed_now = False
        outcome = "OPEN"
        pnl = 0.0
        exit_price = 0.0
        exit_time = ""

        for _, fut in future.iterrows():
            ts_str = str(fut["time"])
            lo, hi, cl = float(fut["low"]), float(fut["high"]), float(fut["close"])
            bars_held += 1

            # Conservative SL check first, then Fixed 1:2 TP (No Trailing)
            if is_buy:
                if lo <= sl:
                    outcome, pnl, exit_price, exit_time = "LOSS (SL)", -risk_usd, sl, ts_str
                    closed_now = True
                    break
                if hi >= tp:
                    outcome, pnl, exit_price, exit_time = "WIN (1:2 TP)", risk_usd * RR_TARGET, tp, ts_str
                    closed_now = True
                    break
            else:
                if hi >= sl:
                    outcome, pnl, exit_price, exit_time = "LOSS (SL)", -risk_usd, sl, ts_str
                    closed_now = True
                    break
                if lo <= tp:
                    outcome, pnl, exit_price, exit_time = "WIN (1:2 TP)", risk_usd * RR_TARGET, tp, ts_str
                    closed_now = True
                    break

            if bars_held >= MAX_HOLD_BARS:
                r_mult = ((cl - entry) / sl_dist) if is_buy else ((entry - cl) / sl_dist)
                pnl = round(r_mult * risk_usd, 2)
                outcome = "TIMEOUT"
                exit_price, exit_time = cl, ts_str
                closed_now = True
                break

            trades.at[idx, "last_bar_ts"] = ts_str

        trades.at[idx, "bars_held"] = bars_held

        if closed_now:
            trades.at[idx, "status"] = outcome
            trades.at[idx, "exit_time"] = exit_time
            trades.at[idx, "exit_price"] = round(exit_price, 2)
            trades.at[idx, "pnl_usd"] = round(pnl, 2)

            if decision == "TAKE":
                cur_sl = float(pst["sl_pct"])
                if pnl < 0:
                    pst["sl_pct"] = round(max(cfg["min_sl_pct"], cur_sl - cfg["sl_step"]), 6)
                else:
                    pst["sl_pct"] = round(min(cfg["max_sl_pct"], cur_sl + cfg["sl_step"]), 6)

                state["capital"] = round(max(0.0, float(state["capital"]) + pnl), 2)
                exit_day = utc_to_ist_date(pd.to_datetime(exit_time))
                state["daily_pnl"][exit_day] = round(state["daily_pnl"].get(exit_day, 0.0) + pnl, 2)
                trades.at[idx, "capital_after"] = state["capital"]

                send_telegram(
                    f"PAPER RESULT [{outcome}] - {pair_name} ({TIMEFRAME}) {direction}\n"
                    f"Entry: {entry:.2f} -> Exit: {exit_price:.2f} | Bars: {bars_held}\n"
                    f"PnL: ${pnl:+.2f} | Shared Today (IST): ${state['daily_pnl'][exit_day]:+.2f}\n"
                    f"Capital: ${state['capital']:.2f} | Next {cfg['code']} SL%: {pst['sl_pct']*100:.2f}%"
                )
            elif decision == "ALERT_ONLY":
                trades.at[idx, "capital_after"] = state["capital"]
                send_telegram(
                    f"ALERT-ONLY RESULT [{outcome}] - {pair_name} ({TIMEFRAME}) {direction}\n"
                    f"Entry: {entry:.2f} -> Exit: {exit_price:.2f} | Virtual PnL: ${pnl:+.2f}\n"
                    f"(Daily -${DAILY_LOSS_LIMIT:.0f} limit active — Capital unchanged: ${state['capital']:.2f})"
                )

    return trades


def format_stats(label: str, sub: pd.DataFrame) -> str:
    if sub.empty:
        return f"{label}: 0 closed"
    closed = sub[sub["status"] != "OPEN"]
    if closed.empty:
        return f"{label}: 0 closed"
    cnt = len(closed)
    wins = int((closed["pnl_usd"].astype(float) > 0).sum())
    losses = cnt - wins
    pnl = float(closed["pnl_usd"].astype(float).sum())
    return f"{label}: {cnt} tr | W={wins} L={losses} ({wins/cnt*100:.1f}%) | Net=${pnl:+.2f}"


def main():
    state = load_state()
    trades = load_trades()
    now_utc = pd.Timestamp.now(tz="UTC").tz_localize(None)
    any_first_run = False
    pair_summaries = []

    for pair_name, cfg in PAIRS_CONFIG.items():
        pst = state["pairs"][pair_name]
        try:
            closed_df, feed_name = fetch_market_data_for_pair(pair_name)
            if len(closed_df) < 30:
                notify_pair_disconnect(pst, pair_name, f"Insufficient candles ({len(closed_df)})")
                pair_summaries.append(f"{pair_name}: FEED ERROR")
                continue

            pst["last_feed"] = feed_name
            notify_pair_reconnect(pst, pair_name, feed_name)
            trades = update_open_trades(trades, closed_df, state, pair_name)

            last_checked_str = pst.get("last_checked_ts", "")
            is_first_run = (not last_checked_str)
            if is_first_run:
                any_first_run = True
                for pos in range(1, len(closed_df) - 1):
                    add_zone_if_detected(closed_df.iloc[pos], pst["active_zones"], cfg["min_move_body"])
                candidate_positions = [len(closed_df) - 1]
            else:
                last_checked_dt = pd.to_datetime(last_checked_str)
                mask = closed_df["time"] > last_checked_dt
                candidate_positions = [int(i) for i in closed_df.index[mask].tolist()]
                if len(candidate_positions) > MAX_CATCHUP_BARS:
                    candidate_positions = candidate_positions[-MAX_CATCHUP_BARS:]

            new_signals = 0
            for pos in candidate_positions:
                if pos < 1:
                    continue
                row = closed_df.iloc[pos]
                prev_row = closed_df.iloc[pos - 1]
                bar_ts = row["time"]
                bar_ts_str = str(bar_ts)
                age_min = (now_utc - (bar_ts + pd.Timedelta(minutes=TF_MINUTES))).total_seconds() / 60.0

                add_zone_if_detected(row, pst["active_zones"], cfg["min_move_body"])

                if float(state["capital"]) <= 0.0:
                    if not state.get("capital_alert_sent", False):
                        send_telegram("BOT PAUSED: Shared paper capital $0.00 ho chuka hai.")
                        state["capital_alert_sent"] = True
                    pst["last_checked_ts"] = bar_ts_str
                    continue

                direction, matched_zone = check_signal_on_bar(row, prev_row, pst["active_zones"])
                if direction and matched_zone is not None:
                    ist_day = utc_to_ist_date(bar_ts)
                    day_pnl = float(state["daily_pnl"].get(ist_day, 0.0))
                    daily_limit_hit = (day_pnl <= -DAILY_LOSS_LIMIT)

                    open_take = (
                        trades[(trades["status"] == "OPEN") & (trades["decision"] == "TAKE")]
                        if not trades.empty else pd.DataFrame()
                    )
                    open_pair_cnt = int((open_take["pair"] == pair_name).sum()) if not open_take.empty else 0
                    open_total_cnt = len(open_take)
                    delay_ok = (age_min <= MAX_ENTRY_DELAY_MIN)

                    if not delay_ok:
                        decision = "SKIP"
                    elif daily_limit_hit:
                        decision = "ALERT_ONLY"
                    elif open_pair_cnt < MAX_OPEN_PER_PAIR and open_total_cnt < MAX_TOTAL_OPEN_TRADES:
                        decision = "TAKE"
                    else:
                        decision = "SKIP"

                    trade_id = f"{cfg['code']}_{direction}_{bar_ts_str.replace(' ', '_')}"
                    if trade_id not in trades["id"].values:
                        matched_zone["used"] = True

                        entry = float(row["close"])
                        used_sl_pct = float(pst["sl_pct"])
                        sl_dist = entry * used_sl_pct
                        tp_dist = sl_dist * RR_TARGET
                        sl_px = (entry - sl_dist) if direction == "BUY" else (entry + sl_dist)
                        tp_px = (entry + tp_dist) if direction == "BUY" else (entry - tp_dist)

                        new_row = {
                            "id": trade_id,
                            "pair": pair_name,
                            "feed": feed_name,
                            "entry_time": bar_ts_str,
                            "last_bar_ts": bar_ts_str,
                            "direction": direction,
                            "move_size_usd": matched_zone["move_size"],
                            "qfl_bottom": matched_zone["bottom"],
                            "qfl_top": matched_zone["top"],
                            "entry": round(entry, 2),
                            "sl": round(sl_px, 2),
                            "tp": round(tp_px, 2),
                            "sl_dist": round(sl_dist, 2),
                            "sl_pct": round(used_sl_pct * 100.0, 3),
                            "risk_usd": FIXED_RISK_USD,
                            "decision": decision,
                            "status": "OPEN",
                            "exit_time": "",
                            "exit_price": 0.0,
                            "pnl_usd": 0.0,
                            "capital_after": state["capital"],
                            "bars_held": 0,
                        }
                        if trades.empty:
                            trades = pd.DataFrame([new_row], columns=COLS)
                        else:
                            trades = pd.concat([trades, pd.DataFrame([new_row], columns=COLS)], ignore_index=True)
                        new_signals += 1

                        if decision in ("TAKE", "ALERT_ONLY"):
                            delay_note = f" | Delay: {age_min:.0f}m" if age_min >= 5 else ""
                            hdr = (
                                f"PAPER TRADE [TAKE {direction}]"
                                if decision == "TAKE"
                                else f"ALERT-ONLY [{direction}] (Daily -${DAILY_LOSS_LIMIT:.0f} Limit)"
                            )
                            send_telegram(
                                f"{hdr} - {pair_name} ({TIMEFRAME}){delay_note}\n"
                                f"Feed: {feed_name} | Candle (UTC): {bar_ts_str}\n"
                                f"QFL Zone (0.89-1.0): {matched_zone['bottom']:.2f} - {matched_zone['top']:.2f} (Move: ${matched_zone['move_size']:.2f})\n"
                                f"Entry: {entry:.2f} | SL: {sl_px:.2f} ({used_sl_pct*100:.2f}%, ${sl_dist:.2f})\n"
                                f"TP (Fixed 1:{RR_TARGET:.0f}): {tp_px:.2f} (+${FIXED_RISK_USD*RR_TARGET:.0f} / -${FIXED_RISK_USD:.0f})\n"
                                f"Shared Capital: ${state['capital']:.2f} | Today (IST): ${day_pnl:+.2f}"
                            )

                pst["last_checked_ts"] = bar_ts_str

            if new_signals > 0:
                trades = update_open_trades(trades, closed_df, state, pair_name)

            last_row = closed_df.iloc[-1]
            c_px = float(last_row["close"])
            trend_lbl = (
                "BULL" if (c_px > float(last_row["ema_30m"]) and c_px > float(last_row["ema_4h"]))
                else ("BEAR" if (c_px < float(last_row["ema_30m"]) and c_px < float(last_row["ema_4h"])) else "MIXED")
            )
            unused_z = sum(1 for z in pst["active_zones"] if not z.get("used", False))
            pair_summaries.append(
                f"{pair_name} [{feed_name}]: Close={c_px:.2f} | 30m+4H={trend_lbl} | Zones={unused_z}/{len(pst['active_zones'])} | SL%={pst['sl_pct']*100:.2f}%"
            )
            print(
                f"[{pst['last_checked_ts']}] {pair_name} ({feed_name}) Close={c_px:.2f} | "
                f"Trend={trend_lbl} | Scanned={len(candidate_positions)} | New={new_signals} | "
                f"Zones={unused_z}/{len(pst['active_zones'])} | SL%={pst['sl_pct']*100:.2f}%"
            )

        except Exception as e:
            notify_pair_disconnect(pst, pair_name, str(e))
            pair_summaries.append(f"{pair_name}: ERROR ({e})")
            print(f"[ERROR] {pair_name}: {e}")

    # Daily IST report + first-run connected message
    today_ist = utc_to_ist_date(now_utc)
    if any_first_run or today_ist != state.get("last_report_date", ""):
        take_df = trades[trades["decision"] == "TAKE"] if not trades.empty else trades
        btc_df = take_df[take_df["pair"] == "BTC/USD"] if not take_df.empty else take_df
        xau_df = take_df[take_df["pair"] == "XAU/USD"] if not take_df.empty else take_df
        open_cnt = int(((trades["status"] == "OPEN") & (trades["decision"] == "TAKE")).sum()) if not trades.empty else 0

        hdr = (
            f"QFL 2-PAIR BOT CONNECTED ({today_ist} IST) - BTC/USD & XAU/USD ({TIMEFRAME})"
            if any_first_run
            else f"Daily QFL 2-Pair Report ({today_ist} IST) - BTC/USD & XAU/USD ({TIMEFRAME})"
        )
        send_telegram("\n".join([
            hdr,
            *pair_summaries,
            f"Rules: Fixed SL ${FIXED_RISK_USD:.0f} | Fixed TP 1:{RR_TARGET:.0f} (${FIXED_RISK_USD*RR_TARGET:.0f}) | Daily Cap -${DAILY_LOSS_LIMIT:.0f}",
            format_stats("BTC/USD", btc_df),
            format_stats("XAU/USD", xau_df),
            format_stats("TOTAL  ", take_df),
            f"Open Trades: {open_cnt}/{MAX_TOTAL_OPEN_TRADES} | Shared Capital: ${state['capital']:.2f}",
        ]))
        state["last_report_date"] = today_ist

    trades.to_csv(TRADES_FILE, index=False)
    save_state(state)
    print(f"Done | Shared Capital=${state['capital']:.2f}")


if __name__ == "__main__":
    main()
