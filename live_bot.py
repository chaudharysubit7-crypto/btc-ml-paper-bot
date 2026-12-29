import os
import json
import time
from datetime import datetime, timezone, timedelta
from typing import Optional
import pandas as pd

from strategy import (
    PAIRS_CONFIG, ENTRY_TIMEFRAMES, TF_MINUTES_MAP,
    START_CAPITAL, FIXED_RISK_USD, DAILY_LOSS_LIMIT,
    MAX_ACTIVE_ZONES, RR_TARGET,
    MAX_OPEN_PER_STREAM, MAX_OPEN_PER_PAIR, MAX_TOTAL_OPEN_TRADES,
    fetch_dual_market_data_for_pair, get_last_feed_note,
    update_multi_candle_leg, check_signal_on_bar,
    send_telegram, upsert_live_status_message
)

ENGINE_VER = "cb_gold_multi_v1"
MAX_CATCHUP_BARS_MAP = {"5m": 24, "1m": 30}

# 1-Minute Live Scanner Controls
SCAN_INTERVAL_SEC = int(os.getenv("SCAN_INTERVAL_SEC", "60"))    # Har 60 sec scan
MAX_SCANS_PER_RUN = int(os.getenv("MAX_SCANS_PER_RUN", "4"))     # GitHub 5m cron ke andar 4 scans
RUN_FOREVER = os.getenv("RUN_FOREVER", "0") == "1"               # Local PC/Termux par 24/7 loop
LIVE_MSG_MODE = os.getenv("LIVE_MSG_MODE", "EDIT").upper()       # "EDIT" (1 live msg) | "NEW" (har min msg)
TD_MIN_POLL_SEC = int(os.getenv("TD_MIN_POLL_SEC", "120"))       # TwelveData fallback quota guard

STORAGE_DIR = os.getenv("BOT_STORAGE_DIR", ".")
os.makedirs(STORAGE_DIR, exist_ok=True)
TRADES_FILE = os.path.join(STORAGE_DIR, "trades_log_5m.csv")
STATE_FILE = os.path.join(STORAGE_DIR, "state_5m.json")

COLS = [
    "id", "pair", "timeframe", "feed", "entry_time", "last_bar_ts", "direction",
    "move_size_usd", "leg_bars", "qfl_bottom", "qfl_top",
    "entry", "sl", "tp", "sl_dist", "sl_pct", "risk_usd",
    "decision", "status", "exit_time", "exit_price",
    "pnl_usd", "capital_after", "bars_held"
]
STR_COLS = [
    "id", "pair", "timeframe", "feed", "entry_time", "last_bar_ts",
    "direction", "decision", "status", "exit_time"
]


def utc_to_ist_date(ts: pd.Timestamp) -> str:
    return (ts + pd.Timedelta(hours=5, minutes=30)).strftime("%Y-%m-%d")


def now_ist_str() -> str:
    return (datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)).strftime("%Y-%m-%d %H:%M:%S IST")


def _default_tf_state(tf_cfg: dict) -> dict:
    return {
        "sl_pct": tf_cfg["base_sl_pct"],
        "active_zones": [],
        "leg_state": {},
        "last_checked_ts": "",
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
    st.setdefault("live_status_msg_id", None)
    st.setdefault("pairs", {})

    need_engine_reseed = (st.get("engine_ver") != ENGINE_VER)

    for pair_name, cfg in PAIRS_CONFIG.items():
        # Migrate legacy keys (CRYPTO:BTCUSD / FOREXCOM:XAUUSD / BTC_USDT)
        if pair_name not in st["pairs"]:
            for old_key in cfg["aliases"]:
                if old_key != pair_name and old_key in st["pairs"]:
                    old_p = st["pairs"].pop(old_key)
                    migrated_tfs = {}
                    for tf in ENTRY_TIMEFRAMES:
                        tf_cfg = cfg["tf_params"][tf]
                        old_sl = (
                            old_p.get("timeframes", {}).get(tf, {}).get("sl_pct")
                            if isinstance(old_p, dict) else None
                        )
                        if old_sl is None and tf == "5m" and isinstance(old_p, dict):
                            old_sl = old_p.get("sl_pct")
                        migrated_tfs[tf] = {
                            "sl_pct": old_sl if old_sl is not None else tf_cfg["base_sl_pct"],
                            "active_zones": [],
                            "leg_state": {},
                            "last_checked_ts": "",
                        }
                    st["pairs"][pair_name] = {
                        "last_feed": "",
                        "last_price": 0.0,
                        "last_trend": "WAIT",
                        "last_td_fetch_epoch": 0.0,
                        "is_connected": True,
                        "timeframes": migrated_tfs,
                    }
                    break

        if pair_name not in st["pairs"] or not isinstance(st["pairs"][pair_name], dict):
            st["pairs"][pair_name] = {}
        pst = st["pairs"][pair_name]
        pst.setdefault("last_feed", "")
        pst.setdefault("last_price", 0.0)
        pst.setdefault("last_trend", "WAIT")
        pst.setdefault("last_td_fetch_epoch", 0.0)
        pst.setdefault("is_connected", True)
        pst.setdefault("timeframes", {})

        for tf in ENTRY_TIMEFRAMES:
            tf_cfg = cfg["tf_params"][tf]
            if tf not in pst["timeframes"] or not isinstance(pst["timeframes"][tf], dict):
                pst["timeframes"][tf] = _default_tf_state(tf_cfg)
            else:
                tst = pst["timeframes"][tf]
                tst.setdefault("sl_pct", tf_cfg["base_sl_pct"])
                tst.setdefault("active_zones", [])
                tst.setdefault("leg_state", {})
                tst.setdefault("last_checked_ts", "")
                if need_engine_reseed:
                    tst["active_zones"] = []
                    tst["leg_state"] = {}
                    tst["last_checked_ts"] = ""

    st["engine_ver"] = ENGINE_VER
    return st


def save_state(state: dict):
    if len(state.get("daily_pnl", {})) > 15:
        keys = sorted(state["daily_pnl"].keys())[-15:]
        state["daily_pnl"] = {k: state["daily_pnl"][k] for k in keys}
    with open(STATE_FILE, "w") as f:
        json.dump(state, f, indent=2)


def load_trades() -> pd.DataFrame:
    if os.path.exists(TRADES_FILE) and os.path.getsize(TRADES_FILE) > 0:
        df = pd.read_csv(TRADES_FILE)
        for c in COLS:
            if c not in df.columns:
                df[c] = "5m" if c == "timeframe" else ("" if c in STR_COLS else 0.0)
        for c in STR_COLS:
            df[c] = df[c].fillna("5m" if c == "timeframe" else "").astype(str)
        for c in COLS:
            if c not in STR_COLS:
                df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
        return df[COLS]
    return pd.DataFrame(columns=COLS)


def notify_pair_disconnect(pst: dict, pair_name: str, reason: str):
    if pst.get("is_connected", True):
        send_telegram(f"FEED DISCONNECTED ({now_ist_str()}) - {pair_name}\nReason: {reason}")
        pst["is_connected"] = False


def notify_pair_reconnect(pst: dict, pair_name: str, feed: str):
    if not pst.get("is_connected", True):
        send_telegram(f"FEED RECONNECTED ({now_ist_str()}) - {pair_name}\nFeed: {feed}")
        pst["is_connected"] = True


def advance_leg_and_store_zone(row, tst: dict, min_move_body: float):
    zone = update_multi_candle_leg(row, tst["leg_state"], min_move_body)
    if zone is None:
        return
    zones = tst["active_zones"]
    if any(z.get("created_ts") == zone["created_ts"] for z in zones):
        return
    zones.append(zone)
    while len(zones) > MAX_ACTIVE_ZONES:
        zones.pop(0)


def update_open_trades(
    trades: pd.DataFrame,
    closed_df: pd.DataFrame,
    forming_bar: Optional[dict],
    state: dict,
    pair_name: str,
    tf: str,
) -> pd.DataFrame:
    """Checks closed bars of trade's timeframe + live forming candle strictly after last closed bar."""
    if trades.empty or closed_df.empty:
        return trades

    cfg = PAIRS_CONFIG[pair_name]
    tf_cfg = cfg["tf_params"][tf]
    tf_min = TF_MINUTES_MAP[tf]
    tst = state["pairs"][pair_name]["timeframes"][tf]
    aliases = cfg["aliases"]
    now_utc_str = pd.Timestamp.now(tz="UTC").tz_localize(None).strftime("%Y-%m-%d %H:%M:%S")

    for idx, t in trades.iterrows():
        if t["status"] != "OPEN" or t["pair"] not in aliases or t["timeframe"] != tf:
            continue

        last_seen = pd.to_datetime(t["last_bar_ts"])
        future = closed_df[closed_df["time"] > last_seen]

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

        # 1. Closed bars on trade's own timeframe (5m or 1m)
        for _, fut in future.iterrows():
            ts_str = str(fut["time"])
            lo, hi, cl = float(fut["low"]), float(fut["high"]), float(fut["close"])
            bars_held += 1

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

            if bars_held >= tf_cfg["max_hold_bars"]:
                r_mult = ((cl - entry) / sl_dist) if is_buy else ((entry - cl) / sl_dist)
                pnl = round(r_mult * risk_usd, 2)
                outcome = "TIMEOUT"
                exit_price, exit_time = cl, ts_str
                closed_now = True
                break

            trades.at[idx, "last_bar_ts"] = ts_str
            last_seen = pd.to_datetime(ts_str)

        # 2. Instant live SL/TP check strictly after last closed candle's close time
        if (
            (not closed_now)
            and forming_bar is not None
            and pd.to_datetime(forming_bar["time"]) >= last_seen + pd.Timedelta(minutes=tf_min)
        ):
            lo, hi = float(forming_bar["low"]), float(forming_bar["high"])
            if is_buy:
                if lo <= sl:
                    outcome, pnl, exit_price, exit_time = "LOSS (SL LIVE)", -risk_usd, sl, now_utc_str
                    closed_now = True
                elif hi >= tp:
                    outcome, pnl, exit_price, exit_time = "WIN (1:2 TP LIVE)", risk_usd * RR_TARGET, tp, now_utc_str
                    closed_now = True
            else:
                if hi >= sl:
                    outcome, pnl, exit_price, exit_time = "LOSS (SL LIVE)", -risk_usd, sl, now_utc_str
                    closed_now = True
                elif lo <= tp:
                    outcome, pnl, exit_price, exit_time = "WIN (1:2 TP LIVE)", risk_usd * RR_TARGET, tp, now_utc_str
                    closed_now = True

        trades.at[idx, "bars_held"] = bars_held

        if closed_now:
            trades.at[idx, "status"] = outcome
            trades.at[idx, "exit_time"] = exit_time
            trades.at[idx, "exit_price"] = round(exit_price, 2)
            trades.at[idx, "pnl_usd"] = round(pnl, 2)

            if decision == "TAKE":
                cur_sl = float(tst["sl_pct"])
                if pnl < 0:
                    tst["sl_pct"] = round(max(tf_cfg["min_sl_pct"], cur_sl - tf_cfg["sl_step"]), 6)
                else:
                    tst["sl_pct"] = round(min(tf_cfg["max_sl_pct"], cur_sl + tf_cfg["sl_step"]), 6)

                state["capital"] = round(max(0.0, float(state["capital"]) + pnl), 2)
                exit_day = utc_to_ist_date(pd.to_datetime(exit_time))
                state["daily_pnl"][exit_day] = round(state["daily_pnl"].get(exit_day, 0.0) + pnl, 2)
                trades.at[idx, "capital_after"] = state["capital"]

                send_telegram(
                    f"PAPER RESULT [{outcome}] - {pair_name} ({tf}) {direction}\n"
                    f"Entry: {entry:.2f} -> Exit: {exit_price:.2f} | Bars: {bars_held}\n"
                    f"PnL: ${pnl:+.2f} | Today (IST): ${state['daily_pnl'][exit_day]:+.2f}\n"
                    f"Capital: ${state['capital']:.2f} | Next {cfg['code']} {tf} SL%: {tst['sl_pct']*100:.2f}%"
                )
            elif decision == "ALERT_ONLY":
                trades.at[idx, "capital_after"] = state["capital"]
                send_telegram(
                    f"ALERT-ONLY RESULT [{outcome}] - {pair_name} ({tf}) {direction}\n"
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


def _format_leg_progress(leg_state: dict) -> str:
    if not leg_state or "active_dir" not in leg_state:
        return "Leg: --"
    d = "UP" if int(leg_state["active_dir"]) == 1 else "DN"
    sz = abs(float(leg_state["last_same_close"]) - float(leg_state["first_open"]))
    bars = int(leg_state.get("bars", 1))
    return f"Leg:{d} ${sz:.1f} ({bars}b)"


def build_live_dashboard_text(state: dict, trades: pd.DataFrame, now_utc: pd.Timestamp) -> str:
    today_ist = utc_to_ist_date(now_utc)
    day_pnl = float(state["daily_pnl"].get(today_ist, 0.0))
    lines = [
        f"LIVE QFL (COINBASE BTC + GOLD SPOT | 5m+1m) | {now_ist_str()}",
        f"Capital: ${state['capital']:.2f} | Today (IST): ${day_pnl:+.2f} / -${DAILY_LOSS_LIMIT:.0f}",
        "------------------------------",
    ]

    for pair_name in PAIRS_CONFIG:
        pst = state["pairs"][pair_name]
        note = get_last_feed_note(pair_name)
        note_str = f" | Note: {note}" if note and note != "OK" else ""
        lines.append(f"{pair_name} [{pst['last_feed'] or 'WAIT'}]{note_str}")
        lines.append(f"  Px: {pst['last_price']:.2f} | 30m+4H Trend: {pst['last_trend']}")
        for tf in ENTRY_TIMEFRAMES:
            tst = pst["timeframes"][tf]
            unused_z = [z for z in tst["active_zones"] if not z.get("used", False)]
            z_txt = f"{unused_z[-1]['type'][0]} {unused_z[-1]['bottom']:.1f}-{unused_z[-1]['top']:.1f}" if unused_z else "None"
            leg_txt = _format_leg_progress(tst.get("leg_state", {}))
            lines.append(
                f"  [{tf}] Z:{len(unused_z)}/{len(tst['active_zones'])} ({z_txt}) | {leg_txt} | SL:{tst['sl_pct']*100:.2f}%"
            )

    open_take = (
        trades[(trades["status"] == "OPEN") & (trades["decision"] == "TAKE")]
        if not trades.empty else pd.DataFrame()
    )
    lines.append("------------------------------")
    if open_take.empty:
        lines.append(f"Open Trades: 0/{MAX_TOTAL_OPEN_TRADES} (BTC: $500 5m / $100 1m | XAU: $5 5m / $2 1m)")
    else:
        lines.append(f"Open Trades: {len(open_take)}/{MAX_TOTAL_OPEN_TRADES}")
        for _, ot in open_take.iterrows():
            p = ot["pair"]
            px_lookup = next((k for k, v in PAIRS_CONFIG.items() if p in v["aliases"]), "")
            cur_px = float(state["pairs"][px_lookup]["last_price"]) if px_lookup else float(ot["entry"])
            entry = float(ot["entry"])
            sl_dist = max(float(ot["sl_dist"]), 1e-9)
            r_live = ((cur_px - entry) / sl_dist) if ot["direction"] == "BUY" else ((entry - cur_px) / sl_dist)
            pnl_live = r_live * float(ot["risk_usd"])
            lines.append(
                f"• {p} ({ot['timeframe']}) {ot['direction']} @ {entry:.2f} | Live: {cur_px:.2f} ({pnl_live:+.2f} USD / {r_live:+.2f}R)"
            )

    return "\n".join(lines)


def run_one_scan_cycle(state: dict, trades: pd.DataFrame, cycle_num: int) -> pd.DataFrame:
    now_utc = pd.Timestamp.now(tz="UTC").tz_localize(None)
    now_epoch = time.time()
    any_first_run = False
    pair_summaries = []

    for pair_name, cfg in PAIRS_CONFIG.items():
        pst = state["pairs"][pair_name]
        aliases = cfg["aliases"]
        try:
            allow_td = (now_epoch - float(pst.get("last_td_fetch_epoch", 0.0))) >= TD_MIN_POLL_SEC
            dfs, forming_map, feed_name = fetch_dual_market_data_for_pair(pair_name, allow_twelvedata=allow_td)
            note = get_last_feed_note(pair_name)

            if feed_name == "NONE" or (dfs["5m"].empty and dfs["1m"].empty):
                notify_pair_disconnect(pst, pair_name, f"Feed error ({note})")
                pair_summaries.append(f"{pair_name}: FEED ERROR ({note})")
                print(f"[Cycle {cycle_num}] {pair_name}: FEED ERROR | Note: {note}")
                continue

            if "TwelveData:" in feed_name:
                pst["last_td_fetch_epoch"] = now_epoch

            pst["last_feed"] = feed_name
            notify_pair_reconnect(pst, pair_name, feed_name)

            live_form = forming_map.get("1m") or forming_map.get("5m")
            ref_closed = dfs["1m"] if not dfs["1m"].empty else dfs["5m"]
            live_px = float(live_form["close"]) if live_form is not None else float(ref_closed.iloc[-1]["close"])
            pst["last_price"] = round(live_px, 2)

            last_row = ref_closed.iloc[-1]
            c_ref = float(last_row["close"])
            trend_lbl = (
                "BULL" if (c_ref > float(last_row["ema_30m"]) and c_ref > float(last_row["ema_4h"]))
                else ("BEAR" if (c_ref < float(last_row["ema_30m"]) and c_ref < float(last_row["ema_4h"])) else "MIXED")
            )
            pst["last_trend"] = trend_lbl

            tf_log_parts = []
            for tf in ENTRY_TIMEFRAMES:
                closed_df = dfs[tf]
                if len(closed_df) < 30:
                    tf_log_parts.append(f"{tf}:WAIT")
                    continue

                tf_min = TF_MINUTES_MAP[tf]
                tf_cfg = cfg["tf_params"][tf]
                tst = pst["timeframes"][tf]
                form_bar = forming_map.get("1m") or forming_map.get(tf)

                # 1. Update open trades for this (pair, tf)
                trades = update_open_trades(trades, closed_df, form_bar, state, pair_name, tf)

                # 2. Seed multi-candle leg_state on first run or after engine migration
                last_checked_str = tst.get("last_checked_ts", "")
                need_seed = (not last_checked_str) or (not tst.get("leg_state"))
                if need_seed:
                    if not last_checked_str:
                        any_first_run = True
                    tst["active_zones"] = []
                    tst["leg_state"] = {}
                    for pos in range(0, len(closed_df) - 1):
                        advance_leg_and_store_zone(closed_df.iloc[pos], tst, tf_cfg["min_move_body"])
                    candidate_positions = [len(closed_df) - 1]
                else:
                    last_checked_dt = pd.to_datetime(last_checked_str)
                    mask = closed_df["time"] > last_checked_dt
                    candidate_positions = [int(i) for i in closed_df.index[mask].tolist()]
                    cap = MAX_CATCHUP_BARS_MAP[tf]
                    if len(candidate_positions) > cap:
                        candidate_positions = candidate_positions[-cap:]

                new_signals = 0
                for pos in candidate_positions:
                    if pos < 1:
                        continue
                    row = closed_df.iloc[pos]
                    prev_row = closed_df.iloc[pos - 1]
                    bar_ts = row["time"]
                    bar_ts_str = str(bar_ts)
                    age_min = (now_utc - (bar_ts + pd.Timedelta(minutes=tf_min))).total_seconds() / 60.0

                    if float(state["capital"]) <= 0.0:
                        if not state.get("capital_alert_sent", False):
                            send_telegram("BOT PAUSED: Shared paper capital $0.00 ho chuka hai.")
                            state["capital_alert_sent"] = True
                    else:
                        direction, matched_zone = check_signal_on_bar(row, prev_row, tst["active_zones"])
                        if direction and matched_zone is not None:
                            ist_day = utc_to_ist_date(bar_ts)
                            day_pnl = float(state["daily_pnl"].get(ist_day, 0.0))
                            daily_limit_hit = (day_pnl <= -DAILY_LOSS_LIMIT)

                            open_take = (
                                trades[(trades["status"] == "OPEN") & (trades["decision"] == "TAKE")]
                                if not trades.empty else pd.DataFrame()
                            )
                            open_stream_cnt = int(((open_take["pair"].isin(aliases)) & (open_take["timeframe"] == tf)).sum()) if not open_take.empty else 0
                            open_pair_cnt = int((open_take["pair"].isin(aliases)).sum()) if not open_take.empty else 0
                            open_total_cnt = len(open_take)
                            delay_ok = (age_min <= tf_cfg["max_delay_min"])

                            if not delay_ok:
                                decision = "SKIP"
                            elif daily_limit_hit:
                                decision = "ALERT_ONLY"
                            elif (
                                open_stream_cnt < MAX_OPEN_PER_STREAM
                                and open_pair_cnt < MAX_OPEN_PER_PAIR
                                and open_total_cnt < MAX_TOTAL_OPEN_TRADES
                            ):
                                decision = "TAKE"
                            else:
                                decision = "SKIP"

                            trade_id = f"{cfg['code']}_{tf}_{direction}_{bar_ts_str.replace(' ', '_')}"
                            if trade_id not in trades["id"].values:
                                matched_zone["used"] = True

                                entry = float(row["close"])
                                used_sl_pct = float(tst["sl_pct"])
                                sl_dist = entry * used_sl_pct
                                tp_dist = sl_dist * RR_TARGET
                                sl_px = (entry - sl_dist) if direction == "BUY" else (entry + sl_dist)
                                tp_px = (entry + tp_dist) if direction == "BUY" else (entry - tp_dist)
                                leg_bars = int(matched_zone.get("bars", 1))

                                new_row = {
                                    "id": trade_id,
                                    "pair": pair_name,
                                    "timeframe": tf,
                                    "feed": feed_name,
                                    "entry_time": bar_ts_str,
                                    "last_bar_ts": bar_ts_str,
                                    "direction": direction,
                                    "move_size_usd": matched_zone["move_size"],
                                    "leg_bars": leg_bars,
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
                                    delay_note = f" | Delay: {age_min:.0f}m" if age_min >= 2 else ""
                                    hdr = (
                                        f"PAPER TRADE [TAKE {direction}]"
                                        if decision == "TAKE"
                                        else f"ALERT-ONLY [{direction}] (Daily -${DAILY_LOSS_LIMIT:.0f} Limit)"
                                    )
                                    send_telegram(
                                        f"{hdr} - {pair_name} ({tf}){delay_note}\n"
                                        f"Feed: {feed_name} | Candle (UTC): {bar_ts_str}\n"
                                        f"Multi-Candle QFL (0.89-1.0): {matched_zone['bottom']:.2f} - {matched_zone['top']:.2f} "
                                        f"(Move: ${matched_zone['move_size']:.2f} / {leg_bars} bars)\n"
                                        f"Entry: {entry:.2f} | SL: {sl_px:.2f} ({used_sl_pct*100:.2f}%, ${sl_dist:.2f})\n"
                                        f"TP (Fixed 1:{RR_TARGET:.0f}): {tp_px:.2f} (+${FIXED_RISK_USD*RR_TARGET:.0f} / -${FIXED_RISK_USD:.0f})\n"
                                        f"Shared Capital: ${state['capital']:.2f} | Today (IST): ${day_pnl:+.2f}"
                                    )

                    advance_leg_and_store_zone(row, tst, tf_cfg["min_move_body"])
                    tst["last_checked_ts"] = bar_ts_str

                if new_signals > 0:
                    trades = update_open_trades(trades, closed_df, form_bar, state, pair_name, tf)

                unused_z = sum(1 for z in tst["active_zones"] if not z.get("used", False))
                tf_log_parts.append(f"{tf}(new={len(candidate_positions)},sig={new_signals},z={unused_z}/{len(tst['active_zones'])},{_format_leg_progress(tst['leg_state'])})")

            note_log = f" | Note={note}" if note and note != "OK" else ""
            pair_summaries.append(f"{pair_name} [{feed_name}]: Live={live_px:.2f} | 30m+4H={trend_lbl}{note_log}")
            print(f"[Cycle {cycle_num} | {now_ist_str()}] {pair_name} ({feed_name}) Live={live_px:.2f} {trend_lbl}{note_log} | {' | '.join(tf_log_parts)}")

        except Exception as e:
            notify_pair_disconnect(pst, pair_name, str(e))
            pair_summaries.append(f"{pair_name}: ERROR ({e})")
            print(f"[ERROR] {pair_name}: {e}")

    # Daily IST Summary (once per day + first run)
    today_ist = utc_to_ist_date(now_utc)
    if any_first_run or today_ist != state.get("last_report_date", ""):
        take_df = trades[trades["decision"] == "TAKE"] if not trades.empty else trades
        open_cnt = int(((trades["status"] == "OPEN") & (trades["decision"] == "TAKE")).sum()) if not trades.empty else 0

        stat_lines = []
        for p in PAIRS_CONFIG:
            aliases = PAIRS_CONFIG[p]["aliases"]
            for tf in ENTRY_TIMEFRAMES:
                sub = take_df[(take_df["pair"].isin(aliases)) & (take_df["timeframe"] == tf)] if not take_df.empty else take_df
                stat_lines.append(format_stats(f"{p} {tf}", sub))
        stat_lines.append(format_stats("TOTAL", take_df))

        hdr = (
            f"QFL BOT CONNECTED — COINBASE BTC + GOLD SPOT ({today_ist} IST)"
            if any_first_run
            else f"Daily QFL Report ({today_ist} IST)"
        )
        send_telegram("\n".join([
            hdr,
            *pair_summaries,
            f"Rules: BTC ($500 5m / $100 1m) | XAU ($5 5m / $2 1m) | Fixed SL ${FIXED_RISK_USD:.0f} | Fixed 1:{RR_TARGET:.0f}",
            *stat_lines,
            f"Open Trades: {open_cnt}/{MAX_TOTAL_OPEN_TRADES} | Shared Capital: ${state['capital']:.2f}",
        ]))
        state["last_report_date"] = today_ist

    # Live 1-Minute Telegram Dashboard Update
    dashboard_text = build_live_dashboard_text(state, trades, now_utc)
    state["live_status_msg_id"] = upsert_live_status_message(
        dashboard_text,
        state.get("live_status_msg_id"),
        mode=LIVE_MSG_MODE,
    )

    trades.to_csv(TRADES_FILE, index=False)
    save_state(state)
    return trades


def main():
    state = load_state()
    trades = load_trades()

    cycle = 0
    while True:
        cycle += 1
        t_start = time.time()
        trades = run_one_scan_cycle(state, trades, cycle)

        if (not RUN_FOREVER) and (cycle >= MAX_SCANS_PER_RUN):
            break

        elapsed = time.time() - t_start
        sleep_s = max(5.0, SCAN_INTERVAL_SEC - elapsed)
        print(f"Sleeping {sleep_s:.1f}s before next 1-minute scan...")
        time.sleep(sleep_s)

    print(f"Run finished after {cycle} scans | Shared Capital=${state['capital']:.2f}")


if __name__ == "__main__":
    main()
