import os
import json
from datetime import datetime, timezone, timedelta
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb

from strategy import (
    STRATEGY_VERSION, SYMBOL, TIMEFRAME, BOT_MODE, EXIT_MODE,
    LOOKAHEAD_BARS, FEATURE_COLS, STARTING_BALANCE,
    TARGET_RR, TRAIL_LOCK_R, ML_THRESHOLD, USE_ML_FILTER,
    get_exchange, fetch_ohlcv_df, build_features_and_signals,
    calc_sl_tp, simulate_trade_outcome, get_stage_plan, send_telegram
)

TRAIN_DAYS = 90        # QFL_PLUS_CCP_TREND mode ho toh 180 kar lein
MODEL_DIR = os.getenv("BOT_STORAGE_DIR", ".")
META_PATH = os.path.join(MODEL_DIR, "model_meta_5m.json")


def label_side(df, side):
    sig_col = "sig_long" if side == "LONG" else "sig_short"
    rows = []
    n = len(df)
    for i in range(2, n - LOOKAHEAD_BARS):
        row = df.iloc[i]
        if row[sig_col] != 1:
            continue
        plan = calc_sl_tp(row, df.iloc[i - 1], side)
        if plan is None:
            continue
        future = df.iloc[i + 1 : i + 1 + LOOKAHEAD_BARS]
        res = simulate_trade_outcome(
            future, side, plan["entry"], plan["sl"], plan["sl_dist"]
        )
        item = {c: float(row[c]) for c in FEATURE_COLS}
        item["confirm_type"] = str(row["confirm_type"])
        item["target"] = res["target_1to2"]
        item["net_r"] = res["net_r"]
        item["capped_r"] = min(float(res["net_r"]), float(TARGET_RR))
        item["status"] = res["status"]
        item["max_r"] = res["max_r"]
        rows.append(item)
    return pd.DataFrame(rows)


def _format_stats_block(title, sub, unit_risk_usd):
    if sub.empty:
        return f"• {title}: 0 trades (sab skip hue)"

    cnt = len(sub)
    tp_hits = int((sub["target"] == 1).sum())
    wins = int(sub["status"].isin(["WIN_TP", "WIN_TRAIL"]).sum())
    losses = int((sub["status"] == "LOSS").sum())
    timeouts = int(sub["status"].isin(["TIMEOUT", "WIN_TARGET_TIMEOUT"]).sum())
    total_r = float(sub["net_r"].sum())
    best1_r = float(sub["net_r"].max())
    no_out_r = total_r - best1_r if cnt > 1 else 0.0
    usd_est = total_r * unit_risk_usd

    top_pats = sub["confirm_type"].value_counts().head(3).to_dict()
    pat_str = ", ".join(f"{k}={v}" for k, v in top_pats.items())

    line_mid = f"  ✅ Wins: {wins} | ❌ Loss: {losses}"
    if timeouts > 0:
        line_mid += f" | ⏳ Timeout: {timeouts}"

    lines = [
        f"• {title}: {cnt} trades ({pat_str})",
        f"  🎯 Target Hit (1:{TARGET_RR:.0f}+): {tp_hits} ({tp_hits / cnt * 100:.1f}%)",
        line_mid,
        f"  🏁 Total (No Fee): {total_r:+.2f}R (≈ {usd_est:+.2f} USD @ ${unit_risk_usd:.0f}/tr)",
    ]
    if EXIT_MODE == "TRAIL_1_8" and cnt > 1:
        lines.append(f"  🔎 Outlier Check: Best1={best1_r:+.2f}R | Bina Best1={no_out_r:+.2f}R")
    return "\n".join(lines)


def train_one_side(df, side, unit_risk_usd, old_version_matches):
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, f"model_{side.lower()}_5m.pkl")
    header = "🟢 BUY (LONG)" if side == "LONG" else "🔴 SELL (SHORT)"

    data = label_side(df, side)
    if len(data) < 40:
        return (
            f"{header} — skip (sirf {len(data)} {BOT_MODE} setups mile; min 40 chahiye)",
            None,
        )

    split = int(len(data) * 0.8)  # Strict time-based split (no shuffle)
    train_df, test_df = data.iloc[:split], data.iloc[split:]

    if train_df["target"].nunique() < 2:
        return (
            f"{header} — skip (training data me Win aur Loss dono nahi mile)",
            None,
        )

    challenger = lgb.LGBMClassifier(
        n_estimators=160, learning_rate=0.04, max_depth=4,
        num_leaves=12, min_child_samples=10, subsample=0.85,
        colsample_bytree=0.85, random_state=42, verbose=-1
    )
    challenger.fit(train_df[FEATURE_COLS], train_df["target"])

    probs = challenger.predict_proba(test_df[FEATURE_COLS])[:, 1]
    ml_sub = test_df[probs >= ML_THRESHOLD]
    new_cnt = len(ml_sub)
    new_cap_r = float(ml_sub["capped_r"].sum()) if new_cnt > 0 else None
    new_raw_r = float(ml_sub["net_r"].sum()) if new_cnt > 0 else None

    should_save = True
    decision = "Pehla model save hua"
    if os.path.exists(model_path):
        try:
            champion = joblib.load(model_path)
            if (not old_version_matches) or (getattr(champion, "n_features_in_", -1) != len(FEATURE_COLS)):
                decision = "Purana strategy/feature format alag tha -> naya save"
            else:
                old_probs = champion.predict_proba(test_df[FEATURE_COLS])[:, 1]
                old_sub = test_df[old_probs >= ML_THRESHOLD]
                old_cnt = len(old_sub)
                old_cap_r = float(old_sub["capped_r"].sum()) if old_cnt > 0 else None

                if new_cnt < 3:
                    should_save = False
                    decision = f"Purana rakha (naye me sirf {new_cnt} trades)"
                elif old_cap_r is None:
                    if new_cap_r > 0:
                        decision = f"Update hua (Capped {new_cap_r:+.2f}R vs Purana 0 trades)"
                    else:
                        should_save = False
                        decision = f"Purana rakha (Capped {new_cap_r:+.2f}R loss me)"
                elif new_cap_r <= old_cap_r:
                    should_save = False
                    decision = f"Purana rakha (Capped {new_cap_r:+.2f}R vs Purana {old_cap_r:+.2f}R)"
                else:
                    decision = f"Update hua (Capped {new_cap_r:+.2f}R vs Purana {old_cap_r:+.2f}R)"
        except Exception:
            decision = "Purana model read nahi hua -> naya save"

    if should_save:
        joblib.dump(challenger, model_path)

    block = "\n".join([
        f"{header} — {len(data)} setups ({len(train_df)} sikhe, {len(test_df)} test)",
        _format_stats_block("Bina AI (Raw)", test_df, unit_risk_usd),
        _format_stats_block(f"AI Filter (>={ML_THRESHOLD*100:.0f}%)", ml_sub, unit_risk_usd),
        f"• Model: {decision}",
    ])
    return block, {"raw_r": float(test_df["capped_r"].sum()), "ml_r": new_cap_r, "ml_raw_r": new_raw_r, "ml_cnt": new_cnt}


def main():
    old_version_matches = False
    if os.path.exists(META_PATH):
        try:
            with open(META_PATH, "r") as f:
                old_meta = json.load(f)
            old_version_matches = (old_meta.get("strategy_version") == STRATEGY_VERSION)
        except Exception:
            old_version_matches = False

    ex = get_exchange()
    total_5m = TRAIN_DAYS * 288
    print(f"{SYMBOL} ({TIMEFRAME}) ke pichle {TRAIN_DAYS} din (~{total_5m} candles) fetch ho rahe hain...")
    df = fetch_ohlcv_df(ex, SYMBOL, TIMEFRAME, total_candles=total_5m, limit=300)
    df_1h = fetch_ohlcv_df(ex, SYMBOL, "1h", total_candles=TRAIN_DAYS * 24 + 80, limit=300)
    df_4h = fetch_ohlcv_df(ex, SYMBOL, "4h", total_candles=TRAIN_DAYS * 6 + 60, limit=300)

    if len(df) < 300 or len(df_1h) < 50 or len(df_4h) < 20:
        raise RuntimeError(f"Insufficient candles fetched: 5m={len(df)}, 1h={len(df_1h)}, 4h={len(df_4h)}")

    print(f"Downloaded: 5m={len(df)} | 1h={len(df_1h)} | 4h={len(df_4h)}. Features ban rahe hain...")
    full = build_features_and_signals(df, df_1h, df_4h)

    unit_risk = get_stage_plan(STARTING_BALANCE)["risk_usd"]
    long_block, long_res = train_one_side(full, "LONG", unit_risk, old_version_matches)
    short_block, short_res = train_one_side(full, "SHORT", unit_risk, old_version_matches)

    now_ist = (datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)).strftime("%d %b %Y | %I:%M %p IST")
    results = [r for r in (long_res, short_res) if r is not None]
    raw_cap_sum = sum(r["raw_r"] for r in results) if results else 0.0
    ml_cap_sum = (
        sum(r["ml_r"] for r in results if r["ml_r"] is not None)
        if any(r["ml_r"] is not None for r in results)
        else None
    )

    exit_lbl = f"Fixed 1:{TARGET_RR:.0f}" if EXIT_MODE == "FIXED_1_2" else f"1:{TARGET_RR:.0f}->Trail 1:{TRAIL_LOCK_R:.1f}"
    ml_mode_lbl = f"Gate ON (>={ML_THRESHOLD*100:.0f}%)" if USE_ML_FILTER else "Log Only (Raw Active)"

    if raw_cap_sum > 0:
        verdict = f"✅ Verdict (Capped, No Fee): Raw positive ({raw_cap_sum:+.2f}R) | AI={f'{ml_cap_sum:+.2f}R' if ml_cap_sum is not None else 'N/A'} — paper track karein."
    else:
        verdict = f"⚠️ Verdict (Capped, No Fee): Raw {raw_cap_sum:+.2f}R loss me hai — sirf Paper Mode rakhein."

    report = "\n\n".join([
        "\n".join([
            f"📊 Weekly Bot Report ({SYMBOL} {TIMEFRAME})",
            f"🕒 {now_ist}",
            f"⚙️ Mode: {BOT_MODE} | {exit_lbl} | ML: {ml_mode_lbl} | Fees: OFF",
            "🧩 Patterns: ROS_SWEEP + PENNANT_WEDGE + ARC + ELLIPSE (4CP OFF)",
        ]),
        long_block,
        short_block,
        verdict,
    ])
    print("\n" + report)

    with open(META_PATH, "w") as f:
        json.dump(
            {
                "strategy_version": STRATEGY_VERSION,
                "bot_mode": BOT_MODE,
                "exit_mode": EXIT_MODE,
                "ml_threshold": ML_THRESHOLD,
                "use_ml_filter": USE_ML_FILTER,
                "fee_model": "none",
                "last_retrain": report,
                "last_retrain_utc": datetime.now(timezone.utc).isoformat(),
            },
            f,
            indent=2,
        )
    send_telegram(report)
    return report


if __name__ == "__main__":
    main()
