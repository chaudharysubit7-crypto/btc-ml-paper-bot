import os
import json
from datetime import datetime, timezone, timedelta
import joblib
import pandas as pd
import lightgbm as lgb

from strategy import (
    SYMBOL, TIMEFRAME, LOOKAHEAD_BARS, FEATURE_COLS, STARTING_BALANCE,
    TARGET_RR, TRAIL_LOCK_R, MAX_REF_MOVES, MAX_COPIES_PER_MOVE,
    get_exchange, fetch_ohlcv_df, build_features_and_signals,
    calc_sl_tp, simulate_trade_outcome, get_stage_plan, send_telegram
)

TRAIN_DAYS = 90        # 90 x 288 = ~25,920 5m candles (~3 months)
THRESHOLD = 0.52       # Zaroorat ho toh 0.35-0.40 par tune karein (1:2 baseline ~30-35%)
MODEL_DIR = os.getenv("BOT_STORAGE_DIR", ".")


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
        item["target"] = res["target_1to2"]      # 1 = 1:2 reached before SL
        item["net_r"] = res["net_r"]             # Pure price-action R (no fees)
        item["status"] = res["status"]
        item["max_r"] = res["max_r"]
        rows.append(item)
    return pd.DataFrame(rows)


def _format_stats_block(title, sub, unit_risk_usd):
    if sub.empty:
        return f"• {title}: 0 trades (sab skip hue)"

    cnt = len(sub)
    tp_hits = int((sub["target"] == 1).sum())
    trail_exits = int((sub["status"] == "WIN_TRAIL").sum())
    losses = int((sub["status"] == "LOSS").sum())
    timeouts = int(sub["status"].isin(["TIMEOUT", "WIN_TARGET_TIMEOUT"]).sum())
    cp2_cnt = int(sub["confirm_type"].astype(str).str.startswith("2CP").sum())
    cp1_cnt = cnt - cp2_cnt

    total_r = float(sub["net_r"].sum())
    usd_est = total_r * unit_risk_usd

    line_mid = f"  🔒 Trail Exit: {trail_exits} | ❌ Loss: {losses}"
    if timeouts > 0:
        line_mid += f" | ⏳ Timeout: {timeouts}"

    return "\n".join([
        f"• {title}: {cnt} trades (2CP={cp2_cnt}, 1CP={cp1_cnt})",
        f"  ✅ Target Hit (1:{TARGET_RR:.0f}+): {tp_hits} ({tp_hits / cnt * 100:.1f}%)",
        line_mid,
        f"  🏁 Total (No Fee): {total_r:+.2f}R (≈ {usd_est:+.2f} USD @ ${unit_risk_usd:.0f}/trade)",
    ])


def train_one_side(df, side, unit_risk_usd):
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, f"model_{side.lower()}_5m.pkl")
    header = "🟢 BUY (LONG)" if side == "LONG" else "🔴 SELL (SHORT)"

    data = label_side(df, side)
    if len(data) < 40:
        return (
            f"{header} — skip (sirf {len(data)} Trend-QFL setups mile; kam se kam 40 chahiye)",
            None,
        )

    split = int(len(data) * 0.8)  # Strict time-based split (no shuffle)
    train_df, test_df = data.iloc[:split], data.iloc[split:]

    if train_df["target"].nunique() < 2:
        return (
            f"{header} — skip (training data me Win aur Loss dono nahi mile)",
            None,
        )

    X_train, y_train = train_df[FEATURE_COLS], train_df["target"]
    X_test = test_df[FEATURE_COLS]

    challenger = lgb.LGBMClassifier(
        n_estimators=160, learning_rate=0.04, max_depth=4,
        num_leaves=12, min_child_samples=10, subsample=0.85,
        colsample_bytree=0.85, random_state=42, verbose=-1
    )
    challenger.fit(X_train, y_train)

    probs = challenger.predict_proba(X_test)[:, 1]
    ml_sub = test_df[probs >= THRESHOLD]
    new_cnt = len(ml_sub)
    new_r = float(ml_sub["net_r"].sum()) if new_cnt > 0 else None

    should_save = True
    decision = "Pehla model save hua"
    if os.path.exists(model_path):
        try:
            champion = joblib.load(model_path)
            old_probs = champion.predict_proba(X_test)[:, 1]
            old_sub = test_df[old_probs >= THRESHOLD]
            old_cnt = len(old_sub)
            old_r = float(old_sub["net_r"].sum()) if old_cnt > 0 else None

            if new_cnt < 3:
                should_save = False
                decision = f"Purana rakha (naye me sirf {new_cnt} trades)"
            elif old_r is None:
                if new_r > 0:
                    decision = f"Update hua (Naya {new_r:+.2f}R vs Purana 0 trades)"
                else:
                    should_save = False
                    decision = f"Purana rakha (Naya {new_r:+.2f}R loss me hai)"
            elif new_r <= old_r:
                should_save = False
                decision = f"Purana rakha (Naya {new_r:+.2f}R vs Purana {old_r:+.2f}R)"
            else:
                decision = f"Update hua (Naya {new_r:+.2f}R vs Purana {old_r:+.2f}R)"
        except Exception:
            decision = "Purana format match nahi hua -> naya save"

    if should_save:
        joblib.dump(challenger, model_path)

    raw_total_r = float(test_df["net_r"].sum())
    block = "\n".join([
        f"{header} — {len(data)} setups ({len(train_df)} sikhe, {len(test_df)} test)",
        _format_stats_block("Bina AI (Raw)", test_df, unit_risk_usd),
        _format_stats_block(f"AI Filter (>={THRESHOLD*100:.0f}%)", ml_sub, unit_risk_usd),
        f"• Model: {decision}",
    ])
    return block, {"raw_r": raw_total_r, "ml_r": new_r, "ml_cnt": new_cnt}


def main():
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
    long_block, long_res = train_one_side(full, "LONG", unit_risk)
    short_block, short_res = train_one_side(full, "SHORT", unit_risk)

    now_ist = (datetime.now(timezone.utc) + timedelta(hours=5, minutes=30)).strftime("%d %b %Y | %I:%M %p IST")

    results = [r for r in (long_res, short_res) if r is not None]
    best_raw = sum(r["raw_r"] for r in results) if results else 0.0
    ml_total = (
        sum(r["ml_r"] for r in results if r["ml_r"] is not None)
        if any(r["ml_r"] is not None for r in results)
        else None
    )

    if ml_total is not None and ml_total > 0 and best_raw > 0:
        verdict = f"✅ Verdict: No-fee test me positive (+{ml_total:.2f}R AI / +{best_raw:.2f}R Raw) — forward paper track karein."
    elif best_raw > 0:
        verdict = f"🟡 Verdict: Bina AI positive ({best_raw:+.2f}R), par AI filter weak hai — THRESHOLD check karein."
    else:
        verdict = f"⚠️ Verdict: No-fee test me bhi LOSS (Raw {best_raw:+.2f}R) — sirf Paper Mode rakhein."

    report = "\n\n".join([
        "\n".join([
            f"📊 Weekly Bot Report ({SYMBOL} {TIMEFRAME})",
            f"🕒 {now_ist}",
            f"⚙️ Rules: BodyCopy/WickMatch (Last {MAX_REF_MOVES}, max {MAX_COPIES_PER_MOVE}x) | 2CP+1CP | Trend Only | 1:{TARGET_RR:.0f}->Trail 1:{TRAIL_LOCK_R:.1f} | Fees: OFF",
        ]),
        long_block,
        short_block,
        verdict,
    ])
    print("\n" + report)

    meta_path = os.path.join(MODEL_DIR, "model_meta_5m.json")
    with open(meta_path, "w") as f:
        json.dump(
            {
                "last_retrain": report,
                "fee_model": "none",
                "confirm_mode": "2CP_PLUS_1CP_TREND_QFL",
                "trail_rule": f"{TARGET_RR}R->{TRAIL_LOCK_R}R",
                "last_retrain_utc": datetime.now(timezone.utc).isoformat(),
            },
            f,
            indent=2,
        )
    send_telegram(report)
    return report


if __name__ == "__main__":
    main()
