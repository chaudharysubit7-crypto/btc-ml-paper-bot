import os
import json
from datetime import datetime, timezone
import joblib
import pandas as pd
import lightgbm as lgb

from strategy import (
    SYMBOL, TIMEFRAME, LOOKAHEAD_BARS, FEATURE_COLS,
    COINSWITCH_EXEC_MODE, get_coinswitch_rt_fee_pct,
    get_exchange, fetch_ohlcv_df, build_features_and_signals,
    calc_sl_tp, simulate_trade_outcome, send_telegram
)

TRAIN_DAYS = 90        # 90 x 288 = ~25,920 5m candles (~3 months)
THRESHOLD = 0.52       # 1:2 RR + BE par ML filter cutoff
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
            future, side, plan["entry"], plan["sl"], plan["tp1"], plan["tp2"],
            plan["sl_dist"], plan["fee_r"]
        )
        item = {c: float(row[c]) for c in FEATURE_COLS}
        item["target"] = res["target_1to2"]      # 1 = TP1 (1:2) hit before SL
        item["net_r"] = res["net_r"]
        item["status"] = res["status"]
        item["max_r"] = res["max_r"]
        item["fee_r"] = plan["fee_r"]
        rows.append(item)
    return pd.DataFrame(rows)


def _stats_line(tag, sub):
    if sub.empty:
        return f"{tag}: 0 trades"
    cnt = len(sub)
    tp1_hits = int((sub["target"] == 1).sum())
    runners = int((sub["status"] == "WIN_RUNNER").sum())
    bes = int((sub["status"] == "BE").sum())
    losses = int((sub["status"] == "LOSS").sum())
    net_r = float(sub["net_r"].sum())
    avg_max_r = float(sub["max_r"].mean())
    avg_fee = float(sub["fee_r"].mean())
    return (
        f"{tag}: {cnt} tr | 1:2={tp1_hits} ({tp1_hits/cnt*100:.1f}%) | "
        f"Runner={runners} | BE={bes} | L={losses} | AvgMaxR={avg_max_r:.2f} | "
        f"AvgFee={avg_fee:.2f}R | Net={net_r:+.2f}R"
    )


def train_one_side(df, side):
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, f"model_{side.lower()}_5m.pkl")
    data = label_side(df, side)
    if len(data) < 40:
        return f"{side}: skipped (sirf {len(data)} Copy&Match QFL setups mile; MIN_MOVE_USD ya QFL bounds adjust karein)."

    split = int(len(data) * 0.8)  # Strict time-based split (no shuffle)
    train_df, test_df = data.iloc[:split], data.iloc[split:]

    if train_df["target"].nunique() < 2:
        return f"{side}: skipped (training set mein Win/Loss dono classes nahi hain)."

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
    new_r = float(ml_sub["net_r"].sum()) if not ml_sub.empty else -999.0

    imps = sorted(zip(FEATURE_COLS, challenger.feature_importances_), key=lambda x: -x[1])[:6]
    top_feats = ", ".join([f"{k}({v})" for k, v in imps])

    should_save = True
    decision = "First model saved"
    if os.path.exists(model_path):
        try:
            champion = joblib.load(model_path)
            old_probs = champion.predict_proba(X_test)[:, 1]
            old_sub = test_df[old_probs >= THRESHOLD]
            old_r = float(old_sub["net_r"].sum()) if not old_sub.empty else -999.0
            if len(ml_sub) < 3 or new_r < old_r:
                should_save = False
                decision = f"Old kept (New {new_r:+.2f}R vs Old {old_r:+.2f}R)"
            else:
                decision = f"UPDATED (New {new_r:+.2f}R vs Old {old_r:+.2f}R)"
        except Exception:
            decision = "Old load failed -> replaced"

    if should_save:
        joblib.dump(challenger, model_path)

    return "\n".join([
        f"[{side}] Total setups={len(data)} (Train={len(train_df)}, Test={len(test_df)})",
        "  " + _stats_line("Raw Test", test_df),
        "  " + _stats_line(f"ML>={THRESHOLD:.2f}", ml_sub),
        f"  Top Clues: {top_feats}",
        f"  Status: {decision}",
    ])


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

    fee_rt_pct = get_coinswitch_rt_fee_pct() * 100.0
    report = "\n".join([
        f"MMC Retrain Report ({SYMBOL} {TIMEFRAME} | Body-to-Body $ Copy)",
        f"Fee Model: CoinSwitch PRO BTC Futures ({COINSWITCH_EXEC_MODE}, RT={fee_rt_pct:.4f}%)",
        f"Candles: {len(full)} | {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        train_one_side(full, "LONG"),
        train_one_side(full, "SHORT"),
    ])
    print("\n" + report)

    meta_path = os.path.join(MODEL_DIR, "model_meta_5m.json")
    with open(meta_path, "w") as f:
        json.dump(
            {
                "last_retrain": report,
                "fee_model": f"coinswitch_{COINSWITCH_EXEC_MODE}",
                "last_retrain_utc": datetime.now(timezone.utc).isoformat(),
            },
            f,
            indent=2,
        )
    send_telegram(report)
    return report


if __name__ == "__main__":
    main()
