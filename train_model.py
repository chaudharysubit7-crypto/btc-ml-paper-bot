import os
import json
from datetime import datetime, timezone
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb

from strategy import (
    SYMBOL, TIMEFRAME, RR_RATIO, LOOKAHEAD_BARS, FEATURE_COLS,
    get_exchange, fetch_ohlcv_df, build_features_and_signals,
    calc_sl_tp, send_telegram
)

THRESHOLD = 0.55      # 1:2 RR par ~38-42% (fees ke baad) breakeven hota hai
REQUIRE_HTF = True    # Agar bahut kam signals aayein toh False karke test karein

def label_side(df, side):
    sig_col = "sig_long" if side == "LONG" else "sig_short"
    rows = []
    n = len(df)
    for i in range(n - LOOKAHEAD_BARS):
        row = df.iloc[i]
        if row[sig_col] != 1 or pd.isna(row["atr"]) or pd.isna(row["rsi_14"]):
            continue
        _, sl, tp, _, fee_r = calc_sl_tp(row, side)
        future = df.iloc[i + 1 : i + 1 + LOOKAHEAD_BARS]
        outcome = 0  # Timeout = avoid
        for _, f in future.iterrows():
            if side == "LONG":
                if f["low"] <= sl:
                    outcome = 0
                    break
                if f["high"] >= tp:
                    outcome = 1
                    break
            else:
                if f["high"] >= sl:
                    outcome = 0
                    break
                if f["low"] <= tp:
                    outcome = 1
                    break
        item = {c: row[c] for c in FEATURE_COLS}
        item["target"] = outcome
        item["fee_r"] = fee_r
        rows.append(item)
    return pd.DataFrame(rows)

def eval_net_r(model, X_test, y_test, fee_series):
    probs = model.predict_proba(X_test)[:, 1]
    mask = probs >= THRESHOLD
    cnt = int(mask.sum())
    if cnt == 0:
        return 0, 0.0, 0.0
    wins = int(y_test.values[mask].sum())
    losses = cnt - wins
    net_r = float((wins * RR_RATIO) - losses - fee_series.values[mask].sum())
    return cnt, wins / cnt, net_r

def train_one_side(df, side):
    model_path = f"model_{side.lower()}.pkl"
    data = label_side(df, side)
    if len(data) < 50:
        return f"{side}: skipped (sirf {len(data)} signals mile; zone/HTF filter thoda loose karein)."

    split = int(len(data) * 0.8)  # Strict time-based split (no shuffle)
    train_df, test_df = data.iloc[:split], data.iloc[split:]

    if train_df["target"].nunique() < 2:
        return f"{side}: skipped (training data mein dono Win/Loss classes nahi hain)."

    X_train, y_train = train_df[FEATURE_COLS], train_df["target"]
    X_test, y_test = test_df[FEATURE_COLS], test_df["target"]
    fee_test = test_df["fee_r"]

    challenger = lgb.LGBMClassifier(
        n_estimators=150, learning_rate=0.05, max_depth=4,
        num_leaves=15, min_child_samples=12, random_state=42, verbose=-1
    )
    challenger.fit(X_train, y_train)
    new_n, new_wr, new_r = eval_net_r(challenger, X_test, y_test, fee_test)

    should_save = True
    reason = "First model saved"
    if os.path.exists(model_path):
        try:
            champion = joblib.load(model_path)
            old_n, old_wr, old_r = eval_net_r(champion, X_test, y_test, fee_test)
            if new_n < 3 or new_r < old_r:
                should_save = False
                reason = f"Old model kept (New: {new_r:.2f}R / {new_n} vs Old: {old_r:.2f}R / {old_n})"
            else:
                reason = f"UPDATED (New: {new_r:.2f}R vs Old: {old_r:.2f}R)"
        except Exception:
            reason = "Old model load failed, replaced with new"

    if should_save:
        joblib.dump(challenger, model_path)

    return (
        f"{side} ({len(data)} setups) -> Test: {new_n} trades | "
        f"WR: {new_wr*100:.1f}% | Net: {new_r:.2f}R | {reason}"
    )

def main():
    ex = get_exchange()
    print("Historical data fetch ho raha hai...")
    df = fetch_ohlcv_df(ex, SYMBOL, TIMEFRAME, total_candles=17500)   # ~6 months
    df_1h = fetch_ohlcv_df(ex, SYMBOL, "1h", total_candles=4500)
    df_4h = fetch_ohlcv_df(ex, SYMBOL, "4h", total_candles=1200)

    full = build_features_and_signals(df, df_1h, df_4h, require_htf=REQUIRE_HTF)
    summary_lines = [
        f"Weekly Retrain Report ({SYMBOL} {TIMEFRAME})",
        f"Candles: {len(full)} | Time: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        train_one_side(full, "LONG"),
        train_one_side(full, "SHORT"),
    ]
    report = "\n".join(summary_lines)
    print(report)

    with open("model_meta.json", "w") as f:
        json.dump({"last_retrain": report}, f, indent=2)
    send_telegram(report)

if __name__ == "__main__":
    main()
