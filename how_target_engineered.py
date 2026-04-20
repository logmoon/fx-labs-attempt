import numpy as np
import pandas as pd


# --------------------------------------------------
# CORE SINGLE-PAIR TARGET (UNCHANGED LOGIC)
# --------------------------------------------------
def _compute_target_single(df):
    K = 0.5
    H_MAX = 6
    S = 2
    VOL_MULT = 1.2
    SUSTAIN_R = 0.8
    BUY_THR = 4

    df = df.copy()
    df["target"] = 0

    for i in range(len(df) - H_MAX - S):

        c0 = df["close"].iloc[i]
        atr = df["atr"].iloc[i]

        if np.isnan(atr):
            continue

        up = c0 + K * atr
        down = c0 - K * atr

        score = 0
        direction = 0

        # ───── Barrier detection ─────
        for j in range(1, H_MAX + 1):

            hi = df["high"].iloc[i + j]
            lo = df["low"].iloc[i + j]

            if hi > up:
                direction = 1
                score += 2
                break

            if lo < down:
                direction = -1
                score += 2
                break

        if direction == 0:
            continue

        # ───── Volume confirmation ─────
        vol = df["volume"].iloc[i + j]
        vol_sma = df["vol_sma20"].iloc[i + j]

        if not np.isnan(vol_sma) and vol > VOL_MULT * vol_sma:
            score += 1

        # ───── Move + sustain ─────
        move = abs(df["close"].iloc[i + j] - c0)

        retr = abs(df["close"].iloc[i + j + S] - df["close"].iloc[i + j])
        if move > 0 and retr < SUSTAIN_R * move:
            score += 1

        # ───── Candle agreement ─────
        if np.sign(df["close"].iloc[i] - df["open"].iloc[i]) == direction:
            score += 1

        # ───── Final decision ─────
        if score >= BUY_THR:
            df.at[df.index[i], "target"] = direction

    return df


# --------------------------------------------------
# PUBLIC FUNCTION (MULTI-PAIR SAFE)
# --------------------------------------------------
def compute_target(df: pd.DataFrame) -> pd.DataFrame:

    if df.empty:
        return df

    if "symbol" not in df.columns:
        raise ValueError("Missing 'symbol' column")

    df = df.copy()

    # --------------------------------------------------
    # 🔥 SAFE DATETIME HANDLING (FIXED)
    # --------------------------------------------------
    if pd.api.types.is_numeric_dtype(df["time"]):
        df["time"] = pd.to_datetime(df["time"], unit="ms", utc=True)
    else:
        df["time"] = pd.to_datetime(df["time"], utc=True)

    # --------------------------------------------------
    # 1. SORT SAFELY
    # --------------------------------------------------
    df = df.sort_values(["symbol", "time"])

    # --------------------------------------------------
    # 2. COMPUTE TARGET PER SYMBOL
    # --------------------------------------------------
    result_parts = []

    for sym, g in df.groupby("symbol"):
        g = g.reset_index(drop=True)  # critical

        out = _compute_target_single(g)
        out["symbol"] = sym

        result_parts.append(out)

    result = pd.concat(result_parts, ignore_index=True)

    # --------------------------------------------------
    # 3. ALIGN TIME (MULTI-PAIR SAFE)
    # --------------------------------------------------
    n_pairs = result["symbol"].nunique()

    counts = result.groupby("time")["symbol"].nunique()
    valid_times = counts[counts == n_pairs].index

    result = result[result["time"].isin(valid_times)]

    # --------------------------------------------------
    # 4. FINAL SORT (UNIFIED MATRIX)
    # --------------------------------------------------
    result = result.sort_values(["time", "symbol"]).reset_index(drop=True)

    # --------------------------------------------------
    # DEBUG
    # --------------------------------------------------
    print("Target symbols:", result["symbol"].unique())
    print("Rows per symbol:")
    print(result.groupby("symbol").size())

    return result
