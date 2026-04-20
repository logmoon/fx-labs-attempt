"""
Target enrichment — adds target_score column to final_unified.parquet
Does NOT change existing target labels (-1/0/1), only adds score (0-5).
Phase 0/1/2 are unaffected. Only Phase 3a/3b training changes.
"""
import numpy as np
import pandas as pd
from tqdm import tqdm

INPUT  = "output/final_unified.parquet"
OUTPUT = "output/final_unified_scored.parquet"

def compute_score_single(df):
    K         = 0.5
    H_MAX     = 6
    S         = 2
    VOL_MULT  = 1.2
    SUSTAIN_R = 0.8

    df     = df.copy().reset_index(drop=True)
    scores = np.zeros(len(df), dtype=np.float32)

    for i in range(len(df) - H_MAX - S):
        c0  = df["close"].iloc[i]
        atr = df["atr"].iloc[i]
        if np.isnan(atr) or atr == 0:
            continue

        up   = c0 + K * atr
        down = c0 - K * atr

        score     = 0
        direction = 0
        hit_j     = -1

        # ── Barrier detection ──────────────────────────────────────────
        for j in range(1, H_MAX + 1):
            hi = df["high"].iloc[i + j]
            lo = df["low"].iloc[i + j]
            if hi > up:
                direction = 1
                score    += 2
                hit_j     = j
                break
            if lo < down:
                direction = -1
                score    += 2
                hit_j     = j
                break

        if direction == 0:
            continue

        # ── Volume confirmation (session-aware) ────────────────────────
        vol     = df["volume"].iloc[i + hit_j]
        vol_sma = df["vol_sma20"].iloc[i + hit_j]

        # Determine session at hit bar
        session_col = None
        for sc in ['is_london', 'is_newyork', 'is_tokyo', 'is_overlap']:
            if sc in df.columns and df[sc].iloc[i + hit_j] == 1:
                session_col = sc
                break

        # Use session-specific rolling mean if available, else fall back to vol_sma20
        if session_col is not None and session_col in df.columns:
            # Rolling 20-bar mean within same session flag
            session_mask  = df[session_col] == 1
            session_vols  = df["volume"].where(session_mask)
            session_mean  = session_vols.iloc[max(0, i+hit_j-20):i+hit_j].mean()
            threshold     = session_mean if not np.isnan(session_mean) else vol_sma
        else:
            threshold = vol_sma

        if not np.isnan(threshold) and threshold > 0 and vol > VOL_MULT * threshold:
            score += 1

        # ── Sustainability — require 2 of next 3 bars to hold ──────────
        move    = abs(df["close"].iloc[i + hit_j] - c0)
        hold_count = 0
        for k in range(1, 4):
            if i + hit_j + k >= len(df):
                break
            retr = abs(df["close"].iloc[i + hit_j + k] - df["close"].iloc[i + hit_j])
            if move > 0 and retr < SUSTAIN_R * move:
                hold_count += 1
        if hold_count >= 2:
            score += 1

        # ── Candle agreement ───────────────────────────────────────────
        candle_dir = np.sign(df["close"].iloc[i] - df["open"].iloc[i])
        if candle_dir == direction:
            score += 1

        scores[i] = score

    return scores


print(f"Loading {INPUT}...")
df = pd.read_parquet(INPUT)
print(f"Loaded {len(df):,} rows\n")

# Compute scores per pair
all_scores = np.zeros(len(df), dtype=np.float32)

for pair in sorted(df['pair'].unique()):
    pair_mask = df['pair'] == pair
    pair_df   = df[pair_mask].sort_values('timestamp').reset_index()
    print(f"Computing scores for {pair}...")
    scores = compute_score_single(pair_df)
    # Map back to original index
    orig_indices = pair_df['index'].values
    for local_i, orig_i in enumerate(tqdm(orig_indices, desc=pair, leave=False)):
        all_scores[orig_i] = scores[local_i]

df['target_score'] = all_scores

# Verify alignment with existing target
# Score should be 0 wherever target == 0, and ≥ 4 wherever target != 0
non_zero_target = df['target'] != 0
non_zero_score  = df['target_score'] >= 4

alignment = (non_zero_target == non_zero_score).mean()
print(f"\nScore/target alignment: {alignment:.1%}")
print(f"Score distribution:")
print(df['target_score'].value_counts().sort_index())
print(f"\nAmong labeled bars (target != 0):")
print(df[non_zero_target]['target_score'].value_counts().sort_index())

df.to_parquet(OUTPUT, index=False)
print(f"\nSaved → {OUTPUT}")
print("Now rerun Phase 0 pointing at final_unified_scored.parquet")
