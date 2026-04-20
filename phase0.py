import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler
import pickle, os

INPUT      = "output/final_unified_scored.parquet"
OUTPUT_DIR = "output/phase0"
os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_parquet(INPUT)
df = df.sort_values(['pair', 'timestamp']).reset_index(drop=True)
print(f"Loaded {len(df):,} rows\n")

# ── 1. Temporal split boundaries ─────────────────────────────────────────────
TRAIN_END = pd.Timestamp("2022-12-31 23:00:00", tz="UTC")
VAL_END   = pd.Timestamp("2023-12-31 23:00:00", tz="UTC")
PURGE     = 9

train_mask = df['timestamp'] <= TRAIN_END
val_mask   = (df['timestamp'] > TRAIN_END) & (df['timestamp'] <= VAL_END)
test_mask  = df['timestamp'] > VAL_END

def apply_purge(df, mask, boundary_ts, direction, n_bars):
    purge_mask = mask.copy()
    for pair in df['pair'].unique():
        pair_idx = df[df['pair'] == pair].index
        pair_ts  = df.loc[pair_idx, 'timestamp']
        if direction == 'after':
            boundary_rows = pair_idx[pair_ts > boundary_ts][:n_bars]
        else:
            boundary_rows = pair_idx[pair_ts <= boundary_ts][-n_bars:]
        purge_mask.loc[boundary_rows] = False
    return purge_mask

train_mask = apply_purge(df, train_mask, TRAIN_END, 'before', PURGE)
val_mask   = apply_purge(df, val_mask,   TRAIN_END, 'after',  PURGE)
val_mask   = apply_purge(df, val_mask,   VAL_END,   'before', PURGE)
test_mask  = apply_purge(df, test_mask,  VAL_END,   'after',  PURGE)

train_df = df[train_mask].copy()
val_df   = df[val_mask].copy()
test_df  = df[test_mask].copy()

print("Split sizes (after purge):")
print(f"  Train : {len(train_df):>7,} rows  "
      f"({train_df['timestamp'].min().date()} → {train_df['timestamp'].max().date()})")
print(f"  Val   : {len(val_df):>7,} rows  "
      f"({val_df['timestamp'].min().date()} → {val_df['timestamp'].max().date()})")
print(f"  Test  : {len(test_df):>7,} rows  "
      f"({test_df['timestamp'].min().date()} → {test_df['timestamp'].max().date()})")
print(f"  Purged: {len(df) - len(train_df) - len(val_df) - len(test_df):>7,} rows\n")

# ── 2. Scaling ────────────────────────────────────────────────────────────────
NO_SCALE = [
    'is_tokyo', 'is_london', 'is_newyork', 'is_overlap', 'is_dead',
    'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos',
    'rsi14', 'rsi28', 'bb_pos', 'cmf',
]
META = ['timestamp', 'pair', 'target', 'target_score', 'ts_ms']
SCALE_COLS = [c for c in df.columns if c not in NO_SCALE + META]

print(f"Columns to scale   : {len(SCALE_COLS)}")
print(f"Columns left raw   : {len(NO_SCALE)}")
print(f"Meta (not features): {META}\n")

scaler = RobustScaler()
scaler.fit(train_df[SCALE_COLS])

def scale_split(split_df):
    out = split_df.copy()
    out[SCALE_COLS] = scaler.transform(split_df[SCALE_COLS])
    return out

train_scaled = scale_split(train_df)
val_scaled   = scale_split(val_df)
test_scaled  = scale_split(test_df)

print("Scaler fitted on train. Spot-check post-scale medians (should be ~0):")
for col in SCALE_COLS[:5]:
    print(f"  {col:30s}: train median={train_scaled[col].median():.4f}  "
          f"val median={val_scaled[col].median():.4f}")

# ── 3. Save splits ────────────────────────────────────────────────────────────
# Reset to clean 0-based index before saving — sequence indices below
# store positional indices into per-pair sorted arrays, so row order
# in the saved parquets must be stable and match what datasets expect.
train_scaled = train_scaled.reset_index(drop=True)
val_scaled   = val_scaled.reset_index(drop=True)
test_scaled  = test_scaled.reset_index(drop=True)

train_scaled.to_parquet(f"{OUTPUT_DIR}/train.parquet", index=False)
val_scaled.to_parquet(  f"{OUTPUT_DIR}/val.parquet",   index=False)
test_scaled.to_parquet( f"{OUTPUT_DIR}/test.parquet",  index=False)
with open(f"{OUTPUT_DIR}/scaler.pkl", 'wb') as f: pickle.dump(scaler, f)
print(f"\nSaved train/val/test parquets and scaler.pkl")

# ── 4. Gap-aware sequence indices ─────────────────────────────────────────────
# Stores (pair, positional_start) where positional_start is the index
# within the pair's own sorted sub-array. Robust to parquet reloads
# since all datasets sort per pair before indexing.
def build_sequence_index(split_df, window_size):
    valid = []
    min_expected_hours = window_size * 0.3

    for pair in sorted(split_df['pair'].unique()):
        sub = (split_df[split_df['pair'] == pair]
               .sort_values('timestamp')
               .reset_index(drop=True))
        n  = len(sub)
        ts = pd.to_datetime(sub['timestamp'])

        for start in range(n - window_size + 1):
            end = start + window_size - 1
            span_hours = (ts.iloc[end] - ts.iloc[start]).total_seconds() / 3600
            if span_hours < min_expected_hours:
                continue
            valid.append((pair, start))   # positional index within pair

    return valid

WINDOW_MACRO = 720
WINDOW_TECH  = 168
WINDOW_SENT  = 48

print("\nBuilding gap-aware sequence indices...")
for split_name, split_df in [('train', train_scaled),
                               ('val',   val_scaled),
                               ('test',  test_scaled)]:
    idx_macro = build_sequence_index(split_df, WINDOW_MACRO)
    idx_tech  = build_sequence_index(split_df, WINDOW_TECH)
    idx_sent  = build_sequence_index(split_df, WINDOW_SENT)
    print(f"  {split_name:5s}: macro={len(idx_macro):,}  "
          f"tech={len(idx_tech):,}  sent={len(idx_sent):,}")
    with open(f"{OUTPUT_DIR}/seq_idx_{split_name}_macro.pkl", 'wb') as f:
        pickle.dump(idx_macro, f)
    with open(f"{OUTPUT_DIR}/seq_idx_{split_name}_tech.pkl",  'wb') as f:
        pickle.dump(idx_tech,  f)
    with open(f"{OUTPUT_DIR}/seq_idx_{split_name}_sent.pkl",  'wb') as f:
        pickle.dump(idx_sent,  f)

print(f"\nSaved to {OUTPUT_DIR}/")

# ── 5. Sanity checks ──────────────────────────────────────────────────────────
print("\n── Sanity checks ──")
assert train_scaled['timestamp'].max() < val_scaled['timestamp'].min(),  "Train/val overlap!"
assert val_scaled['timestamp'].max()   < test_scaled['timestamp'].min(), "Val/test overlap!"
assert train_scaled.isnull().sum().sum() == 0, "NaNs in train!"
assert val_scaled.isnull().sum().sum()   == 0, "NaNs in val!"
assert test_scaled.isnull().sum().sum()  == 0, "NaNs in test!"
assert 'target_score' in train_scaled.columns, "target_score missing!"
print("  No split overlap ✓")
print("  No NaNs ✓")
print("  target_score present ✓")
print("\nPhase 0 complete. Ready for Phase 1.")
