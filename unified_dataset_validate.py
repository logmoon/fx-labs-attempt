import pandas as pd
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

df = pd.read_parquet("output/final/unified_matrix.parquet")

# ── Feature group definitions ──────────────────────────────────────────────
OHLCV       = ['open', 'high', 'low', 'close', 'volume']
TECH        = ['ema_cross','price_vs_ema50','price_vs_sma200','sma10_slope',
               'sma50_slope','rsi14','rsi28','macd_norm','macd_hist',
               'roc1','roc3','roc5','atr','atr_pct','atr_ratio',
               'bb_pos','bb_width','body_ratio','upper_shadow','lower_shadow',
               'vol_sma20','vol_ratio','cmf']
SESSION     = ['is_tokyo','is_london','is_newyork','is_overlap','is_dead']
TIME_ENC    = ['hour_sin','hour_cos','dow_sin','dow_cos','ts_ms']
SENT        = ['sent_signal','sent_mom','sent_fast','sent_slow','sent_news_flow',
               'sent_flow_accel','sent_flow_imbalance','sent_pressure',
               'sent_pressure_change','sent_pressure_regime','sent_trend_strength']
MACRO       = ['yield_z','yield_mom','yield_accel','cb_tone_z','cb_shock_z',
               'macro_strength','macro_momentum','macro_trend',
               'macro_stability','macro_risk_adj','vix_global','vix_z']

ALL_FEATURE_GROUPS = {
    'OHLCV': OHLCV, 'TECH': TECH, 'SESSION': SESSION,
    'TIME_ENC': TIME_ENC, 'SENT': SENT, 'MACRO': MACRO
}

print("=" * 70)
print("SECTION 1 — SCHEMA & COVERAGE")
print("=" * 70)

all_defined = [c for g in ALL_FEATURE_GROUPS.values() for c in g] + ['timestamp','pair','target']
extra   = [c for c in df.columns if c not in all_defined]
missing = [c for c in all_defined if c not in df.columns]
print(f"Columns in data but NOT in any group : {extra  or 'None'}")
print(f"Columns defined in groups but MISSING: {missing or 'None'}")
print(f"\nFeature group sizes:")
for name, cols in ALL_FEATURE_GROUPS.items():
    print(f"  {name:10s}: {len(cols)} features")

print("\n" + "=" * 70)
print("SECTION 2 — PAIR BREAKDOWN")
print("=" * 70)

pairs = df['pair'].unique()
print(f"Pairs found: {pairs.tolist()}")
for pair in sorted(pairs):
    sub = df[df['pair'] == pair]
    print(f"\n  {pair}:")
    print(f"    Rows        : {len(sub)}")
    print(f"    Date range  : {sub['timestamp'].min()} → {sub['timestamp'].max()}")
    tgt = sub['target'].value_counts().sort_index()
    print(f"    Target dist : {tgt.to_dict()}")

print("\n" + "=" * 70)
print("SECTION 3 — TEMPORAL INTEGRITY (per pair)")
print("=" * 70)

for pair in sorted(pairs):
    sub = df[df['pair'] == pair].sort_values('timestamp').reset_index(drop=True)
    deltas = sub['timestamp'].diff().dropna()
    expected = pd.Timedelta('1h')
    gaps = deltas[deltas > expected * 1.5]
    dups = sub.duplicated(subset=['timestamp']).sum()
    not_sorted = (deltas < pd.Timedelta(0)).sum()

    print(f"\n  {pair}:")
    print(f"    Duplicate timestamps  : {dups}")
    print(f"    Out-of-order rows     : {not_sorted}")
    print(f"    Gaps > 1.5h           : {len(gaps)}")
    if len(gaps) > 0:
        top_gaps = gaps.nlargest(5)
        for idx, g in top_gaps.items():
            print(f"      → {sub.loc[idx,'timestamp']}  gap={g}")

print("\n" + "=" * 70)
print("SECTION 4 — ZERO / SENTINEL VALUE ANALYSIS")
print("=" * 70)

print("\nFeatures with >1% exact-zero values (potential masked NaNs):")
zero_flags = []
for col in df.select_dtypes(include='number').columns:
    if col == 'target': continue
    pct = (df[col] == 0.0).mean() * 100
    if pct > 1.0:
        zero_flags.append((col, pct))

zero_flags.sort(key=lambda x: -x[1])
if zero_flags:
    for col, pct in zero_flags:
        print(f"  {col:35s}: {pct:6.2f}% zeros")
else:
    print("  None found above 1% threshold.")

# Check if zeros cluster in early dates
print("\nZero clustering over time (macro group):")
df_sorted = df.sort_values('timestamp')
for col in MACRO:
    zero_mask = df_sorted[col] == 0.0
    if zero_mask.any():
        first_nonzero = df_sorted.loc[~zero_mask, 'timestamp'].min()
        zero_count    = zero_mask.sum()
        print(f"  {col:25s}: {zero_count} zeros, first non-zero at {first_nonzero}")

print("\n" + "=" * 70)
print("SECTION 5 — DISTRIBUTION & RANGE CHECKS")
print("=" * 70)

# Known-bounded features
bounds = {
    'rsi14': (0, 100), 'rsi28': (0, 100),
    'bb_pos': (-3, 3),
    'hour_sin': (-1, 1), 'hour_cos': (-1, 1),
    'dow_sin': (-1, 1),  'dow_cos': (-1, 1),
    'cmf': (-1, 1),
}
print("\nBounded feature range violations:")
any_violation = False
for col, (lo, hi) in bounds.items():
    if col not in df.columns: continue
    out = df[(df[col] < lo) | (df[col] > hi)]
    if len(out):
        print(f"  !! {col}: {len(out)} values outside [{lo}, {hi}]  "
              f"min={df[col].min():.4f}  max={df[col].max():.4f}")
        any_violation = True
if not any_violation:
    print("  All bounded features within expected ranges.")

# Extreme outlier scan (|z| > 10)
print("\nExtreme outliers |z-score| > 10:")
any_outlier = False
for col in df.select_dtypes(include='number').columns:
    if col in ['target', 'ts_ms']: continue
    z = np.abs(stats.zscore(df[col].dropna()))
    n_extreme = (z > 10).sum()
    if n_extreme > 0:
        print(f"  {col:35s}: {n_extreme} extreme values  "
              f"max={df[col].max():.4f}  min={df[col].min():.4f}")
        any_outlier = True
if not any_outlier:
    print("  No extreme outliers detected.")

# Session flags sanity
print("\nSession flag sanity (is_* should be 0 or 1 only):")
for col in SESSION:
    bad = df[~df[col].isin([0, 1])][col]
    if len(bad):
        print(f"  !! {col}: {len(bad)} values not in {{0,1}}")
    else:
        print(f"  {col}: OK")

print("\n" + "=" * 70)
print("SECTION 6 — LEAKAGE DETECTION")
print("=" * 70)

# ts_ms vs target correlation
ts_corr = df['ts_ms'].corr(df['target'])
print(f"\nts_ms ↔ target correlation : {ts_corr:.4f}")
print("  (should be near 0; if not, ts_ms is leaking future info)")

# Point-biserial correlation of all features with target
print("\nTop 10 features most correlated with target (flag if suspiciously high):")
corrs = {}
for col in df.select_dtypes(include='number').columns:
    if col in ['target', 'ts_ms']: continue
    corrs[col] = abs(df[col].corr(df['target']))
top10 = sorted(corrs.items(), key=lambda x: -x[1])[:10]
for col, c in top10:
    flag = " ← !! SUSPICIOUS" if c > 0.5 else ""
    print(f"  {col:35s}: {c:.4f}{flag}")

# Check if OHLC prices appear raw (non-stationary, should be derived)
print("\nRaw price stationarity check (ADF) — should fail stationarity if raw prices leaked:")
from statsmodels.tsa.stattools import adfuller
for pair in sorted(pairs):
    sub = df[df['pair'] == pair].sort_values('timestamp')
    adf_stat, adf_p, *_ = adfuller(sub['close'].dropna(), maxlag=24)
    verdict = "NON-STATIONARY (raw prices present)" if adf_p > 0.05 else "stationary ✓"
    print(f"  {pair} close: ADF p={adf_p:.4f} → {verdict}")

print("\n" + "=" * 70)
print("SECTION 7 — CROSS-PAIR FEATURE OVERLAP CHECK")
print("=" * 70)

# Macro features should differ per pair at same timestamp (global vs pair-specific)
print("\nChecking if macro features are identical across pairs at same timestamps:")
common_ts = None
for pair in sorted(pairs):
    ts_set = set(df[df['pair'] == pair]['timestamp'].tolist())
    common_ts = ts_set if common_ts is None else common_ts & ts_set

common_ts = list(common_ts)[:500]  # sample
df_common = df[df['timestamp'].isin(common_ts)]
for col in MACRO:
    pivot = df_common.pivot_table(index='timestamp', columns='pair', values=col)
    if pivot.shape[1] > 1:
        all_same = (pivot.std(axis=1) == 0).mean()
        note = " ← global (expected)" if all_same > 0.95 else " ← pair-specific"
        print(f"  {col:25s}: {all_same*100:.1f}% identical across pairs{note}")

print("\n" + "=" * 70)
print("SECTION 8 — READINESS SUMMARY")
print("=" * 70)

issues = []
warnings_list = []

# Collect issues
if missing:
    issues.append(f"Missing columns: {missing}")
if extra:
    warnings_list.append(f"Unclassified columns: {extra}")

for pair in sorted(pairs):
    sub = df[df['pair'] == pair].sort_values('timestamp')
    deltas = sub['timestamp'].diff().dropna()
    gaps = deltas[deltas > pd.Timedelta('1.5h')]
    if len(gaps) > 10:
        issues.append(f"{pair} has {len(gaps)} temporal gaps")
    dups = sub.duplicated(subset=['timestamp']).sum()
    if dups > 0:
        issues.append(f"{pair} has {dups} duplicate timestamps")

if zero_flags:
    heavy_zeros = [c for c, p in zero_flags if p > 20]
    if heavy_zeros:
        issues.append(f"Heavy zero masking (>20%) in: {heavy_zeros}")
    else:
        warnings_list.append(f"Moderate zeros in: {[c for c,_ in zero_flags]}")

# Class imbalance
counts = df['target'].value_counts()
ratio = counts.max() / counts.min()
if ratio > 5:
    issues.append(f"Severe class imbalance ratio {ratio:.1f}x — must use class weights")
else:
    warnings_list.append(f"Class imbalance ratio {ratio:.1f}x — use class weights")

print(f"\n{'ISSUES (must fix before training)':-<50}")
if issues:
    for i, iss in enumerate(issues, 1):
        print(f"  [{i}] {iss}")
else:
    print("  None ✓")

print(f"\n{'WARNINGS (investigate)':-<50}")
if warnings_list:
    for i, w in enumerate(warnings_list, 1):
        print(f"  [{i}] {w}")
else:
    print("  None ✓")

print(f"\n{'DATASET STATS':-<50}")
print(f"  Total rows     : {len(df):,}")
print(f"  Date range     : {df['timestamp'].min()} → {df['timestamp'].max()}")
print(f"  Pairs          : {sorted(pairs)}")
print(f"  Total features : {len(df.columns) - 3} (excl. timestamp, pair, target)")
print(f"  Null values    : {df.isnull().sum().sum()}")
print(f"  Target balance : { {k: f'{v/len(df)*100:.1f}%' for k,v in df['target'].value_counts().items()} }")
print("\nDone.")
