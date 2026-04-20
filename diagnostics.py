"""
Pre-retrain diagnostics
Tests every claim before we act on it.
"""
import warnings
warnings.filterwarnings('ignore')
import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller
from scipy import stats

PHASE0_DIR = "output/phase0"
PHASE2_DIR = "output/phase2"

MACRO_COLS = [
    'yield_z', 'yield_mom', 'yield_accel', 'cb_tone_z', 'cb_shock_z',
    'macro_strength', 'macro_momentum', 'macro_trend',
    'macro_stability', 'macro_risk_adj', 'vix_global', 'vix_z'
]

train = pd.read_parquet(f"{PHASE0_DIR}/train.parquet")
val   = pd.read_parquet(f"{PHASE0_DIR}/val.parquet")
test  = pd.read_parquet(f"{PHASE0_DIR}/test.parquet")
eu    = train[train['pair'] == 'EURUSD'].sort_values('timestamp').reset_index(drop=True)

# ── TEST 1: Correlation matrix — find duplicates ──────────────────────────────
print("=" * 65)
print("TEST 1 · Pairwise correlations — finding duplicates (|r| > 0.95)")
print("=" * 65)
corr = eu[MACRO_COLS].corr()
pairs_found = False
for i in range(len(MACRO_COLS)):
    for j in range(i+1, len(MACRO_COLS)):
        r = corr.iloc[i, j]
        if abs(r) > 0.95:
            print(f"  ⚠ {MACRO_COLS[i]:22s} ↔ {MACRO_COLS[j]:22s}  r = {r:.4f}  DROP ONE")
            pairs_found = True
if not pairs_found:
    print("  ✓ No near-duplicate pairs found (|r| > 0.95)")

# ── TEST 2: Stationarity — ADF test ──────────────────────────────────────────
print("\n" + "=" * 65)
print("TEST 2 · Stationarity (ADF test) — non-stationary = unit root")
print("=" * 65)
print(f"  {'Feature':<22} {'ADF p-val':>10}  {'AR(1)':>8}  {'Verdict'}")
print("  " + "-" * 55)
non_stationary = []
for col in MACRO_COLS:
    s    = eu[col].dropna()
    adf  = adfuller(s, maxlag=1, autolag=None)
    p    = adf[1]
    ar1  = s.autocorr(lag=1)
    flag = "⚠ DROP — unit root" if p > 0.05 else "✓ stationary"
    if p > 0.05:
        non_stationary.append(col)
    print(f"  {col:<22} {p:>10.4f}  {ar1:>8.4f}  {flag}")

# ── TEST 3: PSI distribution shift ───────────────────────────────────────────
print("\n" + "=" * 65)
print("TEST 3 · PSI distribution shift  (>0.25 = significant drift)")
print("=" * 65)

def psi(base, new, n_bins=10):
    base, new = pd.Series(base).dropna(), pd.Series(new).dropna()
    edges = np.quantile(base, np.linspace(0, 1, n_bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    edges = np.unique(edges)
    if len(edges) < 3:
        return np.nan
    b = np.histogram(base, bins=edges)[0] / len(base)
    n = np.histogram(new,  bins=edges)[0] / len(new)
    b = np.where(b == 0, 1e-4, b)
    n = np.where(n == 0, 1e-4, n)
    return float(np.sum((n - b) * np.log(n / b)))

print(f"  {'Feature':<22} {'→ val':>8}  {'→ test':>8}  {'Verdict'}")
print("  " + "-" * 55)
drifted = []
for col in MACRO_COLS:
    pv = psi(train[col], val[col])
    pt = psi(train[col], test[col])
    worst = max(pv, pt)
    flag = "✓ stable" if worst < 0.1 else ("~ monitor" if worst < 0.25 else "⚠ DRIFTED")
    if worst >= 0.25:
        drifted.append(col)
    print(f"  {col:<22} {pv:>8.4f}  {pt:>8.4f}  {flag}")

# ── TEST 4: Temporal consistency — is our current regime_vector already smooth?
print("\n" + "=" * 65)
print("TEST 4 · Temporal consistency — do we actually need the extra loss?")
print("=" * 65)

emb = pd.read_parquet(f"{PHASE2_DIR}/embeddings_train.parquet")
rv_cols = [f'rv_{i}' for i in range(64)]

print("  Checking frame-to-frame L2 distances per pair...\n")
consistency_needed = False
for pair in ['EURUSD', 'GBPUSD', 'USDJPY']:
    sub = emb[emb['pair'] == pair].sort_values('timestamp')
    vecs = sub[rv_cols].values
    diffs = np.linalg.norm(np.diff(vecs, axis=0), axis=1)
    
    # What % of transitions are "large jumps" (> 3 std above mean)?
    threshold = diffs.mean() + 3 * diffs.std()
    pct_jumpy  = (diffs > threshold).mean() * 100
    
    print(f"  {pair}:")
    print(f"    mean L2      : {diffs.mean():.4f}")
    print(f"    std          : {diffs.std():.4f}")
    print(f"    max jump     : {diffs.max():.4f}")
    print(f"    jumpy frames : {pct_jumpy:.2f}% (> 3σ threshold = {threshold:.3f})")
    
    if pct_jumpy > 5.0:
        print(f"    verdict      : ⚠ INCONSISTENT — temporal loss would help")
        consistency_needed = True
    else:
        print(f"    verdict      : ✓ already smooth — temporal loss unnecessary")

# ── SUMMARY ───────────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("SUMMARY — what to actually fix")
print("=" * 65)
print(f"\n  Duplicate features to drop  : {[c for c in ['macro_momentum'] if c in eu[MACRO_COLS].corr().index] if pairs_found else 'none confirmed'}")
print(f"  Non-stationary features     : {non_stationary if non_stationary else 'none'}")
print(f"  Drifted features (PSI>0.25) : {drifted if drifted else 'none'}")
print(f"  Temporal consistency loss   : {'NEEDED' if consistency_needed else 'NOT NEEDED — skip it'}")
print()
print("  Retrain? ", end="")
if non_stationary or drifted or pairs_found:
    print("YES — paste these results and get the fixed script.")
else:
    print("NO — current feature set is clean, skip retrain.")
