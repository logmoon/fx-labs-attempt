import pandas as pd
import numpy as np
from sklearn.utils.class_weight import compute_class_weight

INPUT  = "output/final/unified_matrix.parquet"
OUTPUT = "output/final_unified.parquet"

df = pd.read_parquet(INPUT)
print(f"Loaded {len(df):,} rows\n")

report = []

# ── Fix 1: Winsorize extreme macro z-scores ────────────────────────────────
CLIP_COLS  = ['cb_tone_z', 'cb_shock_z', 'macro_momentum', 'macro_risk_adj']
CLIP_LIMIT = 5.0

print("── Fix 1: Winsorizing macro z-scores to ±5 ──")
for col in CLIP_COLS:
    n_above = (df[col] >  CLIP_LIMIT).sum()
    n_below = (df[col] < -CLIP_LIMIT).sum()
    df[col] = df[col].clip(-CLIP_LIMIT, CLIP_LIMIT)
    msg = (f"  {col:20s}: clipped {n_above} high / {n_below} low  "
           f"→ now in [{df[col].min():.3f}, {df[col].max():.3f}]")
    print(msg)
    report.append(msg)

# ── Fix 2: Compute & print class weights (for use in training, not saved) ──
print("\n── Fix 2: Class weights ──")
classes = np.array([-1, 0, 1])
weights = compute_class_weight('balanced', classes=classes, y=df['target'])
cw = dict(zip(classes.tolist(), weights.tolist()))
for cls, w in cw.items():
    msg = f"  class {cls:+d} → weight {w:.4f}"
    print(msg)
    report.append(msg)
print("\n  Save these — you'll pass them to every model's loss function.")
print(f"  class_weights = {cw}")

# ── Sanity check post-fix ──────────────────────────────────────────────────
print("\n── Post-fix sanity check ──")
assert df.isnull().sum().sum() == 0, "Nulls introduced — something went wrong"
for col in CLIP_COLS:
    assert df[col].max() <= CLIP_LIMIT + 1e-6
    assert df[col].min() >= -CLIP_LIMIT - 1e-6
assert len(df) == 204_336, "Row count changed — something went wrong"
print("  No nulls introduced ✓")
print("  All clipped columns within ±5 ✓")
print("  Row count unchanged ✓")

# ── Save ───────────────────────────────────────────────────────────────────
df.to_parquet(OUTPUT, index=False)
print(f"\nSaved → {OUTPUT}")
print("\nDone. Dataset is ready for Phase 0.")
