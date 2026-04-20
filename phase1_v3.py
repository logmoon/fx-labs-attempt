"""
Phase 1 v3 — Macro Agent
Self-supervised masked feature prediction (BERT-style)
Drops: cb_shock_z (drifted + worst reconstruction)
       macro_momentum (r=0.9996 duplicate of cb_tone_z)
       vix_global (drifted, redundant with vix_z)
9 macro features + 3 pair one-hot = 12 input dims
"""

import os, time, pickle, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from sklearn.metrics import f1_score
from tqdm import tqdm
warnings.filterwarnings('ignore')

# ── Config ────────────────────────────────────────────────────────────────────
PHASE0_DIR = "output/phase0"
OUTPUT_DIR = "output/phase1_v3"
os.makedirs(OUTPUT_DIR, exist_ok=True)

MACRO_COLS = [
    'yield_z',          # stable
    'yield_mom',        # borderline — keep, important yield curve signal
    'yield_accel',      # borderline — keep
    'cb_tone_z',        # borderline — keep, primary CB signal
    'macro_strength',   # stable
    'macro_trend',      # stable
    'macro_stability',  # stable
    'macro_risk_adj',   # stable
    'vix_z',            # stable (vix_global dropped — drifted + redundant)
    # DROPPED: cb_shock_z    — PSI 1.56, MSE 5.3 in validation
    # DROPPED: macro_momentum — r=0.9996 duplicate of cb_tone_z
    # DROPPED: vix_global    — PSI 1.86, redundant with vix_z
]

INPUT_DIM  = len(MACRO_COLS) + 3   # 9 + 3 pair one-hot = 12
MASK_RATIO = 0.20
WINDOW     = 720
D_MODEL    = 64
N_HEADS    = 4
FF_DIM     = 256
N_LAYERS   = 4
DROPOUT    = 0.1
LR         = 3e-4
WD         = 1e-4
MAX_EPOCHS = 50
PATIENCE   = 8

DEVICE  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USE_AMP = DEVICE.type == 'cuda'
BATCH   = 64 if DEVICE.type == 'cuda' else 16
WORKERS = 0

print(f"Device     : {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if USE_AMP else ""))
print(f"Batch size : {BATCH}")
print(f"Features   : {len(MACRO_COLS)} macro + 3 pair one-hot = {INPUT_DIM} input dims")
print(f"Dropped    : cb_shock_z, macro_momentum, vix_global")

# ── Dataset ───────────────────────────────────────────────────────────────────
class MacroDataset(Dataset):
    def __init__(self, split_df, window=720, split_name="", desc=""):
        self.window   = window
        self.pair_map = {p: i for i, p in enumerate(sorted(split_df['pair'].unique()))}
        self.data     = {}

        for pair in sorted(split_df['pair'].unique()):
            sub = (split_df[split_df['pair'] == pair]
                   .sort_values('timestamp')
                   .reset_index())
            self.data[pair] = (
                sub[MACRO_COLS].values.astype(np.float32),
                {orig: pos for pos, orig in enumerate(sub['index'].values)}
            )

        idx_path = f"{PHASE0_DIR}/seq_idx_{split_name}_macro.pkl"
        with open(idx_path, 'rb') as f:
            raw_windows = pickle.load(f)

        self.windows = []
        for pair, global_idx in raw_windows:
            _, idx_map = self.data[pair]
            if global_idx in idx_map:
                self.windows.append((pair, idx_map[global_idx]))

        print(f"  {desc:6s}: {len(self.windows):>10,} valid {window}h windows")

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, i):
        pair, start  = self.windows[i]
        macro_arr, _ = self.data[pair]

        macro   = torch.from_numpy(macro_arr[start:start+self.window].copy())
        pair_oh = torch.zeros(self.window, 3)
        pair_oh[:, self.pair_map[pair]] = 1.0

        target = macro.clone()
        mask   = torch.rand(self.window) < MASK_RATIO
        masked = macro.clone()
        masked[mask] = 0.0

        x = torch.cat([masked, pair_oh], dim=-1)   # (720, 12)
        return x, target, mask


# ── Model ─────────────────────────────────────────────────────────────────────
class MacroTransformer(nn.Module):
    def __init__(self, input_dim=12, d_model=64, n_heads=4,
                 ff_dim=256, n_layers=4, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.cls_token  = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.pos_enc    = nn.Parameter(torch.randn(1, WINDOW + 1, d_model) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=ff_dim,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.encoder    = nn.TransformerEncoder(enc_layer, num_layers=n_layers,
                                                enable_nested_tensor=False)
        self.norm       = nn.LayerNorm(d_model)
        self.recon_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, len(MACRO_COLS))
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, x):
        B   = x.size(0)
        x   = self.input_proj(x)
        cls = self.cls_token.expand(B, -1, -1)
        x   = torch.cat([cls, x], dim=1)
        x   = x + self.pos_enc
        x   = self.encoder(x)
        x   = self.norm(x)
        cls_out = x[:, 0, :]            # (B, 64) — regime_vector
        seq_out = x[:, 1:, :]           # (B, 720, 64)
        recon   = self.recon_head(seq_out)
        return recon, cls_out


# ── LR schedule ───────────────────────────────────────────────────────────────
def warmup_cosine(optimizer, warmup_steps, total_steps):
    def _lr(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        p = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + np.cos(np.pi * p))
    return LambdaLR(optimizer, _lr)


# ── Eval ──────────────────────────────────────────────────────────────────────
@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    total_loss = 0.0
    criterion  = nn.MSELoss()
    for x, target, mask in loader:
        x, target, mask = x.to(DEVICE), target.to(DEVICE), mask.to(DEVICE)
        with torch.cuda.amp.autocast(enabled=USE_AMP):
            recon, _ = model(x)
            loss = criterion(recon[mask], target[mask])
        total_loss += loss.item()
    return total_loss / len(loader)


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("\nLoading splits...")
    train_df = pd.read_parquet(f"{PHASE0_DIR}/train.parquet")
    val_df   = pd.read_parquet(f"{PHASE0_DIR}/val.parquet")

    print("Building datasets...")
    train_ds = MacroDataset(train_df, WINDOW, split_name="train", desc="train")
    val_ds   = MacroDataset(val_df,   WINDOW, split_name="val",   desc="val")

    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True,  num_workers=WORKERS)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH, shuffle=False, num_workers=WORKERS)

    model = MacroTransformer(INPUT_DIM, D_MODEL, N_HEADS,
                             FF_DIM, N_LAYERS, DROPOUT).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel params : {n_params:,}")
    print(f"Train batches: {len(train_loader):,} / epoch")

    criterion    = nn.MSELoss()
    optimizer    = AdamW(model.parameters(), lr=LR, weight_decay=WD)
    total_steps  = len(train_loader) * MAX_EPOCHS
    warmup_steps = len(train_loader) * 2
    scheduler    = warmup_cosine(optimizer, warmup_steps, total_steps)
    amp_scaler   = torch.cuda.amp.GradScaler(enabled=USE_AMP)

    best_loss, patience_ctr = float('inf'), 0
    history = []

    print(f"\n{'Epoch':>5}  {'Train Loss':>10}  {'Val Loss':>10}  {'LR':>9}  {'Time':>7}")
    print("─" * 55)

    for epoch in range(1, MAX_EPOCHS + 1):
        t0 = time.time()
        model.train()
        total_loss = 0.0

        for x, target, mask in tqdm(train_loader, desc=f"Epoch {epoch}", leave=False):
            x, target, mask = x.to(DEVICE), target.to(DEVICE), mask.to(DEVICE)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=USE_AMP):
                recon, _ = model(x)
                loss = criterion(recon[mask], target[mask])
            amp_scaler.scale(loss).backward()
            amp_scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            amp_scaler.step(optimizer)
            amp_scaler.update()
            scheduler.step()
            total_loss += loss.item()

        avg_train = total_loss / len(train_loader)
        avg_val   = evaluate(model, val_loader)
        cur_lr    = scheduler.get_last_lr()[0]
        elapsed   = time.time() - t0

        history.append(dict(epoch=epoch, train_loss=avg_train, val_loss=avg_val))
        marker = " ← best" if avg_val < best_loss else ""
        print(f"{epoch:>5}  {avg_train:>10.4f}  {avg_val:>10.4f}  "
              f"{cur_lr:>9.2e}  {elapsed:>6.1f}s{marker}")

        if avg_val < best_loss:
            best_loss    = avg_val
            patience_ctr = 0
            torch.save({
                'epoch': epoch, 'val_loss': avg_val,
                'model_state': model.state_dict(),
                'config': dict(input_dim=INPUT_DIM, d_model=D_MODEL, n_heads=N_HEADS,
                               ff_dim=FF_DIM, n_layers=N_LAYERS, dropout=DROPOUT),
                'macro_cols': MACRO_COLS,
            }, f"{OUTPUT_DIR}/macro_agent_best.pt")
        else:
            patience_ctr += 1
            if patience_ctr >= PATIENCE:
                print(f"\nEarly stopping — best val loss: {best_loss:.4f}")
                break

    pd.DataFrame(history).to_csv(f"{OUTPUT_DIR}/training_log.csv", index=False)
    print(f"\nSaved → {OUTPUT_DIR}/macro_agent_best.pt")
    print("Phase 1 v3 done. Run validation, then phase2 pointed at output/phase1_v3/.")

"""
OUTPUT:

~ python phase1_v3.py
Device     : cuda (NVIDIA GeForce RTX 3050 Ti Laptop GPU)
Batch size : 64
Features   : 9 macro + 3 pair one-hot = 12 input dims
Dropped    : cb_shock_z, macro_momentum, vix_global

Loading splits...
Building datasets...
  train :    146,334 valid 720h windows
  val   :     16,410 valid 720h windows

Model params : 251,849
Train batches: 2,287 / epoch

Epoch  Train Loss    Val Loss         LR     Time
───────────────────────────────────────────────────────
    1      0.7167      0.7005   1.50e-04   286.7s ← best
    2      0.2573      0.2959   3.00e-04   287.0s ← best
    3      0.1236      0.1131   3.00e-04   286.9s ← best
    4      0.0718      0.0599   2.99e-04   286.2s ← best
    5      0.0498      0.0460   2.97e-04   286.3s ← best
    6      0.0392      0.0389   2.95e-04   286.2s ← best
    7      0.0333      0.0364   2.92e-04   286.3s ← best
    8      0.0293      0.0337   2.89e-04   286.6s ← best
    9      0.0265      0.0323   2.85e-04   286.7s ← best
   10      0.0244      0.0305   2.80e-04   286.3s ← best
   11      0.0228      0.0297   2.75e-04   286.3s ← best
   12      0.0215      0.0296   2.69e-04   286.4s ← best
   13      0.0205      0.0286   2.63e-04   286.4s ← best
   14      0.0196      0.0283   2.56e-04   286.3s ← best
   15      0.0190      0.0279   2.49e-04   286.3s ← best
   16      0.0184      0.0277   2.41e-04   287.1s ← best
   17      0.0179      0.0271   2.33e-04   286.9s ← best
   18      0.0175      0.0268   2.25e-04   287.0s ← best
   19      0.0172      0.0267   2.16e-04   287.1s ← best
   20      0.0168      0.0262   2.07e-04   287.0s ← best
   21      0.0166      0.0262   1.98e-04   287.0s ← best
   22      0.0163      0.0257   1.89e-04   287.0s ← best
   23      0.0161      0.0257   1.79e-04   287.2s ← best
   24      0.0159      0.0256   1.70e-04   287.2s ← best
   25      0.0157      0.0256   1.60e-04   287.3s ← best
   26      0.0156      0.0254   1.50e-04   286.9s ← best
   27      0.0154      0.0255   1.40e-04   286.9s
   28      0.0152      0.0253   1.30e-04   287.0s ← best
   29      0.0151      0.0250   1.21e-04   287.1s ← best
   30      0.0150      0.0250   1.11e-04   287.0s ← best
   31      0.0149      0.0250   1.02e-04   287.0s ← best
   32      0.0147      0.0249   9.26e-05   287.1s ← best
   33      0.0146      0.0247   8.37e-05   287.1s ← best
   34      0.0146      0.0248   7.50e-05   287.0s
   35      0.0145      0.0246   6.67e-05   286.9s ← best
   36      0.0144      0.0246   5.87e-05   286.8s ← best
   37      0.0143      0.0246   5.11e-05   286.8s
   38      0.0142      0.0246   4.39e-05   287.2s
   39      0.0142      0.0243   3.72e-05   287.0s ← best
   40      0.0142      0.0246   3.10e-05   286.7s
   41      0.0141      0.0245   2.53e-05   286.7s
   42      0.0140      0.0243   2.01e-05   286.8s
   43      0.0140      0.0244   1.55e-05   286.9s
   44      0.0139      0.0242   1.14e-05   287.0s ← best
   45      0.0139      0.0243   7.96e-06   287.1s
   46      0.0139      0.0242   5.11e-06   287.0s
   47      0.0139      0.0243   2.88e-06   286.9s
   48      0.0139      0.0242   1.28e-06   287.1s
   49      0.0139      0.0244   3.21e-07   286.9s
   50      0.0139      0.0242   0.00e+00   286.9s ← best

Saved → output/phase1_v3/macro_agent_best.pt
Phase 1 v3 done. Run validation, then phase2 pointed at output/phase1_v3/.

---

~ python phase1_validate.py
Loading checkpoint...
Epoch 50 · val_loss=0.0242

Running inference on val set...
=======================================================
CHECK 1 · Per-feature reconstruction MSE (masked only)
=======================================================
Feature                     MSE  Quality
-------------------------------------------------------
  yield_z               0.0030  great  
  yield_mom             0.0787  great  █
  yield_accel           0.1130  great  ██
  cb_tone_z             0.0007  great  
  macro_strength        0.0040  great  
  macro_trend           0.0003  great  
  macro_stability       0.0011  great  
  macro_risk_adj        0.0119  great  
  vix_z                 0.0047  great  

  Overall masked MSE : 0.0241
  Best feature       : macro_trend (0.0003)
  Worst feature      : yield_accel (0.1130)

=======================================================
CHECK 2 · Regime vector temporal smoothness (EURUSD)
=======================================================
  Mean frame-to-frame L2 distance : 0.2309
  Std                             : 0.3751
  Max (biggest single-step jump)  : 8.0765
  Verdict: SMOOTH ✓ — regime changes gradually

=======================================================
CHECK 3 · PCA of regime vectors — visual sanity check
=======================================================
  PCA explained variance: PC1=34.3%  PC2=17.4%
  Combined: 51.7%
  (>20% combined = embedding space has clear structure)

Saved → output/phase1/validation.png

── Summary ──
  Reconstruction MSE  : 0.0241 (target < 0.5 overall)
  Smoothness (mean L2): 0.2309 (target < 2.0)
  PCA variance        : 51.7% (target > 20%)
"""
