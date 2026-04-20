"""
Phase 1 — Macro Agent (v2)
Self-supervised masked feature prediction (BERT-style)
720h window · 12 macro features → 64-dim regime_vector
"""

import os, time, pickle, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from tqdm import tqdm
warnings.filterwarnings('ignore')

# ── Config ────────────────────────────────────────────────────────────────────
PHASE0_DIR = "output/phase0"
OUTPUT_DIR = "output/phase1"
os.makedirs(OUTPUT_DIR, exist_ok=True)

MACRO_COLS = [
    'yield_z', 'yield_mom', 'yield_accel', 'cb_tone_z', 'cb_shock_z',
    'macro_strength', 'macro_momentum', 'macro_trend',
    'macro_stability', 'macro_risk_adj', 'vix_global', 'vix_z'
]
INPUT_DIM  = len(MACRO_COLS) + 3   # 12 macro + 3 pair one-hot = 15
MASK_RATIO = 0.20                   # mask 20% of timesteps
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
WORKERS = 0   # Windows safe

print(f"Device     : {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if USE_AMP else ""))
print(f"Batch size : {BATCH}")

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
        pair, start    = self.windows[i]
        macro_arr, _   = self.data[pair]

        macro   = torch.from_numpy(macro_arr[start:start+self.window].copy())  # (720, 12)
        pair_oh = torch.zeros(self.window, 3)
        pair_oh[:, self.pair_map[pair]] = 1.0

        # Build mask: 20% of timesteps get masked
        mask = torch.rand(self.window) < MASK_RATIO          # (720,) bool
        target   = macro.clone()                              # what we want to reconstruct
        masked   = macro.clone()
        masked[mask] = 0.0                                    # zero out masked positions

        x = torch.cat([masked, pair_oh], dim=-1)             # (720, 15)
        return x, target, mask                                # mask tells loss where to score


# ── Model ─────────────────────────────────────────────────────────────────────
class MacroTransformer(nn.Module):
    def __init__(self, input_dim=15, d_model=64, n_heads=4,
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

        # Reconstruction head: predicts the 12 original macro values at each timestep
        self.recon_head = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, len(MACRO_COLS))   # (B, 720, 12)
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, x):
        B   = x.size(0)
        x   = self.input_proj(x)                        # (B, 720, 64)
        cls = self.cls_token.expand(B, -1, -1)          # (B, 1, 64)
        x   = torch.cat([cls, x], dim=1)                # (B, 721, 64)
        x   = x + self.pos_enc
        x   = self.encoder(x)
        x   = self.norm(x)
        cls_out  = x[:, 0, :]                           # (B, 64) ← regime_vector
        seq_out  = x[:, 1:, :]                          # (B, 720, 64)
        recon    = self.recon_head(seq_out)              # (B, 720, 12)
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
            # Only score masked positions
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

    model = MacroTransformer(INPUT_DIM, D_MODEL, N_HEADS, FF_DIM, N_LAYERS, DROPOUT).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel params : {n_params:,}")
    print(f"Train batches: {len(train_loader):,} / epoch")

    criterion   = nn.MSELoss()
    optimizer   = AdamW(model.parameters(), lr=LR, weight_decay=WD)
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
        print(f"{epoch:>5}  {avg_train:>10.4f}  {avg_val:>10.4f}  {cur_lr:>9.2e}  {elapsed:>6.1f}s{marker}")

        if avg_val < best_loss:
            best_loss   = avg_val
            patience_ctr = 0
            torch.save({
                'epoch': epoch, 'val_loss': avg_val,
                'model_state': model.state_dict(),
                'config': dict(input_dim=INPUT_DIM, d_model=D_MODEL, n_heads=N_HEADS,
                               ff_dim=FF_DIM, n_layers=N_LAYERS, dropout=DROPOUT),
            }, f"{OUTPUT_DIR}/macro_agent_best.pt")
        else:
            patience_ctr += 1
            if patience_ctr >= PATIENCE:
                print(f"\nEarly stopping — best val loss: {best_loss:.4f}")
                break

    pd.DataFrame(history).to_csv(f"{OUTPUT_DIR}/training_log.csv", index=False)
    print(f"\nSaved → {OUTPUT_DIR}/macro_agent_best.pt")
    print("Phase 1 done. Phase 2 next: freeze weights → generate regime embeddings.")
