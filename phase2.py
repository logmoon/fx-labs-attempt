"""
Phase 2 — Freeze + Generate Regime Embeddings
Runs trained macro agent over all splits once.
Caches (timestamp, pair, regime_vector[64], P_macro[3]) per row.
Uses positional indexing — robust to parquet reloads.
"""

import os, pickle, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
warnings.filterwarnings('ignore')

PHASE0_DIR = "output/phase0"
PHASE1_DIR = "output/phase1_v3"
OUTPUT_DIR = "output/phase2_v3"
os.makedirs(OUTPUT_DIR, exist_ok=True)

WINDOW = 720
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
BATCH  = 128

# ── Load checkpoint ───────────────────────────────────────────────────────────
print("Loading macro agent checkpoint...")
ckpt       = torch.load(f"{PHASE1_DIR}/macro_agent_best.pt", map_location=DEVICE)
config     = ckpt['config']
MACRO_COLS = ckpt['macro_cols']
INPUT_DIM  = len(MACRO_COLS) + 3
print(f"Macro cols : {len(MACRO_COLS)} features")
print(f"Input dim  : {INPUT_DIM}")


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

    def forward(self, x):
        B   = x.size(0)
        x   = self.input_proj(x)
        cls = self.cls_token.expand(B, -1, -1)
        x   = torch.cat([cls, x], dim=1)
        x   = x + self.pos_enc
        x   = self.encoder(x)
        x   = self.norm(x)
        cls_out = x[:, 0, :]
        seq_out = x[:, 1:, :]
        recon   = self.recon_head(seq_out)
        return recon, cls_out


class MacroWithHead(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base     = base
        self.cls_head = nn.Sequential(
            nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 3)
        )

    def forward(self, x):
        recon, cls_out = self.base(x)
        p_macro = torch.softmax(self.cls_head(cls_out), dim=-1)
        return cls_out, p_macro


base_model = MacroTransformer(**config).to(DEVICE)
base_model.load_state_dict(ckpt['model_state'])
model = MacroWithHead(base_model).to(DEVICE)
for p in model.parameters():
    p.requires_grad = False
model.eval()
print(f"Checkpoint loaded (epoch {ckpt['epoch']}, val_loss={ckpt['val_loss']:.4f})")
print(f"All weights frozen.\n")


# ── Dataset ───────────────────────────────────────────────────────────────────
class MacroEmbedDataset(Dataset):
    """
    Uses positional indexing: seq_idx stores (pair, start_pos) where
    start_pos is the position within the pair's sorted sub-array.
    No global index mapping needed — immune to parquet reload index changes.
    """
    def __init__(self, split_df, split_name, desc=""):
        self.window   = WINDOW
        self.pair_map = {p: i for i, p in enumerate(sorted(split_df['pair'].unique()))}
        self.data     = {}

        for pair in sorted(split_df['pair'].unique()):
            sub = (split_df[split_df['pair'] == pair]
                   .sort_values('timestamp')
                   .reset_index(drop=True))
            self.data[pair] = (
                sub[MACRO_COLS].values.astype(np.float32),
                sub['timestamp'].values,
            )

        idx_path = f"{PHASE0_DIR}/seq_idx_{split_name}_macro.pkl"
        with open(idx_path, 'rb') as f:
            self.windows = pickle.load(f)   # list of (pair, start_pos)

        print(f"  {desc:6s}: {len(self.windows):>10,} windows")

    def __len__(self): return len(self.windows)

    def __getitem__(self, i):
        pair, start      = self.windows[i]
        macro_arr, ts    = self.data[pair]

        segment = macro_arr[start:start + self.window]
        if len(segment) < self.window:
            pad     = np.repeat(segment[-1:], self.window - len(segment), axis=0)
            segment = np.concatenate([segment, pad], axis=0)

        macro   = torch.from_numpy(segment.copy())
        pair_oh = torch.zeros(self.window, 3)
        pair_oh[:, self.pair_map[pair]] = 1.0
        x = torch.cat([macro, pair_oh], dim=-1)

        ts_idx = min(start + self.window - 1, len(ts) - 1)
        end_ts = int(ts[ts_idx].astype(np.int64))
        return x, end_ts, pair


# ── Inference ─────────────────────────────────────────────────────────────────
@torch.no_grad()
def generate_embeddings(split_df, split_name):
    ds = MacroEmbedDataset(split_df, split_name, desc=split_name)

    if len(ds) == 0:
        print(f"  SKIP {split_name} — 0 windows")
        return

    loader = DataLoader(ds, batch_size=BATCH, shuffle=False, num_workers=0)
    all_ts, all_pairs, all_regime, all_pmacro = [], [], [], []

    for x, end_ts, pairs in loader:
        x = x.to(DEVICE)
        with torch.cuda.amp.autocast(enabled=(DEVICE.type == 'cuda')):
            regime_vec, p_macro = model(x)
        all_ts.extend(end_ts.tolist())
        all_pairs.extend(pairs)
        all_regime.append(regime_vec.cpu().float().numpy())
        all_pmacro.append(p_macro.cpu().float().numpy())

    regime_arr  = np.concatenate(all_regime, axis=0)
    pmacro_arr  = np.concatenate(all_pmacro, axis=0)
    regime_cols = [f'rv_{i}' for i in range(64)]
    pmacro_cols = ['p_macro_sell', 'p_macro_hold', 'p_macro_buy']

    out = pd.DataFrame({'timestamp': all_ts, 'pair': all_pairs})
    out[regime_cols] = regime_arr
    out[pmacro_cols] = pmacro_arr

    out_path = f"{OUTPUT_DIR}/embeddings_{split_name}.parquet"
    out.to_parquet(out_path, index=False)
    print(f"  Saved {len(out):,} rows → {out_path}")


print("Generating embeddings for all splits...")
for split_name in ['train', 'val', 'test']:
    split_df = pd.read_parquet(f"{PHASE0_DIR}/{split_name}.parquet")
    generate_embeddings(split_df, split_name)

print("\nPhase 2 complete.")
print("Each split now has (timestamp, pair, rv_0..rv_63, p_macro_sell/hold/buy).")
print("Phase 3a and 3b next.")
