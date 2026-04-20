"""
Phase 1 Validation — sanity check the macro agent
"""
import pickle, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.decomposition import PCA
warnings.filterwarnings('ignore')

PHASE0_DIR = "output/phase0"
# PHASE1_DIR = "output/phase1"
PHASE1_DIR = "output/phase1_v3"
DEVICE     = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
WINDOW     = 720
BATCH      = 128

ckpt = torch.load(f"{PHASE1_DIR}/macro_agent_best.pt", map_location='cpu')
MACRO_COLS = ckpt['macro_cols']

# ── Same model class as phase1_v2.py ─────────────────────────────────────────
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
        self.recon_head = nn.Sequential(
            nn.Linear(d_model, d_model), nn.GELU(),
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


# ── Dataset ───────────────────────────────────────────────────────────────────
class MacroDataset(Dataset):
    def __init__(self, split_df, split_name):
        self.window   = WINDOW
        self.pair_map = {p: i for i, p in enumerate(sorted(split_df['pair'].unique()))}
        self.data     = {}

        for pair in sorted(split_df['pair'].unique()):
            sub = (split_df[split_df['pair'] == pair]
                   .sort_values('timestamp').reset_index())
            self.data[pair] = (
                sub[MACRO_COLS].values.astype(np.float32),
                sub['timestamp'].values,
                {orig: pos for pos, orig in enumerate(sub['index'].values)}
            )

        with open(f"{PHASE0_DIR}/seq_idx_{split_name}_macro.pkl", 'rb') as f:
            raw = pickle.load(f)

        self.windows = []
        for pair, gidx in raw:
            _, _, idx_map = self.data[pair]
            if gidx in idx_map:
                self.windows.append((pair, idx_map[gidx]))

    def __len__(self): return len(self.windows)

    def __getitem__(self, i):
        pair, start      = self.windows[i]
        macro_arr, ts, _ = self.data[pair]
        macro   = torch.from_numpy(macro_arr[start:start+self.window].copy())
        pair_oh = torch.zeros(self.window, 3)
        pair_oh[:, self.pair_map[pair]] = 1.0
        target  = macro.clone()
        mask    = torch.rand(self.window) < 0.20
        masked  = macro.clone(); masked[mask] = 0.0
        x = torch.cat([masked, pair_oh], dim=-1)
        end_ts = int(ts[start + self.window - 1].astype(np.int64))
        return x, target, mask, end_ts, pair


# ── Load model ────────────────────────────────────────────────────────────────
print("Loading checkpoint...")
ckpt  = torch.load(f"{PHASE1_DIR}/macro_agent_best.pt", map_location=DEVICE)
model = MacroTransformer(**ckpt['config']).to(DEVICE)
model.load_state_dict(ckpt['model_state'])
model.eval()
print(f"Epoch {ckpt['epoch']} · val_loss={ckpt['val_loss']:.4f}\n")

# Use val set for validation (never used in training)
val_df = pd.read_parquet(f"{PHASE0_DIR}/val.parquet")
ds     = MacroDataset(val_df, 'val')
loader = DataLoader(ds, batch_size=BATCH, shuffle=False, num_workers=0)

# ── Run inference ─────────────────────────────────────────────────────────────
all_recon, all_target, all_mask = [], [], []
all_cls, all_ts, all_pairs = [], [], []

print("Running inference on val set...")
with torch.no_grad():
    for x, target, mask, end_ts, pairs in loader:
        x = x.to(DEVICE)
        with torch.cuda.amp.autocast(enabled=(DEVICE.type == 'cuda')):
            recon, cls_out = model(x)
        all_recon.append(recon.cpu().float().numpy())
        all_target.append(target.numpy())
        all_mask.append(mask.numpy())
        all_cls.append(cls_out.cpu().float().numpy())
        all_ts.extend(end_ts.numpy() if hasattr(end_ts,'numpy') else end_ts)
        all_pairs.extend(pairs)

recon_arr  = np.concatenate(all_recon,  axis=0)   # (N, 720, 12)
target_arr = np.concatenate(all_target, axis=0)
mask_arr   = np.concatenate(all_mask,   axis=0)
cls_arr    = np.concatenate(all_cls,    axis=0)   # (N, 64)
ts_arr     = np.array(all_ts)

# ── CHECK 1: Per-feature reconstruction MSE ──────────────────────────────────
print("=" * 55)
print("CHECK 1 · Per-feature reconstruction MSE (masked only)")
print("=" * 55)
print(f"{'Feature':<22} {'MSE':>8}  {'Quality'}")
print("-" * 55)

feature_mses = []
for fi, feat in enumerate(MACRO_COLS):
    feat_mask = mask_arr                         # (N, 720)
    pred = recon_arr[:, :, fi][feat_mask]
    true = target_arr[:, :, fi][feat_mask]
    mse  = np.mean((pred - true) ** 2)
    feature_mses.append(mse)
    bar = '█' * int(min(mse * 20, 30))
    quality = 'great' if mse < 0.3 else ('ok' if mse < 0.8 else 'struggling')
    print(f"  {feat:<20} {mse:>7.4f}  {quality}  {bar}")

print(f"\n  Overall masked MSE : {np.mean(feature_mses):.4f}")
print(f"  Best feature       : {MACRO_COLS[np.argmin(feature_mses)]} ({min(feature_mses):.4f})")
print(f"  Worst feature      : {MACRO_COLS[np.argmax(feature_mses)]} ({max(feature_mses):.4f})")

# ── CHECK 2: Temporal smoothness of regime_vector ────────────────────────────
print("\n" + "=" * 55)
print("CHECK 2 · Regime vector temporal smoothness (EURUSD)")
print("=" * 55)

eu_mask  = np.array(all_pairs) == 'EURUSD'
eu_cls   = cls_arr[eu_mask]
eu_ts    = ts_arr[eu_mask]
sort_idx = np.argsort(eu_ts)
eu_cls   = eu_cls[sort_idx]

# Frame-to-frame L2 distance — should be small (smooth) for macro
frame_diffs = np.linalg.norm(np.diff(eu_cls, axis=0), axis=1)
print(f"  Mean frame-to-frame L2 distance : {frame_diffs.mean():.4f}")
print(f"  Std                             : {frame_diffs.std():.4f}")
print(f"  Max (biggest single-step jump)  : {frame_diffs.max():.4f}")
smooth = frame_diffs.mean() < 2.0
print(f"  Verdict: {'SMOOTH ✓ — regime changes gradually' if smooth else 'JUMPY ✗ — investigate'}")

# ── CHECK 3: PCA regime map — do known periods cluster? ──────────────────────
print("\n" + "=" * 55)
print("CHECK 3 · PCA of regime vectors — visual sanity check")
print("=" * 55)

# Use ALL splits for the timeline
all_cls_list, all_ts_list, all_pair_list = [], [], []
for split in ['train', 'val', 'test']:
    sp_df = pd.read_parquet(f"{PHASE0_DIR}/{split}.parquet")
    sp_ds = MacroDataset(sp_df, split)
    sp_loader = DataLoader(sp_ds, batch_size=BATCH, shuffle=False, num_workers=0)
    with torch.no_grad():
        for x, _, _, end_ts, pairs in sp_loader:
            x = x.to(DEVICE)
            with torch.cuda.amp.autocast(enabled=(DEVICE.type=='cuda')):
                _, cls_out = model(x)
            all_cls_list.append(cls_out.cpu().float().numpy())
            all_ts_list.extend(end_ts.numpy() if hasattr(end_ts,'numpy') else end_ts)
            all_pair_list.extend(pairs)

full_cls  = np.concatenate(all_cls_list, axis=0)
full_ts   = pd.to_datetime(all_ts_list)
full_pair = np.array(all_pair_list)

# PCA → 2D for visualization
pca    = PCA(n_components=2)
coords = pca.fit_transform(full_cls)
print(f"  PCA explained variance: PC1={pca.explained_variance_ratio_[0]:.1%}  PC2={pca.explained_variance_ratio_[1]:.1%}")
print(f"  Combined: {sum(pca.explained_variance_ratio_):.1%}")
print(f"  (>20% combined = embedding space has clear structure)")

# ── Plot everything ───────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.patch.set_facecolor('#0a0c10')
for ax in axes.flat:
    ax.set_facecolor('#111318')
    ax.tick_params(colors='#8b90a0', labelsize=9)
    ax.spines[['top','right','left','bottom']].set_color('#2a2f3a')

# Plot 1: Per-feature MSE
ax = axes[0, 0]
colors = ['#4f7cff' if m < 0.3 else '#f5a623' if m < 0.8 else '#f06060'
          for m in feature_mses]
bars = ax.barh(MACRO_COLS, feature_mses, color=colors, height=0.6)
ax.set_xlabel('MSE (masked positions)', color='#8b90a0', fontsize=9)
ax.set_title('Per-feature reconstruction quality', color='#e8eaf0', fontsize=10, pad=8)
ax.axvline(0.3, color='#4f7cff', linestyle='--', linewidth=0.8, alpha=0.6)
ax.axvline(0.8, color='#f5a623', linestyle='--', linewidth=0.8, alpha=0.6)

# Plot 2: Regime smoothness over time (EURUSD PC1)
ax = axes[0, 1]
eu_full_mask = full_pair == 'EURUSD'
eu_ts_full   = full_ts[eu_full_mask]
eu_pc1       = coords[eu_full_mask, 0]
sort_i       = np.argsort(eu_ts_full)
ax.plot(eu_ts_full[sort_i], eu_pc1[sort_i], color='#4f7cff', linewidth=0.6, alpha=0.8)
ax.set_title('Regime PC1 over time (EURUSD)', color='#e8eaf0', fontsize=10, pad=8)
ax.set_ylabel('PC1', color='#8b90a0', fontsize=9)
# Mark known regime events
events = {
    'COVID\ncrash':  '2020-03-01',
    '2022\nrate hikes': '2022-03-01',
}
for label, date in events.items():
    try:
        ax.axvline(pd.Timestamp(date), color='#f06060', linewidth=1,
                   linestyle='--', alpha=0.7)
        ax.text(pd.Timestamp(date), ax.get_ylim()[1]*0.85, label,
                color='#f06060', fontsize=7, ha='center')
    except: pass
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))

# Plot 3: PCA scatter colored by year
ax = axes[1, 0]
eu_coords = coords[eu_full_mask]
years = eu_ts_full.year
scatter = ax.scatter(eu_coords[:, 0], eu_coords[:, 1],
                     c=years, cmap='plasma',
                     s=1, alpha=0.4, linewidths=0)
plt.colorbar(scatter, ax=ax, label='Year').ax.yaxis.set_tick_params(color='#8b90a0')
ax.set_title('Regime space (EURUSD, colored by year)', color='#e8eaf0', fontsize=10, pad=8)
ax.set_xlabel('PC1', color='#8b90a0', fontsize=9)
ax.set_ylabel('PC2', color='#8b90a0', fontsize=9)

# Plot 4: Frame-to-frame smoothness distribution
ax = axes[1, 1]
ax.hist(frame_diffs, bins=60, color='#7c5cfc', alpha=0.8, edgecolor='none')
ax.set_title('Regime vector smoothness\n(frame-to-frame L2 distance)', color='#e8eaf0', fontsize=10, pad=8)
ax.set_xlabel('L2 distance between consecutive embeddings', color='#8b90a0', fontsize=9)
ax.set_ylabel('Count', color='#8b90a0', fontsize=9)
ax.axvline(frame_diffs.mean(), color='#2dd4a0', linewidth=1.5,
           label=f'mean={frame_diffs.mean():.3f}')
ax.legend(fontsize=8, labelcolor='#8b90a0', facecolor='#111318', edgecolor='#2a2f3a')

plt.tight_layout(pad=2.0)
plt.savefig('output/phase1/validation.png', dpi=150, bbox_inches='tight',
            facecolor='#0a0c10')
plt.close()
print("\nSaved → output/phase1/validation.png")

print("\n── Summary ──")
print(f"  Reconstruction MSE  : {np.mean(feature_mses):.4f} (target < 0.5 overall)")
print(f"  Smoothness (mean L2): {frame_diffs.mean():.4f} (target < 2.0)")
print(f"  PCA variance        : {sum(pca.explained_variance_ratio_):.1%} (target > 20%)")
print("\nOpen output/phase1/validation.png to see the full picture.")
