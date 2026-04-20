"""
Phase 3a — Technical Agent
TCN + LSTM · 168h window · OHLCV + tech features + regime_vector
Supervised classification → P_tech (sell / hold / buy)
Sample weights from target_score: score-5=1.0, score-4=0.7, hold=0.3
Uses positional indexing — robust to parquet reloads.
"""

import os, time, pickle, warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from sklearn.metrics import f1_score, classification_report
from tqdm import tqdm
warnings.filterwarnings('ignore')

# ── Config ────────────────────────────────────────────────────────────────────
PHASE0_DIR = "output/phase0"
PHASE2_DIR = "output/phase2_v3"
OUTPUT_DIR = "output/phase3a"
os.makedirs(OUTPUT_DIR, exist_ok=True)

OHLCV_COLS = ['open', 'high', 'low', 'close', 'volume']
TECH_COLS  = [
    'atr', 'atr_pct', 'atr_ratio',
    'bb_pos', 'bb_width',
    'body_ratio', 'lower_shadow', 'upper_shadow',
    'roc1', 'roc3', 'roc5',
    'rsi14', 'rsi28',
    'macd_hist', 'macd_norm',
    'price_vs_ema50', 'price_vs_sma200',
    'sma10_slope', 'sma50_slope', 'ema_cross',
    'vol_ratio', 'vol_sma20', 'cmf',
    'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos',
    'is_tokyo', 'is_london', 'is_newyork', 'is_overlap', 'is_dead',
]
RV_COLS   = [f'rv_{i}' for i in range(64)]
FEAT_COLS = OHLCV_COLS + TECH_COLS + RV_COLS
INPUT_DIM = len(FEAT_COLS)

TARGET_MAP    = {-1: 0, 0: 1, 1: 2}
INV_TARGET    = {0: -1, 1: 0, 2: 1}
CLASS_WEIGHTS = torch.tensor([1.9855, 0.5438, 1.5211])

WINDOW      = 168
TCN_CH      = 64
LSTM_HID    = 128
LSTM_LAYERS = 2
DROPOUT     = 0.2
LR          = 3e-4
WD          = 1e-4
MAX_EPOCHS  = 50
PATIENCE    = 8

DEVICE  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USE_AMP = DEVICE.type == 'cuda'
BATCH   = 256 if DEVICE.type == 'cuda' else 32
WORKERS = 0

print(f"Device     : {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if USE_AMP else ""))
print(f"Batch size : {BATCH}")
print(f"Input dim  : {INPUT_DIM}")


# ── Dataset ───────────────────────────────────────────────────────────────────
class TechDataset(Dataset):
    def __init__(self, split_df, embed_df, window=168, split_name="", desc=""):
        self.window = window

        embed_df = embed_df.copy()
        embed_df['timestamp'] = pd.to_datetime(
            embed_df['timestamp'], unit='us', utc=True).dt.tz_convert(None)
        split_df = split_df.copy()
        split_df['timestamp'] = pd.to_datetime(
            split_df['timestamp']).dt.tz_localize(None)

        merged = split_df.merge(
            embed_df[['timestamp', 'pair'] + RV_COLS],
            on=['timestamp', 'pair'], how='left'
        )
        merged[RV_COLS] = merged[RV_COLS].fillna(0.0)

        missing = [c for c in FEAT_COLS if c not in merged.columns]
        if missing:
            raise ValueError(f"Missing feature columns: {missing}")

        # Store per-pair sorted arrays — positional indexing
        self.data = {}
        for pair in sorted(merged['pair'].unique()):
            sub = (merged[merged['pair'] == pair]
                   .sort_values('timestamp')
                   .reset_index(drop=True))
            self.data[pair] = (
                sub[FEAT_COLS].values.astype(np.float32),
                sub['target'].values,
                sub['target_score'].values.astype(np.float32),
            )

        idx_path = f"{PHASE0_DIR}/seq_idx_{split_name}_tech.pkl"
        with open(idx_path, 'rb') as f:
            self.windows = pickle.load(f)   # list of (pair, start_pos)

        print(f"  {desc:6s}: {len(self.windows):>10,} valid {window}h windows")

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, i):
        pair, start              = self.windows[i]
        feat_arr, tgt_arr, score_arr = self.data[pair]

        score = float(score_arr[start + self.window - 1])
        weight = 0.3 if score == 0 else (0.7 if score == 4 else 1.0)

        x = torch.from_numpy(feat_arr[start:start+self.window].copy())
        y = TARGET_MAP[int(tgt_arr[start + self.window - 1])]
        return (x,
                torch.tensor(y, dtype=torch.long),
                torch.tensor(weight, dtype=torch.float32))


# ── Model ─────────────────────────────────────────────────────────────────────
class CausalConv1d(nn.Conv1d):
    def __init__(self, in_ch, out_ch, kernel_size, dilation=1, **kwargs):
        self._pad = (kernel_size - 1) * dilation
        super().__init__(in_ch, out_ch, kernel_size,
                         padding=self._pad, dilation=dilation, **kwargs)

    def forward(self, x):
        out = super().forward(x)
        return out[:, :, :-self._pad] if self._pad > 0 else out


class TCNBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, dilation=1, dropout=0.2):
        super().__init__()
        self.conv1      = CausalConv1d(in_ch,  out_ch, kernel_size, dilation)
        self.conv2      = CausalConv1d(out_ch, out_ch, kernel_size, dilation)
        self.norm1      = nn.LayerNorm(out_ch)
        self.norm2      = nn.LayerNorm(out_ch)
        self.drop       = nn.Dropout(dropout)
        self.act        = nn.GELU()
        self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        res = self.downsample(x)
        out = self.conv1(x)
        out = self.norm1(out.transpose(1, 2)).transpose(1, 2)
        out = self.act(self.drop(out))
        out = self.conv2(out)
        out = self.norm2(out.transpose(1, 2)).transpose(1, 2)
        out = self.act(self.drop(out))
        return out + res


class TechAgent(nn.Module):
    def __init__(self, input_dim=101, tcn_channels=64, lstm_hidden=128,
                 lstm_layers=2, dropout=0.2, n_classes=3):
        super().__init__()
        self.tcn = nn.Sequential(
            TCNBlock(input_dim,    tcn_channels, dilation=1, dropout=dropout),
            TCNBlock(tcn_channels, tcn_channels, dilation=2, dropout=dropout),
            TCNBlock(tcn_channels, tcn_channels, dilation=4, dropout=dropout),
        )
        self.lstm = nn.LSTM(tcn_channels, lstm_hidden, lstm_layers,
                            batch_first=True, dropout=dropout)
        self.norm = nn.LayerNorm(lstm_hidden)
        self.head = nn.Sequential(
            nn.Linear(lstm_hidden, lstm_hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(lstm_hidden // 2, n_classes),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.tcn(x)
        x = x.transpose(1, 2)
        _, (h, _) = self.lstm(x)
        h_last = self.norm(h[-1])
        return self.head(h_last)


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
    preds, labels = [], []
    for x, y, _ in loader:
        x = x.to(DEVICE)
        with torch.cuda.amp.autocast(enabled=USE_AMP):
            logits = model(x)
        preds.extend(logits.argmax(-1).cpu().numpy())
        labels.extend(y.numpy())
    return f1_score(labels, preds, average='macro', zero_division=0), preds, labels


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print("\nLoading splits...")
    train_df  = pd.read_parquet(f"{PHASE0_DIR}/train.parquet")
    val_df    = pd.read_parquet(f"{PHASE0_DIR}/val.parquet")
    embed_tr  = pd.read_parquet(f"{PHASE2_DIR}/embeddings_train.parquet")
    embed_val = pd.read_parquet(f"{PHASE2_DIR}/embeddings_val.parquet")

    print("Building datasets...")
    train_ds = TechDataset(train_df, embed_tr,  WINDOW, split_name="train", desc="train")
    val_ds   = TechDataset(val_df,   embed_val, WINDOW, split_name="val",   desc="val")

    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True,  num_workers=WORKERS)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH, shuffle=False, num_workers=WORKERS)

    model = TechAgent(INPUT_DIM, TCN_CH, LSTM_HID, LSTM_LAYERS, DROPOUT).to(DEVICE)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel params : {n_params:,}")
    print(f"Train batches: {len(train_loader):,} / epoch")

    criterion    = nn.CrossEntropyLoss(weight=CLASS_WEIGHTS.to(DEVICE), reduction='none')
    optimizer    = AdamW(model.parameters(), lr=LR, weight_decay=WD)
    total_steps  = len(train_loader) * MAX_EPOCHS
    warmup_steps = len(train_loader) * 2
    scheduler    = warmup_cosine(optimizer, warmup_steps, total_steps)
    amp_scaler   = torch.cuda.amp.GradScaler(enabled=USE_AMP)

    best_f1, patience_ctr = 0.0, 0
    history = []

    print(f"\n{'Epoch':>5}  {'Loss':>9}  {'Val F1':>8}  {'LR':>9}  {'Time':>7}")
    print("─" * 52)

    for epoch in range(1, MAX_EPOCHS + 1):
        t0 = time.time()
        model.train()
        total_loss = 0.0

        for x, y, sample_weights in tqdm(train_loader, desc=f"Epoch {epoch}", leave=False):
            x, y           = x.to(DEVICE), y.to(DEVICE)
            sample_weights = sample_weights.to(DEVICE)
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=USE_AMP):
                logits = model(x)
                losses = criterion(logits, y)
                loss   = (losses * sample_weights).mean()
            amp_scaler.scale(loss).backward()
            amp_scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            amp_scaler.step(optimizer)
            amp_scaler.update()
            scheduler.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        val_f1, _, _ = evaluate(model, val_loader)
        cur_lr   = scheduler.get_last_lr()[0]
        elapsed  = time.time() - t0

        history.append(dict(epoch=epoch, loss=avg_loss, val_f1=val_f1))
        marker = " ← best" if val_f1 > best_f1 else ""
        print(f"{epoch:>5}  {avg_loss:>9.4f}  {val_f1:>8.4f}  {cur_lr:>9.2e}  {elapsed:>6.1f}s{marker}")

        if val_f1 > best_f1:
            best_f1      = val_f1
            patience_ctr = 0
            torch.save({
                'epoch': epoch, 'val_f1': val_f1,
                'model_state': model.state_dict(),
                'config': dict(input_dim=INPUT_DIM, tcn_channels=TCN_CH,
                               lstm_hidden=LSTM_HID, lstm_layers=LSTM_LAYERS,
                               dropout=DROPOUT),
                'feat_cols':  FEAT_COLS,
                'target_map': TARGET_MAP,
            }, f"{OUTPUT_DIR}/tech_agent_best.pt")
        else:
            patience_ctr += 1
            if patience_ctr >= PATIENCE:
                print(f"\nEarly stopping — best val Macro-F1: {best_f1:.4f}")
                break

    print(f"\n── Final report (best checkpoint, val F1={best_f1:.4f}) ──")
    ckpt = torch.load(f"{OUTPUT_DIR}/tech_agent_best.pt", map_location=DEVICE)
    model.load_state_dict(ckpt['model_state'])
    _, preds, labels = evaluate(model, val_loader)
    pred_r  = [INV_TARGET[p] for p in preds]
    label_r = [INV_TARGET[l] for l in labels]
    print(classification_report(label_r, pred_r,
                                 target_names=['SELL', 'HOLD', 'BUY'], digits=4))
    pd.DataFrame(history).to_csv(f"{OUTPUT_DIR}/training_log.csv", index=False)
    print(f"Saved → {OUTPUT_DIR}/tech_agent_best.pt")
    print("Phase 3a done. Run phase3b.py next.")
