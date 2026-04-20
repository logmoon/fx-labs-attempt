"""
Phase 3b — Sentiment Agent
GRU + Attention · 48h window · sentiment features + regime_vector
Supervised classification → P_sent + confidence scalar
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
OUTPUT_DIR = "output/phase3b"
os.makedirs(OUTPUT_DIR, exist_ok=True)

SENT_COLS = [
    'sent_fast', 'sent_slow', 'sent_mom',
    'sent_signal', 'sent_trend_strength',
    'sent_news_flow', 'sent_flow_imbalance', 'sent_flow_accel',
    'sent_pressure', 'sent_pressure_change', 'sent_pressure_regime',
    'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos',
]
RV_COLS   = [f'rv_{i}' for i in range(64)]
FEAT_COLS = SENT_COLS + RV_COLS
INPUT_DIM = len(FEAT_COLS)

TARGET_MAP    = {-1: 0, 0: 1, 1: 2}
INV_TARGET    = {0: -1, 1: 0, 2: 1}
CLASS_WEIGHTS = torch.tensor([1.9855, 0.5438, 1.5211])

WINDOW      = 48
GRU_HID     = 64
GRU_LAYERS  = 2
N_HEADS     = 4
DROPOUT     = 0.2
LR          = 3e-4
WD          = 1e-4
MAX_EPOCHS  = 50
PATIENCE    = 8

DEVICE  = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USE_AMP = DEVICE.type == 'cuda'
BATCH   = 512 if DEVICE.type == 'cuda' else 64
WORKERS = 0

print(f"Device     : {DEVICE}" + (f" ({torch.cuda.get_device_name(0)})" if USE_AMP else ""))
print(f"Batch size : {BATCH}")
print(f"Input dim  : {INPUT_DIM}")


# ── Dataset ───────────────────────────────────────────────────────────────────
class SentDataset(Dataset):
    def __init__(self, split_df, embed_df, window=48, split_name="", desc=""):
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

        idx_path = f"{PHASE0_DIR}/seq_idx_{split_name}_sent.pkl"
        with open(idx_path, 'rb') as f:
            self.windows = pickle.load(f)   # list of (pair, start_pos)

        print(f"  {desc:6s}: {len(self.windows):>10,} valid {window}h windows")

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, i):
        pair, start              = self.windows[i]
        feat_arr, tgt_arr, score_arr = self.data[pair]

        score  = float(score_arr[start + self.window - 1])
        weight = 0.3 if score == 0 else (0.7 if score == 4 else 1.0)

        x = torch.from_numpy(feat_arr[start:start+self.window].copy())
        y = TARGET_MAP[int(tgt_arr[start + self.window - 1])]
        return (x,
                torch.tensor(y, dtype=torch.long),
                torch.tensor(weight, dtype=torch.float32))


# ── Model ─────────────────────────────────────────────────────────────────────
class SentAgent(nn.Module):
    def __init__(self, input_dim=79, gru_hidden=64, gru_layers=2,
                 n_heads=4, dropout=0.2, n_classes=3):
        super().__init__()
        self.gru  = nn.GRU(input_dim, gru_hidden, gru_layers,
                           batch_first=True,
                           dropout=dropout if gru_layers > 1 else 0.0)
        self.attn = nn.MultiheadAttention(gru_hidden, n_heads,
                                          dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(gru_hidden)
        self.drop = nn.Dropout(dropout)
        self.cls_head = nn.Sequential(
            nn.Linear(gru_hidden, gru_hidden // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(gru_hidden // 2, n_classes),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None: nn.init.zeros_(m.bias)

    def forward(self, x):
        gru_out, _       = self.gru(x)
        attn_out, attn_w = self.attn(gru_out, gru_out, gru_out,
                                      need_weights=True,
                                      average_attn_weights=False)
        out    = self.norm(attn_out[:, -1, :])
        out    = self.drop(out)
        logits = self.cls_head(out)

        attn_avg    = attn_w.mean(dim=1)
        last_attn   = attn_avg[:, -1, :] + 1e-8
        entropy     = -(last_attn * last_attn.log()).sum(dim=-1)
        max_entropy = np.log(x.size(1))
        inv_entropy = 1.0 - (entropy / max_entropy).clamp(0, 1)
        probs       = torch.softmax(logits, dim=-1)
        max_prob    = probs.max(dim=-1).values
        confidence  = (max_prob * inv_entropy).unsqueeze(-1)

        return logits, confidence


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
            logits, _ = model(x)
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
    train_ds = SentDataset(train_df, embed_tr,  WINDOW, split_name="train", desc="train")
    val_ds   = SentDataset(val_df,   embed_val, WINDOW, split_name="val",   desc="val")

    train_loader = DataLoader(train_ds, batch_size=BATCH, shuffle=True,  num_workers=WORKERS)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH, shuffle=False, num_workers=WORKERS)

    model = SentAgent(INPUT_DIM, GRU_HID, GRU_LAYERS, N_HEADS, DROPOUT).to(DEVICE)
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
                logits, _ = model(x)
                losses    = criterion(logits, y)
                loss      = (losses * sample_weights).mean()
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
                'config': dict(input_dim=INPUT_DIM, gru_hidden=GRU_HID,
                               gru_layers=GRU_LAYERS, n_heads=N_HEADS,
                               dropout=DROPOUT),
                'feat_cols':  FEAT_COLS,
                'target_map': TARGET_MAP,
            }, f"{OUTPUT_DIR}/sent_agent_best.pt")
        else:
            patience_ctr += 1
            if patience_ctr >= PATIENCE:
                print(f"\nEarly stopping — best val Macro-F1: {best_f1:.4f}")
                break

    print(f"\n── Final report (best checkpoint, val F1={best_f1:.4f}) ──")
    ckpt = torch.load(f"{OUTPUT_DIR}/sent_agent_best.pt", map_location=DEVICE)
    model.load_state_dict(ckpt['model_state'])
    _, preds, labels = evaluate(model, val_loader)
    pred_r  = [INV_TARGET[p] for p in preds]
    label_r = [INV_TARGET[l] for l in labels]
    print(classification_report(label_r, pred_r,
                                 target_names=['SELL', 'HOLD', 'BUY'], digits=4))
    pd.DataFrame(history).to_csv(f"{OUTPUT_DIR}/training_log.csv", index=False)
    print(f"Saved → {OUTPUT_DIR}/sent_agent_best.pt")
    print("Phase 3b done. Both agents complete — Phase 4 next.")
