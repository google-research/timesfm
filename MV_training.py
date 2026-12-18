# MV_training.py loads the underlying TimesFM3Torch module from google/timesfm-3.0-pytorch, attaches LoRA adapters to preserve pre-trained temporal and variate representations, and optimizes using Multi-Quantile Pinball Loss across all 9 quantile heads.
# Because TimesFM3Torch predicts in 64-step output patches (output_patch_length=64), a 512-step forecast horizon equals 8 output patches.
# After training completes, merge the LoRA weights back into TimesFM3Torch and attach it to TimesFM3Forecaster to keep built-in RevIN normalization and stitching: merge_model.py
# Handling missing values (NaN). TimesFM 3.0's internal patching expects clean floating-point tensors during training. Forward-fill or interpolate missing timestamps in your (num_variates, total_timesteps) array before passing it to MultivariateTimeSeriesDataset.
import glob
import math
import os
import random
import re
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, ConcatDataset, Sampler
from timesfm3 import TimesFM3Torch

# ==========================================
# 1. Configuration (Full Fine-Tuning on RTX 5090)
# ==========================================
MODEL_ID = "google/timesfm-3.0-pytorch"
# COMBED (IIIT Delhi) current meters, June 2014: the same 15 meters as the Energy and
# Power runs (AHU, floor totals, lecture block), each a single `amperes` reading every
# 30 s. Every file is its own (univariate) series.
# (COMBED Energy used CSV_GLOB ".../DATASET-root_combed_iiitd*Energy?.csv",
#  CUMULATIVE_TO_DELTA True; COMBED Power used "...*Power?.csv"; all else the same.)
# (AMPds2 Vancouver used CSV_GLOB ".../DATASET-root_AMP_Vancouver-Electricity*.csv",
#  TIMESTAMP_COL "unix_ts", DROP_COLUMN_PATTERNS [r"^(Pt|Qt|St)$"], no resampling,
#  CUMULATIVE_TO_DELTA False, BATCH_SIZE 4 x ACCUM_STEPS 8, strides 256/256.)
CSV_GLOB = "/home/david/Documents/source.csv.files/DATASET-root_combed_iiitd*Current?.csv"  # <<<<
CSV_PATHS = sorted(glob.glob(CSV_GLOB))
TIMESTAMP_COL = "utctimestamp"     #<<<< Matched case-insensitively (unix_ts vs UNIX_TS). None if no time column
# TimesFM 3 takes at most 32 variates. If KEEP_COLUMN_PATTERNS is non-empty, only
# numeric columns matching one of its regexes are kept; then any column matching
# DROP_COLUMN_PATTERNS is removed.
# (OPSD household 1-min used KEEP_COLUMN_PATTERNS = [r"_grid_import$", r"_grid_export$",
#  r"_pv(_|$)"], DROP_COLUMN_PATTERNS = [r"^DE_KN_public"], 2016-03-01..2017-03-01,
#  CUMULATIVE_TO_DELTA = True.)
KEEP_COLUMN_PATTERNS = []
DROP_COLUMN_PATTERNS = []
# Keep only rows in [DATE_START, DATE_END) (UTC; None = no limit).
DATE_START = None
DATE_END = None
# Put every file on a regular grid of this many seconds (last reading in each bin,
# gaps interpolated); None = use rows as they are. COMBED is 30 s (Floor_Total_Energy2
# is read every 3 s; the Power and Current files are all 30 s, so this only guards
# against gaps).
RESAMPLE_SECONDS = 30
# True converts cumulative meter readings to per-step deltas (see cumulative_to_delta).
# COMBED Energy is a running total (True); Power and Current are instantaneous readings.
CUMULATIVE_TO_DELTA = False

CONTEXT_LEN = 2048       # Must be a multiple of 32
HORIZON = 512            # Must be a multiple of 64
BATCH_SIZE = 32          # 1 variate per window, so 32 series per batch (OPSD: 4 x 31 = 124 used ~24 GiB)
ACCUM_STEPS = 1          # Gradient accumulation: effective batch = BATCH_SIZE * ACCUM_STEPS = 32
EPOCHS = 1               # OPSD 15-min peaked on validation after epoch 1
# 15 files x ~86k steps: stride 16 gives ~4.4k training windows per file (~62k total).
TRAIN_STRIDE = 16        # Step between training windows
VAL_STRIDE = 64          # Step between validation windows
LR = 1e-5                # Lower LR for full fine-tuning stability
WEIGHT_DECAY = 1e-2
GRAD_CLIP = 1.0
# The loss is computed after dividing each variate by its context-window std, so
# volts, amps, power factor and watts all count about equally. A flat context
# (e.g. a sub-meter that is off) would make that std ~0, so it is floored at
# SCALE_FLOOR_FRAC x the variate's std over its whole file.
SCALE_FLOOR_FRAC = 0.1
OUTPUT_DIR = "/home/david/timesfm/root_combed_iiitd/Current"
SAVE_DIR = os.path.join(OUTPUT_DIR, "timesfm3_combed_current_full")

QUANTILES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
LOG_EVERY = 100          # Print training progress every N steps

# TimesFM3Torch.decode is wrapped in @torch.no_grad(); __wrapped__ is the plain function.
decode_with_grad = TimesFM3Torch.decode.__wrapped__

# ==========================================
# 2. CSV Loader & Sliding-Window Dataset
# ==========================================
def cumulative_to_delta(df: pd.DataFrame) -> pd.DataFrame:
    """Turn cumulative meter readings into per-step deltas (also used by backtest.py)."""
    # Leading zeros = meter not installed yet; mask them so the first real
    # reading isn't a giant jump, then fill the masked span with 0 usage.
    df = df.astype(np.float64)
    df = df.mask(df.cumsum() == 0)
    df = df.interpolate(method="linear", limit_area="inside")
    df = df.diff().clip(lower=0)
    # A meter catching up after a gap shows up as one huge step (up to ~400 kWh
    # in a minute); treat values >10x the column's 99.99th percentile as missing.
    df = df.mask(df > 10 * df.quantile(0.9999))
    return df.interpolate(method="linear", limit_area="inside").fillna(0.0)

def to_datetime_utc(ts: pd.Series) -> pd.Series:
    """Parse a timestamp column; numbers are Unix seconds, or milliseconds (COMBED) if > 1e11."""
    if pd.api.types.is_numeric_dtype(ts):
        unit = "ms" if ts.abs().max() > 1e11 else "s"
        return pd.to_datetime(ts, unit=unit, utc=True)
    return pd.to_datetime(ts, utc=True)

def filter_date_range(df: pd.DataFrame, timestamp_col: str, start, end) -> pd.DataFrame:
    """Keep rows with start <= timestamp < end (also used by backtest.py)."""
    if start is None and end is None:
        return df
    ts = to_datetime_utc(df[timestamp_col])
    keep = pd.Series(True, index=df.index)
    if start is not None:
        keep &= ts >= pd.Timestamp(start, tz="UTC")
    if end is not None:
        keep &= ts < pd.Timestamp(end, tz="UTC")
    return df[keep]

def load_multivariate_csv(csv_path: str, timestamp_col: str | None = None) -> tuple[np.ndarray, list[str]]:
    """
    Loads a chronological CSV, handles missing values, and returns
    a float32 array of shape (num_variates, total_timesteps) and the column names.
    """
    df = pd.read_csv(csv_path)

    # Match the timestamp column case-insensitively (unix_ts vs UNIX_TS)
    ts_col = next((c for c in df.columns if timestamp_col and c.lower() == timestamp_col.lower()), None)
    if ts_col:
        df = df.sort_values(by=ts_col)
        df = filter_date_range(df, ts_col, DATE_START, DATE_END)
        if RESAMPLE_SECONDS:
            df = df.set_index(to_datetime_utc(df[ts_col])).drop(columns=[ts_col])
            df = df.select_dtypes(include=[np.number]).resample(f"{RESAMPLE_SECONDS}s").last()
            df = df.reset_index(drop=True)
        else:
            df = df.drop(columns=[ts_col])

    # Keep only numeric columns and fill any missing values cleanly
    df = df.select_dtypes(include=[np.number])
    dropped = [c for c in df.columns
               if (KEEP_COLUMN_PATTERNS and not any(re.search(p, c) for p in KEEP_COLUMN_PATTERNS))
               or any(re.search(p, c) for p in DROP_COLUMN_PATTERNS)]
    if dropped:
        df = df.drop(columns=dropped)
        print(f"Dropped {len(dropped)} columns (KEEP/DROP_COLUMN_PATTERNS).")
    if CUMULATIVE_TO_DELTA:
        df = cumulative_to_delta(df)
        print("Converted cumulative meter readings to per-step deltas.")
    df = df.interpolate(method="linear", limit_direction="both").ffill().bfill()

    num_variates = df.shape[1]
    assert 1 <= num_variates <= 32, (
        f"TimesFM 3.0 supports up to 32 variates per forward pass, found {num_variates}."
    )

    # Transpose from (time, variates) -> (variates, time)
    data = df.to_numpy(dtype=np.float32).T
    print(f"Loaded {os.path.basename(csv_path)}: {num_variates} variates, {data.shape[1]} timesteps.")
    return data, list(df.columns)

class PerFileBatchSampler(Sampler):
    """
    Batches for a ConcatDataset whose parts have different variate counts:
    every batch draws from a single part so the tensors can be stacked.
    """
    def __init__(self, sizes: list[int], batch_size: int, shuffle: bool):
        self.sizes = sizes
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.offsets = np.cumsum([0] + sizes[:-1]).tolist()

    def __iter__(self):
        batches = []
        for offset, size in zip(self.offsets, self.sizes):
            idx = list(range(offset, offset + size))
            if self.shuffle:
                random.shuffle(idx)
            batches += [idx[i:i + self.batch_size] for i in range(0, size, self.batch_size)]
        if self.shuffle:
            random.shuffle(batches)
        return iter(batches)

    def __len__(self):
        return sum(math.ceil(s / self.batch_size) for s in self.sizes)

class MultivariateTimeSeriesDataset(Dataset):
    """
    Expects data of shape: (num_variates, total_timesteps)
    Returns context: (num_variates, CONTEXT_LEN)
            target:  (num_variates, HORIZON)
            floor:   (num_variates,) lower bound for the loss scale
    """
    def __init__(self, data: np.ndarray, context_len: int, horizon: int, stride: int = 1,
                 scale_floor: np.ndarray | None = None):
        self.data = torch.tensor(data, dtype=torch.float32)
        if scale_floor is None:
            scale_floor = SCALE_FLOOR_FRAC * data.std(axis=1)
        self.scale_floor = torch.tensor(np.maximum(scale_floor, 1e-6), dtype=torch.float32)
        self.context_len = context_len
        self.horizon = horizon
        self.window_size = context_len + horizon
        self.indices = list(range(0, self.data.shape[1] - self.window_size + 1, stride))

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        start = self.indices[idx]
        mid = start + self.context_len
        end = mid + self.horizon
        context = self.data[:, start:mid]
        target = self.data[:, mid:end]
        return context, target, self.scale_floor

# ==========================================
# 3. Pinball (Quantile) Loss Function
# ==========================================
class MultiQuantileLoss(nn.Module):
    def __init__(self, quantiles: list[float]):
        super().__init__()
        self.register_buffer(
            "quantiles", torch.tensor(quantiles, dtype=torch.float32).view(1, 1, 1, -1)
        )

    def forward(self, preds: torch.Tensor, target: torch.Tensor,
                context: torch.Tensor, floor: torch.Tensor) -> torch.Tensor:
        """
        preds:   (batch, variates, horizon, num_quantiles)
        target:  (batch, variates, horizon)
        context: (batch, variates, context_len), sets each variate's scale
        floor:   (batch, variates), minimum scale
        """
        scale = torch.maximum(context.float().std(dim=-1), floor).unsqueeze(-1)  # (B, V, 1)
        target = (target.float() / scale).unsqueeze(-1)
        errors = target - preds.float() / scale.unsqueeze(-1)
        loss = torch.maximum(self.quantiles * errors, (self.quantiles - 1.0) * errors)
        return loss.mean()

# ==========================================
# 4. Full Fine-Tuning Loop
# ==========================================
def evaluate(model, val_loader, criterion, device) -> float:
    """Mean scaled pinball loss over the validation windows."""
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for context, target, floor in val_loader:
            context = context.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)
            floor = floor.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                preds = model.decode(target=context, horizon=HORIZON)
            loss = criterion(preds, target, context, floor)
            total += loss.item() * context.size(0)
            count += context.size(0)
    return total / count

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True

    if not CSV_PATHS:
        raise FileNotFoundError(f"No CSV files match {CSV_GLOB}")
    print(f"Training on {len(CSV_PATHS)} files matching {CSV_GLOB}")

    # Chronological 85% / 15% train-validation split within each file
    train_parts, val_parts = [], []
    for path in CSV_PATHS:
        data, _ = load_multivariate_csv(path, TIMESTAMP_COL)
        split = int(data.shape[1] * 0.85)
        floor = SCALE_FLOOR_FRAC * data[:, :split].std(axis=1)   # from training part only
        train_parts.append(MultivariateTimeSeriesDataset(data[:, :split], CONTEXT_LEN, HORIZON,
                                                         stride=TRAIN_STRIDE, scale_floor=floor))
        val_parts.append(MultivariateTimeSeriesDataset(data[:, split:], CONTEXT_LEN, HORIZON,
                                                       stride=VAL_STRIDE, scale_floor=floor))
    train_ds, val_ds = ConcatDataset(train_parts), ConcatDataset(val_parts)
    print(f"{len(train_ds):,} training windows, {len(val_ds):,} validation windows.")

    train_loader = DataLoader(train_ds, num_workers=4, pin_memory=True,
                              batch_sampler=PerFileBatchSampler([len(d) for d in train_parts], BATCH_SIZE, shuffle=True))
    val_loader = DataLoader(val_ds, num_workers=4, pin_memory=True,
                            batch_sampler=PerFileBatchSampler([len(d) for d in val_parts], BATCH_SIZE, shuffle=False))

    # Load full model and unfreeze all parameters
    model = TimesFM3Torch.from_pretrained(MODEL_ID).to(device)
    for param in model.parameters():
        param.requires_grad = True

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Full fine-tuning active: {trainable_params:,} trainable parameters.")

    criterion = MultiQuantileLoss(QUANTILES).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, fused=True
    )

    # Scheduler counts optimizer steps, not micro-batches
    total_training_steps = math.ceil(len(train_loader) / ACCUM_STEPS) * EPOCHS
    warmup_steps = int(total_training_steps * 0.1)

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_training_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    best_val_loss = float("inf")
    os.makedirs(SAVE_DIR, exist_ok=True)

    # Baseline: the pretrained model on the same validation windows, before any update
    t0 = time.time()
    base_val_loss = evaluate(model, val_loader, criterion, device)
    print(f"Baseline (pretrained) Val Scaled Pinball Loss: {base_val_loss:.5f} "
          f"({(time.time() - t0) / 60:.1f} min)")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        step, t0 = 0, time.time()
        num_batches = len(train_loader)
        optimizer.zero_grad(set_to_none=True)

        for context, target, floor in train_loader:
            context = context.to(device, non_blocking=True)  # (B, V, CONTEXT_LEN)
            target = target.to(device, non_blocking=True)    # (B, V, HORIZON)
            floor = floor.to(device, non_blocking=True)      # (B, V)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                # decode() is decorated with @torch.no_grad(); call the undecorated
                # function so gradients flow back into the model during training.
                preds = decode_with_grad(model, target=context, horizon=HORIZON)
            loss = criterion(preds, target, context, floor)   # float32, outside autocast

            (loss / ACCUM_STEPS).backward()
            step += 1
            if step % ACCUM_STEPS == 0 or step == num_batches:
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            train_loss += loss.item() * context.size(0)
            if step % LOG_EVERY == 0:
                elapsed = time.time() - t0
                eta_min = elapsed / step * (len(train_loader) - step) / 60
                print(f"  epoch {epoch} step {step}/{len(train_loader)} | loss {loss.item():.5f} "
                      f"| {step / elapsed:.2f} it/s | epoch ETA {eta_min:.0f} min")

        train_loss /= len(train_ds)

        val_loss = evaluate(model, val_loader, criterion, device)
        print(f"Epoch {epoch:02d}/{EPOCHS:02d} | Train Scaled Pinball Loss: {train_loss:.5f} | Val Scaled Pinball Loss: {val_loss:.5f} "
              f"| vs baseline {100 * (val_loss - base_val_loss) / base_val_loss:+.1f}%")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save_pretrained(SAVE_DIR)
            print(f"  -> Saved new best full checkpoint to {SAVE_DIR}")

if __name__ == "__main__":
    train()

