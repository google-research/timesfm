# MV_training.py loads the underlying TimesFM3Torch module from google/timesfm-3.0-pytorch, attaches LoRA adapters to preserve pre-trained temporal and variate representations, and optimizes using Multi-Quantile Pinball Loss across all 9 quantile heads.
# Because TimesFM3Torch predicts in 64-step output patches (output_patch_length=64), a 512-step forecast horizon equals 8 output patches.
# After training completes, merge the LoRA weights back into TimesFM3Torch and attach it to TimesFM3Forecaster to keep built-in RevIN normalization and stitching: merge_model.py
# Handling missing values (NaN). TimesFM 3.0's internal patching expects clean floating-point tensors during training. Forward-fill or interpolate missing timestamps in your (num_variates, total_timesteps) array before passing it to MultivariateTimeSeriesDataset.
import math
import os
import re
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from timesfm3 import TimesFM3Torch

# ==========================================
# 1. Configuration (Full Fine-Tuning on RTX 5090)
# ==========================================
MODEL_ID = "google/timesfm-3.0-pytorch"
CSV_PATH = "/home/david/Documents/source.csv.files/DATASET-root_opsd_household_1min_singleindex.csv"  # <<<<
TIMESTAMP_COL = "utc_timestamp"               #<<<< Set to None if CSV has no date/time column
# TimesFM 3 takes at most 32 variates. If KEEP_COLUMN_PATTERNS is non-empty, only
# numeric columns matching one of its regexes are kept; then any column matching
# DROP_COLUMN_PATTERNS is removed. Household 1-min data: keep each site's grid
# import/export and PV meters, dropping individual appliances and the two public
# buildings, whose meters only recorded for a few months (21 of 68 columns).
# (OPSD 15-min used DROP_COLUMN_PATTERNS = [r"_load_forecast_", r"_capacity$",
#  r"_profile$", r"_wind_generation_actual$", r"^DE_LU_"] with no keep list.)
KEEP_COLUMN_PATTERNS = [r"_grid_import$", r"_grid_export$", r"_pv(_|$)"]
DROP_COLUMN_PATTERNS = [r"^DE_KN_public"]
# Keep only rows in [DATE_START, DATE_END) (UTC; None = no limit). Most household
# meters only overlap from 2016-02-29 to 2017-03-06; outside that, most read zero.
DATE_START = "2016-03-01"
DATE_END = "2017-03-01"
# The household columns are cumulative kWh meter readings (0 before a meter was
# installed). True converts them to energy per step (consecutive differences),
# treating the leading zeros as "no data" so the install doesn't show up as a spike.
CUMULATIVE_TO_DELTA = True

CONTEXT_LEN = 2048       # Must be a multiple of 32
HORIZON = 512            # Must be a multiple of 64
BATCH_SIZE = 4           # Measured on RTX 5090 (31 variates): bs=4 peaks ~24 GiB, bs=8 runs out of memory
ACCUM_STEPS = 8          # Gradient accumulation: effective batch = BATCH_SIZE * ACCUM_STEPS = 32
EPOCHS = 1               # OPSD 15-min peaked on validation after epoch 1
TRAIN_STRIDE = 16        # Step between training windows; 1 = every window (~16x slower, near-duplicate samples)
LR = 1e-5                # Lower LR for full fine-tuning stability
WEIGHT_DECAY = 1e-2
GRAD_CLIP = 1.0
SAVE_DIR = "./root_opsd_household/timesfm3_household_full"  # Separate from the HomeC/OPSD checkpoints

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

def filter_date_range(df: pd.DataFrame, timestamp_col: str, start, end) -> pd.DataFrame:
    """Keep rows with start <= timestamp < end (also used by backtest.py)."""
    if start is None and end is None:
        return df
    ts = df[timestamp_col]
    # Numeric timestamps are Unix seconds (OPSD household's utc_timestamp)
    ts = pd.to_datetime(ts, unit="s", utc=True) if pd.api.types.is_numeric_dtype(ts) \
        else pd.to_datetime(ts, utc=True)
    keep = pd.Series(True, index=df.index)
    if start is not None:
        keep &= ts >= pd.Timestamp(start, tz="UTC")
    if end is not None:
        keep &= ts < pd.Timestamp(end, tz="UTC")
    return df[keep]

def load_multivariate_csv(csv_path: str, timestamp_col: str | None = None) -> np.ndarray:
    """
    Loads a chronological CSV, handles missing values, and returns
    a float32 array of shape: (num_variates, total_timesteps).
    """
    df = pd.read_csv(csv_path)

    if timestamp_col and timestamp_col in df.columns:
        df = df.sort_values(by=timestamp_col)
        df = filter_date_range(df, timestamp_col, DATE_START, DATE_END)
        df = df.drop(columns=[timestamp_col])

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
    print(f"Loaded CSV: {num_variates} variates, {data.shape[1]} timesteps.")
    return data

class MultivariateTimeSeriesDataset(Dataset):
    """
    Expects data of shape: (num_variates, total_timesteps)
    Returns context: (num_variates, CONTEXT_LEN)
            target:  (num_variates, HORIZON)
    """
    def __init__(self, data: np.ndarray, context_len: int, horizon: int, stride: int = 1):
        self.data = torch.tensor(data, dtype=torch.float32)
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
        return context, target

# ==========================================
# 3. Pinball (Quantile) Loss Function
# ==========================================
class MultiQuantileLoss(nn.Module):
    def __init__(self, quantiles: list[float]):
        super().__init__()
        self.register_buffer(
            "quantiles", torch.tensor(quantiles, dtype=torch.float32).view(1, 1, 1, -1)
        )

    def forward(self, preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        preds:  (batch, variates, horizon, num_quantiles)
        target: (batch, variates, horizon)
        """
        target = target.unsqueeze(-1)
        errors = target - preds
        loss = torch.maximum(self.quantiles * errors, (self.quantiles - 1.0) * errors)
        return loss.mean()

# ==========================================
# 4. Full Fine-Tuning Loop
# ==========================================
def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True

    data = load_multivariate_csv(CSV_PATH, TIMESTAMP_COL)
    total_steps = data.shape[1]

    # Chronological 85% / 15% train-validation split
    split = int(total_steps * 0.85)
    train_ds = MultivariateTimeSeriesDataset(data[:, :split], CONTEXT_LEN, HORIZON, stride=TRAIN_STRIDE)
    val_ds = MultivariateTimeSeriesDataset(data[:, split:], CONTEXT_LEN, HORIZON, stride=16)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, pin_memory=True)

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

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_loss = 0.0
        step, t0 = 0, time.time()
        num_batches = len(train_loader)
        optimizer.zero_grad(set_to_none=True)

        for context, target in train_loader:
            context = context.to(device, non_blocking=True)  # (B, V, CONTEXT_LEN)
            target = target.to(device, non_blocking=True)    # (B, V, HORIZON)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                # decode() is decorated with @torch.no_grad(); call the undecorated
                # function so gradients flow back into the model during training.
                preds = decode_with_grad(model, target=context, horizon=HORIZON)
                loss = criterion(preds, target)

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

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for context, target in val_loader:
                context = context.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    preds = model.decode(target=context, horizon=HORIZON)
                    loss = criterion(preds, target)
                val_loss += loss.item() * context.size(0)

        val_loss /= len(val_ds)
        print(f"Epoch {epoch:02d}/{EPOCHS:02d} | Train Pinball Loss: {train_loss:.5f} | Val Pinball Loss: {val_loss:.5f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save_pretrained(SAVE_DIR)
            print(f"  -> Saved new best full checkpoint to {SAVE_DIR}")

if __name__ == "__main__":
    train()

