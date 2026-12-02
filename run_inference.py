# run_inference.py
# Multivariate forecast with TimesFM 3.0 on the GPU.
# Uses the pretrained base model by default. Set USE_FINETUNED = True to use the
# checkpoint from MV_training.py instead (backtest.py found it no more accurate
# than the base model on this dataset: scaled MAE 0.385 vs 0.387).
import os

import numpy as np
import pandas as pd
import torch
from timesfm3 import TimesFM3Forecaster

# Same data and preprocessing as MV_training.py
CSV_PATH = "/home/david/Documents/source.csv.files/DATASET-root_homec_weather_HomeC.csv"
TIMESTAMP_COL = "Time1"          # Set to None if CSV has no date/time column
USE_FINETUNED = False
FINETUNED_DIR = "/home/david/Public/timesfm3_multivariate_full"
BASE_MODEL = "google/timesfm-3.0-pytorch"
CONTEXT_LEN = 2048
HORIZON = 128
OUTPUT_CSV = "run_inference_forecast.csv"


def load_context(csv_path: str, timestamp_col: str | None) -> tuple[np.ndarray, list[str]]:
    """Return the most recent CONTEXT_LEN steps as (num_variates, CONTEXT_LEN)."""
    df = pd.read_csv(csv_path, low_memory=False)
    if timestamp_col and timestamp_col in df.columns:
        df = df.sort_values(by=timestamp_col).drop(columns=[timestamp_col])
    df = df.select_dtypes(include=[np.number])
    df = df.interpolate(method="linear", limit_direction="both").ffill().bfill()
    if not 1 <= df.shape[1] <= 32:
        raise ValueError(f"TimesFM 3.0 supports 1-32 variates, found {df.shape[1]}.")
    return df.tail(CONTEXT_LEN).to_numpy(dtype=np.float32).T, list(df.columns)


def main():
    torch.set_float32_matmul_precision("high")

    checkpoint = BASE_MODEL
    if USE_FINETUNED:
        if os.path.isfile(os.path.join(FINETUNED_DIR, "config.json")):
            checkpoint = FINETUNED_DIR
        else:
            print(f"No fine-tuned checkpoint in {FINETUNED_DIR}; using base model {BASE_MODEL}.")

    forecaster = TimesFM3Forecaster.from_pretrained(checkpoint)  # picks CUDA automatically
    print(f"Model loaded from {checkpoint} on {forecaster.device}.")

    context, columns = load_context(CSV_PATH, TIMESTAMP_COL)
    print(f"Context: {context.shape[0]} variates x {context.shape[1]} steps.")

    # Forecast HORIZON steps ahead across all variates simultaneously
    out = forecaster.predict(context=context, horizon=HORIZON, return_quantiles=True)
    point_forecast = out.forecast          # (num_variates, HORIZON)
    quantile_forecast = out.quantiles      # (num_variates, HORIZON, num_quantiles)
    print(f"Point forecast: {point_forecast.shape}, quantiles: {quantile_forecast.shape}")

    pd.DataFrame(point_forecast.T, columns=columns).to_csv(OUTPUT_CSV, index_label="step")
    print(f"Saved point forecast to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
