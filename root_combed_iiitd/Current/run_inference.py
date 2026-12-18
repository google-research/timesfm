# run_inference.py
# Multivariate forecast with TimesFM 3.0 on the GPU, for every CSV that
# MV_training.py trains on (CSV_GLOB there).
# Uses the fine-tuned checkpoint from MV_training.py (USE_FINETUNED = True); set it
# to False to use the pretrained base model (also used if the checkpoint is absent).
import os
import re

import numpy as np
import pandas as pd
import torch
from timesfm3 import TimesFM3Forecaster

# Same files and preprocessing as MV_training.py
from MV_training import CSV_GLOB, CSV_PATHS, OUTPUT_DIR, SAVE_DIR, TIMESTAMP_COL, load_multivariate_csv

USE_FINETUNED = True     # COMBED Current: fine-tuned val loss 0.301 vs 0.352 pretrained
FINETUNED_DIR = SAVE_DIR  
BASE_MODEL = "google/timesfm-3.0-pytorch"
CONTEXT_LEN = 2048
HORIZON = 128
FORECAST_DIR = os.path.join(OUTPUT_DIR, "forecasts")


def output_csv_path(csv_path: str) -> str:
    """DATASET-root_combed_iiitd-AHU_Current0.csv -> forecasts/AHU_Current0_forecast.csv"""
    name = os.path.splitext(os.path.basename(csv_path))[0]
    name = re.sub(r"^DATASET-root_[^-]+-", "", name)
    return os.path.join(FORECAST_DIR, f"{name}_forecast.csv")


def main():
    torch.set_float32_matmul_precision("high")
    if not CSV_PATHS:
        raise FileNotFoundError(f"No CSV files match {CSV_GLOB}")

    checkpoint = BASE_MODEL
    if USE_FINETUNED:
        if os.path.isfile(os.path.join(FINETUNED_DIR, "config.json")):
            checkpoint = FINETUNED_DIR
        else:
            print(f"No fine-tuned checkpoint in {FINETUNED_DIR}; using base model {BASE_MODEL}.")

    forecaster = TimesFM3Forecaster.from_pretrained(checkpoint)  # picks CUDA automatically
    print(f"Model loaded from {checkpoint} on {forecaster.device}.")
    os.makedirs(FORECAST_DIR, exist_ok=True)

    for csv_path in CSV_PATHS:
        data, columns = load_multivariate_csv(csv_path, TIMESTAMP_COL)
        context = np.ascontiguousarray(data[:, -CONTEXT_LEN:])   # most recent CONTEXT_LEN steps

        # Forecast HORIZON steps ahead across all variates simultaneously
        out = forecaster.predict(context=context, horizon=HORIZON, return_quantiles=True)
        point_forecast = out.forecast          # (num_variates, HORIZON)
        quantile_forecast = out.quantiles      # (num_variates, HORIZON, num_quantiles)
        print(f"  point forecast {point_forecast.shape}, quantiles {quantile_forecast.shape}")

        output_csv = output_csv_path(csv_path)
        pd.DataFrame(point_forecast.T, columns=columns).to_csv(output_csv, index_label="step")
        print(f"  saved {output_csv}")


if __name__ == "__main__":
    main()
