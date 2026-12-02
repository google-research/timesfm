# backtest.py
# Compare the fine-tuned TimesFM 3 checkpoint against the base model (and a
# naive last-value baseline) on held-out windows from the last 15% of the data,
# the same region MV_training.py used for validation (never trained on).
#
# Usage: python backtest.py [--dataset homec|opsd|household]   (default: homec)
import argparse
import gc
import re

import numpy as np
import pandas as pd
import torch
from timesfm3 import TimesFM3Forecaster

from MV_training import cumulative_to_delta, filter_date_range

SOURCE_DIR = "/home/david/Documents/source.csv.files"
BASE_MODEL = "google/timesfm-3.0-pytorch"
# Per-dataset settings; keep/drop patterns and the cumulative flag must match what
# MV_training.py used. If keep_patterns is non-empty, only matching columns are kept.
DATASETS = {
    "homec": {
        "csv": f"{SOURCE_DIR}/DATASET-root_homec_weather_HomeC.csv",
        "timestamp_col": "Time1",
        "keep_patterns": [],
        "drop_patterns": [],
        "date_range": (None, None),
        "cumulative_to_delta": False,
        "fine_tuned": "/home/david/Public/timesfm3_multivariate_full",
        "results_csv": "backtest_results.csv",
        "predictions_npz": "backtest_predictions.npz",
    },
    "opsd": {
        "csv": f"{SOURCE_DIR}/DATASET-root_opsd_timeseries_opsd_time_series_15min.csv",
        "timestamp_col": "utc_timestamp",
        "keep_patterns": [],
        "drop_patterns": [r"_load_forecast_", r"_capacity$", r"_profile$",
                          r"_wind_generation_actual$", r"^DE_LU_"],
        "date_range": (None, None),
        "cumulative_to_delta": False,
        "fine_tuned": "./timesfm3_opsd_full",
        "results_csv": "backtest_results_opsd.csv",
        "predictions_npz": "backtest_predictions_opsd.npz",
    },
    "household": {
        "csv": f"{SOURCE_DIR}/DATASET-root_opsd_household_1min_singleindex.csv",
        "timestamp_col": "utc_timestamp",
        "keep_patterns": [r"_grid_import$", r"_grid_export$", r"_pv(_|$)"],
        "drop_patterns": [r"^DE_KN_public"],
        "date_range": ("2016-03-01", "2017-03-01"),   # Period when most meters overlap
        "cumulative_to_delta": True,   # Cumulative kWh meters -> kWh per minute
        "fine_tuned": "./root_opsd_household/timesfm3_household_full",
        "results_csv": "root_opsd_household/backtest_results.csv",
        "predictions_npz": "root_opsd_household/backtest_predictions.npz",
    },
}
CONTEXT_LEN = 2048
HORIZON = 128
NUM_ORIGINS = 40
CHUNK = 8
QUANTILES = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
CONTEXT_TAIL = 384       # History steps saved before each window, for plotting


def load_data(cfg: dict) -> tuple[np.ndarray, list[str]]:
    """Same preprocessing as MV_training.py; returns (num_variates, total_steps)."""
    df = pd.read_csv(cfg["csv"], low_memory=False)
    ts = cfg["timestamp_col"]
    if ts in df.columns:
        df = df.sort_values(by=ts)
        df = filter_date_range(df, ts, *cfg["date_range"]).drop(columns=[ts])
    df = df.select_dtypes(include=[np.number])
    keep, drop = cfg["keep_patterns"], cfg["drop_patterns"]
    df = df.drop(columns=[c for c in df.columns
                          if (keep and not any(re.search(p, c) for p in keep))
                          or any(re.search(p, c) for p in drop)])
    if cfg["cumulative_to_delta"]:
        df = cumulative_to_delta(df)
    df = df.interpolate(method="linear", limit_direction="both").ffill().bfill()
    return df.to_numpy(dtype=np.float32).T, list(df.columns)


def pinball(q_pred: np.ndarray, actual: np.ndarray) -> np.ndarray:
    """Mean pinball loss per variate. q_pred: (W, V, H, Q), actual: (W, V, H)."""
    err = actual[..., None] - q_pred
    loss = np.maximum(QUANTILES * err, (QUANTILES - 1.0) * err)
    return loss.mean(axis=(0, 2, 3))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=sorted(DATASETS), default="homec")
    cfg = DATASETS[parser.parse_args().dataset]
    models = {"fine-tuned": cfg["fine_tuned"], "base": BASE_MODEL}

    data, columns = load_data(cfg)
    total = data.shape[1]
    split = int(total * 0.85)
    origins = np.linspace(split + CONTEXT_LEN, total - HORIZON, NUM_ORIGINS).astype(int)
    contexts = [data[:, o - CONTEXT_LEN:o] for o in origins]
    actual = np.stack([data[:, o:o + HORIZON] for o in origins])          # (W, V, H)
    print(f"{len(origins)} held-out windows from step {origins[0]} to {origins[-1]} "
          f"(validation region starts at {split}).")

    # Scale each variate by its mean absolute value over the held-out targets so
    # errors are comparable across variates with very different units.
    scale = np.abs(actual).mean(axis=(0, 2)) + 1e-8

    results = {}
    # Raw series and predictions, for plotting actual vs predicted (plot_predictions.py)
    saved = {
        "origins": origins,
        "columns": np.array(columns),
        "context_tail": np.stack([c[:, -CONTEXT_TAIL:] for c in contexts]),  # (W, V, tail)
        "actual": actual,
        "quantile_levels": QUANTILES,
    }
    naive = np.repeat(np.stack([c[:, -1:] for c in contexts]), HORIZON, axis=2)
    results["naive MAE"] = np.abs(naive - actual).mean(axis=(0, 2)) / scale

    for name, path in models.items():
        forecaster = TimesFM3Forecaster.from_pretrained(path)
        points, quants = [], []
        for i in range(0, len(contexts), CHUNK):
            for out in forecaster.predict_batch(
                contexts=contexts[i:i + CHUNK], horizon=HORIZON, return_quantiles=True
            ):
                points.append(out.forecast[:, :HORIZON])
                quants.append(out.quantiles[:, :HORIZON, -len(QUANTILES):])
        points, quants = np.stack(points), np.stack(quants)
        results[f"{name} MAE"] = np.abs(points - actual).mean(axis=(0, 2)) / scale
        results[f"{name} pinball"] = pinball(quants, actual) / scale
        saved[f"{name}_point"] = points
        saved[f"{name}_quantiles"] = quants
        print(f"Scored {name} model ({path}).")
        del forecaster
        gc.collect()
        torch.cuda.empty_cache()

    table = pd.DataFrame(results, index=columns)
    table.index.name = "variate"
    table.to_csv(cfg["results_csv"])
    np.savez_compressed(cfg["predictions_npz"], **saved)

    print("\nScaled error averaged over all variates (lower is better):")
    print(table.mean().round(4).to_string())
    wins = (table["fine-tuned MAE"] < table["base MAE"]).sum()
    print(f"\nFine-tuned beats base on MAE for {wins}/{len(table)} variates.")
    print("\nPer-variate scaled MAE:")
    print(table[["naive MAE", "base MAE", "fine-tuned MAE"]].round(3).to_string())
    print(f"\nSaved per-variate results to {cfg['results_csv']} "
          f"and predictions to {cfg['predictions_npz']}")


if __name__ == "__main__":
    main()
