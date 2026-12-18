from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import timesfm
import torch

CSV_PATH = "sales.csv"
DATE_COLUMN = "date"
VALUE_COLUMN = "value"
HORIZON = 14

def build_model():
    return timesfm.TimesFM3Forecaster.from_pretrained(
        "google/timesfm-3.0-pytorch",
        device="cuda" if torch.cuda.is_available() else "cpu",
    )


def main():
    torch.set_float32_matmul_precision("high")

    df = pd.read_csv(CSV_PATH)
    required = {DATE_COLUMN, VALUE_COLUMN}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"The CSV file is missing some required columns: {sorted(missing)}")

    df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN], errors="coerce")
    df[VALUE_COLUMN] = pd.to_numeric(df[VALUE_COLUMN], errors="coerce")
    df = df.dropna(subset=[DATE_COLUMN, VALUE_COLUMN])
    df = df.sort_values(DATE_COLUMN).reset_index(drop=True)
    if len(df) < 32:
        raise ValueError("Prepare at least 32 data points before making a prediction.")

    history_dates = df[DATE_COLUMN]
    history = df[VALUE_COLUMN].to_numpy(dtype=np.float32)

    print("Use daily increments for the future since this example uses daily data.")
    model = build_model()
    output = model.predict(history, horizon=HORIZON, make_positive=True)
    forecast = np.asarray(output.forecast, dtype=np.float64)[:HORIZON]

    forecast_dates = pd.date_range(
        history_dates.iloc[-1] + pd.Timedelta(days=1),
        periods=HORIZON,
        freq="D",
    )

    result = pd.DataFrame(
        {
            DATE_COLUMN: forecast_dates,
            "forecast": forecast,
        }
    )
    result.to_csv("forecast_result.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(history_dates, history, color="tab:blue", label="Past data")
    ax.plot(
        forecast_dates,
        forecast,
        color="tab:red",
        linestyle="--",
        marker="o",
        label="prediction",
    )
    ax.axvline(
        forecast_dates[0],
        color="black",
        linestyle=":",
        label="Start prediction",
    )
    ax.set_title("TimesFM 3.0 prediction")
    ax.set_xlabel("date")
    ax.set_ylabel(VALUE_COLUMN)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig("forecast_plot.png", dpi=150)
    plt.close(fig)

    print(f"The predicted values ​​have been saved: {Path('forecast_result.csv').resolve()}")
    print(f"graph saved: {Path('forecast_plot.png').resolve()}")

if __name__ == "__main__":
    main()

