# plot_predictions.py
# One PNG per variate: actual data vs predicted values from backtest.py
# (reads backtest_predictions.npz). Each figure shows 4 of the held-out
# windows as small multiples: recent history, the actual values in the
# forecast window, the base and fine-tuned point forecasts, and the base
# model's 10-90% prediction interval.
import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

PREDICTIONS_NPZ = "backtest_predictions.npz"
OUT_DIR = Path("backtest_prediction_plots")
NUM_PANELS = 4
HISTORY_SHOWN = 256      # Steps of history drawn before each forecast window

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
HISTORY = "#a3a29b"
GRID = "#e4e3df"
BASE = "#2a78d6"
BASE_BAND = "#b7d3f6"
FINE = "#eb6834"


def style_axis(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=INK_2, length=0, labelsize=8)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=PREDICTIONS_NPZ, help="predictions .npz from backtest.py")
    parser.add_argument("--out-dir", default=str(OUT_DIR), help="folder for the PNGs")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    d = np.load(args.input)
    columns = [str(c) for c in d["columns"]]
    origins, tail, actual = d["origins"], d["context_tail"], d["actual"]
    levels = d["quantile_levels"]
    lo, hi = int(np.argmin(np.abs(levels - 0.1))), int(np.argmin(np.abs(levels - 0.9)))
    base_pt, fine_pt = d["base_point"], d["fine-tuned_point"]
    base_q = d["base_quantiles"]

    windows = np.linspace(0, len(origins) - 1, NUM_PANELS).astype(int)
    horizon = actual.shape[2]
    hist_x = np.arange(-HISTORY_SHOWN, 0)
    fut_x = np.arange(horizon)
    out_dir.mkdir(parents=True, exist_ok=True)

    for v, name in enumerate(columns):
        fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), sharex=True)
        fig.patch.set_facecolor(SURFACE)
        for ax, w in zip(axes.flat, windows):
            style_axis(ax)
            ax.fill_between(fut_x, base_q[w, v, :, lo], base_q[w, v, :, hi],
                            color=BASE_BAND, linewidth=0, alpha=0.7)
            ax.plot(hist_x, tail[w, v, -HISTORY_SHOWN:], color=HISTORY, linewidth=1.2)
            ax.plot(fut_x, actual[w, v], color=INK, linewidth=1.4)
            ax.plot(fut_x, base_pt[w, v], color=BASE, linewidth=2)
            ax.plot(fut_x, fine_pt[w, v], color=FINE, linewidth=2)
            ax.axvline(0, color=INK_2, linewidth=0.8, linestyle=(0, (3, 3)))
            b_mae = np.abs(base_pt[w, v] - actual[w, v]).mean()
            f_mae = np.abs(fine_pt[w, v] - actual[w, v]).mean()
            ax.set_title(f"Window from step {origins[w]:,}   ·   MAE base {b_mae:.3g}, "
                         f"fine-tuned {f_mae:.3g}", loc="left", fontsize=9, color=INK_2)
        for ax in axes[1]:
            ax.set_xlabel("Steps relative to forecast start", fontsize=8.5, color=INK_2)

        handles = [
            Line2D([], [], color=HISTORY, linewidth=1.2, label="History"),
            Line2D([], [], color=INK, linewidth=1.4, label="Actual"),
            Line2D([], [], color=BASE, linewidth=2, label="Base forecast"),
            Patch(color=BASE_BAND, alpha=0.7, label="Base 10–90% interval"),
            Line2D([], [], color=FINE, linewidth=2, label="Fine-tuned forecast"),
        ]
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.012, 0.925),
                   ncol=5, frameon=False, fontsize=9, labelcolor=INK)
        fig.suptitle(f"{name}: actual vs predicted, {NUM_PANELS} of {len(origins)} "
                     f"held-out windows", x=0.015, ha="left", fontsize=13,
                     color=INK, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        fname = re.sub(r"[^A-Za-z0-9_.-]", "_", name)
        fig.savefig(out_dir / f"{fname}.png", dpi=140, facecolor=SURFACE)
        plt.close(fig)
    print(f"Saved {len(columns)} plots to {out_dir}")


if __name__ == "__main__":
    main()
