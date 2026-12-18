# plot_backtest.py
# One PNG per variate from backtest_results.csv (written by backtest.py):
# left panel = scaled MAE for naive / base / fine-tuned, right panel = scaled
# pinball loss for base / fine-tuned. Lower is better in both.
import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

RESULTS_CSV = "backtest_results.csv"
OUT_DIR = Path("backtest_plots")

# Reference categorical palette (slots 1-2) plus a neutral for the naive baseline.
COLORS = {"naive": "#a3a29b", "base": "#2a78d6", "fine-tuned": "#eb6834"}
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"


def style_axis(ax, title):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", fontsize=10, color=INK_2, pad=8)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="x", colors=INK, length=0, labelsize=10)
    ax.tick_params(axis="y", colors=INK_2, length=0, labelsize=8)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def bar_panel(ax, labels, values, title):
    style_axis(ax, title)
    bars = ax.bar(labels, values, width=0.55, color=[COLORS[l] for l in labels],
                  edgecolor=SURFACE, linewidth=2)
    top = max(values) if max(values) > 0 else 1.0
    ax.set_ylim(0, top * 1.22)
    for bar, v in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + top * 0.03,
                f"{v:.3g}", ha="center", va="bottom", fontsize=9, color=INK)


def verdict(base, fine):
    if base <= 0:
        return "no measurable error"
    change = (fine - base) / base * 100
    if abs(change) < 1:
        return "fine-tuned ≈ base"
    return f"fine-tuned {abs(change):.0f}% {'better' if change < 0 else 'worse'} than base"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=RESULTS_CSV, help="results CSV from backtest.py")
    parser.add_argument("--out-dir", default=str(OUT_DIR), help="folder for the PNGs")
    args = parser.parse_args()
    out_dir = Path(args.out_dir)
    df = pd.read_csv(args.input, index_col="variate")
    out_dir.mkdir(parents=True, exist_ok=True)
    for variate, r in df.iterrows():
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3.6),
                                       gridspec_kw={"width_ratios": [3, 2]})
        fig.patch.set_facecolor(SURFACE)
        bar_panel(ax1, ["naive", "base", "fine-tuned"],
                  [r["naive MAE"], r["base MAE"], r["fine-tuned MAE"]],
                  "Scaled MAE (lower is better)")
        bar_panel(ax2, ["base", "fine-tuned"],
                  [r["base pinball"], r["fine-tuned pinball"]],
                  "Scaled pinball loss (lower is better)")
        fig.suptitle(f"{variate}: {verdict(r['base MAE'], r['fine-tuned MAE'])}",
                     x=0.02, ha="left", fontsize=13, color=INK, fontweight="bold")
        fig.text(0.02, 0.875, "40 held-out 128-step windows · errors scaled by the "
                 "variate's mean absolute value", fontsize=8.5, color=INK_2)
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        name = re.sub(r"[^A-Za-z0-9_.-]", "_", str(variate))
        fig.savefig(out_dir / f"{name}.png", dpi=150, facecolor=SURFACE)
        plt.close(fig)
    print(f"Saved {len(df)} plots to {out_dir}")


if __name__ == "__main__":
    main()
