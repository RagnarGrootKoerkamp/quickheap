#!/usr/bin/env python3
"""Usage: ./plot_small file_name col_x col_y col_competitors

Reads data/experiments/file_name.csv (next to this script) and plots col_y over
col_x with one line per value of col_competitors.
Writes data/experiments/plots/file_name_col_y.{pdf,png}
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data" / "experiments"
OUT_DIR = DATA_DIR / "plots"

FIG_W = 6.3      # inches, ~ A4 text width
FIG_H = 3.4

plt.rcParams.update({
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
})


def main():
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    name, col_x, col_y, col_comp = sys.argv[1:]
    name = name.removesuffix(".csv")

    df = pd.read_csv(DATA_DIR / f"{name}.csv", skipinitialspace=True)
    missing = [c for c in (col_x, col_y, col_comp) if c not in df.columns]
    if missing:
        sys.exit(f"Columns not in data: {missing} (available: {list(df.columns)})")

    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    for value, g in df.groupby(col_comp):
        g = g.sort_values(col_x)
        ax.plot(g[col_x], g[col_y], label=f"{col_comp} = {value}")

    # log2 axis (as in gen.py) if all x are powers of two, else linear
    xs = sorted(df[col_x].unique())
    if all(x > 0 and x == int(x) and int(x) & (int(x) - 1) == 0 for x in xs):
        ax.set_xscale("log", base=2)
        ax.set_xlim(xs[0] / 1.1, xs[-1] * 1.1)
    elif len(xs) <= 12:
        ax.set_xticks(xs)

    ax.set_ylim(0, df[col_y].max() * 1.05)
    ax.set_xlabel(col_x)
    ax.set_ylabel(col_y)
    ax.grid(alpha=0.3)

    handles, _ = ax.get_legend_handles_labels()
    fig.legend(handles=handles, loc="lower center", ncol=min(len(handles), 4),
               frameon=False)
    nrows_leg = -(-len(handles) // 4)
    fig.tight_layout(rect=(0, (0.24 + 0.16 * nrows_leg) / FIG_H, 1, 1))

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT_DIR / f"{name}_{col_y}.{ext}", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
