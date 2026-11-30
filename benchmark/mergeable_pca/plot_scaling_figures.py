"""Scaling figures for the paper: block-scaling and multi-bridge panels from the committed artifacts.

All values are read from the committed benchmark artifacts
``benchmark/mergeable_pca/results/{block_scaling,multi_bridge_scaling}.json``;
nothing is a hand-entered number. House style matches plot_figures.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402

ACM_COLUMN_IN = 3.3

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "mathtext.fontset": "dejavuserif",
        "font.size": 7.5,
        "axes.labelsize": 7.5,
        "legend.fontsize": 6.2,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "lines.linewidth": 1.0,
        "lines.markersize": 3.2,
        "axes.grid": True,
        "grid.alpha": 0.30,
        "grid.linewidth": 0.4,
        "legend.frameon": False,
        "figure.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    }
)

COL = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "red": "#D55E00",
    "grey": "#4D4D4D",
}


def figure_block_scaling(results_dir: Path, out_dir: Path) -> Path:
    """6.4: merge time against the number of blocks at fixed total N, plus the
    predicted B*d^3 slope for reference. Two measured points per block count
    (the JSON carries per-repeat times) are not shown; the median is."""
    d = json.load(open(results_dir / "block_scaling.json"))["results"]
    B = [r["n_block"] for r in d]
    med = [r["median_s"] for r in d]
    lo = [r["median_s"] - r["min_s"] for r in d]
    hi = [r["max_s"] - r["median_s"] for r in d]

    fig, ax = plt.subplots(figsize=(ACM_COLUMN_IN, 2.3))
    ax.errorbar(
        B,
        med,
        yerr=[lo, hi],
        marker="o",
        ms=3.2,
        lw=1.0,
        color=COL["blue"],
        capsize=2,
        label="measured merge time",
    )
    # cost-model reference line through the first measured point, slope 1 (linear in B).
    ref0 = med[0]
    ax.plot(
        B,
        [ref0 * b / B[0] for b in B],
        ls="--",
        lw=0.8,
        color=COL["grey"],
        label=r"$O(B\,d^{3})$",
    )
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(B)
    ax.set_xticklabels(B)
    ax.set_xlabel("blocks $B$ ($d=64$, $R=8$, fixed $N=8192$)")
    ax.set_ylabel("merge-tree time (s)")
    ax.legend(loc="upper left")
    fig.savefig(out_dir / "block_scaling.png")
    plt.close(fig)
    return out_dir / "block_scaling.png"


def figure_multi_bridge(results_dir: Path, out_dir: Path) -> Path:
    """6.5: per-bridge wire bytes (chunk vs summary, flat vs falling) and merge
    time against the bridge count B, two panels."""
    d = json.load(open(results_dir / "multi_bridge_scaling.json"))["results"]
    # B=1 is a real measurement for the wire panel (one bridge holds the whole field); its merge is
    # degenerate (a single summary is its own root), so the time panel starts at B=2.
    wire = d
    rows = [r for r in d if r["n_bridges"] > 1]
    B = [r["n_bridges"] for r in wire]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(ACM_COLUMN_IN, 3.9), sharex=True, gridspec_kw={"hspace": 0.10})
    ax1.plot(
        B,
        [r["per_bridge_legacy_wire_bytes"] / 1024 for r in wire],
        marker="o",
        ms=3.2,
        lw=1.0,
        color=COL["red"],
        label="full chunk per bridge",
    )
    ax1.plot(
        B,
        [r["per_bridge_summary_wire_bytes"] / 1024 for r in wire],
        marker="s",
        ms=3.0,
        lw=1.0,
        color=COL["blue"],
        label="summary per bridge",
    )
    ax1.set_xscale("log", base=2)
    ax1.set_yscale("log")
    ax1.set_ylabel("wire KiB / bridge")
    ax1.legend(loc="upper right")

    B = [r["n_bridges"] for r in rows]
    med = [r["merge_median_s"] for r in rows]
    lo = [r["merge_median_s"] - min(r.get("merge_min_s", r["merge_median_s"]), r["merge_median_s"]) for r in rows]
    hi = [max(r.get("merge_max_s", r["merge_median_s"]), r["merge_median_s"]) - r["merge_median_s"] for r in rows]
    ax2.errorbar(B, med, yerr=[lo, hi], marker="o", ms=3.2, lw=1.0, color=COL["blue"], capsize=2)
    ax2.set_xscale("log", base=2)
    ax2.set_yscale("log")
    ax2.set_xticks(B)
    ax2.set_xticklabels(B)
    ax2.set_xlabel("bridges $B$ ($d=64$, $R=8$, fixed $N=16384$)")
    ax2.set_ylabel("merge time (s)")

    fig.savefig(out_dir / "multi_bridge_scaling.png")
    plt.close(fig)
    return out_dir / "multi_bridge_scaling.png"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path("benchmark/mergeable_pca/results"))
    ap.add_argument("--out", type=Path, default=Path("benchmark/mergeable_pca/figures"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    made = [
        figure_block_scaling(args.results, args.out),
        figure_multi_bridge(args.results, args.out),
    ]
    for m in made:
        print("wrote", m)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
