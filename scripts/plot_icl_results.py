"""Plot ICL accuracy against the number of in-context examples from saved results.

This reads summary.json (and config.json) written by scripts/icl_experiment.py
and runs no inference. It draws two versions of the same data:

  accuracy_vs_examples_linear.png  uniform x-axis (k = 0 ... 500, evenly divided)
  accuracy_vs_examples_log.png     logarithmic x-axis (k = 5 ... 500). k = 0
                                   cannot sit on a log axis, so the zero-shot
                                   accuracy is drawn as a labelled horizontal
                                   reference line instead.

The y-axis starts just below the lowest accuracy (not at 0) so differences are
easy to read. When chance level falls below the axis it is shown as a note.

Usage (from the repo root):
    python scripts/plot_icl_results.py                                  # default results dir
    python scripts/plot_icl_results.py results/icl_qwen3.5-0.8b_test    # any results dir
"""

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIR = ROOT / "results" / "icl_qwen3.5-0.8b_test"
CHANCE = 100 / 77

# Chart tokens: light surface, two text inks, a recessive grid, one series hue.
SURFACE, INK, INK_2, GRID, SERIES = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#2a78d6"


def _style_axes(ax, ylabel):
    ax.set_facecolor(SURFACE)
    ax.set_ylabel(ylabel, color=INK_2)
    ax.grid(axis="both", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9)


def _draw_series(ax, ks, acc):
    ax.plot(ks, acc, color=SERIES, linewidth=2, solid_joinstyle="round", solid_capstyle="round", zorder=3)
    ax.scatter(ks, acc, s=64, color=SERIES, edgecolors=SURFACE, linewidths=2, zorder=4)


def _label_points(ax, ks, acc, indices, below=()):
    # Label a few points only; the results table has every value.
    # Indices in `below` get their label under the point, clear of crowded neighbours.
    for i in sorted(set(indices)):
        under = i in below
        ax.annotate(f"{acc[i]:.1f}%", (ks[i], acc[i]), textcoords="offset points", xytext=(0, -10 if under else 9),
                    ha="center", va="top" if under else "bottom", fontsize=9, color=INK)


def _y_limits(values):
    """Tight y-range: a few points below the lowest value and above the highest, on multiples of 5."""
    low = max(0, 5 * math.floor((min(values) - 3) / 5))
    high = min(100, 5 * math.ceil((max(values) + 4) / 5))
    return low, high


def _chance_marker(ax, x_right, ybottom):
    """Draw the chance level as a line if it is inside the y-range, otherwise as a corner note."""
    if CHANCE >= ybottom:
        ax.axhline(CHANCE, color=INK_2, linewidth=1, zorder=1)
        ax.text(x_right, CHANCE + 1.2, f"chance ({CHANCE:.1f}%)", color=INK_2, fontsize=9, ha="right", va="bottom")
    else:
        ax.text(0.99, 0.02, f"chance = {CHANCE:.1f}% (below axis)", transform=ax.transAxes,
                color=INK_2, fontsize=9, ha="right", va="bottom")


def make_plots(out_dir, results, split, model_id):
    """Write the linear- and log-axis plots into out_dir and return their paths."""
    out_dir = Path(out_dir)
    results = sorted(results, key=lambda r: r["k"])
    ks = [r["k"] for r in results]
    acc = [100 * r["accuracy"] for r in results]
    ylabel = f"{split.capitalize()} accuracy (%)"
    ybottom, ytop = _y_limits(acc)
    title = f"{model_id}: BANKING77 accuracy vs. in-context examples ({split})"
    best = max(range(len(acc)), key=acc.__getitem__)
    paths = []

    # ---- Uniform (linear) x-axis -------------------------------------------
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=200, facecolor=SURFACE)
    _style_axes(ax, ylabel)
    _chance_marker(ax, ks[-1], ybottom)
    _draw_series(ax, ks, acc)
    _label_points(ax, ks, acc, [0, best, len(acc) - 1], below={0})
    step = 100 if ks[-1] > 200 else 50
    ax.set_xticks(range(0, ks[-1] + 1, step))
    ax.set_xlim(-0.03 * ks[-1], ks[-1] * 1.04)
    ax.set_ylim(ybottom, ytop)
    ax.set_xlabel("In-context examples (k), uniform scale", color=INK_2)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    fig.tight_layout()
    paths.append(out_dir / "accuracy_vs_examples_linear.png")
    fig.savefig(paths[-1], facecolor=SURFACE)
    plt.close(fig)

    # ---- Logarithmic x-axis (k > 0), zero-shot as a reference line ---------
    pos = [i for i, k in enumerate(ks) if k > 0]
    kp, ap = [ks[i] for i in pos], [acc[i] for i in pos]
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=200, facecolor=SURFACE)
    _style_axes(ax, ylabel)
    ax.set_xscale("log")
    xmin, xmax = kp[0] / 1.35, kp[-1] * 1.35
    _chance_marker(ax, kp[-1], ybottom)
    if 0 in ks:
        zero = acc[ks.index(0)]
        ax.axhline(zero, color=INK_2, linewidth=1, linestyle=(0, (4, 3)), zorder=2)
        ax.text(kp[-1], zero + 0.4, f"zero-shot, k = 0 ({zero:.1f}%)", color=INK_2, fontsize=9,
                ha="right", va="bottom")
    _draw_series(ax, kp, ap)
    best_p = max(range(len(ap)), key=ap.__getitem__)
    _label_points(ax, kp, ap, [0, best_p, len(ap) - 1])
    ax.xaxis.set_major_locator(FixedLocator(kp))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([str(k) for k in kp])
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ybottom, ytop)
    ax.set_xlabel("In-context examples (k), log scale", color=INK_2)
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    fig.tight_layout()
    paths.append(out_dir / "accuracy_vs_examples_log.png")
    fig.savefig(paths[-1], facecolor=SURFACE)
    plt.close(fig)
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results_dir", nargs="?", default=str(DEFAULT_DIR))
    args = parser.parse_args()

    out_dir = Path(args.results_dir)
    results = json.loads((out_dir / "summary.json").read_text())
    config_path = out_dir / "config.json"
    config = json.loads(config_path.read_text()) if config_path.exists() else {}
    for path in make_plots(out_dir, results, config.get("split", "test"), config.get("model", "Qwen/Qwen3.5-0.8B")):
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
