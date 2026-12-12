"""Publication figures generated only from the verified analysis files."""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from spectral_analysis import constants

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tools"))
from figure_style import COLORS, INK, MUTED, apply_style, panel_label, save_figure

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "figs"
MARKERS = ["o", "s", "^"]
LINESTYLES = ["-", "-.", ":"]
apply_style(font_size=8.5)


def save(fig, name):
  # Preserve the designed journal width rather than rescaling a tight crop.
  save_figure(fig, FIGS / name, tight=False)
  plt.close(fig)


def splitting(*, plot_only=False):
  # The supplement includes this figure at 0.88 of a journal column.
  fig, ax = plt.subplots(figsize=(2.97, 3.1), layout="constrained")
  fig.get_layout_engine().set(rect=(0, 0, 1, .88))
  yroots = np.roots([1, -504, 27504])
  angles = 2 * np.pi * np.arange(3) / 3
  exact = np.concatenate([r ** (1/3) * np.exp(1j * angles) for r in yroots])
  truncated = 504 ** (1/3) * np.exp(1j * angles)
  ax.scatter(exact.real, exact.imag, c=COLORS[0], s=27, marker="o",
             edgecolors="white", linewidths=.6, label="Exact: two triplets", zorder=3)
  ax.scatter(truncated.real, truncated.imag, c=COLORS[1], s=30, marker="x",
             linewidths=1.15, label=r"Linear-in-$z$ truncation", zorder=4)
  ax.scatter([0], [0], c=INK, s=23, marker="D", edgecolors="white", linewidths=.5)
  ax.annotate("Zero multiplicity\nexact: 2; truncation: 5", (0, 0), xytext=(.8, -2.4),
              fontsize=7.5, va="top",
              arrowprops={"arrowstyle": "-", "color": MUTED, "lw": .6})
  ax.axhline(0, color="#dddddd", lw=.55, zorder=0)
  ax.axvline(0, color="#dddddd", lw=.55, zorder=0)
  ax.set(xlabel=r"Re $[\mu/z^{1/3}]$", ylabel=r"Im $[\mu/z^{1/3}]$",
         ylim=(-8, 9.3), xlim=(-5.5, 10.5), xticks=[-5, 0, 5, 10], yticks=[-5, 0, 5])
  ax.text(.97, .96, r"$n=7,\ d=2$", transform=ax.transAxes,
          ha="right", va="top", fontsize=8)
  # A separate legend strip leaves both negative-real triplets unobscured.
  fig.legend(*ax.get_legend_handles_labels(), loc="upper center",
             bbox_to_anchor=(.56, 1), handletextpad=.5)
  ax.set_aspect("equal", adjustable="box")
  save(fig, "splitting")
  if not plot_only:
    rows = [("exact", a.real, a.imag) for a in exact]
    rows += [("truncation", a.real, a.imag) for a in truncated]
    with (ROOT / "data" / "splitting_table.csv").open("w") as f:
      writer = csv.writer(f, lineterminator="\n")
      writer.writerow(["spectrum", "real_scaled_mu", "imag_scaled_mu"])
      writer.writerows(rows)
      writer.writerow(["exact_zero_multiplicity_2", 0, 0])
      writer.writerow(["truncated_zero_multiplicity_5", 0, 0])


def scaling(*, plot_only=False):
  perron = json.loads((ROOT / "data" / "verified_perron.json").read_text())
  precision = json.loads((ROOT / "data" / "verified_precision.json").read_text())
  fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.55), layout="constrained")
  fig.get_layout_engine().set(w_pad=.035, h_pad=.04, wspace=.035)
  table = []
  for idx, d in enumerate([2, 3, 4]):
    c = constants(d)
    rows = [r for r in perron["points"] if r["d"] == d]
    n = np.array([r["n"] for r in rows])
    mu = np.array([r["value"] for r in rows])
    root_ratio = mu / (c["C"] * n ** c["alpha"])
    scaled_correction = n * (root_ratio - 1)
    # Keep every point at its original position, including the dense large-n end.
    style = dict(color=COLORS[idx], marker=MARKERS[idx], markersize=3.8,
                 linestyle=LINESTYLES[idx], markeredgecolor="white",
                 markeredgewidth=.45, label=rf"$d={d}$", zorder=3)
    axes[0].plot(1/n, root_ratio, **style)
    axes[1].plot(1/n, scaled_correction, **style)
    correction_limit = c["first_correction"] / c["C"]
    axes[1].plot([0, .064], [correction_limit]*2, color=COLORS[idx], lw=.8,
                 ls=(0, (5, 3)), zorder=1)
    axes[1].annotate(rf"$d={d}$", (1/n[0], scaled_correction[0]),
                     xytext=(-4, 10 if d == 4 else -13), textcoords="offset points",
                     ha="right", fontsize=8)
    pr = [r for r in precision["points"] if r["d"] == d]
    pn = np.array([r["n"] for r in pr])
    gap = np.array([r["gap"] for r in pr])
    axes[2].plot(1/pn, gap / (c["internal_gap"] * pn ** c["beta"]), **style)
    for r, rr, cor in zip(rows, root_ratio, scaled_correction):
      table.append([d, r["n"], r["value"], r["lower"], r["upper"], rr, cor,
                    correction_limit, r["gap_one"], r["gap_two"]])
  axes[0].axhline(1, color=MUTED, ls=(0, (5, 3)), lw=.8, zorder=1)
  axes[2].axhline(1, color=MUTED, ls=(0, (5, 3)), lw=.8, zorder=1)
  axes[0].set(ylabel=r"$\kappa_{n,d}/(C_d n^{\alpha_d})$")
  axes[1].set(ylabel=r"$n[\kappa_{n,d}/(C_d n^{\alpha_d})-1]$")
  axes[2].set(ylabel=r"$\delta_{n,d}/(2a_d\Omega_d n^{\beta_d})$")
  for ax, letter, title in zip(axes, "abc", ["Leading edge", "First correction", "Internal spacing"]):
    ax.set(xlabel=r"$1/n$", xlim=(-.001, .066), xticks=[0, .02, .04, .06])
    panel_label(ax, letter, x=0, y=1.025)
    ax.text(.16, 1.025, title, transform=ax.transAxes, va="bottom", fontsize=8.5)
  axes[0].legend(loc="lower left", handlelength=1.8)
  # Panel (c) curves converge; the legend avoids detached endpoint labels.
  axes[2].legend(loc="upper left", handlelength=1.8)
  save(fig, "scaling")
  if not plot_only:
    with (ROOT / "data" / "scaling_table.csv").open("w") as f:
      writer = csv.writer(f, lineterminator="\n")
      writer.writerow(["d", "n", "perron", "lower", "upper", "leading_ratio",
                       "scaled_correction", "predicted_correction", "gap_one", "gap_two"])
      writer.writerows(table)


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--plot-only", action="store_true", help="Regenerate figures without writing CSV tables.")
  args = parser.parse_args()
  splitting(plot_only=args.plot_only)
  scaling(plot_only=args.plot_only)
