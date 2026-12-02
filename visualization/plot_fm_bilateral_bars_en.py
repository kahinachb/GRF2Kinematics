"""Per-DOF bar charts (English): RMSE and CC, real vs synthetic, personalized vs both-subject model.

For each subject (Christine, Jovana): per-DOF RMSE (deg) and Pearson CC for
* the personalized model (trained on that subject only),
* the model trained on both subjects,
each evaluated on the real trial and on the 75 held-out synthetic test variants.
The window W of each model is the one with the lowest synthetic validation loss.

Usage: python visualization/plot_fm_bilateral_bars_en.py [--results results/fm_causal_bilateral]
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_REPO = _Path(__file__).resolve().parents[1]  # racine du repo (modules train_*, utils)
sys.path[:0] = [str(_REPO), str(_REPO / "visualization")]
from paths import FM_BILATERAL  # noqa: E402
from plot_fm_bilateral_per_dof import best_window, read_per_dof
from train_linear_christine_npz import JOINT_NAMES

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
# Hue = model, shade = domain (dark = real, light = synthetic).
COLORS = {("pers", "real"): "#257de0", ("pers", "synth"): "#a9cdf5",
          ("both", "real"): "#e0601f", ("both", "synth"): "#f9c3a5"}
TRIAL = {"Christine": "Trial110", "Jovana": "Trial111"}
GROUPS = [("Right leg", 0, 6), ("Left leg", 6, 12), ("Upper body", 12, 29)]


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2); ax.spines[s].set_linewidth(.7)
    ax.tick_params(colors=INK2, labelsize=8, length=2)
    ax.yaxis.grid(True, color=GRID, lw=.7); ax.set_axisbelow(True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=FM_BILATERAL)
    args = p.parse_args()
    out = args.results / "figures"; out.mkdir(parents=True, exist_ok=True)
    w_both = best_window(args.results, "both")

    fig, axes = plt.subplots(4, 1, figsize=(18, 14), sharex=True,
                             gridspec_kw=dict(hspace=.32, height_ratios=[1.15, 1, 1.15, 1]))
    x = np.arange(29); bw = .2
    series = [("pers", "real"), ("pers", "synth"), ("both", "real"), ("both", "synth")]
    for k, subject in enumerate(("Christine", "Jovana")):
        exp = subject.lower(); w_pers = best_window(args.results, exp)
        labels = {("pers", "real"): f"Personalized model (W={w_pers}), real",
                  ("pers", "synth"): f"Personalized model (W={w_pers}), synthetic test",
                  ("both", "real"): f"Both-subject model (W={w_both}), real",
                  ("both", "synth"): f"Both-subject model (W={w_both}), synthetic test"}
        vals = {}
        for model, dom in series:
            e, w = (exp, w_pers) if model == "pers" else ("both", w_both)
            key = "real_full" if dom == "real" else "synth_test"
            vals[(model, dom)] = read_per_dof(args.results / e / f"window_{w}" / f"metrics_per_dof_{subject}_{key}.csv")
        for m, (metric, unit) in enumerate((("RMSE", " (°)"), ("CC", ""))):
            ax = axes[2 * k + m]
            for i, s in enumerate(series):
                v = vals[s][m]
                ax.bar(x + (i - 1.5) * bw, v, bw * .9, color=COLORS[s], label=labels[s], zorder=2)
            for _, a, b in GROUPS[1:]:
                ax.axvline(a - .5, color=INK2, lw=.8, ls=(0, (2, 3)))
            ax.set_xlim(-.6, 28.6); style(ax)
            if metric == "CC":
                ax.set_ylim(min(0, min(np.nanmin(v[1]) for v in vals.values()) - .05), 1.02)
                ax.axhline(0, color=INK2, lw=.7)
            ax.set_ylabel(metric + unit, fontsize=10, color=INK)
            # Leg means as a compact summary on the right of the title
            legs = "   ".join(f"{labels[s].split(',')[0].split(' (')[0].replace(' model', '')} {s[1]}: "
                               f"{np.nanmean(vals[s][m][:12]) if metric == 'RMSE' else np.nanmedian(vals[s][m][:12]):.2f}"
                               f"{'°' if metric == 'RMSE' else ''}" for s in series)
            stat = "mean RMSE" if metric == "RMSE" else "median CC"
            ax.set_title(f"{subject} ({TRIAL[subject]}) — {metric} per DOF", loc="left", fontsize=12,
                         color=INK, fontweight="bold" if m == 0 else "normal")
            ax.text(1, 1.02, f"legs, {stat} — {legs}", transform=ax.transAxes, ha="right", va="bottom",
                    fontsize=7.8, color=INK2)
            if m == 0:
                top = max(np.nanmax(v[0]) for v in vals.values()) * 1.15
                ax.set_ylim(0, top)
                for name, a, b in GROUPS:
                    ax.text((a + b - 1) / 2, top * .97, name, ha="center", va="top", fontsize=9, color=INK2)
        if k == 0:
            handles, _ = axes[0].get_legend_handles_labels()
    generic = ["Personalized model, real", "Personalized model, synthetic test",
               "Both-subject model, real", "Both-subject model, synthetic test"]
    fig.legend(handles, generic, loc="upper left", ncol=4, frameon=False, fontsize=10,
               bbox_to_anchor=(.035, .945))
    axes[-1].set_xticks(x, JOINT_NAMES, rotation=50, ha="right", fontsize=8.5, color=INK)
    fig.suptitle("Causal flow matching (GRFM → joint angles): per-DOF error and correlation, real vs synthetic",
                 x=.035, ha="left", fontsize=15, color=INK, y=.985)
    fig.text(.035, .958, "Personalized = trained on the subject's synthetic data only; both-subject = trained on "
             "Christine + Jovana. Window W chosen on synthetic validation loss. Real = full measured trial; "
             "synthetic test = 75 held-out variants.", fontsize=9.5, color=INK2)
    fig.subplots_adjust(left=.035, right=.995, top=.905, bottom=.09)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"bars_per_dof_real_vs_synth_en.{ext}", dpi=170)
    print(out / "bars_per_dof_real_vs_synth_en.png")


if __name__ == "__main__":
    main()
