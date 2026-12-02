"""Per-DoF trajectories of the causal FM LOSO model on the real trial of a held-out subject.

Two figures (lower body: 12 DoF; upper body: 17 DoF), reference vs prediction in degrees,
with the RMSE and CC of each DoF in its panel title. Uses the predictions saved at the end of
training (results/fm_causal_bilateral/loso_<subject>/window_<W>/predictions_<Subject>_real.npz),
so no inference is rerun.

Usage: python visualization/plot_loso_real_dof.py [--subject Jeremy] [--window 100]
       python visualization/plot_loso_real_dof.py --tag loso_mixed --label "50/50 mix" --all
       (no --subject: a held-out subject is drawn at random)
"""
import argparse
import random
from pathlib import Path
import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # racine du repo (paths)
from paths import FM_BILATERAL  # noqa: E402

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SUBJECTS = ["Christine", "Jovana", "Jeremy", "Maria", "Serge", "Subject1", "Vincent"]
INK, INK2, GRID, PRED = "#191919", "#666666", "#e6e6e6", "#257de0"
DT = 0.01


def stats(ref, pred):
    rmse = np.sqrt(((pred - ref) ** 2).mean(0))
    cc = np.array([np.corrcoef(ref[:, j], pred[:, j])[0, 1] if ref[:, j].std() > 1e-9 else np.nan
                   for j in range(ref.shape[1])])
    return rmse, cc


def figure(t, ref, pred, names, idx, ncols, title, path, model="FM"):
    rmse, cc = stats(ref[:, idx], pred[:, idx])
    nrows = int(np.ceil(len(idx) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 1.9 * nrows), sharex=True, squeeze=False)
    for k, ax in enumerate(axes.flat):
        if k >= len(idx):
            ax.set_visible(False)
            continue
        j = idx[k]
        ax.plot(t, ref[:, j], color=INK, lw=1.2, label="reference (measured)")
        ax.plot(t, pred[:, j], color=PRED, lw=1.0, label=f"prediction ({model})")
        ax.set_title(f"{names[j]}   RMSE {rmse[k]:.1f}°   CC {cc[k]:.2f}", fontsize=9, color=INK, loc="left")
        ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(INK2)
        ax.tick_params(colors=INK2, labelsize=8)
        if k % ncols == 0:
            ax.set_ylabel("deg", fontsize=8, color=INK2)
    for ax in axes[-1]:
        ax.set_xlabel("time (s)", fontsize=8, color=INK2)
    for k in range(len(idx), nrows * ncols):  # x labels on the last visible row of each column
        axes.flat[k - ncols].set_xlabel("time (s)", fontsize=8, color=INK2)
        axes.flat[k - ncols].xaxis.set_tick_params(labelbottom=True)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.suptitle(f"{title}\nmean RMSE {np.nanmean(rmse):.2f}°, mean CC {np.nanmean(cc):.2f}",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.025, 1, 0.97))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"{path}: mean RMSE {np.nanmean(rmse):.2f} deg, mean CC {np.nanmean(cc):.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subject", choices=SUBJECTS, default=None)
    ap.add_argument("--window", type=int, default=100)
    ap.add_argument("--results", type=Path, default=FM_BILATERAL)
    ap.add_argument("--tag", default="loso", help="run lu : <tag>_<sujet> (ex. loso_mixed)")
    ap.add_argument("--label", default=None, help="precision ajoutee au titre (ex. 'trained on the 50/50 mix')")
    ap.add_argument("--all", action="store_true", help="les 7 sujets")
    ap.add_argument("--model", default="Causal FM", help="nom du modele (titre ; legende : 'prediction (<model>)')")
    args = ap.parse_args()
    for s in (SUBJECTS if args.all else [args.subject or random.choice(SUBJECTS)]):
        plot_subject(args, s)


def plot_subject(args, s):
    d = args.results / f"{args.tag}_{s.lower()}" / f"window_{args.window}"
    with np.load(d / f"predictions_{s}_real.npz") as z:
        ref, pred = np.degrees(z["q_ref"]), np.degrees(z["q_pred"])
        t, names = z["frames"] * DT, [str(n) for n in z["joint_names"]]
    out = args.results / "figures" / f"{args.tag}_real_dof"; out.mkdir(parents=True, exist_ok=True)
    label = f", {args.label}" if args.label else ""
    base = f"{args.model}, LOSO (W={args.window}{label})\nheld-out subject {s}, full real trial"
    # lower body: right leg in the left column, left leg in the right column
    lower = [j for pair in zip(range(0, 6), range(6, 12)) for j in pair]
    figure(t, ref, pred, names, lower, 2, f"{base}, lower body (12 DoF)", out / f"{s}_real_lower_body.png",
           args.model.replace("Causal ", ""))
    figure(t, ref, pred, names, list(range(12, 29)), 3, f"{base}, upper body (17 DoF)",
           out / f"{s}_real_upper_body.png", args.model.replace("Causal ", ""))


if __name__ == "__main__":
    main()
