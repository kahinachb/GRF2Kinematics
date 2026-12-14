"""Figures d'un run train_fm_addb.py (#17) : pour chaque tache, un sujet du split choisi, angles predits et de reference.

Pour chaque tache presente dans le split (--split, test par defaut, d'apres variant_splits.csv de --data-root), on prend
le sujet qui a le plus de frames propres, puis son plus long morceau (selection du run), limite a --seconds secondes
de frames cibles. Le modele best.pth de --window predit chaque frame (Heun, --steps pas, graine --seed : un seul tirage
du flow matching). Figure : force verticale de chaque pied (repere du pied, poids du corps), puis les DDL de --dofs,
reference en noir, prediction en couleur, RMSE (deg) du morceau dans le titre de chaque panneau.

Sorties dans --out (defaut <run>/figures_<split>_W<window>) : <tache>.png et <tache>.npz (q_ref, q_pred, noms,
sujet, essai), et rmse_<split>.csv (RMSE de chaque DDL trace, par tache, sur le morceau trace).

  python analysis/addb_figures.py --run results/fm_addb/baseline --data-root /pfcalcul/datasets/AddBiomechanics_npz
  python analysis/addb_figures.py --run ... --data-root ... --tasks squat jump --window 50 --seconds 20
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_fm_causal_windows_christine_npz import CausalFlowModel, heun  # noqa: E402
from utils.addb_data import GRAVITY_NAMES, load_addb  # noqa: E402

DOFS = ["hip_flexion_r", "hip_flexion_l", "knee_angle_r", "knee_angle_l", "ankle_angle_r", "ankle_angle_l",
        "hip_adduction_r", "lumbar_extension", "lumbar_bending", "arm_flex_r", "elbow_flex_r", "pelvis_tilt_vs_gravity"]
FPS = 100.0


def pelvis_angle(g):
    """Angle (deg) entre l'axe y du bassin et la verticale, depuis la verticale exprimee dans le repere du bassin."""
    g = g / np.linalg.norm(g, axis=1, keepdims=True)
    return np.degrees(np.arccos(np.clip(g[:, 1], -1, 1)))


@torch.no_grad()
def predict(model, x, window, stats, steps, seed, device, batch=2048):
    xm, xs, ym, ys = (np.asarray(stats[k], np.float32) for k in ("xm", "xs", "ym", "ys"))
    xn = torch.from_numpy((x - xm) / xs).float().to(device)
    ends = torch.arange(window - 1, len(x), device=device)
    lags = torch.arange(-window + 1, 1, device=device)
    torch.manual_seed(seed); out = []
    for i in range(0, len(ends), batch):
        out.append(heun(model, xn[ends[i:i + batch, None] + lags], steps).cpu().numpy())
    return np.concatenate(out) * ys + ym


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True, help="dossier --output-dir de train_fm_addb.py")
    p.add_argument("--data-root", type=Path, required=True)
    p.add_argument("--window", type=int, default=100)
    p.add_argument("--split", default="test")
    p.add_argument("--tasks", nargs="*", default=None, help="taches a tracer (defaut : toutes celles du split)")
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--dofs", nargs="+", default=DOFS)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    out = args.out or args.run / f"figures_{args.split}_W{args.window}"; out.mkdir(parents=True, exist_ok=True)

    ckpt = torch.load(args.run / f"window_{args.window}" / "best.pth", map_location=args.device, weights_only=False)
    a, names = ckpt["args"], ckpt["output_names"]
    model = CausalFlowModel(args.window, a["dim"], a["heads"], a["layers"], out_dim=len(names)).to(args.device)
    model.load_state_dict(ckpt["model"]); model.eval()
    arms = any(n.startswith("arm_") for n in names)

    rows = pd.read_csv(args.data_root / "variant_splits.csv")
    rows = rows[(rows.split == args.split) & ((rows.trial_ok == 1) | (a["selection"] == "windows"))]
    tasks = args.tasks or sorted(rows.task.unique())
    rmse_rows = []
    for task in tasks:
        sub = rows[rows.task == task].groupby("subject").usable_frames.sum()
        if sub.empty:
            print(f"{task}: aucun sujet dans {args.split}"); continue
        subject = sub.idxmax()
        data = load_addb(args.data_root, (args.split,), a["selection"], tasks=[task], subjects=[subject], arms=arms)
        segs = data.splits[args.split]
        if data.output_names != names:
            raise ValueError(f"sorties du modele {names} != donnees {data.output_names}")
        seg = max(segs, key=lambda s: len(s.x))
        if len(seg.x) < args.window:
            print(f"{task}: plus long morceau de {subject} ({len(seg.x)} frames) < W={args.window}"); continue
        n = min(len(seg.x), args.window - 1 + int(args.seconds * FPS))
        x, y = seg.x[:n], seg.y[:n]
        pred = predict(model, x, args.window, ckpt["stats"], args.steps, args.seed, args.device)
        ref = y[args.window - 1:]
        t = np.arange(len(ref)) / FPS

        def series(arr, dof):
            if dof == "pelvis_tilt_vs_gravity":
                return pelvis_angle(arr[:, [names.index(g) for g in GRAVITY_NAMES]])
            return np.degrees(arr[:, names.index(dof)])

        dofs = [d for d in args.dofs if d in names or d == "pelvis_tilt_vs_gravity"]
        ncol = 3; nrow = 1 + -(-len(dofs) // ncol)
        fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 2.3 * nrow), sharex=True)
        ax0 = plt.subplot2grid((nrow, ncol), (0, 0), colspan=ncol, fig=fig)
        for ax in axes[0]:
            ax.remove()
        fy = x[args.window - 1:]
        ax0.plot(t, fy[:, 1], label="pied gauche", color="tab:blue")
        ax0.plot(t, fy[:, 7], label="pied droit", color="tab:red")
        ax0.set_ylabel("F verticale\n(poids du corps)"); ax0.legend(loc="upper right", fontsize=8)
        ax0.set_title(f"{task} : {subject}, essai {seg.trial} ({seg.source}), W={args.window}, "
                      f"{len(ref) / FPS:.1f} s, un tirage FM (graine {args.seed})", fontsize=10)
        r = {"task": task, "subject": subject, "trial": seg.trial, "seconds": len(ref) / FPS}
        for ax, dof in zip(axes[1:].ravel(), dofs):
            yr, yp = series(ref, dof), series(pred, dof)
            e = float(np.sqrt(((yp - yr) ** 2).mean())); r[dof] = e
            ax.plot(t, yr, color="k", lw=1.2, label="reference")
            ax.plot(t, yp, color="tab:orange", lw=1.0, label="prediction")
            ax.set_title(f"{dof}  RMSE {e:.1f} deg", fontsize=9)
        for ax in axes[1:].ravel()[len(dofs):]:
            ax.remove()
        axes[1, 0].legend(fontsize=8)
        for ax in axes[-1]:
            ax.set_xlabel("temps (s)")
        fig.tight_layout()
        stem = task.replace(" / ", "_").replace(" ", "_")
        fig.savefig(out / f"{stem}.png", dpi=120); plt.close(fig)
        np.savez(out / f"{stem}.npz", q_ref=ref, q_pred=pred, names=np.array(names), subject=subject, trial=seg.trial,
                 grfm=x[args.window - 1:])
        rmse_rows.append(r)
        print(f"{task:24s} {subject:24s} {seg.trial:28s} {len(ref) / FPS:5.1f} s  " +
              " ".join(f"{d}={r[d]:.1f}" for d in dofs[:6]), flush=True)
    if rmse_rows:
        with (out / f"rmse_{args.split}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, list(dict.fromkeys(k for r in rmse_rows for k in r))); w.writeheader()
            w.writerows(rmse_rows)
    print(f"figures dans {out}")


if __name__ == "__main__":
    main()
