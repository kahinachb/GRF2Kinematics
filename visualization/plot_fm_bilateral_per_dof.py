"""Figures par DDL pour le FM causal bilateral (train_fm_causal_bilateral.py).

1. Trajectoires: pour chaque experience (christine, jovana, both), fenetre W et
   sujet evalue, une figure 29 DDL (verite vs prediction, en degres) avec le
   RMSE et le CC de chaque DDL, sur:
   * l'essai reel (predictions_<sujet>_real.npz sauvegardees a l'entrainement);
   * une variante synthetique de TEST (jamais vue en entrainement), la meme pour
     tous les modeles; l'inference est relancee ici avec best.pth.
2. Synthese: par sujet, heatmaps RMSE et CC par DDL pour tous les modeles
   (metrics_per_dof_*: reel complet, et les 75 variantes test synthetiques).

Usage: python visualization/plot_fm_bilateral_per_dof.py [--results results/fm_causal_bilateral]
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
import numpy as np
import torch

import sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_REPO = _Path(__file__).resolve().parents[1]  # racine du repo (modules train_*, utils)
sys.path[:0] = [str(_REPO), str(_REPO / "visualization")]
from paths import FM_BILATERAL  # noqa: E402
from train_fm_causal_bilateral import Frames, predict, to_xy
from train_fm_causal_windows_christine_npz import CausalFlowModel
from train_linear_christine_npz import JOINT_NAMES, correlation_columns

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
C_PRED = {"real": "#257de0", "synth": "#00a888"}
EXPS = {"christine": ["Christine"], "jovana": ["Jovana"], "both": ["Christine", "Jovana"]}
EXP_LABEL = {"christine": "entraîné sur Christine", "jovana": "entraîné sur Jovana",
             "both": "entraîné sur Christine + Jovana"}
TRIAL = {"Christine": "Trial110", "Jovana": "Trial111"}
def best_window(results, exp, windows=(1, 50, 100)):
    """Fenetre choisie sur la val_loss synthetique minimale (jamais sur le reel)."""
    def best_val(w):
        return min(float(r["val_loss"]) for r in csv.DictReader(open(results / exp / f"window_{w}" / "history.csv")))
    return min(windows, key=best_val)


GROUPS = [("Jambe D", range(0, 6)), ("Jambe G", range(6, 12)), ("Haut du corps", range(12, 29))]


def test_variant(data_root, subject):
    rows = [r for r in csv.DictReader(open(data_root / "variant_splits.csv"))
            if r["subject"] == subject and r["split"] == "test"]
    return data_root / rows[0]["file"]


def synth_prediction(ckpt_path, variant, device, steps, seed):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    a = ckpt["args"]; st = ckpt["stats"]
    stats = tuple(np.asarray(st[k], dtype=np.float32) for k in ("xm", "xs", "ym", "ys"))
    model = CausalFlowModel(ckpt["window"], a["dim"], a["heads"], a["layers"]).to(device)
    model.load_state_dict(ckpt["model"]); model.eval()
    with np.load(variant) as z:
        x, y = to_xy(z, "grfm_", a["moment"], a["bw_normalize"])
    frames = Frames([(x, y)], ckpt["window"], stats, device, first=a["first_eval_frame"])
    ref, pred = predict(model, frames, steps, 2048, 1, seed)
    ym, ys = stats[2], stats[3]
    return ref * ys + ym, pred * ys + ym, frames.idx.cpu().numpy()


def style(ax, small=False):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2); ax.spines[s].set_linewidth(.6)
    ax.tick_params(colors=INK2, labelsize=6.5 if small else 8, length=2, pad=1)
    ax.grid(True, color=GRID, lw=.5); ax.set_axisbelow(True)


def trajectories(q_ref, q_pred, frames, title, subtitle, color, out):
    ref, pred = np.degrees(q_ref), np.degrees(q_pred)
    rmse = np.sqrt(((pred - ref) ** 2).mean(0)); cc = correlation_columns(ref, pred)
    t = frames * .01
    fig = plt.figure(figsize=(17, 12.5))
    gs = fig.add_gridspec(5, 6, hspace=.75, wspace=.32, left=.04, right=.99, top=.885, bottom=.04)
    slots = [(0, c) for c in range(6)] + [(1, c) for c in range(6)] + \
            [(r, c) for r in (2, 3, 4) for c in range(6)][:17]
    for j, (r, c) in enumerate(slots):
        ax = fig.add_subplot(gs[r, c])
        ax.plot(t, ref[:, j], color=INK, lw=1.1, label="vérité")
        ax.plot(t, pred[:, j], color=color, lw=.9, label="prédiction")
        bad = not np.isfinite(cc[j]) or cc[j] < .5
        ax.set_title(f"{JOINT_NAMES[j]}\nRMSE {rmse[j]:.1f}° · CC {cc[j]:.2f}", fontsize=7.5,
                     color="#c0392b" if bad else INK, pad=3, fontweight="bold" if bad else "normal")
        ax.set_xlim(t[0], t[-1]); style(ax, small=True)
        if c == 0:
            ax.set_ylabel("°", fontsize=7, color=INK2, rotation=0, labelpad=6)
    for (name, idx), r in zip(GROUPS, (0, 1, 2)):
        fig.text(.005, [.895, .717, .54][r], name, fontsize=10, color=INK, fontweight="bold")
    # Panneau resume dans la case libre
    ax = fig.add_subplot(gs[4, 5]); ax.axis("off")
    ax.plot([], [], color=INK, lw=1.5, label="vérité")
    ax.plot([], [], color=color, lw=1.5, label="prédiction FM")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.text(0, .35, f"RMSE moyen jambes : {rmse[:12].mean():.2f}°\nRMSE moyen 29 DDL : {rmse.mean():.2f}°\n"
            f"CC médian 29 DDL : {np.nanmedian(cc):.2f}\n\nen rouge : CC < 0,5\ntemps en s",
            fontsize=8.5, color=INK, va="top", transform=ax.transAxes)
    fig.suptitle(title, x=.01, ha="left", fontsize=14, color=INK, y=.975)
    fig.text(.01, .935, subtitle, fontsize=9.5, color=INK2)
    fig.savefig(out, dpi=150); plt.close(fig)
    return rmse, cc


def read_per_dof(path):
    rows = list(csv.DictReader(open(path)))
    return np.array([float(r["rmse_deg"]) for r in rows]), np.array([float(r["cc"]) for r in rows])


def heatmaps(results, subject, out):
    models = [(e, w) for e in ("christine", "jovana", "both") if subject in EXPS[e] for w in (1, 50, 100)]
    best = {e: best_window(results, e) for e in EXPS}
    labels = [f"{'★ ' if best[e] == w else ''}{'1 sujet' if e != 'both' else '2 sujets'} · W={w}" for e, w in models]
    data = {}
    for dom, key in (("real", "real_full"), ("synth", "synth_test")):
        r, c = zip(*[read_per_dof(results / e / f"window_{w}" / f"metrics_per_dof_{subject}_{key}.csv")
                     for e, w in models])
        data[dom] = (np.array(r), np.array(c))
    fig, axes = plt.subplots(4, 1, figsize=(17, 11.5), gridspec_kw=dict(hspace=.55))
    panels = [("real", 0, "RMSE (°) — essai réel"), ("synth", 0, "RMSE (°) — 75 variantes synthétiques de test"),
              ("real", 1, "CC — essai réel"), ("synth", 1, "CC — 75 variantes synthétiques de test")]
    for ax, (dom, m, name) in zip(axes, panels):
        v = data[dom][m]
        if m == 0:
            norm, cmap = LogNorm(.3, 40), plt.get_cmap("Blues")
        else:
            norm, cmap = Normalize(0, 1), plt.get_cmap("Purples_r")
        im = ax.imshow(np.clip(v, norm.vmin, norm.vmax), aspect="auto", cmap=cmap, norm=norm)
        for i in range(v.shape[0]):
            for j in range(v.shape[1]):
                val = v[i, j]
                dark = (norm(np.clip(val, norm.vmin, norm.vmax)) > .6) if m == 0 else (val < .45)
                ax.text(j, i, f"{val:.1f}" if m == 0 else f"{val:.2f}", ha="center", va="center",
                        fontsize=6.3, color="white" if dark else INK)
        ax.set_yticks(range(len(labels)), labels, fontsize=8, color=INK)
        ax.set_xticks(range(29), JOINT_NAMES if ax is axes[-1] else [""] * 29, rotation=55, ha="right",
                      fontsize=7.5, color=INK)
        for x in (5.5, 11.5):
            ax.axvline(x, color="white", lw=2.5)
        ax.axhline(2.5, color="white", lw=2.5) if len(models) > 3 else None
        ax.set_title(name, fontsize=10.5, color=INK, loc="left")
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        cb = fig.colorbar(im, ax=ax, fraction=.015, pad=.01)
        cb.ax.tick_params(labelsize=7, colors=INK2); cb.outline.set_visible(False)
    fig.suptitle(f"{subject} ({TRIAL[subject]}) — FM causal, erreur et corrélation par DDL pour chaque modèle",
                 x=.01, ha="left", fontsize=14, color=INK, y=.985)
    fig.text(.01, .955, "Lignes : modèle entraîné sur 1 sujet ou sur les 2, fenêtre W (frames à 100 Hz). "
             "Colonnes : jambe D | jambe G | haut du corps. Plus foncé = moins bon. "
             "Échelle RMSE logarithmique. ★ = fenêtre choisie sur la validation synthétique.", fontsize=9, color=INK2)
    fig.subplots_adjust(left=.09, right=.97, top=.92, bottom=.11)
    fig.savefig(out, dpi=150); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=FM_BILATERAL)
    p.add_argument("--data-root", type=Path,
                   default=Path("DATA/GRF2Kinematics_Christine_Jovana_1000/GRF2Kinematics_bilateral"))
    p.add_argument("--windows", type=int, nargs="+", default=[1, 50, 100])
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    out = args.results / "figures"; out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for subject in ("Christine", "Jovana"):
        variant = test_variant(args.data_root, subject)
        heatmaps(args.results, subject, out / f"heatmap_per_dof_{subject}.png")
        for exp, subjects in EXPS.items():
            if subject not in subjects:
                continue
            for w in args.windows:
                d = args.results / exp / f"window_{w}"
                real = np.load(d / f"predictions_{subject}_real.npz")
                head = f"FM causal W={w} — {EXP_LABEL[exp]} — testé sur {subject}"
                r, c = trajectories(real["q_ref"], real["q_pred"], real["frames"],
                                    head + f" réel ({TRIAL[subject]})",
                                    "Essai réel complet (frames ≥ 199). Vérité en noir, prédiction en bleu. "
                                    "RMSE en degrés, CC = corrélation de Pearson.",
                                    C_PRED["real"], out / f"traj_{exp}_W{w}_{subject}_real.png")
                rows.append((exp, w, subject, "real", r[:12].mean(), r.mean(), np.nanmedian(c)))
                cache = d / f"predictions_{subject}_synth_{variant.stem}.npz"
                if cache.exists():
                    z = np.load(cache); q_ref, q_pred, frames = z["q_ref"], z["q_pred"], z["frames"]
                else:
                    q_ref, q_pred, frames = synth_prediction(d / "best.pth", variant, device, args.steps, args.seed)
                    np.savez(cache, q_ref=q_ref, q_pred=q_pred, frames=frames, variant=str(variant))
                r, c = trajectories(q_ref, q_pred, frames, head + " synthétique (variante de test)",
                                    f"Variante {variant.parent.parent.name}/{variant.name}, split test : jamais "
                                    "vue à l'entraînement ni pour choisir le modèle. Vérité en noir, prédiction en vert.",
                                    C_PRED["synth"], out / f"traj_{exp}_W{w}_{subject}_synth.png")
                rows.append((exp, w, subject, "synth_variant", r[:12].mean(), r.mean(), np.nanmedian(c)))
                print(f"{exp:9s} W={w:3d} {subject:9s} ok", flush=True)
    with (out / "per_figure_summary.csv").open("w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["experience", "window", "subject", "domain", "rmse_legs", "rmse_all", "cc_median"])
        wr.writerows(rows)
    import shutil
    best_dir = out / "best"; best_dir.mkdir(exist_ok=True)
    for exp, subjects in EXPS.items():
        w = best_window(args.results, exp)
        print(f"fenetre choisie (val synth) {exp}: W={w}")
        for subject in subjects:
            for dom in ("real", "synth"):
                f = out / f"traj_{exp}_W{w}_{subject}_{dom}.png"
                if f.exists():
                    shutil.copy(f, best_dir / f.name)
    for subject in ("Christine", "Jovana"):
        shutil.copy(out / f"heatmap_per_dof_{subject}.png", best_dir)
    print("figures dans", out, "| selection dans", best_dir)


if __name__ == "__main__":
    main()
