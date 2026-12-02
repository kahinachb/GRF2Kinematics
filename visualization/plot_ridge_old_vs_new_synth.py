"""Figure de synthese: Ridge GRFM -> q, ancien vs nouveau dataset synthetique.

Meme protocole pour les deux datasets:
* Ridge (lambda=1e-2), 12 canaux GRFM par pied (moments au point pied), z-score;
* entrainement sur toutes les variantes train;
* synth->synth: 5 variantes test; synth->reel: 2e moitie de l'essai reel;
* oracle: Ridge entraine sur la 1re moitie du reel, teste sur la 2e;
* metrique: RMSE moyenne sur les 12 DDL des jambes (deg).

Ancien: DATA/Christine_synthetic, DATA/Jovana_root_so3_lumbar10 (split 70/15/15, seed 42).
Nouveau: GRF2Kinematics_bilateral (variant_splits.csv).
Reel: DATA/GRF2Kine_real_refs (prepare_real_references.py).

Usage: python visualization/plot_ridge_old_vs_new_synth.py [--out results/ridge_bilateral]
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_REPO = _Path(__file__).resolve().parents[1]  # racine du repo (modules train_*, utils)
sys.path[:0] = [str(_REPO), str(_REPO / "visualization")]
from paths import RIDGE_BILATERAL  # noqa: E402
from train_linear_christine_npz import (JOINT_NAMES, NPZ_TO_CANONICAL, discover_variant_files,
                                        load_pair, split_files)

LEGS = slice(0, 12)
KNEE = JOINT_NAMES.index("Rknee_flex_ext")
OLD = {"Christine": Path("DATA/Christine_synthetic"), "Jovana": Path("DATA/Jovana_root_so3_lumbar10")}
NEW = Path("DATA/GRF2Kinematics_Christine_Jovana_1000/GRF2Kinematics_bilateral")
REAL = Path("DATA/GRF2Kine_real_refs")

# Palette de reference (dataviz): slot 1 bleu, slot 2 orange; textes en encres neutres.
C_NEW, C_OLD = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
LANG = "fr"
EN = {"Ancien synth.": "Old synthetic", "Nouveau synth.": "New synthetic",
      "Synth → synth": "Synth → synth", "Synth → réel": "Synth → real",
      "oracle réel → réel": "oracle real → real", "RMSE jambes (°)": "leg RMSE (°)",
      "Réel (mesuré)": "Real (measured)", "tronquée, atteint": "clipped, reaches",
      "temps (s) — 2e moitié de l'essai réel": "time (s) — 2nd half of the real trial",
      "flexion genou D (°)": "right knee flexion (°)",
      "Régression linéaire (Ridge) GRFM → angles : l'ancien synthétique ne transfère pas au réel, le nouveau oui":
          "Linear regression (Ridge) GRFM → joint angles: the old synthetic data does not transfer to real, the new one does",
      "Ridge sur les 12 canaux GRFM par pied, entraîné sur le synthétique. RMSE moyenne sur les 12 DDL des jambes. "
      "Réel évalué sur la 2e moitié de l'essai ; oracle = Ridge entraîné sur la 1re moitié du réel.":
          "Ridge on the 12 per-foot GRFM channels, trained on synthetic data. Mean RMSE over the 12 leg DOFs. "
          "Real evaluated on the 2nd half of the trial; oracle = Ridge trained on the 1st half of the real trial."}


def tr(text):
    return EN.get(text, text) if LANG == "en" else text


def ridge(a, b, lam=1e-2):
    m, s = a.mean(0), a.std(0) + 1e-9
    an = np.c_[(a - m) / s, np.ones(len(a))]
    w = np.linalg.solve(an.T @ an + lam * np.eye(an.shape[1]), an.T @ b)
    return lambda z: np.c_[(z - m) / s, np.ones(len(z))] @ w


def leg_rmse(p, t):
    return float(np.degrees(np.sqrt(((p - t) ** 2).mean(0)))[LEGS].mean())


def load_new(path):
    with np.load(path) as z:
        x = np.c_[z["grfm_left_world"], z["grfm_right_world"]].astype(float)
        y = z["q"][:, 7:36].astype(float)[:, NPZ_TO_CANONICAL]
    return x, y


def load_real(subject):
    path, = sorted(REAL.glob(f"{subject}_*_reference.npz"))
    with np.load(path) as z:
        return (np.c_[z["grfm_left_world"], z["grfm_right_world"]].astype(float),
                z["q"][:, 7:36].astype(float)[:, NPZ_TO_CANONICAL])


def datasets(subject):
    files = discover_variant_files(OLD[subject])
    train, _, test = split_files(files, 42, .7, .15)
    old = ([load_pair(p, "q") for p in train], [load_pair(p, "q") for p in test[:5]])
    rows = [r for r in csv.DictReader(open(NEW / "variant_splits.csv")) if r["subject"] == subject]
    new = ([load_new(NEW / r["file"]) for r in rows if r["split"] == "train"],
           [load_new(NEW / r["file"]) for r in rows if r["split"] == "test"][:5])
    return {"Ancien synth.": old, "Nouveau synth.": new}


def evaluate(subject):
    rx, ry = load_real(subject); half = len(rx) // 2
    out = {"oracle": leg_rmse(ridge(rx[:half], ry[:half])(rx[half:]), ry[half:]), "real_q": ry, "half": half}
    for name, (train, test) in datasets(subject).items():
        X = np.concatenate([x for x, _ in train]); Y = np.concatenate([y for _, y in train])
        model = ridge(X, Y)
        sx = np.concatenate([x for x, _ in test]); sy = np.concatenate([y for _, y in test])
        pred = model(rx)
        out[name] = dict(n_train=len(train), synth=leg_rmse(model(sx), sy),
                         real=leg_rmse(pred[half:], ry[half:]), pred=pred,
                         knee_rmse=float(np.degrees(np.sqrt(((pred[half:, KNEE] - ry[half:, KNEE]) ** 2).mean()))),
                         knee_cc=float(np.corrcoef(pred[half:, KNEE], ry[half:, KNEE])[0, 1]))
        print(f"{subject:9s} {name:15s} n_train={len(train)} synth->synth={out[name]['synth']:.2f} "
              f"synth->reel={out[name]['real']:.2f} oracle={out['oracle']:.2f} "
              f"genouD={out[name]['knee_rmse']:.1f} (CC {out[name]['knee_cc']:.2f})", flush=True)
    return out


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2); ax.spines[s].set_linewidth(.8)
    ax.tick_params(colors=INK2, labelsize=9, length=3)
    ax.yaxis.grid(True, color=GRID, lw=.8); ax.set_axisbelow(True)


def bars(ax, res, subject):
    groups = [tr("Synth → synth"), tr("Synth → réel")]
    w, gap = .36, .04
    xs = np.arange(len(groups))
    ymax = max(res[n][k] for n in ("Ancien synth.", "Nouveau synth.") for k in ("synth", "real"))
    for i, (name, color) in enumerate((("Ancien synth.", C_OLD), ("Nouveau synth.", C_NEW))):
        vals = [res[name]["synth"], res[name]["real"]]
        pos = xs + (i - .5) * (w + gap)
        ax.bar(pos, vals, w, color=color, label=tr(name), zorder=2)
        for p, v in zip(pos, vals):
            ax.text(p, v + ymax * .015, f"{v:.1f}°", ha="center", va="bottom", fontsize=9, color=INK,
                    zorder=5, bbox=dict(boxstyle="round,pad=.15", fc="white", ec="none"))
    ax.axhline(res["oracle"], color=INK2, lw=1.1, ls=(0, (4, 3)), zorder=1)
    ax.text(2.12, res["oracle"] + ymax * .02, f"{tr('oracle réel → réel')} : {res['oracle']:.1f}°", va="bottom",
            ha="right", fontsize=8.5, color=INK2)
    ax.set_xticks(xs, groups, fontsize=10, color=INK)
    ax.set_xlim(-.6, 2.15); ax.set_ylim(0, ymax * 1.12)
    ax.set_ylabel(tr("RMSE jambes (°)"), fontsize=9.5, color=INK2)
    ax.set_title(subject, fontsize=12, color=INK, loc="left", fontweight="bold")
    style(ax)


def knee(ax, res, subject):
    half, ry = res["half"], res["real_q"]
    t = np.arange(len(ry)) * .01
    sl = slice(half, len(ry))
    ax.plot(t[sl], np.degrees(ry[sl, KNEE]), color=INK, lw=2, label=tr("Réel (mesuré)"), zorder=4)
    for name, color in (("Ancien synth.", C_OLD), ("Nouveau synth.", C_NEW)):
        r = res[name]
        old = name == "Ancien synth."
        extra = ""
        if old:
            peak = np.degrees(np.abs(r["pred"][sl, KNEE])).max()
            extra = f" — {tr('tronquée, atteint')} ±{peak:.0f}°"
        ax.plot(t[sl], np.degrees(r["pred"][sl, KNEE]), color=color, lw=1.2 if old else 1.8,
                alpha=.75 if old else 1, zorder=2 if old else 3,
                label=f"Ridge {tr(name).lower()}  ({r['knee_rmse']:.0f}°, CC {r['knee_cc']:.2f}){extra}")
    ax.set_xlim(t[half], t[-1]); ax.set_ylim(-45, 165)
    ax.set_xlabel(tr("temps (s) — 2e moitié de l'essai réel"), fontsize=9.5, color=INK2)
    ax.set_ylabel(tr("flexion genou D (°)"), fontsize=9.5, color=INK2)
    ax.legend(fontsize=8.5, frameon=True, framealpha=.9, edgecolor="none", loc="upper left", labelcolor=INK)
    style(ax)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=RIDGE_BILATERAL)
    p.add_argument("--lang", choices=["fr", "en"], default="fr")
    args = p.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    global LANG
    LANG = args.lang
    name = "ridge_old_vs_new_synth" + ("_en" if LANG == "en" else "")
    results = {s: evaluate(s) for s in ("Christine", "Jovana")}

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2), gridspec_kw=dict(height_ratios=[1, 1.05]))
    for j, s in enumerate(results):
        bars(axes[0, j], results[s], s)
        knee(axes[1, j], results[s], s)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper left", ncol=2, frameon=False, fontsize=10, bbox_to_anchor=(.005, .925))
    fig.suptitle(tr("Régression linéaire (Ridge) GRFM → angles : l'ancien synthétique ne transfère pas au réel, "
                    "le nouveau oui"), x=.01, ha="left", fontsize=13, color=INK, y=.985)
    fig.text(.01, .935, tr("Ridge sur les 12 canaux GRFM par pied, entraîné sur le synthétique. "
             "RMSE moyenne sur les 12 DDL des jambes. Réel évalué sur la 2e moitié de l'essai ; "
             "oracle = Ridge entraîné sur la 1re moitié du réel."), fontsize=9, color=INK2, ha="left")
    fig.tight_layout(rect=(0, 0, 1, .89), h_pad=2.5, w_pad=3)
    fig.savefig(args.out / f"{name}.png", dpi=180)
    fig.savefig(args.out / f"{name}.pdf")
    summary = {s: {k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "pred"})
                   for k, v in r.items() if k not in ("real_q", "half")} for s, r in results.items()}
    (args.out / "ridge_old_vs_new_synth.json").write_text(json.dumps(summary, indent=1))
    print("figure:", args.out / f"{name}.png")


if __name__ == "__main__":
    main()
