"""Diagnostics sim2real avec des modeles lineaires (Ridge) sur les NPZ synthetiques.

Pour chaque dataset (Christine, Jovana), on compare les GRFM synthetiques et
reelles, puis on entraine des Ridge sous plusieurs variantes d'entree:

* 12 canaux par pied (comme train_linear_christine_npz.py);
* 6 canaux d'effort TOTAL (Christine uniquement: les NPZ Jovana ne contiennent
  pas l'effort total synthetique);
* les memes avec une petite fenetre causale (retards 0, 10, 25, 50 frames);
* entrees reelles re-normalisees sur les stats synthetiques;
* "oracle": Ridge entraine sur la 1re moitie de l'essai reel, teste sur la 2e.

Usage: python analysis/sim2real_linear_tests.py [--n-train 120]
"""
import argparse
from pathlib import Path

import numpy as np

import sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_REPO = _Path(__file__).resolve().parents[1]  # racine du repo (modules train_*, utils)
sys.path[:0] = [str(_REPO), str(_REPO / "visualization")]
from train_linear_christine_npz import (JOINT_NAMES, discover_variant_files,
                                        load_pair, split_files)

CHANNELS = ["FxL", "FyL", "FzL", "MxL", "MyL", "MzL",
            "FxR", "FyR", "FzR", "MxR", "MyR", "MzR"]
LEGS = slice(0, 12)


def ridge(a, b, lam=1e-2):
    m, s = a.mean(0), a.std(0) + 1e-9
    an = np.c_[(a - m) / s, np.ones(len(a))]
    w = np.linalg.solve(an.T @ an + lam * np.eye(an.shape[1]), an.T @ b)
    return lambda z: np.c_[(z - m) / s, np.ones(len(z))] @ w


def leg_rmse(prediction, target):
    return np.degrees(np.sqrt(((prediction - target) ** 2).mean(0)))[LEGS].mean()


def causal_lags(a, lags=(0, 10, 25, 50)):
    return np.concatenate([np.roll(a, lag, 0) for lag in lags], 1)


def total_wrench(path, reference):
    with np.load(path, allow_pickle=True) as d:
        if reference:
            return np.asarray(d["reference_wrench_measured_world"])
        if "F_total_reconstructed_world" not in d.files:
            return None
        return np.c_[d["F_total_reconstructed_world"], d["M_total_reconstructed_world"]]


def nn_distance(queries, bank, xm, xs, every=20):
    q = ((queries - xm) / xs)[::every]
    return np.median(np.sqrt(((q[:, None] - bank[None]) ** 2).sum(-1).min(1)))


def run(root, n_train):
    print(f"\n{'=' * 25} {root.name}")
    files = discover_variant_files(root)
    train, _, test = split_files(files, 42, .7, .15)
    train = train[:n_train]
    test_file = test[0]
    pairs = [load_pair(p, "q") for p in train]
    X = np.concatenate([p[0] for p in pairs]); Y = np.concatenate([p[1] for p in pairs])
    sx, sy = load_pair(test_file, "q")
    rx, ry = load_pair(test_file, "q", reference=True)
    xm, xs = X.mean(0), X.std(0)

    np.set_printoptions(precision=2, suppress=True, linewidth=200)
    print("Canaux                ", "  ".join(f"{c:>6s}" for c in CHANNELS))
    print("Std synth (train)     ", xs)
    print("Std reel              ", rx.std(0))
    print("Ratio std reel/synth  ", rx.std(0) / xs)
    share_s = X[:, 2] / (X[:, 2] + X[:, 8]); share_r = rx[:, 2] / (rx[:, 2] + rx[:, 8])
    print(f"Part de Fz sur pied G: std synth={share_s.std():.3f} | std reel={share_r.std():.3f}")

    bank = (X - xm) / xs
    bank = bank[np.random.default_rng(0).choice(len(bank), 30000, replace=False)]
    print(f"Distance au plus proche voisin train (median, espace normalise): "
          f"test synth={nn_distance(sx, bank, xm, xs):.2f} | reel={nn_distance(rx, bank, xm, xs):.2f}")

    lo, hi = np.percentile(Y, .5, 0), np.percentile(Y, 99.5, 0)
    outside = ((ry < lo) | (ry > hi)).mean(0) * 100
    worst = np.argsort(outside)[::-1][:5]
    print("Frames reelles hors enveloppe synth (top 5):",
          ", ".join(f"{JOINT_NAMES[i]} {outside[i]:.0f}%" for i in worst))

    variants = {"12 canaux par pied": (X, sx, rx),
                "par pied + fenetre": (causal_lags(X), causal_lags(sx), causal_lags(rx))}
    tw = [total_wrench(p, False) for p in train]
    if all(w is not None for w in tw):
        W = np.concatenate(tw); sw = total_wrench(test_file, False); rw = total_wrench(test_file, True)
        print("Std effort total synth", W.std(0), "| reel", rw.std(0), "(Fx Fy Fz Mx My Mz)")
        variants["6 canaux effort TOTAL"] = (W, sw, rw)
        variants["TOTAL + fenetre"] = (causal_lags(W), causal_lags(sw), causal_lags(rw))

    half = len(rx) // 2
    print(f"\nRMSE moyenne jambes (deg)   synth->synth  synth->REEL  reel->reel(oracle)")
    for name, (a, a_synth, a_real) in variants.items():
        model = ridge(a, Y); oracle = ridge(a_real[:half], ry[:half])
        print(f"  {name:24s} {leg_rmse(model(a_synth), sy):11.2f} "
              f"{leg_rmse(model(a_real[half:]), ry[half:]):12.2f} "
              f"{leg_rmse(oracle(a_real[half:]), ry[half:]):18.2f}")
    model = ridge(X, Y)
    renorm = (rx - rx.mean(0)) / rx.std(0) * xs + xm
    print(f"  {'reel re-normalise':24s} {'':11s} {leg_rmse(model(renorm[half:]), ry[half:]):12.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-train", type=int, default=120,
                        help="Nombre de variantes d'entrainement utilisees (memoire).")
    parser.add_argument("--roots", type=Path, nargs="+",
                        default=[Path("DATA/Christine_synthetic"),
                                 Path("DATA/Jovana_root_so3_lumbar10")])
    args = parser.parse_args()
    for root in args.roots:
        run(root, args.n_train)


if __name__ == "__main__":
    main()
