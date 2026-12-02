"""Compare deux datasets synthetiques bilateraux au reel, sujet par sujet (metriques du handover, section 3).

Pour chaque sujet et chaque dataset (variantes train, echantillon de --n-files fichiers) :
  * part de Fz portee par le pied gauche : ecart-type synth vs reel (repartition G/D) ;
  * ecart-type de l'effort total Fx et My (N, N.m) : dynamique horizontale ;
  * distance au plus proche voisin des GRFM reelles dans le nuage synthetique (z-score synth) ;
  * % de frames reelles hors de l'enveloppe synthetique (0.5-99.5 percentiles) sur les 12 DDL des jambes ;
  * Ridge meme sujet synth -> reel (2e moitie de l'essai reel), RMSE jambes (deg).

Usage: python process_data/compare_synth_datasets.py --a DATA/.../GRF2Kinematics_bilateral --b DATA/.../GRF2Kinematics_bilateral
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # racine du repo (paths)
from paths import BILATERAL, REAL_REFS  # noqa: E402

SUBJECTS = ["Christine", "Jovana", "Jeremy", "Maria", "Serge", "Subject1", "Vincent"]
LEGS = np.r_[0:6, 23:29]  # dans q[:, 7:] : jambe G 0:6, jambe D 23:29


def load(path, total_key):
    with np.load(path) as z:
        return (np.c_[z["grfm_left_world"], z["grfm_right_world"]].astype(float), z["q"][:, 7:].astype(float),
                z[total_key].astype(float))


def ridge(a, b, lam=1e-2):
    m, s = a.mean(0), a.std(0) + 1e-9
    an = np.c_[(a - m) / s, np.ones(len(a))]
    w = np.linalg.solve(an.T @ an + lam * np.eye(an.shape[1]), an.T @ b)
    return lambda z: np.c_[(z - m) / s, np.ones(len(z))] @ w


def stats(root, subject, real, n_files, rng):
    rows = [r for r in csv.DictReader(open(root / "variant_splits.csv"))
            if r["subject"] == subject and r["split"] == "train"]
    pick = rng.choice(len(rows), min(n_files, len(rows)), replace=False)
    data = [load(root / rows[i]["file"], "wrench_rnea_world") for i in pick]
    X = np.concatenate([d[0] for d in data]); Y = np.concatenate([d[1] for d in data])
    W = np.concatenate([d[2] for d in data])
    xr, yr, wr = real
    share = lambda a: a[:, 2] / (a[:, 2] + a[:, 8])
    xm, xs = X.mean(0), X.std(0) + 1e-9
    bank = ((X - xm) / xs)[rng.choice(len(X), min(30000, len(X)), replace=False)]
    q = ((xr - xm) / xs)[::20]
    nn = np.median(np.sqrt(((q[:, None] - bank[None]) ** 2).sum(-1).min(1)))
    lo, hi = np.percentile(Y[:, LEGS], .5, 0), np.percentile(Y[:, LEGS], 99.5, 0)
    outside = ((yr[:, LEGS] < lo) | (yr[:, LEGS] > hi)).mean() * 100
    half = len(yr) // 2
    pred = ridge(X, Y)(xr[half:])
    rmse = np.degrees(np.sqrt(((pred - yr[half:]) ** 2).mean(0)))[LEGS].mean()
    return dict(fz_share_sd=share(X).std(), fz_share_sd_real=share(xr).std(),
                total_fx_sd=W[:, 0].std(), total_fx_sd_real=wr[:, 0].std(),
                total_my_sd=W[:, 4].std(), total_my_sd_real=wr[:, 4].std(),
                nn_real=nn, real_outside_legs_pct=outside, ridge_same_subject_legs_deg=rmse)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a", type=Path, default=BILATERAL, help="dataset A (GRF2Kinematics_bilateral)")
    p.add_argument("--b", type=Path, required=True, help="dataset B (GRF2Kinematics_bilateral)")
    p.add_argument("--real-root", type=Path, default=REAL_REFS)
    p.add_argument("--n-files", type=int, default=60, help="variantes train tirees par sujet et par dataset")
    p.add_argument("--out", type=Path, default=None, help="CSV de sortie (optionnel)")
    args = p.parse_args()

    out = []
    for s in SUBJECTS:
        path, = sorted(args.real_root.glob(f"{s}_*_reference.npz"))
        with np.load(path) as d:
            real = (np.c_[d["grfm_left_world"], d["grfm_right_world"]].astype(float), d["q"][:, 7:].astype(float),
                    d["wrench_measured_world"].astype(float))
        for name, root in (("A", args.a), ("B", args.b)):
            r = stats(root, s, real, args.n_files, np.random.default_rng(0))
            out.append(dict(subject=s, dataset=name, **r))
            print(f"{s:9s} {name}: " + " ".join(f"{k}={v:.3f}" for k, v in r.items()), flush=True)
    df = pd.DataFrame(out)
    print(f"\nA = {args.a}\nB = {args.b}\n")
    print(df.groupby("dataset").mean(numeric_only=True).T.round(3).to_string())
    if args.out:
        df.to_csv(args.out, index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
