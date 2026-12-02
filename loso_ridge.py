"""Ridge GRFM -> angles en leave-one-subject-out sur le dataset synthetique 7 sujets.

Pour chaque sujet test S:
  * LOSO: Ridge entraine sur les variantes train des 6 autres sujets, teste sur
    l'essai reel complet de S (jamais vu: ni sa cinematique ni ses forces) et
    sur ses variantes synthetiques de test.
  * meme sujet: Ridge entraine sur les variantes train de S, teste sur la 2e
    moitie de l'essai reel de S (non independant: meme essai que la generation).
  * oracle: Ridge entraine sur la 1re moitie de l'essai reel de S, teste sur la 2e.

Entrees testees (12 canaux, deux pieds):
  * foot      : GRFM au point pied, brutes (N, N.m)
  * foot/BW   : GRFM au point pied divisees par le poids du sujet (yaml)
  * foot/BW+h : idem + historique causal (retards 0, 10, 25, 50 frames)
  * origin/BW : GRFM a l'origine monde divisees par le poids

Metriques: RMSE moyenne des 12 DDL des jambes (deg), RMSE et CC du genou droit,
RMSE moyenne des 29 DDL.

Usage: python loso_ridge.py [--stride 5] [--lam 1e-2]
"""
import argparse
import csv
from pathlib import Path

from paths import BILATERAL, REFERENCE_GRFM, RIDGE_BILATERAL, SUBJECTS_META

import numpy as np

SUBJECTS = {"Christine": "Trial110", "Jovana": "Trial111", "Jeremy": "Trial111", "Maria": "Trial114",
            "Serge": "Trial111", "Subject1": "Trial111", "Vincent": "Trial112"}
LEGS = np.r_[0:6, 23:29]  # dans q[:, 7:]: jambe G 0:6, jambe D 23:29
KNEE_R = 26
LAGS = (0, 10, 25, 50)
CONFIGS = {"foot": ("world", False, False), "foot/BW": ("world", True, False),
           "foot/BW+h": ("world", True, True), "origin/BW": ("origin_world", True, False)}


def weight_n(subject):
    for line in open(SUBJECTS_META / subject / f"{subject}.yaml"):
        if line.startswith("weight_kg"):
            return float(line.split(":")[1]) * 9.81
    raise KeyError(subject)


def features(z, conv, bw, hist):
    x = np.c_[z[f"grfm_left_{conv}"], z[f"grfm_right_{conv}"]].astype(np.float64)
    if bw is not None:
        x = x / bw
    if not hist:
        return x
    lagged = [np.r_[np.repeat(x[:1], k, 0), x[:len(x) - k]] for k in LAGS]
    return np.concatenate(lagged, 1)


def ridge(a, b, lam):
    m, s = a.mean(0), a.std(0) + 1e-9
    an = np.c_[(a - m) / s, np.ones(len(a))]
    w = np.linalg.solve(an.T @ an + lam * np.eye(an.shape[1]), an.T @ b)
    return lambda x: np.c_[(x - m) / s, np.ones(len(x))] @ w


def scores(p, t):
    rmse = np.degrees(np.sqrt(((p - t) ** 2).mean(0)))
    cc = np.corrcoef(p[:, KNEE_R], t[:, KNEE_R])[0, 1]
    return rmse[LEGS].mean(), rmse[KNEE_R], cc, rmse.mean()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stride", type=int, default=5, help="garde une frame synthetique sur N")
    ap.add_argument("--lam", type=float, default=1e-2)
    ap.add_argument("--n-test", type=int, default=10, help="variantes synthetiques de test par sujet")
    ap.add_argument("--data-root", type=Path, default=BILATERAL, help="variantes et variant_splits.csv")
    ap.add_argument("--ref-dir", type=Path, default=REFERENCE_GRFM, help="essais reels <Sujet>_<Essai>_grfm.npz")
    ap.add_argument("--out", type=Path, default=RIDGE_BILATERAL / "loso_ridge.csv")
    args = ap.parse_args()
    root = args.data_root
    rows = list(csv.DictReader(open(root / "variant_splits.csv")))
    skip = max(LAGS)

    data = {}
    for s, trial in SUBJECTS.items():
        bw = weight_n(s)
        files = {k: [root / r["file"] for r in rows if r["subject"] == s and r["split"] == k] for k in ("train", "test")}
        d = {"bw": bw}
        for split, fl in (("train", files["train"]), ("test", files["test"][:args.n_test])):
            X = {c: [] for c in CONFIGS}; Y = []
            for f in fl:
                with np.load(f, allow_pickle=False) as z:
                    sl = slice(skip, None, args.stride if split == "train" else 1)
                    for c, (conv, norm, hist) in CONFIGS.items():
                        X[c].append(features(z, conv, bw if norm else None, hist)[sl])
                    Y.append(z["q"][sl, 7:].astype(np.float64))
            d[split] = ({c: np.concatenate(v) for c, v in X.items()}, np.concatenate(Y))
        with np.load(args.ref_dir / f"{s}_{trial}_grfm.npz", allow_pickle=False) as z:
            d["real"] = ({c: features(z, conv, bw if norm else None, hist)[skip:]
                          for c, (conv, norm, hist) in CONFIGS.items()}, z["q"][skip:, 7:].astype(np.float64))
        data[s] = d
        print(f"charge {s}: {len(d['train'][1]):,} frames train, poids {bw:.0f} N", flush=True)

    out = []
    for c in CONFIGS:
        print(f"\n===== entree {c}  (RMSE jambes deg | genou D RMSE deg, CC | RMSE 29 DDL)")
        print(f"{'sujet test':10s} | {'LOSO -> reel complet':30s} | {'LOSO -> synth test':20s} | "
              f"{'meme sujet -> reel 2e moitie':30s} | {'oracle reel -> reel':20s}")
        for s in SUBJECTS:
            Xtr = np.concatenate([data[o]["train"][0][c] for o in SUBJECTS if o != s])
            Ytr = np.concatenate([data[o]["train"][1] for o in SUBJECTS if o != s])
            loso = ridge(Xtr, Ytr, args.lam)
            xr, yr = data[s]["real"][0][c], data[s]["real"][1]
            xs, ys = data[s]["test"][0][c], data[s]["test"][1]
            half = len(yr) // 2
            own = ridge(data[s]["train"][0][c], data[s]["train"][1], args.lam)
            orc = ridge(xr[:half], yr[:half], args.lam)
            r = {"loso_real": scores(loso(xr), yr), "loso_synth": scores(loso(xs), ys),
                 "own_real_half2": scores(own(xr[half:]), yr[half:]), "oracle_half2": scores(orc(xr[half:]), yr[half:])}
            fmt = lambda v: f"{v[0]:5.1f} | {v[1]:5.1f}, {v[2]:4.2f} | {v[3]:4.1f}"
            print(f"{s:10s} | {fmt(r['loso_real']):30s} | {r['loso_synth'][0]:5.1f}{'':15s} | "
                  f"{fmt(r['own_real_half2']):30s} | {r['oracle_half2'][0]:5.1f}")
            for k, v in r.items():
                out.append(dict(config=c, subject=s, eval=k, leg_rmse_deg=v[0], knee_r_rmse_deg=v[1],
                                knee_r_cc=v[2], all29_rmse_deg=v[3]))
        m = lambda k: np.mean([o["leg_rmse_deg"] for o in out if o["config"] == c and o["eval"] == k])
        print(f"{'moyenne':10s} | {m('loso_real'):5.1f}{'':25s} | {m('loso_synth'):5.1f}{'':15s} | "
              f"{m('own_real_half2'):5.1f}{'':25s} | {m('oracle_half2'):5.1f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader(); w.writerows(out)
    print(f"\n-> {args.out}")


if __name__ == "__main__":
    main()
