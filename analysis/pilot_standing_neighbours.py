"""Les GRFM reelles en position debout ressemblent-elles aux frames des squats « pilot » (#20) ?

Pour chaque sujet tenu a l'ecart : ses frames reelles debout (genou droit mesure < 15 deg, une frame sur 5 a partir de
la frame 199) sont comparees aux frames d'entrainement des 6 autres sujets, 35 variantes pilot et 35 variantes
originales tirees au hasard par sujet (une frame sur 5 a partir de la frame 99). Distance euclidienne sur les 12 canaux
GRFM normalises par le poids du corps, z-scores sur l'union des deux ensembles.

Sorties par sujet : part des frames debout dont le plus proche voisin est une frame pilot (plutot qu'originale), genou
droit median de ces voisins pilot et originaux, distances medianes ; puis la correlation de Spearman entre cette part et
l'evolution de l'erreur debout (pilot_comparison.csv), si ce fichier existe.

Usage:
  python analysis/pilot_standing_neighbours.py
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # racine du repo
from paths import FM_BILATERAL, PILOT_WEIGHTED, REAL_REFS  # noqa: E402
from train_fm_causal_bilateral import ALL_SUBJECTS, load_real, to_xy  # noqa: E402
from train_linear_christine_npz import JOINT_NAMES  # noqa: E402


def frames(root, rows, first=99, step=5):
    X, K = [], []
    for r in rows:
        with np.load(root / r["file"]) as z:
            x, _ = to_xy(z, "grfm_", "foot", True)
            k = np.degrees(z["q"][:, json.loads(str(z["q_columns_json"])).index("Rknee_flex_ext")])
        X.append(x[first::step]); K.append(k[first::step])
    return np.concatenate(X), np.concatenate(K)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, default=PILOT_WEIGHTED)
    p.add_argument("--real-root", type=Path, default=REAL_REFS)
    p.add_argument("--comparison", type=Path, default=FM_BILATERAL / "loso_pilot_tables" / "pilot_comparison.csv")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)
    rows = [r for r in csv.DictReader(open(args.data_root / "variant_splits.csv")) if r["split"] == "train"]

    train = {}
    for s in ALL_SUBJECTS:
        pil = [r for r in rows if r["subject"] == s and r["source"] == "pilot"]
        ori = [r for r in rows if r["subject"] == s and r["source"] == "original"]
        ori = [ori[i] for i in rng.choice(len(ori), len(pil), replace=False)]
        train[s] = frames(args.data_root, pil), frames(args.data_root, ori)

    out = []
    for s in ALL_SUBJECTS:
        x, y = load_real(args.real_root, s, "foot", True)
        knee = np.degrees(y[:, JOINT_NAMES.index("Rknee_flex_ext")])
        x, knee = x[199::5], knee[199::5]
        st = knee < 15
        others = [o for o in ALL_SUBJECTS if o != s]
        XP, KP = (np.concatenate(a) for a in zip(*[train[o][0] for o in others]))
        XO, KO = (np.concatenate(a) for a in zip(*[train[o][1] for o in others]))
        both = np.r_[XP, XO]
        m, sd = both.mean(0), both.std(0) + 1e-9
        dp, ip = cKDTree((XP - m) / sd).query((x[st] - m) / sd)
        do, io = cKDTree((XO - m) / sd).query((x[st] - m) / sd)
        out.append(dict(subject=s, share_nearest_pilot=np.mean(dp < do), nn_pilot_knee_med=np.median(KP[ip]),
                        nn_original_knee_med=np.median(KO[io]), dist_pilot_med=np.median(dp),
                        dist_original_med=np.median(do)))
    t = pd.DataFrame(out)
    print(t.to_string(index=False, float_format="%.2f"))
    if args.comparison.exists():
        c = pd.read_csv(args.comparison).set_index("subject")
        d = c.loc[t.subject, "standing_6_flexions_difference"].to_numpy()
        r = spearmanr(t.share_nearest_pilot, d)
        print(f"Spearman(share nearest pilot, change of standing RMSE) = {r.statistic:.2f} (p = {r.pvalue:.2f})")


if __name__ == "__main__":
    main()
