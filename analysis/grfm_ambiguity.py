"""Les donnees synthetiques contiennent-elles de l'ambiguite GRFM -> posture ? (#19, sans modele)

Si le FM s'effondre sur une sortie quasi deterministe (tirages ~0,7 deg d'ecart-type, cf. fm_uncertainty.py), est-ce
parce que les donnees d'entrainement n'ont qu'une posture par fenetre de GRFM, ou parce que le FM n'apprend pas une
ambiguite qui existe ?

Fenetres : W = 100 frames de GRFM (memes entrees que le FM : moment au pied, normalisees par le poids du corps),
sous-echantillonnees tous les --lag-step frames puis z-scorees par canal. Base : toutes les fenetres du split train des
7 sujets, une fin de fenetre toutes les --stride frames.

Pour chaque fenetre requete (--queries par sujet), distance minimale a chacune des autres variantes (la plus proche
fenetre de chaque variante), puis les k variantes les plus proches (--k), en excluant la variante de la requete :
  * dispersion conditionnelle empirique : ecart-type des postures des k voisins (deg), par DDL. C'est l'ambiguite
    contenue dans les donnees, a comparer a l'ecart-type des tirages du FM ;
  * ecart requete - plus proche voisin (RMS, deg) ;
  * references : memes mesures pour k variantes tirees au hasard (dispersion marginale), et voisins restreints aux
    autres sujets.
Puis, pour l'essai reel de chaque sujet (fold LOSO) : plus proche voisin dans la base des 6 autres sujets ; distance
GRFM rapportee a celle des requetes synthetiques (hors distribution ?) et erreur d'un k-NN (moyenne des k voisins).

Sorties : results/fm_causal_bilateral/loso_tables/grfm_ambiguity.md (+ .csv par DDL).

Usage: python analysis/grfm_ambiguity.py [--queries 300] [--k 10]
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import BILATERAL, FM_BILATERAL, REAL_REFS  # noqa: E402
from train_fm_causal_bilateral import ALL_SUBJECTS, load_real, to_xy  # noqa: E402
from train_linear_christine_npz import JOINT_NAMES  # noqa: E402

SETS = {"legs (12)": slice(0, 12), "upper body (17)": slice(12, 29), "all 29": slice(0, 29)}


def windows(x, y, W, lag_step, stride):
    """(fins de fenetre, features (n, W/lag_step * 12), postures (n, 29))."""
    ends = np.arange(W - 1, len(x), stride)
    lags = np.arange(-W + 1, 1, lag_step) + (lag_step - 1)  # se termine a 0
    return x[ends[:, None] + lags].reshape(len(ends), -1), y[ends]


def nearest_per_variant(q, db, vid, n_var, chunk=64):
    """Distance minimale de chaque requete a chaque variante, et indice de la fenetre atteignant ce minimum."""
    dmin = torch.full((len(q), n_var), np.inf); amin = torch.zeros((len(q), n_var), dtype=torch.long)
    vid_t = torch.from_numpy(vid)
    for i in range(0, len(q), chunk):
        d = torch.cdist(q[i:i + chunk], db)  # (c, N)
        order = torch.argsort(d, dim=1)  # pour garder l'indice de la fenetre la plus proche par variante
        ds = torch.gather(d, 1, order); vs = vid_t[order]
        # premiere occurrence de chaque variante dans l'ordre croissant = sa fenetre la plus proche
        for r in range(len(ds)):
            first = np.unique(vs[r].numpy(), return_index=True)[1]
            v = vs[r, first]; dmin[i + r, v] = ds[r, first]; amin[i + r, v] = order[r, first]
    return dmin, amin


def rms(a, axis=None):
    return np.sqrt(np.mean(a ** 2, axis=axis))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, default=BILATERAL)
    p.add_argument("--real-root", type=Path, default=REAL_REFS)
    p.add_argument("--out", type=Path, default=FM_BILATERAL / "loso_tables")
    p.add_argument("--window", type=int, default=100)
    p.add_argument("--lag-step", type=int, default=10)
    p.add_argument("--stride", type=int, default=20)
    p.add_argument("--queries", type=int, default=300, help="fenetres requetes par sujet")
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    rows = [r for r in csv.DictReader(open(args.data_root / "variant_splits.csv")) if r["split"] == "train"]
    F, Y, V, S = [], [], [], []
    for v, r in enumerate(rows):
        with np.load(args.data_root / r["file"]) as z:
            x, y = to_xy(z, "grfm_", "foot", True)
        f, yy = windows(x, y, args.window, args.lag_step, args.stride)
        F.append(f); Y.append(yy); V.append(np.full(len(f), v)); S.append(np.full(len(f), ALL_SUBJECTS.index(r["subject"])))
        if v % 350 == 349:
            print(f"charge {r['subject']}", flush=True)
    F, Y, V, S = np.concatenate(F), np.degrees(np.concatenate(Y)), np.concatenate(V), np.concatenate(S)
    var_subj = np.array([ALL_SUBJECTS.index(r["subject"]) for r in rows])
    n_var = len(rows)
    mu, sd = F.mean(0), F.std(0) + 1e-8
    db = torch.from_numpy((F - mu) / sd).float()
    print(f"base : {len(F)} fenetres, {n_var} variantes, {F.shape[1]} dims", flush=True)

    # ---------------- requetes synthetiques
    q_idx = np.concatenate([rng.choice(np.flatnonzero(S == s), args.queries, replace=False) for s in range(7)])
    dmin, amin = nearest_per_variant(db[q_idx], db, V, n_var)
    dmin[torch.arange(len(q_idx)), torch.from_numpy(V[q_idx])] = np.inf  # exclure la variante de la requete
    dim_norm = np.sqrt(F.shape[1])  # distance rapportee en z-score RMS par dimension

    def neigh(mask_other_subject):
        d = dmin.clone()
        if mask_other_subject:
            d[torch.from_numpy(var_subj[None, :] == S[q_idx][:, None])] = np.inf
        dk, vk = torch.topk(d, args.k, largest=False)
        wk = torch.gather(amin, 1, vk).numpy()
        return dk.numpy() / dim_norm, Y[wk]  # (Q, k), (Q, k, 29)

    res = {}
    for name, other in [("any subject", False), ("other subjects", True)]:
        dk, yk = neigh(other)
        res[name] = dict(d1=dk[:, 0], dk=dk[:, -1], spread=yk.std(1, ddof=1), nn_diff=np.abs(yk[:, 0] - Y[q_idx]),
                         knn_err=np.abs(yk.mean(1) - Y[q_idx]))
    rnd = Y[rng.integers(0, len(Y), (len(q_idx), args.k))]
    res["random windows"] = dict(spread=rnd.std(1, ddof=1), nn_diff=np.abs(rnd[:, 0] - Y[q_idx]))
    # repere de distance : deux fenetres prises au hasard
    a, b = rng.integers(0, len(F), (2, 5000))
    d_rand = (db[a] - db[b]).norm(dim=1).numpy() / dim_norm

    # ---------------- essais reels (LOSO : base = 6 autres sujets)
    real_rows = []
    for s_i, s in enumerate(ALL_SUBJECTS):
        x, y = load_real(args.real_root, s, "foot", True)
        f, yy = windows(x, y, args.window, args.lag_step, args.stride)
        keep = np.flatnonzero(S != s_i)
        sub_db, sub_v = db[keep], V[keep]
        q = torch.from_numpy((f - mu) / sd).float()
        dm, am = nearest_per_variant(q, sub_db, sub_v, n_var)
        dk, vk = torch.topk(dm, args.k, largest=False)
        yk = Y[keep][torch.gather(am, 1, vk).numpy()]
        yy = np.degrees(yy)
        real_rows.append(dict(subject=s, d1=np.median(dk[:, 0].numpy()) / dim_norm,
                              knn_err=rms(yk.mean(1) - yy, axis=0), spread=yk.std(1, ddof=1).mean(0)))
        print(f"reel {s}: d1 median {real_rows[-1]['d1']:.2f}", flush=True)

    # ---------------- tables
    per_dof = pd.DataFrame({"dof": JOINT_NAMES})
    for name, r in res.items():
        per_dof[f"spread {name}"] = r["spread"].mean(0)
        per_dof[f"nn diff {name}"] = rms(r["nn_diff"], axis=0)
    per_dof["kNN err synth (any)"] = rms(res["any subject"]["knn_err"], axis=0)
    per_dof["kNN err real"] = np.mean([r["knn_err"] for r in real_rows], axis=0)
    per_dof["spread real kNN"] = np.mean([r["spread"] for r in real_rows], axis=0)
    fm = FM_BILATERAL / "loso_tables" / "fm_uncertainty.csv"
    if fm.exists():
        u = pd.read_csv(fm).groupby("dof", sort=False)[["std", "rmse"]].mean()
        per_dof["FM std (real)"] = u.loc[JOINT_NAMES, "std"].to_numpy()
        per_dof["FM RMSE (real)"] = u.loc[JOINT_NAMES, "rmse"].to_numpy()
    per_dof.to_csv(args.out / "grfm_ambiguity.csv", index=False, float_format="%.3f")

    cols = [c for c in per_dof.columns if c != "dof"]
    reg = ["| DoF set | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
    for n, sl in SETS.items():
        reg.append(f"| {n} | " + " | ".join(f"{per_dof[c].iloc[sl].mean():.2f}" for c in cols) + " |")
    dof_t = ["| DoF | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
    dof_t += [f"| {r.dof} | " + " | ".join(f"{r[c]:.2f}" for c in cols) + " |" for _, r in per_dof.iterrows()]
    q = lambda a: f"{np.median(a):.2f} [{np.quantile(a, .1):.2f}, {np.quantile(a, .9):.2f}]"
    dist = ["| Pairs | distance (median [p10, p90]) |", "|---|---|",
            f"| query - nearest other variant, any subject | {q(res['any subject']['d1'])} |",
            f"| query - {args.k}th nearest variant, any subject | {q(res['any subject']['dk'])} |",
            f"| query - nearest variant, other subjects | {q(res['other subjects']['d1'])} |",
            f"| two random windows | {q(d_rand)} |"]
    dist += [f"| real {r['subject']} - nearest variant of the 6 other subjects (median) | {r['d1']:.2f} |"
             for r in real_rows]
    text = f"""# Is there GRFM -> posture ambiguity in the synthetic training data?

Script: `analysis/grfm_ambiguity.py`. Train split of the original dataset (7 subjects x 350 variants). Windows of
W = {args.window} frames of GRFM (FM inputs: foot moments, body-weight normalised), one lag every {args.lag_step}
frames, z-scored per dimension; one window end every {args.stride} frames. {args.queries} query windows per subject.
For each query, the closest window of every other variant, then the {args.k} closest variants (the query's own
variant excluded). Angles in degrees. Distances: RMS z-score per dimension.

- **spread**: standard deviation of the posture over the {args.k} neighbours, i.e. the empirical conditional spread
  of the posture given the GRFM window in the data. Compare with **FM std**, the spread of the FM samples
  (`fm_uncertainty.py`, real trials).
- **nn diff**: RMS difference between the query posture and its nearest neighbour's.
- **random windows**: the same for {args.k} random windows (marginal spread of the posture).
- **kNN err**: RMS error of the mean posture of the {args.k} neighbours, synthetic queries and real trials (LOSO:
  neighbours among the 6 other subjects).

## Distances

{chr(10).join(dist)}

## Per DoF set (mean over DoF)

{chr(10).join(reg)}

## Per DoF

{chr(10).join(dof_t)}
"""
    (args.out / "grfm_ambiguity.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
