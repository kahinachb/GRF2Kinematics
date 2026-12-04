"""Ridge causal GRFM[t-W+1:t] -> q[t] en leave-one-subject-out, avec exactement le protocole du FM causal.

Meme protocole que train_fm_causal_bilateral.py (ticket #9) :
  * memes donnees et chargement (load_split / load_real du FM) : 12 GRFM, moments au point pied, divisees par le
    Fz total moyen de chaque enregistrement (--bw-normalize), 29 angles dans l'ordre canonique ;
  * memes folds : entrainement sur les variantes ``train`` des 6 autres sujets, z-score (entrees par canal, sorties)
    sur leurs frames d'entrainement ;
  * selection sur les variantes ``validation`` des 6 sujets d'entrainement : le lambda de la grille qui minimise
    la MSE (sorties z-scorees) sur la validation ; le sujet tenu a l'ecart n'intervient jamais ;
  * memes evaluations : variantes ``test`` du sujet tenu a l'ecart (a partir de la frame 199, une frame sur 5),
    son essai reel complet (a partir de la frame 199), 2e moitie, dernier tiers ; 2e moitie de l'essai reel des
    sujets d'entrainement ; memes metriques (metrics() du FM).

Entree : la fenetre causale de W frames, echantillonnee tous les --lag-step frames (W = 100, pas 5 : 20 retards x 12
canaux = 240 variables, plus une constante). W = 1 donne le Ridge instantane.

Le Ridge est resolu en forme close a partir des statistiques suffisantes (Z^T Z, Z = [entrees, 1, sorties])
accumulees par sujet sur toutes les frames : chaque fold et chaque lambda ne coutent qu'un produit de matrices.

Sorties au format des runs FM, lisibles par analysis/run_report.py, compare_loso_runs_detailed.py, eval_loso_fk.py :
  <results>/<tag>_<sujet>/{config.json, summary.csv}
  <results>/<tag>_<sujet>/window_<W>/{history.csv, metrics_per_dof_<Sujet>_<domaine>.csv, predictions_<Sujet>_real.npz}
history.csv a une ligne par lambda (colonne epoch = indice dans la grille, train_loss / val_loss = MSE z-scoree) ;
best_epoch de summary.csv = indice du lambda retenu.

Usage:
  python train_ridge_bilateral.py                          # W = 100, 7 folds -> results/ridge_bilateral/loso_ridge_<sujet>/
  python train_ridge_bilateral.py --window 1 --tag loso_ridge_w1
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from paths import BILATERAL, REAL_REFS, RIDGE_BILATERAL
from train_fm_causal_bilateral import ALL_SUBJECTS, JOINT_NAMES, load_real, load_split, metrics

N_IN = 12


def lagged(x, lags, start, stride=1):
    """Variables de la frame t : x[t - lag] pour chaque retard (ordre retard-major), t = start, start+stride, ..."""
    t = np.arange(start, len(x), stride)
    return x[t[:, None] - lags[None, :]].reshape(len(t), -1), t


def gram(recordings, lags, start):
    """Z^T Z (Z = [entrees retardees, 1, sorties], float64) sur toutes les frames t >= start des enregistrements."""
    g = 0.
    for x, y in recordings:
        f, t = lagged(x.astype(np.float64), lags, start)
        z = np.c_[f, np.ones(len(t)), y[t].astype(np.float64)]
        g = g + z.T @ z
    return g


def moments(recordings):
    """Somme, somme des carres et nombre de frames, entrees et sorties (pour le z-score du fold, comme le FM)."""
    x = np.concatenate([r[0] for r in recordings]).astype(np.float64)
    y = np.concatenate([r[1] for r in recordings]).astype(np.float64)
    return np.r_[x.sum(0), y.sum(0)], np.r_[(x ** 2).sum(0), (y ** 2).sum(0)], len(x)


def standardize(g, nl, stats):
    """Gram des donnees brutes -> Gram des donnees z-scorees (entrees par canal, repetees sur les retards)."""
    xm, xs, ym, ys = stats
    m, s = np.r_[np.tile(xm, nl), 0., ym], np.r_[np.tile(xs, nl), 1., ys]
    k = nl * N_IN  # indice de la colonne constante
    T = np.diag(1 / s)
    T[k, :] = -m / s
    T[k, k] = 1.
    return T.T @ g @ T


def solve(gz, nl, lam):
    """Ridge sur le Gram z-score : (X'X + lam N P) w = X'Y, constante non penalisee. Renvoie w et la MSE z-scoree."""
    k = nl * N_IN + 1
    xx, xy, yy, n = gz[:k, :k], gz[:k, k:], gz[k:, k:], gz[k - 1, k - 1]
    p = np.ones(k); p[-1] = 0.
    w = np.linalg.solve(xx + lam * n * np.diag(p), xy)
    return w, mse(gz, w)


def mse(gz, w):
    k = w.shape[0]
    xx, xy, yy, n = gz[:k, :k], gz[:k, k:], gz[k:, k:], gz[k - 1, k - 1]
    return float((np.trace(yy) - 2 * np.sum(w * xy) + np.sum(w * (xx @ w))) / (n * w.shape[1]))


def predict(w, x, lags, stats, start, stride=1):
    xm, xs, ym, ys = stats
    f, t = lagged(((x - xm) / xs).astype(np.float64), lags, start, stride)
    return (np.c_[f, np.ones(len(t))] @ w) * ys + ym, t


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, default=BILATERAL)
    ap.add_argument("--real-root", type=Path, default=REAL_REFS)
    ap.add_argument("--results", type=Path, default=RIDGE_BILATERAL)
    ap.add_argument("--tag", default="loso_ridge")
    ap.add_argument("--test-subjects", nargs="+", default=ALL_SUBJECTS, choices=ALL_SUBJECTS)
    ap.add_argument("--window", type=int, default=100)
    ap.add_argument("--lag-step", type=int, default=5, help="un retard tous les N frames dans la fenetre")
    ap.add_argument("--lams", type=float, nargs="+", default=list(np.logspace(-10, 0, 21)),
                    help="grille de lambda (relatif au nombre de frames, variables z-scorees)")
    ap.add_argument("--moment", choices=["foot", "origin"], default="foot")
    ap.add_argument("--bw-normalize", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--eval-stride", type=int, default=5, help="stride sur les variantes synth de test (comme le FM)")
    ap.add_argument("--first-eval-frame", type=int, default=199)
    args = ap.parse_args()
    W = args.window
    lags = np.arange(0, W, args.lag_step)
    nl, start = len(lags), W - 1

    data = load_split(args.data_root, ALL_SUBJECTS, args.moment, args.bw_normalize)
    reals = {s: load_real(args.real_root, s, args.moment, args.bw_normalize) for s in ALL_SUBJECTS}
    print(f"W={W}, {nl} retards x {N_IN} canaux ; Gram par sujet...", flush=True)
    G = {(sp, s): gram(data[(sp, s)], lags, start) for s in ALL_SUBJECTS for sp in ("train", "validation")}
    MOM = {s: moments(data[("train", s)]) for s in ALL_SUBJECTS}

    for test in args.test_subjects:
        train = [s for s in ALL_SUBJECTS if s != test]
        s1 = sum(MOM[s][0] for s in train); s2 = sum(MOM[s][1] for s in train); n = sum(MOM[s][2] for s in train)
        mean = s1 / n; std = np.sqrt(np.maximum(s2 / n - mean ** 2, 0)) + 1e-6  # comme X.std(0) + 1e-6 du FM
        stats = (mean[:N_IN], std[:N_IN], mean[N_IN:], std[N_IN:])
        g_tr = standardize(sum(G[("train", s)] for s in train), nl, stats)
        g_va = standardize(sum(G[("validation", s)] for s in train), nl, stats)

        history, best = [], None
        for i, lam in enumerate(args.lams):
            w, tl = solve(g_tr, nl, lam)
            vl = mse(g_va, w)
            history.append(dict(epoch=i, lam=lam, train_loss=tl, val_loss=vl))
            if best is None or vl < best[2]:
                best = (i, w, vl)
        ib, w, _ = best

        fold = args.results / f"{args.tag}_{test.lower()}"
        out = fold / f"window_{W}"
        out.mkdir(parents=True, exist_ok=True)
        with (out / "history.csv").open("w", newline="") as f:
            wr = csv.DictWriter(f, list(history[0])); wr.writeheader(); wr.writerows(history)
        (fold / "config.json").write_text(json.dumps(
            {**{k: str(v) for k, v in vars(args).items()}, "test_subject": test, "subjects": str(train),
             "lags": str(lags.tolist()), "best_lam": args.lams[ib]}, indent=1))

        evals = {(test, "synth_test"): (data[("test", test)], args.eval_stride, lambda n_: args.first_eval_frame),
                 (test, "real_full"): ([reals[test]], 1, lambda n_: args.first_eval_frame),
                 (test, "real_2nd_half"): ([reals[test]], 1, lambda n_: int(n_ * .5)),
                 (test, "real_last_third"): ([reals[test]], 1, lambda n_: int(n_ * (1 - 1 / 3)))}
        for s in train:
            evals[(s, "real_2nd_half")] = ([reals[s]], 1, lambda n_: int(n_ * .5))
        rows = []
        for (s, dom), (recs, stride, first) in evals.items():
            refs, preds = [], []
            for x, y in recs:
                p, t = predict(w, x, lags, stats, max(start, first(len(x))), stride)
                refs.append(y[t]); preds.append(p)
                if dom == "real_full":
                    np.savez(out / f"predictions_{s}_real.npz", q_ref=y[t], q_pred=p.astype(np.float32), frames=t,
                             joint_names=np.array(JOINT_NAMES))
            rmse, cc, summ = metrics(np.concatenate(refs), np.concatenate(preds), 0., 1.)
            with (out / f"metrics_per_dof_{s}_{dom}.csv").open("w", newline="") as f:
                wr = csv.writer(f); wr.writerow(["dof", "rmse_deg", "cc"]); wr.writerows(zip(JOINT_NAMES, rmse, cc))
            rows.append(dict(window=W, subject=s, role="test" if s == test else "train", domain=dom, best_epoch=ib,
                             **summ))
        with (fold / "summary.csv").open("w", newline="") as f:
            wr = csv.DictWriter(f, list(rows[0])); wr.writeheader(); wr.writerows(rows)
        r = {d: x for x in rows if x["subject"] == test for d in [x["domain"]]}
        print(f"{test:9s} lambda={args.lams[ib]:.0e} (val {history[ib]['val_loss']:.4f}) | "
              f"reel: jambes {r['real_full']['rmse_legs']:.2f} genouD {r['real_full']['rmse_rknee']:.2f} "
              f"29 {r['real_full']['rmse_all']:.2f} | synth: jambes {r['synth_test']['rmse_legs']:.2f}", flush=True)
    print(f"-> {args.results}/{args.tag}_<sujet>/")


if __name__ == "__main__":
    main()
