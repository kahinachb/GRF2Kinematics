"""Observabilite par DDL : quels angles les GRFM reelles permettent-elles de retrouver ?

Pour chaque sujet, sur son essai reel (DATA/GRF2Kine_real_refs_all) :
  * oracle    : Ridge entraine sur la 1re moitie de l'essai, teste sur la 2e. Memes entrees que le FM causal
                (GRFM au point pied, 12 canaux, divisees par le Fz total moyen de l'enregistrement, z-scorees),
                avec un historique causal (retards --lags, en frames, qui couvrent la fenetre W=100 du FM).
                La regularisation est choisie par DDL dans --lams, sur une validation interne a la 1re moitie
                (3 premiers quarts -> dernier quart), puis le Ridge est reentraine sur toute la 1re moitie :
                la 2e moitie ne sert jamais au reglage.
  * constante : moyenne de chaque angle sur la 1re moitie, predite a chaque frame de la 2e.
  * FM LOSO   : predictions existantes du FM causal sur l'essai reel du sujet tenu a l'ecart
                (results/fm_causal_bilateral/loso_<sujet>/window_<W>/predictions_<Sujet>_real.npz),
                restreintes a la meme 2e moitie.

Critere (decide, voir GLOSSARY.md « DDL observable ») : un DDL est observable si, sur au moins --min-subjects
sujets, RMSE oracle < --ratio x RMSE constante ET CC oracle > --min-cc. Les deux cotes d'une articulation
(R*/L*) sont traites ensemble : pour chaque sujet, on teste la moyenne du ratio et du CC des deux cotes, et la
paire recoit un seul statut (un squat est symetrique ; une difference G/D autour du seuil est du bruit).

Ce critere ne depend que des donnees, pas du FM. Il est optimiste (meme essai, squats repetes) : un DDL qui
echoue meme a cet oracle n'est pas predictible a partir des GRFM, quelle que soit la recette d'entrainement.
L'ecart RMSE FM - RMSE oracle sur les DDL observables sert a decider des nouvelles recettes (#11).

Sorties dans <results>/loso_tables/ : observability.csv (sujet x DDL), observability_summary.csv (par DDL),
observability.md.

Usage: python analysis/observability.py [--lags 0 10 25 50 75 99] [--lams 1e-2 1 1e2 1e4]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # racine du repo (paths, train_*)
from paths import FM_BILATERAL, REAL_REFS  # noqa: E402
from train_fm_causal_bilateral import load_real  # noqa: E402
from train_linear_christine_npz import JOINT_NAMES  # noqa: E402

SUBJECTS = ["Christine", "Jovana", "Jeremy", "Maria", "Serge", "Subject1", "Vincent"]
GROUPS = {"legs (12)": slice(0, 12), "upper body (17)": slice(12, 29), "all 29": slice(0, 29)}


def lagged(x, lags):
    """Historique causal : x[t - k] pour chaque retard k (les premieres frames repetent x[0])."""
    return np.concatenate([np.r_[np.repeat(x[:1], k, 0), x[:len(x) - k]] for k in lags], 1)


def ridge(a, b, lam):
    m, s = a.mean(0), a.std(0) + 1e-9
    an = np.c_[(a - m) / s, np.ones(len(a))]
    w = np.linalg.solve(an.T @ an + lam * np.eye(an.shape[1]), an.T @ b)
    return lambda x: np.c_[(x - m) / s, np.ones(len(x))] @ w


def oracle(x, y, lams):
    """Ridge avec lambda choisi par DDL (validation interne : 3 premiers quarts -> dernier quart de x, y),
    reentraine sur tout x, y. Renvoie la fonction de prediction et les lambdas retenus."""
    cut = int(0.75 * len(y))
    val = np.stack([((ridge(x[:cut], y[:cut], l)(x[cut:]) - y[cut:]) ** 2).mean(0) for l in lams])
    best = val.argmin(0)
    fits = {i: ridge(x, y, lams[i]) for i in np.unique(best)}
    cols = [np.flatnonzero(best == i) for i in fits]

    def predict(xt):
        out = np.empty((len(xt), y.shape[1]))
        for (i, f), c in zip(fits.items(), cols):
            out[:, c] = f(xt)[:, c]
        return out
    return predict, np.asarray(lams)[best]


def rmse_deg(p, t):
    return np.degrees(np.sqrt(((p - t) ** 2).mean(0)))


def cc(p, t):
    p, t = p - p.mean(0), t - t.mean(0)
    den = np.sqrt((p ** 2).sum(0) * (t ** 2).sum(0))
    return np.where(den > 0, (p * t).sum(0) / np.where(den > 0, den, 1), np.nan)


def subject_rows(s, args):
    x, y = load_real(args.real_root, s, "foot", True)
    x, y = x.astype(np.float64), y.astype(np.float64)
    half, start = len(y) // 2, max(args.lags)
    xl = lagged(x, args.lags)
    orc, lam = oracle(xl[start:half], y[start:half], args.lams)
    test = slice(half, None)
    p_orc, y_te = orc(xl[test]), y[test]
    p_const = np.broadcast_to(y[start:half].mean(0), y_te.shape)

    pred = args.results / f"loso_{s.lower()}" / f"window_{args.window}" / f"predictions_{s}_real.npz"
    with np.load(pred) as z:
        frames, q_pred, q_ref = z["frames"], z["q_pred"].astype(np.float64), z["q_ref"].astype(np.float64)
    assert np.allclose(q_ref, y[frames], atol=1e-5), f"{s}: q_ref des predictions FM != essai reel"
    keep = frames >= half
    p_fm, y_fm = q_pred[keep], q_ref[keep]

    r_orc, r_const, r_fm = rmse_deg(p_orc, y_te), rmse_deg(p_const, y_te), rmse_deg(p_fm, y_fm)
    return pd.DataFrame(dict(
        subject=s, dof=JOINT_NAMES, rmse_oracle_deg=r_orc, rmse_const_deg=r_const,
        ratio=r_orc / np.maximum(r_const, 1e-9), cc_oracle=cc(p_orc, y_te),
        rmse_fm_deg=r_fm, cc_fm=cc(p_fm, y_fm), gap_fm_oracle_deg=r_fm - r_orc,
        std_ref_deg=np.degrees(y_te.std(0)), lam_oracle=lam))


def joint_key(dof):
    """Nom commun aux deux cotes (Rknee_flex_ext, Lknee_flex_ext -> knee_flex_ext) ; inchange si pas de paire."""
    other = {"R": "L", "L": "R"}.get(dof[0], "") + dof[1:]
    return dof[1:] if other in JOINT_NAMES else dof


def summarize(df, args):
    df = df.assign(joint=df.dof.map(joint_key))
    pair = df.groupby(["subject", "joint"])[["ratio", "cc_oracle"]].transform("mean")
    df = df.assign(passes=(pair.ratio < args.ratio) & (pair.cc_oracle > args.min_cc))
    g = df.groupby("dof", sort=False)
    out = pd.DataFrame({
        "n_pass": g.passes.sum(),
        "observable": g.passes.sum() >= args.min_subjects,
        "median_ratio": g.ratio.median(),
        "median_cc_oracle": g.cc_oracle.median(),
        "rmse_const_deg": g.rmse_const_deg.mean(),
        "rmse_oracle_deg": g.rmse_oracle_deg.mean(),
        "rmse_fm_deg": g.rmse_fm_deg.mean(),
        "gap_fm_oracle_deg": g.gap_fm_oracle_deg.mean(),
        "median_cc_fm": g.cc_fm.median(),
    })
    return df, out


def md_table(summ, args):
    cols = ["n_pass", "observable", "median_ratio", "median_cc_oracle", "rmse_const_deg", "rmse_oracle_deg",
            "rmse_fm_deg", "gap_fm_oracle_deg", "median_cc_fm"]
    head = ["DoF", f"subjects passing (/{len(SUBJECTS)})", "observable", "median ratio oracle/const",
            "median CC oracle", "RMSE const (deg)", "RMSE oracle (deg)", "RMSE FM LOSO (deg)",
            "FM − oracle (deg)", "median CC FM"]
    lines = ["| " + " | ".join(head) + " |", "|---|" + "---:|" * (len(head) - 1)]
    for dof, r in summ[cols].iterrows():
        cells = [f"{int(r.n_pass)}", "**yes**" if r.observable else "no"] + \
                [f"{r[c]:.2f}" for c in cols[2:4]] + [f"{r[c]:.1f}" for c in cols[4:8]] + [f"{r.median_cc_fm:.2f}"]
        lines.append(f"| {dof} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def group_means(summ, obs):
    rows = []
    sets = dict(GROUPS)
    for name, sl in sets.items():
        sub = summ.iloc[sl]
        rows.append((name, sub))
    rows.append((f"observable ({int(obs.sum())})", summ[obs]))
    lines = ["| DoF set | RMSE const (deg) | RMSE oracle (deg) | RMSE FM LOSO (deg) | FM − oracle (deg) |",
             "|---|---:|---:|---:|---:|"]
    for name, sub in rows:
        lines.append(f"| {name} | {sub.rmse_const_deg.mean():.1f} | {sub.rmse_oracle_deg.mean():.1f} | "
                     f"{sub.rmse_fm_deg.mean():.1f} | {sub.gap_fm_oracle_deg.mean():.1f} |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--real-root", type=Path, default=REAL_REFS)
    p.add_argument("--results", type=Path, default=FM_BILATERAL)
    p.add_argument("--window", type=int, default=100, help="fenetre du FM dont on lit les predictions")
    p.add_argument("--lags", type=int, nargs="+", default=[0, 10, 25, 50, 75, 99])
    p.add_argument("--lams", type=float, nargs="+", default=[1e-2, 1e-1, 1, 1e1, 1e2, 1e3, 1e4],
                   help="grille de regularisation du Ridge oracle, choisie par DDL (validation interne)")
    p.add_argument("--ratio", type=float, default=0.7)
    p.add_argument("--min-cc", type=float, default=0.5)
    p.add_argument("--min-subjects", type=int, default=5)
    args = p.parse_args()

    df = pd.concat([subject_rows(s, args) for s in SUBJECTS], ignore_index=True)
    df, summ = summarize(df, args)
    obs = summ.observable.values

    out = args.results / "loso_tables"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "observability.csv", index=False, float_format="%.4f")
    summ.to_csv(out / "observability_summary.csv", float_format="%.4f")

    names = list(summ.index[obs])
    text = f"""# Observability of each DoF from the real GRFM

Script: `analysis/observability.py`. For each subject, on its real trial:
- **oracle**: Ridge trained on the 1st half, tested on the 2nd half; λ chosen per DoF in {args.lams} on an
  inner validation inside the 1st half (first three quarters → last quarter), then refit on the whole 1st half. Same inputs as the causal FM
  (12 foot GRFM channels divided by the mean total Fz, z-scored) with a causal history (lags {args.lags} frames).
- **const**: mean of each angle over the 1st half.
- **FM LOSO**: existing predictions of the causal FM (W = {args.window}) on the real trial of the held-out subject,
  restricted to the same 2nd half.

**Criterion**: a DoF is observable if, on at least {args.min_subjects} of {len(SUBJECTS)} subjects,
RMSE oracle < {args.ratio} × RMSE const **and** CC oracle > {args.min_cc}. Left and right sides of a joint are tested
together (per subject, mean ratio and mean CC of both sides) and share one status.

The oracle is optimistic (same trial, repeated squats): a DoF that fails even this oracle cannot be predicted from
the GRFM, whatever the training recipe.

## Result: {len(names)} observable DoF

{", ".join(f"`{n}`" for n in names)}

## Means per DoF set (over subjects)

{group_means(summ, obs)}

## Per DoF

RMSE values are means over the 7 subjects; ratio and CC are medians. "FM − oracle" is the gap that a better
training recipe could at most close on that DoF (#11).

{md_table(summ, args)}
"""
    (out / "observability.md").write_text(text)
    print(text)
    print(f"-> {out}/observability*.csv, observability.md")


if __name__ == "__main__":
    main()
