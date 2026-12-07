"""FM causal LOSO : la dispersion des tirages indique-t-elle l'erreur ? (checkpoints existants, sans reentrainer)

Pour chaque fold (sujet tenu a l'ecart S), N tirages par frame sur l'essai reel de S (a partir de
--first-eval-frame), comme analysis/fm_multisample.py. Prediction = moyenne des N tirages ; incertitude = ecart-type
des N tirages, par frame et par DDL.

Mesures, par DDL puis par ensemble (jambes, haut du corps, 29, DDL observables) :
  * std moyen des tirages (deg) et RMSE de la moyenne (deg) ; rapport std / RMSE (1 = incertitude a la bonne echelle,
    << 1 = modele trop sur de lui) ;
  * couverture : part des frames ou la reference tombe dans [min, max] des N tirages. Si la reference etait un
    tirage de plus de la meme loi, elle vaudrait (N - 1) / (N + 1) (90,5 % pour N = 20) ;
  * Spearman, sur les frames, entre std et |erreur| : la dispersion suit-elle l'erreur dans le temps ?
  * |erreur| moyenne dans les 20 % de frames les plus incertaines / dans les 20 % les moins incertaines
    (1 = la dispersion ne trie pas les frames) ;
  * entre sujets : Spearman, sur les 7 folds, entre std moyen et RMSE (le modele sait-il quel sujet il predit mal ?).

Sorties : <results>/loso_tables/fm_uncertainty.csv (fold x DDL), fm_uncertainty.md.

Usage: python analysis/fm_uncertainty.py [--n 20] [--subjects Christine Jovana]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fm_multisample import GROUPS, SUBJECTS, contexts, sample  # noqa: E402
from paths import FM_BILATERAL, REAL_REFS  # noqa: E402
from train_fm_causal_bilateral import Frames, load_real  # noqa: E402
from train_fm_causal_windows_christine_npz import CausalFlowModel  # noqa: E402
from train_linear_christine_npz import JOINT_NAMES  # noqa: E402


def fold(s, args):
    d = args.results / f"loso_{s.lower()}" / f"window_{args.window}"
    ckpt = torch.load(d / "best.pth", map_location="cpu", weights_only=False)
    a = ckpt["args"]
    xm, xs, ym, ys = (np.asarray(ckpt["stats"][k], dtype=np.float32) for k in ("xm", "xs", "ym", "ys"))
    model = CausalFlowModel(ckpt["window"], int(a["dim"]), int(a["heads"]), int(a["layers"]), out_dim=len(ym))
    model.load_state_dict(ckpt["model"]); model.eval()
    real = load_real(args.real_root, s, a["moment"], bool(a["bw_normalize"]))
    frames = Frames([real], ckpt["window"], (xm, xs, ym, ys), torch.device("cpu"), args.first_eval_frame)
    ctx, ref = contexts(model, frames, args.batch_size)
    gen = torch.Generator().manual_seed(args.seed)
    draws = np.degrees(sample(model, ctx, args.n, args.steps, gen).numpy() * ys + ym)   # (N, T, 29), deg
    ref = np.degrees(ref.numpy() * ys + ym)

    pred, std = draws.mean(0), draws.std(0, ddof=1)
    err = np.abs(pred - ref)
    cover = (ref >= draws.min(0)) & (ref <= draws.max(0))
    rows = []
    for j, name in enumerate(JOINT_NAMES):
        lo, hi = np.quantile(std[:, j], [.2, .8])
        rho = spearmanr(std[:, j], err[:, j]).statistic if std[:, j].std() > 0 else np.nan
        rows.append(dict(fold=s, dof=name, std=std[:, j].mean(), rmse=np.sqrt((err[:, j] ** 2).mean()),
                         coverage=cover[:, j].mean(), spearman=rho,
                         err_top20=err[std[:, j] >= hi, j].mean(), err_bot20=err[std[:, j] <= lo, j].mean()))
    out = pd.DataFrame(rows)
    legs = out.iloc[:12]
    print(f"{s:9s} legs: std {legs['std'].mean():.2f} rmse {legs.rmse.mean():.2f} "
          f"cover {legs.coverage.mean():.0%} rho {legs.spearman.mean():.2f} "
          f"top/bot {(legs.err_top20 / legs.err_bot20).mean():.2f}", flush=True)
    return out


def summary_md(df, sets, args):
    ideal = (args.n - 1) / (args.n + 1)
    lines = ["| DoF set | std of draws (deg) | RMSE of mean (deg) | std / RMSE | coverage [min, max] | "
             "Spearman std vs abs(err), frames | err top 20 % std / bottom 20 % | Spearman std vs RMSE, folds |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, idx in sets.items():
        sub = df[df.dof.isin([JOINT_NAMES[i] for i in idx])].copy()
        sub["ratio"] = sub.err_top20 / sub.err_bot20
        per = sub.groupby("fold")[["std", "rmse", "coverage", "spearman", "ratio"]].mean()
        m = per.mean()
        rho_f = spearmanr(per["std"], per.rmse).statistic
        lines.append(f"| {name} | {m['std']:.2f} | {m.rmse:.2f} | {m['std'] / m.rmse:.2f} | {m.coverage:.0%} | "
                     f"{m.spearman:.2f} | {m.ratio:.2f} | {rho_f:.2f} |")
    per_fold = df[df.dof.isin(JOINT_NAMES[:12])].groupby("fold")[["std", "rmse", "coverage", "spearman"]].mean()
    fl = ["| Held-out subject | std (deg) | RMSE (deg) | coverage | Spearman frames |", "|---|---:|---:|---:|---:|"]
    fl += [f"| {s} | {r['std']:.2f} | {r.rmse:.2f} | {r.coverage:.0%} | {r.spearman:.2f} |"
           for s, r in per_fold.sort_values("rmse").iterrows()]
    dof = df.groupby("dof", sort=False)[["std", "rmse", "coverage", "spearman"]].mean()
    dl = ["| DoF | std (deg) | RMSE (deg) | coverage | Spearman frames |", "|---|---:|---:|---:|---:|"]
    dl += [f"| {d} | {r['std']:.2f} | {r.rmse:.2f} | {r.coverage:.0%} | {r.spearman:.2f} |" for d, r in dof.iterrows()]
    return f"""# Causal FM, LOSO: does the spread of the samples track the error?

Script: `analysis/fm_uncertainty.py`. Existing LOSO checkpoints (W = {args.window}), no retraining. Real trial of the
held-out subject, from frame {args.first_eval_frame}. N = {args.n} samples per frame (Heun, {args.steps} steps,
seed {args.seed}); prediction = mean of the samples, uncertainty = their standard deviation. Means over DoF of the set
and over the 7 folds.

- std / RMSE: 1 = the spread has the scale of the error; << 1 = overconfident.
- coverage: share of frames where the reference lies in [min, max] of the samples; {ideal:.1%} if the reference
  were one more sample of the same distribution.
- Spearman, frames: rank correlation over time between the std and the absolute error of the mean, per DoF and fold.
- err top / bottom: mean absolute error on the 20 % most uncertain frames over the 20 % least uncertain ones
  (1 = the spread does not sort frames).
- Spearman, folds: over the 7 held-out subjects, mean std vs RMSE (does the model know which subject it predicts
  badly?).

## Per DoF set

{chr(10).join(lines)}

## Legs (12) per fold, sorted by RMSE

{chr(10).join(fl)}

## Per DoF (mean over folds)

{chr(10).join(dl)}
"""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=FM_BILATERAL)
    p.add_argument("--real-root", type=Path, default=REAL_REFS)
    p.add_argument("--subjects", nargs="+", default=SUBJECTS, choices=SUBJECTS)
    p.add_argument("--window", type=int, default=100)
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--first-eval-frame", type=int, default=199)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    summ = args.results / "loso_tables" / "observability_summary.csv"
    obs = pd.read_csv(summ, index_col=0).observable
    sets = dict(GROUPS)
    sets[f"observable ({int(obs.sum())})"] = [JOINT_NAMES.index(d) for d in obs[obs].index]

    df = pd.concat([fold(s, args) for s in args.subjects], ignore_index=True)
    out = args.results / "loso_tables"
    df.to_csv(out / "fm_uncertainty.csv", index=False, float_format="%.4f")
    text = summary_md(df, sets, args)
    (out / "fm_uncertainty.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
