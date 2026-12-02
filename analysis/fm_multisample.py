"""FM causal LOSO : moyenne de N tirages par frame, sur les checkpoints existants (sans reentrainer).

Pour chaque fold (sujet tenu a l'ecart S), charge results/fm_causal_bilateral/loso_<s>/window_<W>/best.pth et
predit l'essai reel complet de S (a partir de --first-eval-frame, comme le rapport LOSO) avec N tirages par frame,
agreges par la moyenne, pour N dans --ns. Les tirages sont emboites : la moyenne pour N=5 utilise les 5 premiers
des 20 tirages, etc.

Le contexte GRFM est encode une seule fois par frame ; seuls le bruit et le petit reseau de vitesse sont repetes.
En mode eval (sans dropout) c'est exactement le meme calcul que model(x, t, condition).

Mesures, par DDL puis par ensemble (jambes, haut du corps, 29, DDL observables de observability_summary.csv) :
  * RMSE (deg) et CC ;
  * rugosite : moyenne de |q[t+1] - q[t]| (deg/frame), predite et de reference ; un rapport > 1 signifie une
    prediction plus agitee que le mouvement reel.

Sorties : <results>/loso_tables/fm_multisample.csv (fold x N x DDL), fm_multisample.md, et pour chaque fold et
chaque N, loso_<s>/window_<W>/predictions_<S>_real_n<N>.npz (memes champs que predictions_<S>_real.npz).

Usage: python analysis/fm_multisample.py [--ns 1 5 10 20] [--subjects Christine Jovana]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # racine du repo (paths, train_*)
from paths import FM_BILATERAL, REAL_REFS  # noqa: E402
from train_fm_causal_bilateral import Frames, load_real  # noqa: E402
from train_fm_causal_windows_christine_npz import CausalFlowModel  # noqa: E402
from train_linear_christine_npz import JOINT_NAMES, correlation_columns  # noqa: E402

SUBJECTS = ["Christine", "Jovana", "Jeremy", "Maria", "Serge", "Subject1", "Vincent"]
GROUPS = {"legs (12)": list(range(12)), "upper body (17)": list(range(12, 29)), "all 29": list(range(29))}


@torch.no_grad()
def contexts(model, frames, batch_size):
    out, refs = [], []
    for cond, target in frames.iterate(batch_size):
        memory = model.encoder(model.cond_in(cond) + model.pos[:, :cond.shape[1]])
        out.append(memory[:, -1]); refs.append(target)
    return torch.cat(out), torch.cat(refs)


@torch.no_grad()
def sample(model, context, n, steps, gen):
    """n tirages par frame, integration de Heun ; renvoie (n, T, out_dim) en espace z-score."""
    T = len(context)
    ctx = context.repeat(n, 1)
    x = torch.randn((n * T, model.out_dim), generator=gen)
    v = lambda x, t: model.out(torch.cat((model.x_in(x), model.time(t), ctx), dim=1))
    dt = 1 / steps
    for i in range(steps):
        t0 = torch.full((len(x),), i / steps); t1 = torch.full((len(x),), (i + 1) / steps)
        v0 = v(x, t0)
        x = x + .5 * dt * (v0 + v(x + dt * v0, t1))
    return x.view(n, T, -1)


def fold(s, args, observable):
    d = args.results / f"loso_{s.lower()}" / f"window_{args.window}"
    ckpt = torch.load(d / "best.pth", map_location="cpu", weights_only=False)
    a = ckpt["args"]
    xm, xs, ym, ys = (np.asarray(ckpt["stats"][k], dtype=np.float32) for k in ("xm", "xs", "ym", "ys"))
    model = CausalFlowModel(ckpt["window"], int(a["dim"]), int(a["heads"]), int(a["layers"]), out_dim=len(ym))
    model.load_state_dict(ckpt["model"]); model.eval()
    assert len(ym) == 29, f"{s}: le checkpoint predit aussi le bassin, non gere ici"

    real = load_real(args.real_root, s, a["moment"], bool(a["bw_normalize"]))
    frames = Frames([real], ckpt["window"], (xm, xs, ym, ys), torch.device("cpu"), args.first_eval_frame)
    ctx, ref = contexts(model, frames, args.batch_size)
    gen = torch.Generator().manual_seed(args.seed)
    z = sample(model, ctx, max(args.ns), args.steps, gen).numpy()
    ref = ref.numpy() * ys + ym
    draws = z * ys + ym                                   # (Nmax, T, 29), rad
    idx = frames.idx.numpy()

    rows = []
    rough_ref = np.degrees(np.abs(np.diff(ref, axis=0)).mean(0))
    for n in args.ns:
        pred = draws[:n].mean(0)
        rmse = np.degrees(np.sqrt(((pred - ref) ** 2).mean(0)))
        cc = correlation_columns(ref, pred)
        rough = np.degrees(np.abs(np.diff(pred, axis=0)).mean(0))
        rows.append(pd.DataFrame(dict(fold=s, n=n, dof=JOINT_NAMES, rmse_deg=rmse, cc=cc,
                                      rough_pred=rough, rough_ref=rough_ref)))
        np.savez(d / f"predictions_{s}_real_n{n}.npz", q_ref=ref, q_pred=pred, frames=idx,
                 joint_names=np.array(JOINT_NAMES), n_samples=n)
    out = pd.concat(rows, ignore_index=True)
    g = out.groupby("n")
    print(f"{s:9s} " + "  ".join(
        f"N={n}: legs {grp.rmse_deg.iloc[:12].mean():.2f} obs {grp.rmse_deg.iloc[observable].mean():.2f} "
        f"rough {grp.rough_pred.iloc[:12].mean() / grp.rough_ref.iloc[:12].mean():.1f}x" for n, grp in g), flush=True)
    return out


def summary_md(df, observable, args):
    sets = dict(GROUPS)
    sets[f"observable ({len(observable)})"] = observable
    lines = ["| DoF set | " + " | ".join(f"RMSE N={n} (deg)" for n in args.ns) + " | " +
             " | ".join(f"CC N={n}" for n in args.ns) + " | " +
             " | ".join(f"roughness N={n} (× ref)" for n in args.ns) + " |",
             "|---|" + "---:|" * (3 * len(args.ns))]
    for name, idx in sets.items():
        sub = df[df.dof.isin([JOINT_NAMES[i] for i in idx])]
        per = sub.groupby(["n", "fold"]).agg(rmse=("rmse_deg", "mean"), cc=("cc", "mean"),
                                             rp=("rough_pred", "mean"), rr=("rough_ref", "mean"))
        per["ratio"] = per.rp / per.rr
        m = per.groupby("n").mean()
        lines.append(f"| {name} | " + " | ".join(f"{m.rmse[n]:.2f}" for n in args.ns) + " | " +
                     " | ".join(f"{m.cc[n]:.2f}" for n in args.ns) + " | " +
                     " | ".join(f"{m.ratio[n]:.1f}" for n in args.ns) + " |")
    legs = df[df.dof.isin(JOINT_NAMES[:12])].groupby(["fold", "n"]).rmse_deg.mean().unstack()
    fold_lines = ["| Held-out subject | " + " | ".join(f"N={n}" for n in args.ns) + " |",
                  "|---|" + "---:|" * len(args.ns)]
    for s, r in legs.iterrows():
        fold_lines.append(f"| {s} | " + " | ".join(f"{r[n]:.2f}" for n in args.ns) + " |")
    return f"""# Causal FM, LOSO: averaging N samples per frame

Script: `analysis/fm_multisample.py`. Existing LOSO checkpoints (W = {args.window}), no retraining. Real trial of
the held-out subject, from frame {args.first_eval_frame}. N samples per frame (Heun, {args.steps} steps, seed
{args.seed}), averaged; nested draws (N = 5 uses the first 5 of the {max(args.ns)} draws). Means over the 7 folds.

Roughness = mean |q[t+1] − q[t]| of the prediction divided by the same quantity on the reference
(1 = as smooth as the real motion).

## Per DoF set

{chr(10).join(lines)}

## RMSE legs (12) per fold (deg)

{chr(10).join(fold_lines)}
"""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=FM_BILATERAL)
    p.add_argument("--real-root", type=Path, default=REAL_REFS)
    p.add_argument("--subjects", nargs="+", default=SUBJECTS, choices=SUBJECTS)
    p.add_argument("--window", type=int, default=100)
    p.add_argument("--ns", type=int, nargs="+", default=[1, 5, 10, 20])
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--first-eval-frame", type=int, default=199)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    args.ns = sorted(args.ns)

    summ = args.results / "loso_tables" / "observability_summary.csv"
    obs = pd.read_csv(summ, index_col=0).observable if summ.exists() else None
    observable = [JOINT_NAMES.index(d) for d in obs[obs].index] if obs is not None else list(range(12))
    if obs is None:
        print(f"{summ} absent (lancer analysis/observability.py) : 'observable' = jambes")

    df = pd.concat([fold(s, args, observable) for s in args.subjects], ignore_index=True)
    out = args.results / "loso_tables"
    df.to_csv(out / "fm_multisample.csv", index=False, float_format="%.4f")
    text = summary_md(df, observable, args)
    (out / "fm_multisample.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
