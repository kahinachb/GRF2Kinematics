"""Calibration de l'offset de posture du sujet tenu a l'ecart (post-traitement des predictions FM LOSO).

Le biais du FM sur un nouveau sujet est surtout une posture propre au sujet (#5, #6). Si l'on dispose d'une courte
mesure cinematique du sujet debout immobile, on peut estimer ce biais et le retrancher :

    offset = moyenne sur la phase statique de (q mesure - q predit)
    q calibre(t) = q predit(t) + offset

Source de la phase statique : la 1re seconde de l'essai reel (frames [0, --calib-frames)), si le sujet y est immobile
(ecart-type de chaque angle des jambes < --still-deg). Sinon le sujet est rapporte sans calibration. Un essai
statique separe par sujet pourra remplacer cette source.

Le FM causal (W=100) ne predit qu'a partir de la frame W-1 : pour la 1re seconde, l'historique GRFM est complete en
repetant la 1re frame (sujet deja debout et immobile). Les frames evaluees (a partir de --first-eval-frame) ne
touchent pas ce remplissage : leurs predictions sont identiques a celles de fm_multisample.py.

N tirages moyennes par frame (#6). L'evaluation exclut la phase de calibration (elle commence a la frame 199).

Sorties : <results>/loso_tables/offset_calibration.csv (fold x mode x DDL), offset_calibration.md.

Usage: python analysis/offset_calibration.py [--n 20] [--calib-frames 100] [--still-deg 1]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from paths import FM_BILATERAL, REAL_REFS  # noqa: E402
from fm_multisample import SUBJECTS, contexts, sample  # noqa: E402
from train_fm_causal_bilateral import Frames, load_real  # noqa: E402
from train_fm_causal_windows_christine_npz import CausalFlowModel  # noqa: E402
from train_linear_christine_npz import JOINT_NAMES, correlation_columns  # noqa: E402

GROUPS = {"legs (12)": list(range(12)), "upper body (17)": list(range(12, 29)), "all 29": list(range(29))}


def load_model(d):
    ckpt = torch.load(d / "best.pth", map_location="cpu", weights_only=False)
    a = ckpt["args"]
    stats = tuple(np.asarray(ckpt["stats"][k], dtype=np.float32) for k in ("xm", "xs", "ym", "ys"))
    model = CausalFlowModel(ckpt["window"], int(a["dim"]), int(a["heads"]), int(a["layers"]), out_dim=len(stats[2]))
    model.load_state_dict(ckpt["model"]); model.eval()
    return model, ckpt["window"], stats, a


def predict_all(model, window, stats, x, y, n, steps, seed, batch_size):
    """Predictions pour toutes les frames, historique complete par la 1re frame. Renvoie q_ref, q_pred (rad)."""
    pad = window - 1
    xp, yp = np.r_[np.repeat(x[:1], pad, 0), x], np.r_[np.repeat(y[:1], pad, 0), y]
    frames = Frames([(xp, yp)], window, stats, torch.device("cpu"), pad)
    ctx, ref = contexts(model, frames, batch_size)
    z = sample(model, ctx, n, steps, torch.Generator().manual_seed(seed)).numpy().mean(0)
    ym, ys = stats[2], stats[3]
    return ref.numpy() * ys + ym, z * ys + ym


def scores(pred, ref):
    return np.degrees(np.sqrt(((pred - ref) ** 2).mean(0))), correlation_columns(ref, pred)


def fold(s, args):
    d = args.results / f"loso_{s.lower()}" / f"window_{args.window}"
    model, window, stats, a = load_model(d)
    x, y = load_real(args.real_root, s, a["moment"], bool(a["bw_normalize"]))
    ref, pred = predict_all(model, window, stats, x, y, args.n, args.steps, args.seed, args.batch_size)

    calib = slice(0, args.calib_frames)
    still = np.degrees(ref[calib, :12].std(0)).max()
    usable = still < args.still_deg
    offset = (ref[calib] - pred[calib]).mean(0)
    ev = slice(args.first_eval_frame, None)

    rows = []
    modes = {"raw": pred[ev]}
    if usable:
        modes["calibrated"] = pred[ev] + offset
    for mode, p in modes.items():
        rmse, cc = scores(p, ref[ev])
        rows.append(pd.DataFrame(dict(fold=s, mode=mode, dof=JOINT_NAMES, rmse_deg=rmse, cc=cc,
                                      offset_deg=np.degrees(offset), still_deg=still)))
    print(f"{s:9s} immobilite 1re s: {still:5.2f} deg -> " + ("calibre" if usable else "NON calibre (bouge)")
          + "  " + "  ".join(f"{m}: legs {r.rmse_deg.iloc[:12].mean():.2f} upper {r.rmse_deg.iloc[12:].mean():.2f}"
                             for m, r in zip(modes, rows)), flush=True)
    return pd.concat(rows, ignore_index=True)


def report(df, observable, args):
    sets = dict(GROUPS)
    sets[f"observable ({len(observable)})"] = observable
    cal = sorted(df[df["mode"] == "calibrated"].fold.unique())
    sub = df[df.fold.isin(cal)]
    lines = ["| DoF set | RMSE raw (deg) | RMSE calibrated (deg) | Δ (deg) | CC raw | CC calibrated |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, idx in sets.items():
        names = [JOINT_NAMES[i] for i in idx]
        m = sub[sub.dof.isin(names)].groupby(["mode", "fold"]).agg(rmse=("rmse_deg", "mean"), cc=("cc", "mean"))
        m = m.groupby("mode").mean()
        lines.append(f"| {name} | {m.rmse['raw']:.2f} | {m.rmse['calibrated']:.2f} | "
                     f"{m.rmse['calibrated'] - m.rmse['raw']:+.2f} | {m.cc['raw']:.2f} | {m.cc['calibrated']:.2f} |")
    per = sub[sub.dof.isin(JOINT_NAMES[:12])].groupby(["fold", "mode"]).rmse_deg.mean().unstack()
    fold_lines = ["| Held-out subject | RMSE legs raw | RMSE legs calibrated |", "|---|---:|---:|"]
    for s, r in per.iterrows():
        fold_lines.append(f"| {s} | {r['raw']:.2f} | {r['calibrated']:.2f} |")
    uncal = sorted(set(df.fold) - set(cal))
    still = df.groupby("fold").still_deg.first()
    dof = sub.pivot_table(index="dof", columns="mode", values="rmse_deg", aggfunc="mean").reindex(JOINT_NAMES)
    dof_lines = ["| DoF | RMSE raw | RMSE calibrated | Δ |", "|---|---:|---:|---:|"]
    for n, r in dof.iterrows():
        dof_lines.append(f"| {n} | {r['raw']:.2f} | {r['calibrated']:.2f} | {r['calibrated'] - r['raw']:+.2f} |")
    return f"""# Causal FM, LOSO: subject posture offset calibration

Script: `analysis/offset_calibration.py`. Existing LOSO checkpoints (W = {args.window}), N = {args.n} samples
averaged per frame. Offset = mean of (measured − predicted) angles over the first {args.calib_frames} frames
({args.calib_frames / 100:.0f} s) of the held-out subject's real trial, added to every prediction. The GRFM history
of the first second is padded with the first frame. Evaluation from frame {args.first_eval_frame} (excludes the
calibration phase).

**This protocol assumes one kinematic measurement of the subject standing still.**

Calibration requires the subject to be still during that second (std of every leg angle < {args.still_deg}°):
- calibrated: {", ".join(f"{s} ({still[s]:.2f}°)" for s in cal)};
- not calibrated (moving from the first frame): {", ".join(f"{s} ({still[s]:.1f}°)" for s in uncal) or "none"}.

All means below are over the {len(cal)} calibrated subjects only.

## Per DoF set

{chr(10).join(lines)}

## RMSE legs per fold (deg)

{chr(10).join(fold_lines)}

## Per DoF (mean over calibrated subjects, deg)

{chr(10).join(dof_lines)}
"""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=FM_BILATERAL)
    p.add_argument("--real-root", type=Path, default=REAL_REFS)
    p.add_argument("--subjects", nargs="+", default=SUBJECTS, choices=SUBJECTS)
    p.add_argument("--window", type=int, default=100)
    p.add_argument("--n", type=int, default=20, help="tirages moyennes par frame")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--calib-frames", type=int, default=100)
    p.add_argument("--still-deg", type=float, default=1.0)
    p.add_argument("--first-eval-frame", type=int, default=199)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    summ = args.results / "loso_tables" / "observability_summary.csv"
    obs = pd.read_csv(summ, index_col=0).observable
    observable = [JOINT_NAMES.index(d) for d in obs[obs].index]

    df = pd.concat([fold(s, args) for s in args.subjects], ignore_index=True)
    out = args.results / "loso_tables"
    df.to_csv(out / "offset_calibration.csv", index=False, float_format="%.4f")
    text = report(df, observable, args)
    (out / "offset_calibration.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
