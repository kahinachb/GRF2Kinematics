"""FM causal LOSO : les tirages sont-ils aussi etroits sur les donnees d'entrainement ? (#19, checkpoints existants)

fm_uncertainty.py montre que, sur l'essai reel du sujet tenu a l'ecart, l'ecart-type des tirages (~0,7 deg) est ~15
fois plus petit que l'erreur. Ici, memes mesures sur des donnees de plus en plus proches de l'entrainement :
  * synth, train subjects, train split : variantes vues a l'entrainement (sujets d'entrainement du fold) ;
  * synth, train subjects, test split : variantes non vues des memes sujets (dans la distribution) ;
  * synth, held-out subject, test split : variantes synthetiques du sujet tenu a l'ecart ;
  * real, held-out subject : son essai reel (comme fm_uncertainty.py).
Si les tirages sont etroits ET justes sur les donnees d'entrainement (std / RMSE ~ 1, couverture ~90 %), le FM a
appris la bonne loi, et cette loi est etroite : l'ambiguite n'est pas dans les donnees (cf. grfm_ambiguity.py).

Mesures par ensemble de DDL : std moyen des N tirages, RMSE de leur moyenne, std / RMSE, couverture [min, max]
(90,5 % pour N = 20 si la reference est un tirage de plus de la meme loi).

Sorties : results/fm_causal_bilateral/loso_tables/fm_spread_in_distribution.md (+ .csv fold x jeu x DDL).

Usage: python analysis/fm_spread_in_distribution.py [--n 20] [--variants 3] [--subjects Christine]
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fm_multisample import GROUPS, SUBJECTS, sample  # noqa: E402
from paths import BILATERAL, FM_BILATERAL, REAL_REFS  # noqa: E402
from train_fm_causal_bilateral import Frames, load_real, to_xy  # noqa: E402
from train_fm_causal_windows_christine_npz import CausalFlowModel  # noqa: E402
from train_linear_christine_npz import JOINT_NAMES  # noqa: E402

SETS = ["synth, train subjects, train split", "synth, train subjects, test split",
        "synth, held-out subject, test split", "real, held-out subject"]


@torch.no_grad()
def contexts(model, frames, batch_size, stride):
    out, refs = [], []
    for cond, target in frames.iterate(batch_size, stride=stride):
        out.append(model.encoder(model.cond_in(cond) + model.pos[:, :cond.shape[1]])[:, -1]); refs.append(target)
    return torch.cat(out), torch.cat(refs)


def variants(root, rows, subjects, split, k):
    out = []
    for s in subjects:
        for r in [r for r in rows if r["subject"] == s and r["split"] == split][:k]:
            with np.load(root / r["file"]) as z:
                out.append(to_xy(z, "grfm_", "foot", True))
    return out


def fold(s, args, rows):
    d = args.results / f"loso_{s.lower()}" / f"window_{args.window}"
    ckpt = torch.load(d / "best.pth", map_location="cpu", weights_only=False)
    a = ckpt["args"]
    assert a["moment"] == "foot" and bool(a["bw_normalize"])
    stats = tuple(np.asarray(ckpt["stats"][k], dtype=np.float32) for k in ("xm", "xs", "ym", "ys"))
    ym, ys = stats[2], stats[3]
    model = CausalFlowModel(ckpt["window"], int(a["dim"]), int(a["heads"]), int(a["layers"]), out_dim=len(ym))
    model.load_state_dict(ckpt["model"]); model.eval()
    train_subj = [t for t in SUBJECTS if t != s]
    recs = {SETS[0]: (variants(args.data_root, rows, train_subj, "train", args.variants_train), args.stride),
            SETS[1]: (variants(args.data_root, rows, train_subj, "test", args.variants), args.stride),
            SETS[2]: (variants(args.data_root, rows, [s], "test", 2 * args.variants), args.stride),
            SETS[3]: ([load_real(args.real_root, s, "foot", True)], args.real_stride)}
    gen = torch.Generator().manual_seed(args.seed)
    out = []
    for name, (rec, stride) in recs.items():
        frames = Frames(rec, ckpt["window"], stats, torch.device("cpu"), args.first_eval_frame)
        ctx, ref = contexts(model, frames, args.batch_size, stride)
        draws = np.degrees(sample(model, ctx, args.n, args.steps, gen).numpy() * ys + ym)
        ref = np.degrees(ref.numpy() * ys + ym)
        pred = draws.mean(0)
        cover = ((ref >= draws.min(0)) & (ref <= draws.max(0))).mean(0)
        out.append(pd.DataFrame(dict(fold=s, set=name, dof=JOINT_NAMES, std=draws.std(0, ddof=1).mean(0),
                                     rmse=np.sqrt(((pred - ref) ** 2).mean(0)), coverage=cover)))
        u = out[-1].iloc[12:]
        print(f"{s:9s} {name:38s} frames {len(ref):5d} | upper std {u['std'].mean():.2f} rmse "
              f"{u.rmse.mean():.2f} cover {u.coverage.mean():.0%}", flush=True)
    return pd.concat(out)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=FM_BILATERAL)
    p.add_argument("--data-root", type=Path, default=BILATERAL)
    p.add_argument("--real-root", type=Path, default=REAL_REFS)
    p.add_argument("--subjects", nargs="+", default=SUBJECTS, choices=SUBJECTS)
    p.add_argument("--window", type=int, default=100)
    p.add_argument("--variants", type=int, default=3, help="variantes test par sujet d'entrainement (x2 pour le "
                                                            "sujet tenu a l'ecart)")
    p.add_argument("--variants-train", type=int, default=2, help="variantes train par sujet d'entrainement")
    p.add_argument("--stride", type=int, default=10, help="une frame evaluee toutes les N (synthetique)")
    p.add_argument("--real-stride", type=int, default=5)
    p.add_argument("--n", type=int, default=20)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--first-eval-frame", type=int, default=199)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    rows = list(csv.DictReader(open(args.data_root / "variant_splits.csv")))

    df = pd.concat([fold(s, args, rows) for s in args.subjects], ignore_index=True)
    out = args.results / "loso_tables"
    df.to_csv(out / "fm_spread_in_distribution.csv", index=False, float_format="%.4f")
    ideal = (args.n - 1) / (args.n + 1)
    lines = []
    for g, idx in GROUPS.items():
        lines += [f"\n### {g}\n", "| Data | std of draws (deg) | RMSE of mean (deg) | std / RMSE | coverage |",
                  "|---|---:|---:|---:|---:|"]
        sub = df[df.dof.isin([JOINT_NAMES[i] for i in idx])]
        for name in SETS:
            m = sub[sub.set == name].groupby("fold")[["std", "rmse", "coverage"]].mean().mean()
            lines.append(f"| {name} | {m['std']:.2f} | {m.rmse:.2f} | {m['std'] / m.rmse:.2f} | {m.coverage:.0%} |")
    text = f"""# Causal FM, LOSO: are the samples as narrow on the training data?

Script: `analysis/fm_spread_in_distribution.py`. Existing LOSO checkpoints (W = {args.window}), no retraining.
N = {args.n} samples per frame (Heun, {args.steps} steps, seed {args.seed}); prediction = mean of the samples.
Synthetic sets: first {args.variants_train} train / {args.variants} test variants of each training subject of the
fold, first {2 * args.variants} test variants of the held-out subject, one frame every {args.stride}; real trial one
frame every {args.real_stride}; from frame {args.first_eval_frame}. Means over the DoF of the set, then over the
{len(args.subjects)} folds. Coverage: share of frames where the reference lies in [min, max] of the samples
({ideal:.1%} if the reference were one more sample of the same distribution).
{chr(10).join(lines)}
"""
    (out / "fm_spread_in_distribution.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
