"""FM causal LOSO evalue sur tous les essais reels du sujet tenu a l'ecart (analysis/real_trials.py), pas seulement
sur son squat de reference. Checkpoints existants, sans reentrainer.

Entree du FM comme a l'entrainement (moment = foot, normalisation par le poids) : GRFM de chaque pied avec les
moments au « point pied » = projection au sol (z = 0) du repere left_foot / right_foot de la mocap, a chaque frame,
comme p_left_world / p_right_world des npz de reference. M_pied = M_O - p x F.

Un tirage par frame (Heun, 20 pas, seed 42), a partir de --first-eval-frame. Sur l'essai de reference, l'ecart avec
loso_per_dof.csv ne vient que des GRFM (filtrees ici depuis kinetics_glob_filtered_.csv, corrigees par le pipeline
de generation la-bas).

Sortie : results/all_tasks/fm_all_trials.csv (sujet x essai x DDL : rmse_deg, cc).

Usage: python analysis/fm_all_trials.py [--subjects Christine]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pinocchio as pin
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "visualization"), str(REPO / "analysis")]
from fm_multisample import contexts, sample  # noqa: E402
from paths import FM_BILATERAL, RESULTS, URDF_DIR  # noqa: E402
from real_trials import SUBJECTS, load_trial, trials  # noqa: E402
from train_fm_causal_bilateral import Frames, to_xy  # noqa: E402
from train_fm_causal_windows_christine_npz import CausalFlowModel  # noqa: E402
from train_linear_christine_npz import JOINT_NAMES, correlation_columns  # noqa: E402
from viz_synth_bilateral import load_model  # noqa: E402


def foot_points(model, q):
    data = model.createData()
    ids = [model.getFrameId(f) for f in ("left_foot", "right_foot")]
    p = np.zeros((2, len(q), 3))
    for t in range(len(q)):
        pin.framesForwardKinematics(model, data, q[t])
        for k, i in enumerate(ids):
            p[k, t, :2] = data.oMf[i].translation[:2]
    return p


def with_foot_moments(z, model):
    out = dict(z)
    for side, p in zip(("left", "right"), foot_points(model, z["q"])):
        w = z[f"grfm_{side}_origin_world"]
        out[f"grfm_{side}_world"] = np.c_[w[:, :3], w[:, 3:] - np.cross(p, w[:, :3])]
    return out


def run(s, args):
    d = args.results / f"loso_{s.lower()}" / f"window_{args.window}"
    ckpt = torch.load(d / "best.pth", map_location="cpu", weights_only=False)
    a = ckpt["args"]
    stats = tuple(np.asarray(ckpt["stats"][k], dtype=np.float32) for k in ("xm", "xs", "ym", "ys"))
    model = CausalFlowModel(ckpt["window"], int(a["dim"]), int(a["heads"]), int(a["layers"]), out_dim=len(stats[2]))
    model.load_state_dict(ckpt["model"]); model.eval()
    urdf, _, _ = load_model(URDF_DIR / f"{s}_scaled.urdf")
    rows = []
    for t in trials(s):
        z = with_foot_moments(load_trial(s, t), urdf)
        x, y = to_xy(z, "grfm_", a["moment"], bool(a["bw_normalize"]))
        frames = Frames([(x, y)], ckpt["window"], stats, torch.device("cpu"), args.first_eval_frame)
        ctx, ref = contexts(model, frames, args.batch_size)
        gen = torch.Generator().manual_seed(args.seed)
        pred = sample(model, ctx, 1, args.steps, gen)[0].numpy() * stats[3] + stats[2]
        ref = ref.numpy() * stats[3] + stats[2]
        rmse = np.degrees(np.sqrt(((pred - ref) ** 2).mean(0)))
        rows.append(pd.DataFrame(dict(subject=s, trial=t, is_ref=z["is_ref"], dof=JOINT_NAMES, rmse_deg=rmse,
                                      cc=correlation_columns(ref, pred))))
        print(f"{s:9s} {t} {'ref' if z['is_ref'] else '   '} legs {rmse[:12].mean():.2f} upper {rmse[12:].mean():.2f}",
              flush=True)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subjects", nargs="+", default=SUBJECTS, choices=SUBJECTS)
    p.add_argument("--results", type=Path, default=FM_BILATERAL)
    p.add_argument("--window", type=int, default=100)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--first-eval-frame", type=int, default=199)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=RESULTS / "all_tasks")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    df = pd.concat([r for s in args.subjects for r in run(s, args)], ignore_index=True)
    df.to_csv(args.out / "fm_all_trials.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
