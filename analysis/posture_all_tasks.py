"""Posture a partir du centre de masse (experience 1) sur tous les essais reels, toutes taches (analysis/real_trials.py).

Meme estimation par frame que analysis/posture_from_com.py (MAP : pieds + centre de masse + a priori gaussien +
continuite faible, deux departs par frame), avec ce qui est appris sur les autres sujets (LOSO) pris sur **tous leurs
essais**, pas seulement leur squat :
  * a priori (moyenne, covariance des 29 angles) : une frame sur --prior-stride de tous les essais des 6 autres
    sujets ;
  * correction des pieds tires du CoP : decalage moyen pose brute -> pose mocap, par pied, sur tous les essais des 6
    autres sujets.

Variantes, sur chaque essai du sujet tenu a l'ecart :
  * mean          : moyenne de l'a priori (toutes taches), sans optimisation ;
  * true_c_cop    : pieds du CoP + vrai CoM (mocap) + a priori toutes taches. Borne superieure ;
  * est_c_cop     : pieds du CoP + CoM estime depuis les GRFM (zupt_stand) + a priori toutes taches. Aucune mocap du
                    sujet ;
  * est_c_cop_sq  : idem avec l'a priori appris sur les squats seuls des 6 autres sujets (comme posture_from_com.py),
                    pour mesurer l'effet d'un a priori specifique a la tache.

GRFM : kinetics_glob_filtered_.csv filtrees a 2 Hz pour tous les essais, y compris le squat de reference (memes
entrees que analysis/fm_all_trials.py).

Sorties : results/all_tasks/posture_all_tasks.csv (sujet x essai x variante x DDL), feet_all_tasks.csv.
Le tableau de synthese est fait par analysis/all_tasks_report.py.

Usage: python analysis/posture_all_tasks.py [--subjects Christine] [--trials Trial107]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pinocchio as pin

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "visualization"), str(REPO / "analysis")]
from centroidal_from_grfm import G, estimate, standing_height, static_mask  # noqa: E402
from paths import RESULTS, URDF_DIR  # noqa: E402
from posture_from_com import FEET, PRIOR_JITTER, SIGMA_C, Solver, feet_from_cop, mean_pose, pose_error  # noqa: E402
from real_trials import SUBJECTS, load_trial, trials  # noqa: E402
from train_linear_christine_npz import JOINT_NAMES, NPZ_TO_CANONICAL, correlation_columns  # noqa: E402
from viz_synth_bilateral import load_model  # noqa: E402

VARIANTS = ["mean", "true_c_cop", "est_c_cop", "est_c_cop_sq"]


def gaussian(thetas):
    th = np.concatenate(thetas)
    mu, cov = th.mean(0), np.cov(th.T) + PRIOR_JITTER * np.eye(th.shape[1])
    return mu, np.linalg.inv(np.linalg.cholesky(cov))


def mocap_feet(model, q, step=20):
    data = model.createData()
    poses = [[], []]
    for t in range(0, len(q), step):
        pin.framesForwardKinematics(model, data, q[t])
        for k, name in enumerate(FEET):
            poses[k].append(data.oMf[model.getFrameId(name)].copy())
    return [mean_pose(p) for p in poses]


def learn_from_others(others, stride):
    """A priori (toutes taches, squats seuls), orientation initiale du bassin et correction des pieds."""
    th_all, th_sq, quats, offs = [], [], [], [[], []]
    for o in others:
        model, _, _ = load_model(URDF_DIR / f"{o}_scaled.urdf")
        for t in trials(o):
            z = load_trial(o, t)
            th_all.append(z["q"][::stride, 7:])
            if z["is_ref"]:
                th_sq.append(z["q"][::stride, 7:])
                quats.append(z["q"][0, 3:7])
            raw = feet_from_cop(model, z, z["wrench_measured_world"][:, 2].mean())
            for k, (e, r) in enumerate(zip(raw, mocap_feet(model, z["q"]))):
                offs[k].append(e.actInv(r))
    quats = np.array(quats)
    quats *= np.sign(quats @ quats[0])[:, None]
    quat = quats.mean(0) / np.linalg.norm(quats.mean(0))
    return dict(all=gaussian(th_all), sq=gaussian(th_sq)), quat, [mean_pose(o) for o in offs]


def solve_trial(model, feet, mu, W, quat0, c, T, args):
    solver = Solver(model, feet, mu, W, SIGMA_C["true_c"])
    q_init = np.r_[(feet[0].translation + feet[1].translation) / 2 + [0, 0, 0.9], quat0, mu]
    q_cold = solver.solve(q_init, c[0], None, 200)
    q, out = q_cold, np.zeros((T, model.nq))
    for t in range(T):
        prev = out[t - 1] if t else None
        cands = [solver.solve(q, c[t], prev, args.iters), solver.solve(q_cold, c[t], None, args.cold_iters)]
        q = min(cands, key=lambda x: solver.cost(x, c[t], None))
        out[t] = q
    return out


def run(s, args):
    others = [o for o in SUBJECTS if o != s]
    priors, quat0, corr = learn_from_others(others, args.prior_stride)
    model, _, _ = load_model(URDF_DIR / f"{s}_scaled.urdf")
    data = model.createData()
    h = standing_height(model)
    rows, feet_rows = [], []
    for t in args.trials or trials(s):
        if t not in trials(s):
            continue
        z = load_trial(s, t)
        q_ref, Wr, dt = z["q"], z["wrench_measured_world"], z["dt"]
        T = len(q_ref)
        c_true = np.array([pin.centerOfMass(model, data, qq) for qq in q_ref])
        m = Wr[:, 2].mean() / G
        c_est, _ = estimate(Wr, m, static_mask(Wr[:, :3], m * G, dt), dt, "zupt_stand", c_true, h)
        raw = feet_from_cop(model, z, m * G)
        feet = [e * d for e, d in zip(raw, corr)]
        for name, e, r in zip(FEET, feet, mocap_feet(model, q_ref)):
            dxyz, ang = pose_error(e, r)
            feet_rows.append(dict(subject=s, trial=t, is_ref=z["is_ref"], foot=name, dist_cm=np.linalg.norm(dxyz),
                                  angle_deg=ang))
        ref = q_ref[args.first_eval_frame:, 7:][:, NPZ_TO_CANONICAL]
        for v in VARIANTS:
            t0 = time.time()
            mu, W = priors["sq" if v.endswith("_sq") else "all"]
            if v == "mean":
                q_est = q_ref.copy()
                q_est[:, 7:] = mu
            else:
                q_est = solve_trial(model, feet, mu, W, quat0, c_true if v.startswith("true") else c_est, T, args)
            np.savez(args.out / f"{s}_{t}_{v}.npz", q=q_est)
            est = q_est[args.first_eval_frame:, 7:][:, NPZ_TO_CANONICAL]
            rmse = np.degrees(np.sqrt(((est - ref) ** 2).mean(0)))
            cc = correlation_columns(ref, est) if v != "mean" else np.full(29, np.nan)
            rows.append(pd.DataFrame(dict(subject=s, trial=t, is_ref=z["is_ref"], variant=v, dof=JOINT_NAMES,
                                          rmse_deg=rmse, cc=cc)))
            print(f"{s:9s} {t} {'ref' if z['is_ref'] else '   '} {v:13s} legs {rmse[:12].mean():5.2f} "
                  f"upper {rmse[12:].mean():5.2f} ({time.time() - t0:.0f} s)", flush=True)
    return rows, feet_rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subjects", nargs="+", default=SUBJECTS, choices=SUBJECTS)
    p.add_argument("--trials", nargs="+", default=None)
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--cold-iters", type=int, default=40)
    p.add_argument("--prior-stride", type=int, default=5)
    p.add_argument("--first-eval-frame", type=int, default=199)
    p.add_argument("--out", type=Path, default=RESULTS / "all_tasks")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows, feet_rows = [], []
    for s in args.subjects:
        r, f = run(s, args)
        rows += r; feet_rows += f
        pd.concat(rows).to_csv(args.out / "posture_all_tasks.csv", index=False, float_format="%.4f")
        pd.DataFrame(feet_rows).to_csv(args.out / "feet_all_tasks.csv", index=False, float_format="%.3f")


if __name__ == "__main__":
    main()
