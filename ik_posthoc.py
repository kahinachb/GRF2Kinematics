"""Post-hoc inverse kinematics on the causal FM LOSO predictions: estimates the pelvis instead of copying it.

The FM model predicts the 29 joint angles only. Instead of borrowing the reference pelvis pose, this script solves,
frame by frame and causally (warm start from the previous frame), for the full configuration q = (pelvis 6 DoF,
29 angles) minimising

    sum_feet || log6( M_foot_target^-1 * M_foot(q) ) / sigma_foot ||^2          feet flat at their place
  + || (CoM_xy(q) - CoP_xy) / sigma_com ||^2                                     balance (quasi-static squat)
  + sum_j || (q_j - q_FM,j) / sigma_prior ||^2                                   stay close to the FM prediction

with joint angles clamped to the URDF limits (Levenberg-Marquardt, Pinocchio Jacobians).

Inputs used (no reference kinematics during the trial):
  * the FM joint angles;
  * the total CoP, from the measured GRFM;
  * the foot placements (pose of the ``left_foot`` / ``right_foot`` bodies), assumed static during the squat and
    known from a one-off measurement: here, their mean over the first second of the trial (frames 0-99, before the
    evaluated frames, which start at 199). This stands for a static calibration of where the feet stand.
The pelvis of the first frame is initialised from that same calibration second; the solution does not depend on it
once converged.

Variants:
  * feet      : feet term + prior (no CoM term)
  * feet_com  : feet + CoM over CoP + prior
  * ref_check : feet_com applied to the REFERENCE angles: checks that the method recovers the reference pelvis.

Writes results_fm_causal_bilateral/loso_tables/ik_posthoc.csv and the IK trajectories to
results_fm_causal_bilateral/loso_<subject>/window_<W>/ik_<variant>.npz (for viz_loso_pred.py --ik).

Usage: python ik_posthoc.py [--sigma-prior-deg 5] [--sigma-com-cm 1] [--subjects Jeremy ...]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pinocchio as pin

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO / "visualization"))
from eval_loso_fk import POINTS, SOLE, anchor_base, contact_flags, fk, frame_ids  # noqa: E402
from train_linear_christine_npz import NPZ_TO_CANONICAL  # noqa: E402
from viz_loso_pred import RESULTS, load  # noqa: E402
from viz_synth_bilateral import URDF_DIR, load_model, normalize_quat  # noqa: E402

SUBJECTS = ["Christine", "Jovana", "Jeremy", "Maria", "Serge", "Subject1", "Vincent"]
FEET = ("left_foot", "right_foot")
CALIB = slice(0, 100)  # first second of the trial: foot placement calibration
CANON = 7 + np.asarray(NPZ_TO_CANONICAL)  # q columns in canonical DoF order (legs 0:12, upper body 12:29)


def mean_se3(placements):
    """Mean of rigid placements: mean translation, mean rotation projected on SO(3)."""
    t = np.mean([m.translation for m in placements], 0)
    u, _, vt = np.linalg.svd(np.mean([m.rotation for m in placements], 0))
    r = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt
    return pin.SE3(r, t)


def foot_targets(model, q_calib):
    data = model.createData()
    ids = [model.getFrameId(f) for f in FEET]
    out = [[], []]
    for q in q_calib:
        pin.framesForwardKinematics(model, data, q)
        for k, i in enumerate(ids):
            out[k].append(data.oMf[i].copy())
    return [mean_se3(o) for o in out]


def solve_frame(model, data, q, q_prior, targets, cop, w, iters, lo, hi):
    """Levenberg-Marquardt on one frame. w: dict of inverse sigmas (feet_t, feet_r, com, prior)."""
    ids = [model.getFrameId(f) for f in FEET]
    nv = model.nv
    lam = 1e-4
    for _ in range(iters):
        pin.computeJointJacobians(model, data, q)
        pin.updateFramePlacements(model, data)
        res, jac = [], []
        for i, target in zip(ids, targets):
            err = pin.log6(target.actInv(data.oMf[i])).vector          # (v, w) in the foot frame
            jl = pin.getFrameJacobian(model, data, i, pin.LOCAL)
            j = pin.Jlog6(target.actInv(data.oMf[i])) @ jl
            s = np.r_[np.full(3, w["feet_t"]), np.full(3, w["feet_r"])]
            res.append(s * err); jac.append(s[:, None] * j)
        if w["com"] > 0:
            jc = pin.jacobianCenterOfMass(model, data, q)
            res.append(w["com"] * (data.com[0][:2] - cop)); jac.append(w["com"] * jc[:2])
        jp = np.zeros((model.nq - 7, nv)); jp[:, 6:] = np.eye(model.nq - 7)
        res.append(w["prior"] * (q[7:] - q_prior[7:])); jac.append(w["prior"] * jp)
        r, j = np.concatenate(res), np.vstack(jac)
        dq = -np.linalg.solve(j.T @ j + lam * np.eye(nv), j.T @ r)
        q = pin.integrate(model, q, dq)
        q[7:] = np.clip(q[7:], lo, hi)
        if np.linalg.norm(dq) < 1e-6:
            break
    return q


def solve_trajectory(model, q_angles, targets, cop, w, iters=10, q0=None):
    """IK over a trajectory. q_angles: (T, nq), only columns 7: are used (prior). Returns q (T, nq)."""
    data = model.createData()
    lo, hi = model.lowerPositionLimit[7:], model.upperPositionLimit[7:]
    out = np.empty_like(q_angles)
    q = q_angles[0].copy() if q0 is None else q0.copy()
    q[7:] = np.clip(q_angles[0, 7:], lo, hi)
    for t in range(len(q_angles)):
        if t > 0:
            q[7:] = np.clip(q_angles[t, 7:], lo, hi)  # pelvis from previous frame, angles from the prior
        q = solve_frame(model, data, q, q_angles[t], targets, cop[t], w, iters * (5 if t == 0 else 1), lo, hi)
        out[t] = q
    return out


def angle_rmse(q, q_ref):
    r = np.degrees(np.sqrt(((q[:, CANON] - q_ref[:, CANON]) ** 2).mean(0)))
    return r[:12].mean(), r[12:].mean(), r.mean()


def pelvis_error(q, q_ref):
    dp = np.linalg.norm(q[:, :3] - q_ref[:, :3], axis=1) * 100
    da = [np.degrees(np.linalg.norm(pin.log3(pin.XYZQUATToSE3(a).rotation.T @ pin.XYZQUATToSE3(b).rotation)))
          for a, b in zip(q[:, :7], q_ref[:, :7])]
    return dp.mean(), float(np.mean(da))


def cartesian(model, q, q_ref):
    data = model.createData()
    ids, sole = frame_ids(model, list(POINTS.values())), frame_ids(model, SOLE["left"] + SOLE["right"])
    err = np.linalg.norm(fk(model, data, q, ids) - fk(model, data, q_ref, ids), axis=2) * 100
    low = ((fk(model, data, q, sole)[..., 2] - fk(model, data, q_ref, sole)[..., 2]) * 100).min(1)
    com = np.array([pin.centerOfMass(model, data, qt)[:2] for qt in q])
    return err[:, :6].mean(), err[:, 6:].mean(), (low < -2).mean(), com


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--window", type=int, default=100)
    ap.add_argument("--subjects", nargs="+", default=SUBJECTS, choices=SUBJECTS)
    ap.add_argument("--sigma-prior-deg", type=float, default=5.0)
    ap.add_argument("--sigma-com-cm", type=float, default=1.0)
    ap.add_argument("--sigma-foot-mm", type=float, default=5.0)
    ap.add_argument("--sigma-foot-deg", type=float, default=2.0)
    ap.add_argument("--iters", type=int, default=10)
    args = ap.parse_args()
    base_w = dict(feet_t=1 / (args.sigma_foot_mm / 1000), feet_r=1 / np.radians(args.sigma_foot_deg),
                  prior=1 / np.radians(args.sigma_prior_deg), com=1 / (args.sigma_com_cm / 100))
    variants = {"feet": dict(base_w, com=0.0), "feet_com": base_w, "ref_check": base_w}

    rows = []
    for s in args.subjects:
        _, ref_path, frames, q_ref, q_pred, ref, _ = load(s, args.window)
        q_ref, q_pred = normalize_quat(q_ref), normalize_quat(q_pred)
        model, _, _ = load_model(URDF_DIR / f"{s}_scaled.urdf")
        with np.load(ref_path) as z:
            q_calib = normalize_quat(z["q"][CALIB].astype(float))
        targets = foot_targets(model, q_calib)
        wl, wr = ref["grfm_left_origin_world"], ref["grfm_right_origin_world"]
        w_tot = wl + wr
        cop = np.c_[-w_tot[:, 4] / w_tot[:, 2], w_tot[:, 3] / w_tot[:, 2]]
        q0 = q_calib[-1]

        cands = {"shared": q_pred, "anchored": anchor_base(model, q_pred, q_ref, contact_flags(ref))[0]}
        for name, w in variants.items():
            tic = time.time()
            src = q_ref if name == "ref_check" else q_pred
            cands[name] = solve_trajectory(model, src, targets, cop, w, args.iters, q0)
            print(f"{s} {name}: {time.time() - tic:.0f}s", flush=True)
            if name != "ref_check":
                np.savez(RESULTS / f"loso_{s.lower()}" / f"window_{args.window}" / f"ik_{name}.npz",
                         q=cands[name], frames=frames, weights=np.array(str(w)))
        for name, q in cands.items():
            legs, upper, allj = angle_rmse(q, q_ref)
            dp, da = pelvis_error(q, q_ref)
            feet, wrists, below, com = cartesian(model, q, q_ref)
            rows.append(dict(subject=s, method=name, rmse_legs_deg=legs, rmse_upper_deg=upper, rmse_all_deg=allj,
                             pelvis_pos_cm=dp, pelvis_rot_deg=da, feet_cm=feet, wrists_cm=wrists,
                             frac_foot_below_ref_2cm=below,
                             com_minus_cop_cm=np.linalg.norm(com - cop, axis=1).mean() * 100))

    df = pd.DataFrame(rows)
    out = RESULTS / "loso_tables"; out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "ik_posthoc.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 220)
    order = ["shared", "anchored", "feet", "feet_com", "ref_check"]
    print(df.groupby("method").mean(numeric_only=True).reindex(order).round(2).to_string())
    print(df.pivot(index="subject", columns="method", values="rmse_legs_deg")[order].round(2).to_string())


if __name__ == "__main__":
    main()
