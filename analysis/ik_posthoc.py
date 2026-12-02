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

With --pelvis, the predictions come from the loso_pelvis_<subject> folds (the model also predicts the pelvis height
and the vertical in the pelvis frame, i.e. roll + pitch; see train_fm_causal_bilateral.py --predict-pelvis), and
two more variants use that predicted pelvis (x, y and yaw stay unobserved: they come from the previous IK frame):
  * feet_com_init  : feet_com, but each frame starts from the predicted pelvis height and tilt;
  * feet_com_prior : feet_com_init + a soft term pulling the pelvis height / vertical towards the prediction
                     (--sigma-pelvis-cm, --sigma-pelvis-deg).
  * pred_pelvis    : no IK, predicted height and tilt with x, y and yaw of the REFERENCE (what the viewer shows).
Outputs then go to loso_tables/ik_posthoc_pelvis.csv and loso_pelvis_<subject>/window_<W>/ik_<variant>.npz.

With --feet-from-grfm, no reference kinematics at all: the foot targets come from the GRFM of the calibration second
(per-foot CoP, forward direction perpendicular to the left-right CoP line) plus population parameters measured on the
6 OTHER subjects (toe-out, CoP -> foot frame offset, foot frame height and tilt; see foot_params), and the first
frame starts from a pelvis placed above the CoPs (see initial_pose). Outputs get the suffix _grfmfeet.

Writes results_fm_causal_bilateral/loso_tables/ik_posthoc.csv and the IK trajectories to
results_fm_causal_bilateral/loso_<subject>/window_<W>/ik_<variant>.npz (for viz_loso_pred.py --ik).

Usage: python analysis/ik_posthoc.py [--sigma-prior-deg 5] [--sigma-com-cm 1] [--subjects Jeremy ...]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pinocchio as pin

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "visualization")]
from eval_loso_fk import POINTS, SOLE, anchor_base, contact_flags, fk, frame_ids  # noqa: E402
from train_linear_christine_npz import NPZ_TO_CANONICAL  # noqa: E402
from viz_loso_pred import RESULTS, load, pelvis_from_prediction  # noqa: E402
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


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def set_pelvis_height_tilt(q, pelvis):
    """Moves the pelvis of q to the predicted height and vertical (h, g = R^T e_z), keeping its x, y and yaw."""
    q = q.copy()
    r = pin.Quaternion(q[6], *q[3:6]).normalized().toRotationMatrix()
    g = pelvis[1:] / np.linalg.norm(pelvis[1:])
    q[2] = pelvis[0]
    q[3:7] = pin.Quaternion(r @ pin.Quaternion.FromTwoVectors(g, r.T[:, 2]).toRotationMatrix()).coeffs()
    return q


def calib_cops(ref_path):
    """Mean CoP (x, y) of each foot over the calibration second, from the measured GRFM (moments at the origin)."""
    with np.load(ref_path) as z:
        out = []
        for key in ("grfm_left_origin_world", "grfm_right_origin_world"):
            g = z[key][CALIB].astype(float).mean(0)
            out.append(np.array([-g[4] / g[2], g[3] / g[2]]))
    return out


def heading_frame(cops):
    """Forward and left unit vectors (2D) of the stance: forward is perpendicular to the right->left CoP line."""
    v = cops[0] - cops[1]
    lat = v / np.linalg.norm(v)
    return np.array([lat[1], -lat[0]]), lat


def yaw(r):
    return np.arctan2(r[1, 0], r[0, 0])  # heading of the foot / pelvis frame x axis


def foot_params(targets, cops):
    """Foot pose parameters relative to the stance heading frame, per foot: yaw offset (rad), CoP -> foot offset
    (forward, left; m), height (m), vertical in the foot frame (R^T e_z)."""
    fwd, lat = heading_frame(cops)
    psi = np.arctan2(fwd[1], fwd[0])
    out = []
    for m, c in zip(targets, cops):
        d = m.translation[:2] - c
        out.append(dict(dyaw=np.angle(np.exp(1j * (yaw(m.rotation) - psi))), fwd=d @ fwd, lat=d @ lat,
                        z=m.translation[2], g=m.rotation.T[:, 2]))
    return out


def foot_targets_from_grfm(cops, params):
    """Foot targets from the calibration CoPs and (population mean) foot_params, without kinematics."""
    fwd, lat = heading_frame(cops)
    psi = np.arctan2(fwd[1], fwd[0])
    out = []
    for c, p in zip(cops, params):
        g = p["g"] / np.linalg.norm(p["g"])
        r = pin.Quaternion.FromTwoVectors(g, np.array([0, 0, 1.0])).toRotationMatrix()  # R g = e_z, i.e. R^T e_z = g
        r = pin.rpy.rpyToMatrix(0, 0, psi + p["dyaw"] - yaw(r)) @ r                         # set the heading
        out.append(pin.SE3(r, np.r_[c + p["fwd"] * fwd + p["lat"] * lat, p["z"]]))
    return out


def mean_params(plist):
    """Average of foot_params over subjects (per foot)."""
    return [{k: np.mean([p[f][k] for p in plist], 0) for k in plist[0][f]} for f in range(2)]


def initial_pose(model, q_angles0, cops, base_tilt, height):
    """First-frame guess without kinematics: pelvis above the CoPs, at a population height and tilt, facing forward."""
    fwd, _ = heading_frame(cops)
    q = q_angles0.copy()
    r = pin.Quaternion.FromTwoVectors(base_tilt / np.linalg.norm(base_tilt), np.array([0, 0, 1.0])).toRotationMatrix()
    r = pin.rpy.rpyToMatrix(0, 0, np.arctan2(fwd[1], fwd[0]) - yaw(r)) @ r
    q[:2], q[2] = np.mean(cops, 0), height
    q[3:7] = pin.Quaternion(r).coeffs()
    return q


def solve_frame(model, data, q, q_prior, targets, cop, w, iters, lo, hi, pelvis=None):
    """Levenberg-Marquardt on one frame. w: dict of inverse sigmas (feet_t, feet_r, com, prior[, pelvis_h,
    pelvis_g]). pelvis: predicted (height, vertical in the pelvis frame), used when w has pelvis_h / pelvis_g."""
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
        if pelvis is not None and w.get("pelvis_h", 0) > 0:
            r_base = pin.Quaternion(q[6], *q[3:6]).normalized().toRotationMatrix()
            jh = np.zeros((1, nv)); jh[0, :3] = r_base[2]                  # dz/dv: local linear velocity
            res.append(w["pelvis_h"] * np.atleast_1d(q[2] - pelvis[0])); jac.append(w["pelvis_h"] * jh)
            g, g_pred = r_base.T[:, 2], pelvis[1:] / np.linalg.norm(pelvis[1:])
            jg = np.zeros((3, nv)); jg[:, 3:6] = skew(g)                    # g = R^T e_z, R <- R exp(w): dg = g x w
            res.append(w["pelvis_g"] * (g - g_pred)); jac.append(w["pelvis_g"] * jg)
        jp = np.zeros((model.nq - 7, nv)); jp[:, 6:] = np.eye(model.nq - 7)
        res.append(w["prior"] * (q[7:] - q_prior[7:])); jac.append(w["prior"] * jp)
        r, j = np.concatenate(res), np.vstack(jac)
        dq = -np.linalg.solve(j.T @ j + lam * np.eye(nv), j.T @ r)
        q = pin.integrate(model, q, dq)
        q[7:] = np.clip(q[7:], lo, hi)
        if np.linalg.norm(dq) < 1e-6:
            break
    return q


def solve_trajectory(model, q_angles, targets, cop, w, iters=10, q0=None, pelvis=None):
    """IK over a trajectory. q_angles: (T, nq), only columns 7: are used (prior). Returns q (T, nq).
    pelvis: (T, 4) predicted height + vertical; if given, each frame starts from it (x, y, yaw of the previous
    frame) and it is used as a soft target when w has pelvis_h / pelvis_g."""
    data = model.createData()
    lo, hi = model.lowerPositionLimit[7:], model.upperPositionLimit[7:]
    out = np.empty_like(q_angles)
    q = q_angles[0].copy() if q0 is None else q0.copy()
    q[7:] = np.clip(q_angles[0, 7:], lo, hi)
    for t in range(len(q_angles)):
        if t > 0:
            q[7:] = np.clip(q_angles[t, 7:], lo, hi)  # pelvis from previous frame, angles from the prior
        if pelvis is not None:
            q = set_pelvis_height_tilt(q, pelvis[t])
        q = solve_frame(model, data, q, q_angles[t], targets, cop[t], w, iters * (5 if t == 0 else 1), lo, hi,
                        None if pelvis is None else pelvis[t])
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
    ap.add_argument("--pelvis", action="store_true", help="use the loso_pelvis folds and their predicted pelvis")
    ap.add_argument("--sigma-pelvis-cm", type=float, default=3.0)
    ap.add_argument("--sigma-pelvis-deg", type=float, default=5.0)
    ap.add_argument("--skip-ref-check", action="store_true")
    ap.add_argument("--feet-from-grfm", action="store_true",
                    help="foot targets from the calibration GRFM + population parameters (no reference kinematics)")
    args = ap.parse_args()
    base_w = dict(feet_t=1 / (args.sigma_foot_mm / 1000), feet_r=1 / np.radians(args.sigma_foot_deg),
                  prior=1 / np.radians(args.sigma_prior_deg), com=1 / (args.sigma_com_cm / 100))
    variants = {"feet": dict(base_w, com=0.0), "feet_com": base_w, "ref_check": base_w}
    if args.pelvis:
        variants = {"feet_com": base_w, "feet_com_init": base_w,
                    "feet_com_prior": dict(base_w, pelvis_h=1 / (args.sigma_pelvis_cm / 100),
                                           pelvis_g=1 / np.radians(args.sigma_pelvis_deg)),
                    "ref_check": base_w}
    if args.skip_ref_check:
        variants.pop("ref_check")
    tag = "loso_pelvis" if args.pelvis else "loso"
    suffix = "_grfmfeet" if args.feet_from_grfm else ""
    if args.feet_from_grfm:  # population parameters, measured on every subject's calibration second
        pop = {}
        for s in SUBJECTS:
            _, ref_path, *_ = load(s, args.window)
            model, _, _ = load_model(URDF_DIR / f"{s}_scaled.urdf")
            with np.load(ref_path) as z:
                q_c = normalize_quat(z["q"][CALIB].astype(float))
            r_base = pin.XYZQUATToSE3(normalize_quat(q_c.mean(0)[None])[0, :7]).rotation
            pop[s] = dict(feet=foot_params(foot_targets(model, q_c), calib_cops(ref_path)),
                          base_g=r_base.T[:, 2], height=q_c[:, 2].mean())

    rows = []
    for s in args.subjects:
        pred_path, ref_path, frames, q_ref, q_pred, ref, _ = load(s, args.window)
        pelvis_pred = None
        if args.pelvis:
            # angles of the pelvis model; its base is only used by the "shared" baseline below
            pred_path, ref_path, frames, q_ref, q_pred, ref, _ = load(s, args.window, pelvis=False)
            with np.load(RESULTS / f"loso_pelvis_{s.lower()}" / f"window_{args.window}"
                         / f"predictions_{s}_real.npz") as z:
                q_pred[:, CANON] = z["q_pred"]
                pelvis_pred = z["pelvis_pred"].astype(float)
        q_ref, q_pred = normalize_quat(q_ref), normalize_quat(q_pred)
        model, _, _ = load_model(URDF_DIR / f"{s}_scaled.urdf")
        with np.load(ref_path) as z:
            q_calib = normalize_quat(z["q"][CALIB].astype(float))
        targets = foot_targets(model, q_calib)
        if args.feet_from_grfm:
            others = [pop[o] for o in SUBJECTS if o != s]  # leave-one-subject-out
            cops = calib_cops(ref_path)
            mocap = targets
            targets = foot_targets_from_grfm(cops, mean_params([o["feet"] for o in others]))
            for side, a, b in zip(("left", "right"), mocap, targets):
                print(f"{s} {side} foot target error: {np.linalg.norm(a.translation - b.translation) * 100:.1f} cm, "
                      f"{np.degrees(np.linalg.norm(pin.log3(a.rotation.T @ b.rotation))):.1f} deg", flush=True)
        wl, wr = ref["grfm_left_origin_world"], ref["grfm_right_origin_world"]
        w_tot = wl + wr
        cop = np.c_[-w_tot[:, 4] / w_tot[:, 2], w_tot[:, 3] / w_tot[:, 2]]
        q0 = q_calib[-1]
        if args.feet_from_grfm:
            q0 = initial_pose(model, q_pred[0], cops, np.mean([o["base_g"] for o in others], 0),
                              np.mean([o["height"] for o in others]))

        cands = {"shared": q_pred, "anchored": anchor_base(model, q_pred, q_ref, contact_flags(ref))[0]}
        if args.pelvis:
            cands["pred_pelvis"] = normalize_quat(pelvis_from_prediction(q_ref, pelvis_pred))
            cands["pred_pelvis"][:, 7:] = q_pred[:, 7:]
        for name, w in variants.items():
            tic = time.time()
            src = q_ref if name == "ref_check" else q_pred
            pel = pelvis_pred if name in ("feet_com_init", "feet_com_prior") else None
            cands[name] = solve_trajectory(model, src, targets, cop, w, args.iters, q0, pel)
            print(f"{s} {name}: {time.time() - tic:.0f}s", flush=True)
            if name != "ref_check":
                np.savez(RESULTS / f"{tag}_{s.lower()}" / f"window_{args.window}" / f"ik_{name}{suffix}.npz",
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
    df.to_csv(out / (("ik_posthoc_pelvis" if args.pelvis else "ik_posthoc") + suffix + ".csv"), index=False,
              float_format="%.4f")
    pd.set_option("display.width", 220)
    order = [m for m in ["shared", "anchored", "pred_pelvis", "feet", "feet_com", "feet_com_init", "feet_com_prior",
                         "ref_check"] if m in set(df.method)]
    print(df.groupby("method").mean(numeric_only=True).reindex(order).round(2).to_string())
    print(df.pivot(index="subject", columns="method", values="rmse_legs_deg")[order].round(2).to_string())


if __name__ == "__main__":
    main()
