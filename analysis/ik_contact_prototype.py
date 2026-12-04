"""Prototype (#18): post-hoc IK with per-frame contact, force-line constraint and the FM-predicted pelvis, offline.

Same inputs as ik_posthoc.py --feet-from-grfm (no reference kinematics), but without its two squat assumptions:

* contact per foot and per frame (Fz of the foot > FZ_MIN). A foot in contact is held on a target that is constant
  over its contact period (no slip), placed from the mean CoP of that foot over the period and the population
  foot parameters of the 6 other subjects (as ik_posthoc.foot_targets_from_grfm); a foot without contact is free;
* force line instead of "CoM above the CoP": the total ground reaction force passes through the CoM (rate of the
  centroidal angular momentum neglected): CoM_xy = CoP_xy + z_CoM * F_xy / F_z. With F_xy = 0 it is the quasi-static
  constraint;
* the FM-predicted pelvis (loso_pelvis runs: height and vertical in the pelvis frame) is a soft prior and the start of
  each frame;
* offline: frames without any contact get the FM angles and pelvis height / tilt, and x, y, yaw interpolated between
  the IK pelvis before and after the gap; then a zero-phase low-pass filter (Butterworth, --cutoff Hz) on the pelvis
  and the angles.

Variants, all from the loso_pelvis FM angles:
  baseline          : ik_posthoc feet_com with feet from the GRFM of the first second (current method)
  contact           : per-frame contact + force line + FM pelvis prior, no smoothing
  contact_smooth    : contact + offline smoothing
  contact_gaps      : contact_smooth with contact removed on windows (--gap-len frames every --gap-every frames),
                      to imitate phases without support
  ref_check         : contact_smooth on the reference angles (error due to the method itself)

Usage: python analysis/ik_contact_prototype.py --subject Jovana
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pinocchio as pin
from scipy.signal import butter, filtfilt

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "visualization"), str(REPO / "analysis")]
from eval_loso_fk import joint_centres, sota_metrics  # noqa: E402
from ik_posthoc import (CALIB, CANON, FEET, SUBJECTS, angle_rmse, calib_cops, cartesian, foot_params,  # noqa: E402
                        foot_targets, foot_targets_from_grfm, initial_pose, mean_params, pelvis_error,
                        set_pelvis_height_tilt, skew, solve_trajectory, yaw)
from viz_loso_pred import RESULTS, load  # noqa: E402
from viz_synth_bilateral import FZ_MIN, URDF_DIR, load_model, normalize_quat  # noqa: E402


def periods(c, min_len=10):
    """Contiguous runs of True in c: list of (start, stop)."""
    d = np.diff(np.r_[0, c.astype(int), 0])
    return [(a, b) for a, b in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)) if b - a >= min_len]


def foot_cop(w):
    return np.c_[-w[:, 4] / w[:, 2], w[:, 3] / w[:, 2]]


def contact_targets(contact, cops, params, start_len=None):
    """Per frame and foot, the target placement (pin.SE3) or None. Constant over each contact period: placed from the
    mean CoP of that foot over the period. Heading from the right->left line of the mean CoPs over the frames with
    both feet in contact (squat, standing), as foot_targets_from_grfm."""
    both = contact.all(1)
    ref_cops = [cops[k][both].mean(0) for k in range(2)]
    out = [[None] * len(contact) for _ in range(2)]
    for k in range(2):
        for a, b in periods(contact[:, k]):
            c = list(ref_cops)
            c[k] = cops[k][a:b if start_len is None else min(b, a + start_len)].mean(0)
            m = foot_targets_from_grfm(c, params)[k]
            for t in range(a, b):
                out[k][t] = m
    return out


def solve_frame(model, data, q, q_prior, targets, force, pelvis, w, iters, lo, hi):
    """LM on one frame. targets: [left, right] SE3 or None; force: (cop_xy, f_xy / f_z) or None."""
    ids = [model.getFrameId(f) for f in FEET]
    nv = model.nv
    for _ in range(iters):
        pin.computeJointJacobians(model, data, q)
        pin.updateFramePlacements(model, data)
        res, jac = [], []
        for i, target in zip(ids, targets):
            if target is None:
                continue
            err = pin.log6(target.actInv(data.oMf[i])).vector
            j = pin.Jlog6(target.actInv(data.oMf[i])) @ pin.getFrameJacobian(model, data, i, pin.LOCAL)
            s = np.r_[np.full(3, w["feet_t"]), np.full(3, w["feet_r"])]
            res.append(s * err); jac.append(s[:, None] * j)
        if force is not None:
            cop, slope = force
            jc = pin.jacobianCenterOfMass(model, data, q)
            c = data.com[0]
            res.append(w["com"] * (c[:2] - cop - c[2] * slope))
            jac.append(w["com"] * (jc[:2] - np.outer(slope, jc[2])))
        r_base = pin.Quaternion(q[6], *q[3:6]).normalized().toRotationMatrix()
        jh = np.zeros((1, nv)); jh[0, :3] = r_base[2]
        if w["pelvis_h"] == 0:
            jh[:] = 0
        res.append(w["pelvis_h"] * np.atleast_1d(q[2] - pelvis[0])); jac.append(w["pelvis_h"] * jh)
        g, g_pred = r_base.T[:, 2], pelvis[1:] / np.linalg.norm(pelvis[1:])
        jg = np.zeros((3, nv)); jg[:, 3:6] = skew(g)
        res.append(w["pelvis_g"] * (g - g_pred)); jac.append(w["pelvis_g"] * jg)
        jp = np.zeros((model.nq - 7, nv)); jp[:, 6:] = np.eye(model.nq - 7)
        res.append(w["prior"] * (q[7:] - q_prior[7:])); jac.append(w["prior"] * jp)
        r, j = np.concatenate(res), np.vstack(jac)
        dq = -np.linalg.solve(j.T @ j + 1e-4 * np.eye(nv), j.T @ r)
        q = pin.integrate(model, q, dq)
        q[7:] = np.clip(q[7:], lo, hi)
        if np.linalg.norm(dq) < 1e-6:
            break
    return q


def pelvis_pose(x, y, psi, pelvis):
    """Configuration of the free flyer from x, y, yaw and the predicted (height, vertical in the pelvis frame)."""
    g = pelvis[1:] / np.linalg.norm(pelvis[1:])
    r = pin.Quaternion.FromTwoVectors(g, np.array([0, 0, 1.0])).toRotationMatrix()
    r = pin.rpy.rpyToMatrix(0, 0, psi - yaw(r)) @ r
    return np.r_[x, y, pelvis[0], pin.Quaternion(r).coeffs()]


def solve_contact(model, q_fm, pelvis, contact, cops, f_tot, params, q0, w, iters, start_len=None, use_pelvis=True,
                  corrected=False):
    """Forward pass over the frames with contact; gaps (no contact at all) filled offline."""
    data = model.createData()
    lo, hi = model.lowerPositionLimit[7:], model.upperPositionLimit[7:]
    targets = contact_targets(contact, cops, params, start_len)
    p_tot = np.c_[-f_tot[:, 4] / f_tot[:, 2], f_tot[:, 3] / f_tot[:, 2]]
    out, solved = q_fm.copy(), contact.any(1)
    q = q0.copy()
    for t in np.flatnonzero(solved):
        q[7:] = np.clip(q_fm[t, 7:], lo, hi)
        if use_pelvis:
            q = set_pelvis_height_tilt(q, pelvis[t])
        force = (p_tot[t], f_tot[t, :2] / f_tot[t, 2])
        q = solve_frame(model, data, q, q_fm[t], [targets[0][t], targets[1][t]], force, pelvis[t], w,
                        iters * (5 if t == 0 else 1), lo, hi)
        out[t] = q
    for a, b in periods(~solved, 1):  # gaps: FM angles and pelvis height / tilt, x, y, yaw interpolated
        before, after = out[a - 1] if a > 0 else out[b], out[b] if b < len(out) else out[a - 1]
        psi0, psi1 = (yaw(pin.XYZQUATToSE3(v[:7]).rotation) for v in (before, after))
        psi1 = psi0 + np.angle(np.exp(1j * (psi1 - psi0)))
        m0, m1 = pin.XYZQUATToSE3(before[:7]), pin.XYZQUATToSE3(after[:7])
        for t in range(a, b):
            s = (t - a + 1) / (b - a + 1)
            out[t, 7:] = np.clip(q_fm[t, 7:], lo, hi)
            if not use_pelvis:  # no FM pelvis: rigid interpolation of the whole pelvis pose
                out[t, :7] = pin.SE3ToXYZQUAT(m0 * pin.exp6(s * pin.log6(m0.actInv(m1))))
                continue
            out[t, :7] = pelvis_pose((1 - s) * before[0] + s * after[0], (1 - s) * before[1] + s * after[1],
                                     (1 - s) * psi0 + s * psi1, pelvis[t])
            if corrected:  # FM pelvis + correction (height, rotation) seen at the gap ends, interpolated
                ia, ib = max(a - 1, 0), min(b, len(out) - 1)
                corr = []
                for i, v in ((ia, before), (ib, after)):
                    fm = pelvis_pose(v[0], v[1], yaw(pin.XYZQUATToSE3(v[:7]).rotation), pelvis[i])
                    corr.append((v[2] - fm[2], pin.log3(pin.XYZQUATToSE3(v[:7]).rotation
                                                         @ pin.XYZQUATToSE3(fm[:7]).rotation.T)))
                m = pin.XYZQUATToSE3(out[t, :7])
                rc = pin.exp3((1 - s) * corr[0][1] + s * corr[1][1])
                out[t, 2] += (1 - s) * corr[0][0] + s * corr[1][0]
                out[t, 3:7] = pin.Quaternion(rc @ m.rotation).coeffs()
    return out


def smooth(model, q, cutoff, fs=100.0):
    """Zero-phase low-pass filter on the pelvis position, quaternion (sign made continuous) and joint angles."""
    q = q.copy()
    quat = q[:, 3:7]
    for t in range(1, len(quat)):
        if quat[t] @ quat[t - 1] < 0:
            quat[t] = -quat[t]
    b, a = butter(4, cutoff / (fs / 2))
    q = filtfilt(b, a, q, axis=0)
    q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
    q[:, 7:] = np.clip(q[:, 7:], model.lowerPositionLimit[7:], model.upperPositionLimit[7:])
    return q


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subject", default="Jovana", choices=SUBJECTS)
    ap.add_argument("--window", type=int, default=100)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--cutoff", type=float, default=6.0, help="Hz, offline low-pass filter")
    ap.add_argument("--gap-len", type=int, default=100, help="frames without contact in the contact_gaps variant")
    ap.add_argument("--gap-every", type=int, default=400)
    args = ap.parse_args()
    s = args.subject
    w = dict(feet_t=1 / 0.005, feet_r=1 / np.radians(2), prior=1 / np.radians(5), com=1 / 0.01,
             pelvis_h=1 / 0.03, pelvis_g=1 / np.radians(5))

    pop = {}
    for o in SUBJECTS:  # population foot parameters, from the calibration second of the OTHER subjects
        if o == s:
            continue
        _, ref_path, *_ = load(o, args.window)
        model, _, _ = load_model(URDF_DIR / f"{o}_scaled.urdf")
        with np.load(ref_path) as z:
            q_c = normalize_quat(z["q"][CALIB].astype(float))
        r_base = pin.XYZQUATToSE3(normalize_quat(q_c.mean(0)[None])[0, :7]).rotation
        pop[o] = dict(feet=foot_params(foot_targets(model, q_c), calib_cops(ref_path)), base_g=r_base.T[:, 2],
                      height=q_c[:, 2].mean())
    params = mean_params([p["feet"] for p in pop.values()])

    _, ref_path, frames, q_ref, q_fm, ref, dt = load(s, args.window, tag="loso_pelvis")
    with np.load(RESULTS / f"loso_pelvis_{s.lower()}" / f"window_{args.window}" / f"predictions_{s}_real.npz") as z:
        pelvis = z["pelvis_pred"].astype(float)
    q_ref, q_fm = normalize_quat(q_ref), normalize_quat(q_fm)
    model, _, _ = load_model(URDF_DIR / f"{s}_scaled.urdf")
    wl, wr = ref["grfm_left_origin_world"], ref["grfm_right_origin_world"]
    contact = np.c_[wl[:, 2] > FZ_MIN, wr[:, 2] > FZ_MIN]
    cops, f_tot = [foot_cop(wl), foot_cop(wr)], wl + wr
    q0 = initial_pose(model, q_fm[0], calib_cops(ref_path), np.mean([p["base_g"] for p in pop.values()], 0),
                      np.mean([p["height"] for p in pop.values()]))
    gaps = np.zeros(len(frames), bool)
    for a in range(300, len(frames) - args.gap_len, args.gap_every):
        gaps[a:a + args.gap_len] = True
    print(f"{s}: {len(frames)} frames, contact L {contact[:, 0].mean():.0%} R {contact[:, 1].mean():.0%}; "
          f"gap frames {gaps.mean():.0%}", flush=True)

    cands, tic = {}, time.time()
    w_base = dict(feet_t=w["feet_t"], feet_r=w["feet_r"], prior=w["prior"], com=w["com"])
    targets_calib = foot_targets_from_grfm(calib_cops(ref_path), params)
    p_tot = np.c_[-f_tot[:, 4] / f_tot[:, 2], f_tot[:, 3] / f_tot[:, 2]]
    cands["baseline"] = solve_trajectory(model, q_fm, targets_calib, p_tot, w_base, args.iters, q0)
    print(f"baseline {time.time() - tic:.0f}s", flush=True)
    w_nop = dict(w, pelvis_h=0.0, pelvis_g=0.0)
    cg = contact & ~gaps[:, None]
    for name, src, c, kw in (("contact", q_fm, contact, {}),
                             ("contact_nopelvis", q_fm, contact, dict(use_pelvis=False, w=w_nop)),
                             ("contact_gaps", q_fm, cg, {}),
                             ("contact_gaps_nopelvis", q_fm, cg, dict(use_pelvis=False, w=w_nop)),
                             ("contact_gaps_corrected", q_fm, cg, dict(corrected=True)),
                             ("ref_check", q_ref, contact, {})):
        tic = time.time()
        q = solve_contact(model, src, pelvis, c, cops, f_tot, params, q0, kw.pop("w", w), args.iters, **kw)
        if name == "contact":
            cands["contact"] = q
            name = "contact_smooth"
        cands[name] = smooth(model, q, args.cutoff)
        print(f"{name} {time.time() - tic:.0f}s", flush=True)

    out = RESULTS / f"loso_pelvis_{s.lower()}" / f"window_{args.window}"
    pj_ref = joint_centres(model, model.createData(), q_ref)
    rows = []
    for name, q in cands.items():
        np.savez(out / f"ik_proto_{name}.npz", q=q, frames=frames)
        sel = {"all": np.ones(len(q), bool)}
        if name.startswith("contact_gaps"):
            sel.update(gap=gaps, no_gap=~gaps)
        for part, m in sel.items():
            legs, upper, _ = angle_rmse(q[m], q_ref[m])
            dp, da = pelvis_error(q[m], q_ref[m])
            feet, wrists, below, _ = cartesian(model, q[m], q_ref[m])
            sm = sota_metrics(joint_centres(model, model.createData(), q[m]), pj_ref[m], q[m], q_ref[m], dt)
            rows.append(dict(variant=name, frames=part, rmse_legs_deg=legs, rmse_upper_deg=upper, pelvis_cm=dp,
                             pelvis_deg=da, feet_cm=feet, mpjpe_legs_cm=sm["mpjpe_legs_cm"],
                             rr_mpjpe_legs_cm=sm["rr_mpjpe_legs_cm"], mpjve_legs_cm_s=sm["mpjve_legs_cm_s"],
                             foot_below_2cm=below))
    df = pd.DataFrame(rows)
    df.to_csv(out / "ik_proto.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 220)
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
