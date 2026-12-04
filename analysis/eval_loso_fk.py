"""Cartesian errors of the causal FM LOSO predictions (forward kinematics with Pinocchio).

For each held-out subject, on its full real trial (predictions saved at the end of training):

* Foot and hand position errors (cm) between the predicted and the reference body, for two pelvis poses:
    - ``shared``  : the prediction uses the reference pelvis pose (what the model outputs: angles only);
    - ``anchored``: the prediction's pelvis is moved by the rigid transform that best puts its feet onto the
      reference feet (least squares over 5 markers per foot in contact, Kabsch); see ``anchor_base``.
* Ground penetration: height of the lowest foot marker (heel, toe, 5th metatarsal) of the prediction, compared with
  the same marker of the reference (``foot_dz``, cm; negative = lower than the reference) and fraction of frames
  where it is below the reference by more than 2 cm.
* Joint limits: fraction of frames where an angle leaves the URDF limits, for the prediction and the reference.

State-of-the-art metrics (ticket #8; Step2Motion, MotionPRO, GRIP, SolePoser), on 17 joint centres (``JOINTS``: pelvis,
hips, knees, ankles, toes, lumbar, neck, head, shoulders, elbows, wrists; legs = hips, knees, ankles, toes), for:
    - ``shared``: the model's angles on the reference pelvis (the raw prediction);
    - ``ik_<variant>``: the post-hoc IK of ik_posthoc.py (its own pelvis), if ik_<variant>.npz exists for the run
      (default variant: feet_com_grfmfeet, no reference kinematics at all).
  * MPJPE (cm), all joints and legs, in world coordinates, and root-relative (pelvis position subtracted, pelvis
    excluded from the mean); with the reference pelvis both are equal;
  * PA-MPJPE (cm): after the per-frame similarity Procrustes alignment (rotation, translation, scale) of all joints;
  * MPJVE legs (cm/s): error of the root-relative leg joint velocities (finite differences, 100 Hz);
  * jerk legs (m/s^3): mean norm of the third derivative of the world leg joint positions, prediction and reference;
  * pelvis error: position (cm) and rotation (deg); zero for ``shared``;
  * ground penetration: lowest sole marker vs the reference, as above.

Writes results/fm_causal_bilateral/loso_tables/fk_errors.csv, joint_limits.csv and fk_sota.csv (all folds), and
fk_sota.csv in each fold's window_<W>/ folder.

With --pred-suffix _n20, the angles come from predictions_<Subject>_real_n20.npz (mean of 20 FM samples per frame,
analysis/fm_multisample.py) instead of the single sample, and the outputs get the same suffix.

Usage: python analysis/eval_loso_fk.py [--window 100] [--tag loso_mixed] [--ik feet_com_grfmfeet] [--pred-suffix _n20]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pinocchio as pin

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "visualization")]
from paths import FM_BILATERAL  # noqa: E402
from viz_loso_pred import load  # noqa: E402
from train_linear_christine_npz import NPZ_TO_CANONICAL  # noqa: E402
from viz_synth_bilateral import FZ_MIN, URDF_DIR, load_model, normalize_quat  # noqa: E402

SUBJECTS = ["Christine", "Jovana", "Jeremy", "Maria", "Serge", "Subject1", "Vincent"]
FOOT = {"left": ["L_ankle_study", "L_mankle_study", "L_calc_study", "L_toe_study", "L_5meta_study"],
        "right": ["r_ankle_study", "r_mankle_study", "r_calc_study", "r_toe_study", "r_5meta_study"]}
SOLE = {"left": ["L_calc_study", "L_toe_study", "L_5meta_study"],
        "right": ["r_calc_study", "r_toe_study", "r_5meta_study"]}
POINTS = {"left_ankle": "L_ankle_study", "right_ankle": "r_ankle_study", "left_toe": "L_toe_study",
          "right_toe": "r_toe_study", "left_heel": "L_calc_study", "right_heel": "r_calc_study",
          "left_wrist": "L_lwrist_study", "right_wrist": "r_lwrist_study"}
# joint centres for the state-of-the-art metrics: a URDF joint (its origin) or the mean of several frames
JOINTS = {"pelvis": "root_joint", "left_hip": "left_hip_Z", "right_hip": "right_hip_Z",
          "left_knee": "left_knee_Z", "right_knee": "right_knee_Z", "left_ankle": "left_ankle_Z",
          "right_ankle": "right_ankle_Z", "left_toe": ["L_toe_study"], "right_toe": ["r_toe_study"],
          "lumbar": "middle_lumbar_Z", "neck": "middle_cervical_Z", "head": ["LFHD", "RFHD", "LBHD", "RBHD"],
          "left_shoulder": "left_shoulder_Z", "right_shoulder": "right_shoulder_Z",
          "left_elbow": "left_elbow_Z", "right_elbow": "right_elbow_Z",
          "left_wrist": ["L_lwrist_study", "L_mwrist_study"], "right_wrist": ["r_lwrist_study", "r_mwrist_study"]}
LEG_JOINTS = ["left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle", "left_toe", "right_toe"]


def frame_ids(model, names):
    ids = [model.getFrameId(n) for n in names]
    assert all(i < model.nframes for i in ids), names
    return ids


def fk(model, data, q, ids):
    """World positions (T, len(ids), 3) of the given frames along a trajectory q (T, nq)."""
    out = np.empty((len(q), len(ids), 3))
    for t, qt in enumerate(q):
        pin.framesForwardKinematics(model, data, qt)
        for k, i in enumerate(ids):
            out[t, k] = data.oMf[i].translation
    return out


def joint_centres(model, data, q):
    """World positions (T, len(JOINTS), 3) of the joint centres of JOINTS."""
    spec = [(model.getJointId(v), None) if isinstance(v, str) else (None, frame_ids(model, v)) for v in JOINTS.values()]
    assert all(j is None or j < model.njoints for j, _ in spec)
    out = np.empty((len(q), len(spec), 3))
    for t, qt in enumerate(q):
        pin.framesForwardKinematics(model, data, qt)
        for k, (j, fr) in enumerate(spec):
            out[t, k] = data.oMi[j].translation if j is not None else np.mean([data.oMf[i].translation for i in fr], 0)
    return out


def procrustes(src, dst):
    """Per-frame similarity alignment of src (T, J, 3) onto dst: returns the aligned src."""
    ms, md = src.mean(1, keepdims=True), dst.mean(1, keepdims=True)
    a, b = src - ms, dst - md
    u, s, vt = np.linalg.svd(np.einsum("tji,tjk->tik", a, b))
    d = np.sign(np.linalg.det(np.einsum("tij,tjk->tik", u, vt)))
    s[:, 2] *= d; u[:, :, 2] *= d[:, None]
    r = np.einsum("tij,tjk->tik", u, vt)                    # a @ r ~ b
    scale = s.sum(1) / (a ** 2).sum((1, 2))
    return scale[:, None, None] * np.einsum("tji,tik->tjk", a, r) + md


def sota_metrics(p, p_ref, q, q_ref, dt):
    """State-of-the-art metrics from joint centres p, p_ref (T, J, 3, m) and configurations q, q_ref (T, nq)."""
    names = list(JOINTS)
    legs, root = [names.index(n) for n in LEG_JOINTS], names.index("pelvis")
    other = [i for i in range(len(names)) if i != root]
    e = np.linalg.norm(p - p_ref, axis=2) * 100
    rr, rr_ref = p - p[:, root:root + 1], p_ref - p_ref[:, root:root + 1]
    e_rr = np.linalg.norm(rr - rr_ref, axis=2) * 100
    e_pa = np.linalg.norm(procrustes(p, p_ref) - p_ref, axis=2) * 100
    v, v_ref = np.diff(rr[:, legs], axis=0) / dt, np.diff(rr_ref[:, legs], axis=0) / dt
    jerk = lambda x: np.linalg.norm(np.diff(x[:, legs], 3, axis=0) / dt ** 3, axis=2).mean()
    rot = [np.degrees(np.linalg.norm(pin.log3(pin.XYZQUATToSE3(a).rotation.T @ pin.XYZQUATToSE3(b).rotation)))
           for a, b in zip(q[:, :7], q_ref[:, :7])]
    return dict(mpjpe_cm=e.mean(), mpjpe_legs_cm=e[:, legs].mean(), rr_mpjpe_cm=e_rr[:, other].mean(),
                rr_mpjpe_legs_cm=e_rr[:, legs].mean(), pa_mpjpe_cm=e_pa.mean(),
                mpjve_legs_cm_s=np.linalg.norm(v - v_ref, axis=2).mean() * 100,
                jerk_legs_m_s3=jerk(p), jerk_legs_ref_m_s3=jerk(p_ref),
                pelvis_pos_cm=e[:, root].mean(), pelvis_rot_deg=float(np.mean(rot)))


def kabsch(src, dst, w):
    """Rigid (R, t) minimising sum w ||R src + t - dst||^2."""
    w = w / w.sum()
    cs, cd = w @ src, w @ dst
    h = (src - cs).T @ (w[:, None] * (dst - cd))
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1, 1, d]) @ u.T
    return r, cd - r @ cs


def anchor_base(model, q_pred, q_ref, contact):
    """Moves the predicted pelvis so that the predicted feet best match the reference feet.

    q_pred already carries the reference pelvis pose. For each frame, the 5 markers of each foot in contact
    (contact: (T, 2) bool, left/right; both feet if none) are computed by forward kinematics for the prediction
    and the reference; the rigid transform (R, t) that best maps the predicted markers onto the reference ones
    is applied to the whole predicted body, i.e. to its pelvis: M_pelvis <- (R, t) * M_pelvis. Joint angles are
    unchanged. Returns the new q and the per-frame mean residual distance of the foot markers (m).
    """
    data = model.createData()
    ids = frame_ids(model, FOOT["left"] + FOOT["right"])
    p_pred, p_ref = fk(model, data, q_pred, ids), fk(model, data, q_ref, ids)
    q_new, resid = q_pred.copy(), np.empty(len(q_pred))
    n = len(FOOT["left"])
    for t in range(len(q_pred)):
        c = contact[t] if contact[t].any() else np.ones(2, bool)
        w = np.r_[np.full(n, float(c[0])), np.full(n, float(c[1]))]
        r, tr = kabsch(p_pred[t], p_ref[t], w)
        m = pin.SE3(r, tr) * pin.XYZQUATToSE3(q_pred[t, :7])
        q_new[t, :7] = pin.SE3ToXYZQUAT(m)
        moved = p_pred[t] @ r.T + tr
        resid[t] = (w * np.linalg.norm(moved - p_ref[t], axis=1)).sum() / w.sum()
    return q_new, resid


def contact_flags(ref):
    return np.c_[ref["grfm_left_origin_world"][:, 2] > FZ_MIN, ref["grfm_right_origin_world"][:, 2] > FZ_MIN]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--window", type=int, default=100)
    ap.add_argument("--tag", default="loso", help="run lu : <tag>_<sujet> (ex. loso_mixed)")
    ap.add_argument("--results", type=Path, default=FM_BILATERAL, help="dossier des runs (ex. results/lstm_bilateral)")
    ap.add_argument("--out", type=Path, default=None, help="defaut : loso_tables/ (loso) ou <tag>_tables/")
    ap.add_argument("--ik", nargs="*", default=["feet_com_grfmfeet"],
                    help="variantes IK de ik_posthoc.py evaluees si ik_<variante>.npz existe pour le run")
    ap.add_argument("--pred-suffix", default="", help="predictions_<Sujet>_real<suffixe>.npz (ex. _n20)")
    args = ap.parse_args()
    if args.out is None:
        args.out = args.results / ("loso_tables" if args.tag == "loso" else f"{args.tag}_tables")
    rows, lim_rows, sota_rows = [], [], []
    for s in SUBJECTS:
        pred_path, _, frames, q_ref, q_pred, ref, dt = load(s, args.window, tag=args.tag, results=args.results)
        if args.pred_suffix:
            with np.load(pred_path.with_name(pred_path.stem + args.pred_suffix + ".npz")) as z:
                assert np.array_equal(z["frames"], frames)
                q_pred[:, 7 + np.asarray(NPZ_TO_CANONICAL)] = z["q_pred"]
            args.ik = [v for v in args.ik if v.endswith(args.pred_suffix)]  # IK faite sur ces predictions seulement
        q_ref, q_pred = normalize_quat(q_ref), normalize_quat(q_pred)
        model, _, _ = load_model(URDF_DIR / f"{s}_scaled.urdf")
        data = model.createData()
        q_anch, resid = anchor_base(model, q_pred, q_ref, contact_flags(ref))
        ids = frame_ids(model, list(POINTS.values()))
        sole = frame_ids(model, SOLE["left"] + SOLE["right"])
        p_ref, z_ref = fk(model, data, q_ref, ids), fk(model, data, q_ref, sole)[..., 2]
        for setting, q in (("shared", q_pred), ("anchored", q_anch)):
            p = fk(model, data, q, ids)
            err = np.linalg.norm(p - p_ref, axis=2) * 100
            dz = (fk(model, data, q, sole)[..., 2] - z_ref) * 100          # (T, 6) cm
            low = dz.min(1)                                                # lowest sole marker vs reference
            row = dict(subject=s, setting=setting, **{f"{k}_cm": err[:, i].mean() for i, k in enumerate(POINTS)})
            row.update(feet_cm=err[:, :6].mean(), wrists_cm=err[:, 6:].mean(), foot_dz_min_mean_cm=low.mean(),
                       frac_frames_foot_below_ref_2cm=(low < -2).mean(),
                       foot_fit_residual_cm=resid.mean() * 100 if setting == "anchored" else np.nan)
            rows.append(row)
        # metriques de type etat de l'art : prediction brute (bassin de reference) et IK post-hoc
        settings = [("shared", q_pred)]
        for v in args.ik:
            f = pred_path.parent / f"ik_{v}.npz"
            if f.exists():
                with np.load(f) as z:
                    assert np.array_equal(z["frames"], frames), f
                    settings.append((f"ik_{v}", normalize_quat(z["q"].astype(float))))
        pj_ref = joint_centres(model, data, q_ref)
        fold_rows = []
        for setting, q in settings:
            low = ((fk(model, data, q, sole)[..., 2] - z_ref) * 100).min(1)
            fold_rows.append(dict(subject=s, setting=setting,
                                  **sota_metrics(joint_centres(model, data, q), pj_ref, q, q_ref, dt),
                                  foot_dz_min_mean_cm=low.mean(), frac_frames_foot_below_ref_2cm=(low < -2).mean()))
        pd.DataFrame(fold_rows).to_csv(pred_path.parent / f"fk_sota{args.pred_suffix}.csv", index=False, float_format="%.4f")
        sota_rows += fold_rows
        lo, hi = model.lowerPositionLimit[7:], model.upperPositionLimit[7:]
        for who, q in (("reference", q_ref), ("prediction", q_pred)):
            a = q[:, 7:]
            out = (a < lo - 1e-6) | (a > hi + 1e-6)
            for j in np.flatnonzero(out.any(0)):
                lim_rows.append(dict(subject=s, who=who, joint=model.names[int(j) + 2], frac_frames=out[:, j].mean(),
                                     worst_deg=np.degrees(np.maximum(lo[j] - a[:, j], a[:, j] - hi[j]).max()),
                                     lower_deg=np.degrees(lo[j]), upper_deg=np.degrees(hi[j])))
        print(f"{s}: done", flush=True)

    df = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out / f"fk_errors{args.pred_suffix}.csv", index=False, float_format="%.4f")
    lim = pd.DataFrame(lim_rows)
    lim.to_csv(args.out / f"joint_limits{args.pred_suffix}.csv", index=False, float_format="%.4f")
    sota = pd.DataFrame(sota_rows)
    sota.to_csv(args.out / f"fk_sota{args.pred_suffix}.csv", index=False, float_format="%.4f")
    cols = ["feet_cm", "wrists_cm", "foot_dz_min_mean_cm", "frac_frames_foot_below_ref_2cm", "foot_fit_residual_cm"]
    pd.set_option("display.width", 200)
    print(df.pivot(index="subject", columns="setting", values=cols).reindex(SUBJECTS).round(2).to_string())
    print(df.groupby("setting")[cols + [f"{k}_cm" for k in POINTS]].mean().round(2).T.to_string())
    print("\nstate-of-the-art metrics, mean over folds:\n"
          + sota.groupby("setting").mean(numeric_only=True).round(2).T.to_string())
    print("\njoint limit violations:\n" + (lim.round(3).to_string(index=False) if len(lim) else "none"))


if __name__ == "__main__":
    main()
