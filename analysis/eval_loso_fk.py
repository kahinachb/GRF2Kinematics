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

Writes results/fm_causal_bilateral/loso_tables/fk_errors.csv and joint_limits.csv.

Usage: python analysis/eval_loso_fk.py [--window 100] [--tag loso_mixed]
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
from viz_synth_bilateral import FZ_MIN, URDF_DIR, load_model, normalize_quat  # noqa: E402

SUBJECTS = ["Christine", "Jovana", "Jeremy", "Maria", "Serge", "Subject1", "Vincent"]
FOOT = {"left": ["L_ankle_study", "L_mankle_study", "L_calc_study", "L_toe_study", "L_5meta_study"],
        "right": ["r_ankle_study", "r_mankle_study", "r_calc_study", "r_toe_study", "r_5meta_study"]}
SOLE = {"left": ["L_calc_study", "L_toe_study", "L_5meta_study"],
        "right": ["r_calc_study", "r_toe_study", "r_5meta_study"]}
POINTS = {"left_ankle": "L_ankle_study", "right_ankle": "r_ankle_study", "left_toe": "L_toe_study",
          "right_toe": "r_toe_study", "left_heel": "L_calc_study", "right_heel": "r_calc_study",
          "left_wrist": "L_lwrist_study", "right_wrist": "r_lwrist_study"}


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
    args = ap.parse_args()
    if args.out is None:
        args.out = args.results / ("loso_tables" if args.tag == "loso" else f"{args.tag}_tables")
    rows, lim_rows = [], []
    for s in SUBJECTS:
        _, _, frames, q_ref, q_pred, ref, _ = load(s, args.window, tag=args.tag, results=args.results)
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
    df.to_csv(args.out / "fk_errors.csv", index=False, float_format="%.4f")
    lim = pd.DataFrame(lim_rows)
    lim.to_csv(args.out / "joint_limits.csv", index=False, float_format="%.4f")
    cols = ["feet_cm", "wrists_cm", "foot_dz_min_mean_cm", "frac_frames_foot_below_ref_2cm", "foot_fit_residual_cm"]
    pd.set_option("display.width", 200)
    print(df.pivot(index="subject", columns="setting", values=cols).reindex(SUBJECTS).round(2).to_string())
    print(df.groupby("setting")[cols + [f"{k}_cm" for k in POINTS]].mean().round(2).T.to_string())
    print("\njoint limit violations:\n" + (lim.round(3).to_string(index=False) if len(lim) else "none"))


if __name__ == "__main__":
    main()
