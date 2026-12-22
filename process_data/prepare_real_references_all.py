"""Assemble un NPZ de reference reelle par sujet pour les 7 squats du dataset synthetique.

Sources:
  - GRFM: Reference_GRFM/<Sujet>_<Trial>_grfm.npz, fourni avec le dataset
    GRF2Kinematics_AllSubjects_3500_complete. Ce sont les GRFM mesurees
    corrigees par le pipeline de generation (filtre 2 Hz, correction des offsets),
    avec le meme point pied que les variantes synthetiques.
  - q: champ q de Reference_GRFM (dataset _complete): q de processed aligne
    frame a frame, avec Lumbar_flex_ext filtre a 0.5 Hz comme dans la generation.
    Si le champ manque (anciennes versions), q est pris dans
    DATA/data/processed/<Sujet>/joints_filtered_.csv aux lignes source_frame_index.

Sortie, au format lu par check_bilateral_synth.py:

    <out>/<Sujet>_<Trial>_reference.npz

Champs: q, grfm_left_world, grfm_right_world (moments au point pied),
grfm_left_origin_world, grfm_right_origin_world, wrench_measured_world,
p_left_world, p_right_world, time_s, source_frame_index, calibration_interval_s,
diagnostic_start_s, q_columns_json, dt, subject, trial.

Usage: python process_data/prepare_real_references_all.py [--out DATA/GRF2Kine_real_refs_all]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # racine du repo (paths)
from paths import BILATERAL, PROCESSED, REAL_REFS, REFERENCE_GRFM, SUBJECTS_META, URDF_DIR  # noqa: E402

COPIED = ["grfm_left_world", "grfm_right_world", "grfm_left_origin_world", "grfm_right_origin_world",
          "p_left_world", "p_right_world", "time_s", "source_frame_index", "calibration_interval_s",
          "diagnostic_start_s", "dt", "subject", "trial"]


def _cop_and_free_tz(go):
    """CoP (z=0) et moment libre vertical Tz depuis un torseur d'origine monde (T, 6)."""
    fz = go[:, 2]
    ok = np.abs(fz) > 1e-6
    cop = np.zeros((len(go), 3), dtype=np.float64)
    cop[ok, 0] = -go[ok, 4] / fz[ok]
    cop[ok, 1] = go[ok, 3] / fz[ok]
    tz = np.where(ok, go[:, 5] - (cop[:, 0] * go[:, 1] - cop[:, 1] * go[:, 0]), 0.0)
    return cop, tz


def _horizontal_foot_frame(fwd_vec):
    """Matrice R (T, 3, 3) Z-up du pied (+X avant horizontal, +Y gauche, +Z haut)."""
    x = np.c_[fwd_vec[:, 0], fwd_vec[:, 1], np.zeros(len(fwd_vec))]
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
    z = np.broadcast_to(np.array([0.0, 0.0, 1.0]), x.shape)
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=2)


def add_zenno_foot_fields(out, vinc_dir, urdf_dir):
    """Ajoute les champs GRFM dans le repere anatomique horizontal du pied a la cheville (convention zenno_v1).

    Conserve intacts grfm_*_world et grfm_*_origin_world pour la compatibilite avec train_fm_causal_bilateral.py
    et check_bilateral_synth.py. Restaure la composante antisymetrique horizontale supprimee plaque par plaque
    dans rnea_pin_*.py depuis <vinc_dir>/<Sujet>/<Trial>_forces.csv (plaque 2 = gauche, plaque 1 = droite).
    """
    subject = str(out["subject"])
    trial = str(out["trial"])
    forces_csv = vinc_dir / subject / f"{trial}_forces.csv"
    urdf_path = urdf_dir / f"{subject}_scaled.urdf"
    if not (forces_csv.is_file() and urdf_path.is_file()):
        print(f"  [WARN] {subject}: {forces_csv} ou {urdf_path} absent ; champs zenno non ajoutes")
        return

    import pinocchio as pin

    sfi = np.asarray(out["source_frame_index"], dtype=int)
    df = pd.read_csv(forces_csv)
    anti_r = np.array([
        0.5 * (df["FX1"].values[sfi].mean() - df["FX2"].values[sfi].mean()),
        0.5 * (df["FY1"].values[sfi].mean() - df["FY2"].values[sfi].mean()),
        0.0,
    ], dtype=np.float64)
    anti_l = -anti_r

    go_l = np.asarray(out["grfm_left_origin_world"], dtype=np.float64)
    go_r = np.asarray(out["grfm_right_origin_world"], dtype=np.float64)
    cop_l, tz_l = _cop_and_free_tz(go_l)
    cop_r, tz_r = _cop_and_free_tz(go_r)
    f_l = go_l[:, :3] + anti_l
    f_r = go_r[:, :3] + anti_r

    model = pin.buildModelFromUrdf(str(urdf_path), pin.JointModelFreeFlyer())
    data = model.createData()
    q = np.asarray(out["q"], dtype=np.float64).copy()
    q[:, 3:7] /= np.maximum(np.linalg.norm(q[:, 3:7], axis=1, keepdims=True), 1e-8)
    lf_id = model.getFrameId("left_foot")
    rf_id = model.getFrameId("right_foot")
    t_len = len(q)
    ank_l = np.zeros((t_len, 3), dtype=np.float64)
    ank_r = np.zeros((t_len, 3), dtype=np.float64)
    fwd_l = np.zeros((t_len, 3), dtype=np.float64)
    fwd_r = np.zeros((t_len, 3), dtype=np.float64)
    for t in range(t_len):
        pin.framesForwardKinematics(model, data, q[t])
        ank_l[t] = data.oMf[lf_id].translation
        ank_r[t] = data.oMf[rf_id].translation
        fwd_l[t] = data.oMf[lf_id].rotation[:, 0]
        fwd_r[t] = data.oMf[rf_id].rotation[:, 0]

    r_l = _horizontal_foot_frame(fwd_l)
    r_r = _horizontal_foot_frame(fwd_r)
    m_l_ank = np.cross(cop_l - ank_l, f_l) + np.column_stack([np.zeros(t_len), np.zeros(t_len), tz_l])
    m_r_ank = np.cross(cop_r - ank_r, f_r) + np.column_stack([np.zeros(t_len), np.zeros(t_len), tz_r])

    out["antisym_fxy_left_world"] = anti_l
    out["antisym_fxy_right_world"] = anti_r
    out["ankle_left_world"] = ank_l
    out["ankle_right_world"] = ank_r
    out["foot_fwd_left_world"] = r_l[:, :, 0]
    out["foot_fwd_right_world"] = r_r[:, :, 0]
    out["grfm_left_foot_zenno"] = np.column_stack([
        np.einsum("ti,tij->tj", f_l, r_l),
        np.einsum("ti,tij->tj", m_l_ank, r_l),
    ])
    out["grfm_right_foot_zenno"] = np.column_stack([
        np.einsum("ti,tij->tj", f_r, r_r),
        np.einsum("ti,tij->tj", m_r_ank, r_r),
    ])


def build(ref_path, processed_root, synth_root, vinc_dir=None, urdf_dir=None):
    with np.load(ref_path, allow_pickle=False) as r:
        out = {k: r[k] for k in COPIED}
        out["wrench_measured_world"] = r["wrench_measured_origin_world"]
        q_ref = r["q"].astype(float) if "q" in r.files else None
    subject = str(out["subject"])
    first = sorted((synth_root / subject / "variants").glob("*.npz"))[0]
    with np.load(first, allow_pickle=False) as z:
        q_columns_json = str(z["q_columns_json"])
        T = len(z["q"])
    assert len(out["time_s"]) == T, f"{subject}: {len(out['time_s'])} frames de reference, {T} par variante"
    if q_ref is not None:
        out["q"] = q_ref
    else:
        joints = pd.read_csv(processed_root / subject / "joints_filtered_.csv")
        assert list(joints.columns) == json.loads(q_columns_json), f"{subject}: ordre des colonnes q different"
        out["q"] = joints.values[out["source_frame_index"]].astype(float)
    out["q_columns_json"] = q_columns_json
    if vinc_dir is not None and urdf_dir is not None:
        add_zenno_foot_fields(out, vinc_dir, urdf_dir)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ref-dir", type=Path, default=REFERENCE_GRFM)
    p.add_argument("--synth-root", type=Path, default=BILATERAL)
    p.add_argument("--processed", type=Path, default=PROCESSED)
    p.add_argument("--vinc-dir", type=Path, default=SUBJECTS_META)
    p.add_argument("--urdf-dir", type=Path, default=URDF_DIR)
    p.add_argument("--out", type=Path, default=REAL_REFS)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for ref_path in sorted(args.ref_dir.glob("*_grfm.npz")):
        data = build(ref_path, args.processed, args.synth_root, args.vinc_dir, args.urdf_dir)
        path = args.out / f"{data['subject']}_{data['trial']}_reference.npz"
        np.savez(path, **{k: np.asarray(v) for k, v in data.items()})
        zen = "zenno ok" if "grfm_left_foot_zenno" in data else "sans champs zenno"
        print(f"{path}: {len(data['q'])} frames, Fz total moyen {data['wrench_measured_world'][:, 2].mean():.0f} N ({zen})")


if __name__ == "__main__":
    main()
