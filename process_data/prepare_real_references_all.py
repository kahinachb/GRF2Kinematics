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
from paths import BILATERAL, PROCESSED, REAL_REFS, REFERENCE_GRFM  # noqa: E402

COPIED = ["grfm_left_world", "grfm_right_world", "grfm_left_origin_world", "grfm_right_origin_world",
          "p_left_world", "p_right_world", "time_s", "source_frame_index", "calibration_interval_s",
          "diagnostic_start_s", "dt", "subject", "trial"]


def build(ref_path, processed_root, synth_root):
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
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ref-dir", type=Path, default=REFERENCE_GRFM)
    p.add_argument("--synth-root", type=Path, default=BILATERAL)
    p.add_argument("--processed", type=Path, default=PROCESSED)
    p.add_argument("--out", type=Path, default=REAL_REFS)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for ref_path in sorted(args.ref_dir.glob("*_grfm.npz")):
        data = build(ref_path, args.processed, args.synth_root)
        path = args.out / f"{data['subject']}_{data['trial']}_reference.npz"
        np.savez(path, **{k: np.asarray(v) for k, v in data.items()})
        print(f"{path}: {len(data['q'])} frames, Fz total moyen {data['wrench_measured_world'][:, 2].mean():.0f} N")


if __name__ == "__main__":
    main()
