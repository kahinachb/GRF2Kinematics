"""Extrait les essais reels (GRFM mesurees + cinematique de reference) des anciens datasets.

Le dataset GRF2Kinematics_bilateral ne contient que du synthetique. Ce script
ecrit un petit NPZ par sujet, au meme format que les variantes bilaterales:

    <out>/Christine_Trial110_reference.npz
    <out>/Jovana_Trial111_reference.npz

Champs: q, grfm_left_world, grfm_right_world (moments au point pied),
grfm_left_origin_world, grfm_right_origin_world (moments a l'origine monde),
wrench_measured_world, q_columns_json, dt, subject, trial.

Usage: python process_data/prepare_real_references.py [--out DATA/GRF2Kine_real_refs]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # racine du repo (paths)
from paths import CHRISTINE_SYNTH, JOVANA_SYNTH, REAL_REFS_CJ  # noqa: E402


def christine(root):
    # Ancien format plat: chaque variante embarque les champs reference_*.
    path = sorted(p for p in root.glob("*.npz") if p.name != "reference.npz")[0]
    with np.load(path) as d:
        return dict(
            q=d["reference_q"], dt=d["dt"], q_columns_json=d["q_columns_json"],
            subject=d["subject"], trial=d["trial"],
            grfm_left_world=d["reference_grfm_left_world"],
            grfm_right_world=d["reference_grfm_right_world"],
            grfm_left_origin_world=d["reference_grfm_left_origin_world"],
            grfm_right_origin_world=d["reference_grfm_right_origin_world"],
            wrench_measured_world=d["reference_wrench_measured_world"])


def jovana(root):
    with np.load(root / "reference.npz") as d:
        return dict(
            q=d["reference_q"], dt=d["dt"], q_columns_json=d["q_columns_json"],
            subject=d["subject"], trial=d["trial"],
            grfm_left_world=d["measured_grfm_left_world"],
            grfm_right_world=d["measured_grfm_right_world"],
            grfm_left_origin_world=d["measured_grfm_left_origin_world"],
            grfm_right_origin_world=d["measured_grfm_right_origin_world"],
            wrench_measured_world=d["reference_wrench_measured_world"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--christine-root", type=Path, default=CHRISTINE_SYNTH)
    p.add_argument("--jovana-root", type=Path, default=JOVANA_SYNTH)
    p.add_argument("--out", type=Path, default=REAL_REFS_CJ)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for data in (christine(args.christine_root), jovana(args.jovana_root)):
        name = f"{data['subject']}_{data['trial']}_reference.npz"
        np.savez(args.out / name, **{k: np.asarray(v) for k, v in data.items()})
        print(f"{args.out / name}: {len(data['q'])} frames")


if __name__ == "__main__":
    main()
