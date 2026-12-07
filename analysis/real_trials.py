"""Tous les essais reels des 7 sujets (DATA/Vinc/<Sujet>/Trial*), pas seulement le squat du dataset synthetique.

Chaque sujet a 4 ou 5 essais de 45 s, les deux pieds sur les plateformes. L'essai de reference (celui dont sont
generees les variantes, REAL_REFS) est un squat ; les autres sont des taches debout, genoux presque tendus.

Sources par essai :
  * q : DATA/Vinc/<Sujet>/Trial<N>_joints.csv (meme format et meme ordre que le champ q des npz de reference) ;
  * GRFM : DATA/Vinc/<Sujet>/Trial<N>/kinetics_glob_filtered_.csv, repere monde, N et N.m, moments a l'origine ;
    plateforme 1 = pied droit, plateforme 2 = pied gauche ; filtre passe-bas a 2 Hz (Butterworth 2, aller-retour)
    comme le pipeline de generation. Sur l'essai de reference, ecart a la reference corrigee par le pipeline :
    ~1 N et ~1 N.m apres filtrage, sauf Mz (decalage ~8 N.m).

L'essai de reference est coupe a la longueur de son npz et prend le q du npz (Lumbar_flex_ext filtre a 0,5 Hz par le
pipeline de generation, ecarts de quelques centiemes de rad ailleurs) : memes frames et memes angles que
l'evaluation LOSO du FM. Les autres essais prennent q tel quel.

load_trial renvoie un dict avec les cles des npz de reference utiles ici : q, grfm_left_origin_world,
grfm_right_origin_world, wrench_measured_world, dt, plus subject, trial, is_ref.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import REAL_REFS, SUBJECTS_META  # noqa: E402

SUBJECTS = ["Christine", "Jovana", "Jeremy", "Maria", "Serge", "Subject1", "Vincent"]
DT = 0.01
CUTOFF_HZ = 2.0


def reference_trial(s):
    path, = sorted(REAL_REFS.glob(f"{s}_*_reference.npz"))
    return re.search(r"_(Trial\d+)_reference", path.name).group(1), path


def trials(s):
    return sorted(re.search(r"(Trial\d+)_joints", p.name).group(1)
                  for p in (SUBJECTS_META / s).glob("Trial*_joints.csv"))


def normalize_quat(q):
    q = q.copy()
    q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
    return q


def load_trial(s, trial):
    q = pd.read_csv(SUBJECTS_META / s / f"{trial}_joints.csv").to_numpy(float)
    g = pd.read_csv(SUBJECTS_META / s / trial / "kinetics_glob_filtered_.csv")
    T = min(len(q), len(g))
    ref_trial, ref_path = reference_trial(s)
    if trial == ref_trial:
        q = np.load(ref_path)["q"].astype(float)
        T = min(T, len(q))
    b, a = butter(2, CUTOFF_HZ / (0.5 / DT))
    wr = {side: filtfilt(b, a, g[[f"{c}{k}_glob" for c in ("Fx", "Fy", "Fz", "Mx", "My", "Mz")]].to_numpy(float)[:T],
                         axis=0)
          for side, k in (("left", 2), ("right", 1))}
    return dict(q=normalize_quat(q[:T]), grfm_left_origin_world=wr["left"], grfm_right_origin_world=wr["right"],
                wrench_measured_world=wr["left"] + wr["right"], dt=DT, subject=s, trial=trial,
                is_ref=trial == ref_trial)


def all_trials(subjects=SUBJECTS):
    return [(s, t) for s in subjects for t in trials(s)]


if __name__ == "__main__":
    for s, t in all_trials():
        z = load_trial(s, t)
        print(f"{s:9s} {t} {'ref' if z['is_ref'] else '   '} T={len(z['q'])} "
              f"Fz total {z['wrench_measured_world'][:, 2].mean():.0f} N")
