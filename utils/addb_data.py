"""Chargeur des donnees AddBiomechanics converties (process_data/convert_addbiomechanics.py, #17).

Lit variant_splits.csv et les .npz d'une conversion, et rend pour chaque split une liste de morceaux (x, y) :
des suites de frames consecutives toutes gardees par la selection. Chaque morceau se passe tel quel a la classe Frames
de train_fm_causal_bilateral.py (AddBData.records), qui ne prend que les fenetres entierement dans un morceau (aucune fenetre ne
chevauche une frame ecartee ni deux essais).

Selection des frames :
  * "trials" (defaut) : essais propres, trial_ok == 1, frames usable (GRF fiables, seuls les pieds au sol) ;
  * "windows" : frames clean de tous les essais (tests du check GRFM frame par frame) ; morceaux plus courts.

Entrees x (T, 12) : GRFM de chaque pied dans le repere de ce pied (comme une semelle), gauche puis droite, chacune
[F (3), M (3)] au point origine du calcaneus, divisees par le poids du corps (mass_kg * 9.81) : forces en poids du
corps, moments en poids du corps x m.

Sorties y (T, n) : angles du modele Rajagopal (rad), dans l'ordre de q_columns_json, sans les 6 coordonnees du bassin :
sa position et son orientation sont exprimees dans le repere du labo, qui change d'un labo a l'autre et n'est pas
observable depuis des semelles. A la place, avec pelvis_gravity=True, la verticale exprimee dans le repere du bassin
(3 colonnes gravity_in_pelvis_*, vecteur unitaire) : inclinaison du bassin par rapport a la gravite, sans le cap,
comme --predict-pelvis de train_fm_causal_bilateral.py. Rotation du bassin d'OpenSim : R = Rz(tilt) Rx(list)
Ry(rotation), y vertical (verifie par cinematique directe nimblephysics). arms=False retire les 14 DDL des bras.

Inventaire en ligne de commande (minutes reellement disponibles par split et tache pour des fenetres de W frames) :
  python utils/addb_data.py --root /pfcalcul/datasets/AddBiomechanics_npz --windows 1 50 100 200
  python utils/addb_data.py --root ... --selection windows --windows 50 100
"""
import argparse
import csv
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

G = 9.81
PELVIS = ["pelvis_tilt", "pelvis_list", "pelvis_rotation", "pelvis_tx", "pelvis_ty", "pelvis_tz"]
ARM_PREFIXES = ("arm_", "elbow_", "pro_sup_", "wrist_")
GRAVITY_NAMES = ["gravity_in_pelvis_x", "gravity_in_pelvis_y", "gravity_in_pelvis_z"]
INPUT_NAMES = [f"{side}_{k}" for side in ("left", "right") for k in ("Fx", "Fy", "Fz", "Mx", "My", "Mz")]


def runs(mask):
    """(debut, fin) exclue de chaque suite de True de mask."""
    d = np.diff(np.r_[0, np.asarray(mask, np.int8), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def gravity_in_pelvis(tilt, lst, rot):
    """Verticale (y monde) exprimee dans le repere du bassin, R^T e_y avec R = Rz(tilt) Rx(list) Ry(rot) : (T, 3)."""
    ct, st, cl, sl, cr, sr = np.cos(tilt), np.sin(tilt), np.cos(lst), np.sin(lst), np.cos(rot), np.sin(rot)
    # R^T e_y = Ry^T Rx^T Rz^T e_y, avec Rz^T e_y = (sin tilt, cos tilt, 0)
    return np.c_[cr * st + sr * sl * ct, cl * ct, sr * st - cr * sl * ct]


@dataclass
class Segment:
    x: np.ndarray
    y: np.ndarray
    subject: str
    source: str
    task: str
    trial: str



@dataclass
class AddBData:
    splits: dict            # {split: [Segment, ...]}
    input_names: list
    output_names: list
    selection: str
    rows: dict = field(default_factory=dict)  # {split: lignes de variant_splits.csv retenues}

    def records(self, split):
        """[(x, y), ...] du split, la forme des enregistrements de Frames (train_fm_causal_bilateral.py)."""
        return [(s.x, s.y) for s in self.splits[split]]


def load_addb(root, splits=("train", "validation", "test"), selection="trials", tasks=None, exclude_tasks=(),
              sources=None, arms=True, pelvis_gravity=True, min_frames=1, subjects=None):
    """Charge les morceaux de chaque split. tasks / sources / subjects : listes a garder (None = tout) ;
    exclude_tasks : a retirer ; min_frames : morceaux plus courts ignores (W pour ne garder que ceux qui donnent une
    fenetre)."""
    if selection not in ("trials", "windows"):
        raise ValueError(f"selection inconnue : {selection!r} (trials ou windows)")
    root = Path(root)
    rows = [r for r in csv.DictReader(open(root / "variant_splits.csv"))
            if (tasks is None or r["task"] in tasks) and r["task"] not in exclude_tasks
            and (sources is None or r["source"] in sources) and (subjects is None or r["subject"] in subjects)
            and (selection == "windows" or r["trial_ok"] == "1")]
    out, kept, names = {}, {}, None
    for split in splits:
        sel = [r for r in rows if r["split"] == split]
        kept[split], out[split] = sel, []
        for r in sel:
            with np.load(root / r["file"]) as z:
                cols = json.loads(str(z["q_columns_json"]))
                keep = [i for i, c in enumerate(cols)
                        if c not in PELVIS and (arms or not c.startswith(ARM_PREFIXES))]
                these = [cols[i] for i in keep] + (GRAVITY_NAMES if pelvis_gravity else [])
                if names is None:
                    names = these
                elif these != names:
                    raise ValueError(f"DDL differents dans {r['file']} : {these} au lieu de {names}")
                mask = z["usable"] if selection == "trials" else z["clean"]
                q = np.asarray(z["q"], np.float64)
                y = q[:, keep]
                if pelvis_gravity:
                    i = [cols.index(c) for c in PELVIS[:3]]
                    y = np.c_[y, gravity_in_pelvis(*q[:, i].T)]
                x = np.c_[z["grfm_left_foot"], z["grfm_right_foot"]] / (float(z["mass_kg"]) * G)
            for a, b in runs(mask):
                if b - a >= min_frames:
                    out[split].append(Segment(x[a:b].astype(np.float32), y[a:b].astype(np.float32),
                                              r["subject"], r["source"], r["task"], r["trial"]))
    return AddBData(out, list(INPUT_NAMES), names or [], selection, kept)


def window_minutes(segments, window, fps=100.0):
    """Minutes de frames cibles disponibles pour des fenetres causales de window frames (fin de fenetre a la frame
    cible, debut dans le meme morceau)."""
    return sum(max(len(s.x) - window + 1, 0) for s in segments) / fps / 60


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True, help="dossier --out de convert_addbiomechanics.py")
    p.add_argument("--selection", choices=["trials", "windows"], default="trials")
    p.add_argument("--windows", type=int, nargs="+", default=[1, 50, 100])
    p.add_argument("--exclude-tasks", nargs="*", default=[])
    args = p.parse_args()
    data = load_addb(args.root, selection=args.selection, exclude_tasks=args.exclude_tasks)
    print(f"selection={args.selection} ; {len(data.input_names)} entrees, {len(data.output_names)} sorties : "
          f"{data.output_names}")
    print("minutes de frames cibles par split et tache, pour chaque longueur de fenetre W (frames, 100 Hz)")
    print(f"{'split':10s} {'tache':24s} {'sujets':>6s} " + " ".join(f"{'W=' + str(w):>8s}" for w in args.windows))
    for split, segs in data.splits.items():
        for task in sorted({s.task for s in segs}) + ["TOTAL"]:
            ss = [s for s in segs if task in (s.task, "TOTAL")]
            print(f"{split:10s} {task:24s} {len({s.subject for s in ss}):6d} "
                  + " ".join(f"{window_minutes(ss, w):8.1f}" for w in args.windows))


if __name__ == "__main__":
    main()
