"""Conversion AddBiomechanics (.b3d) -> .npz : GRFM 6D de chaque pied dans le repere de ce pied (comme une semelle)
et angles natifs du modele Rajagopal (#17).

Pour chaque essai garde (tache hors --exclude-tasks, assis-debout par defaut), passage KINEMATICS (IK sur
marqueurs seuls, pour que les forces ne fuient pas dans la cinematique) :

  * repere du pied = repere du corps calcn_<cote> du modele mis a l'echelle (cinematique directe) : origine a
    l'origine du calcaneus, axes du calcaneus d'OpenSim (x vers l'avant, y vers le haut, z vers la droite du pied
    quand le pied est a plat). Le pied est rigide jusqu'aux orteils (une vraie semelle flechit aux orteils) ;
  * GRFM du pied : force F (N) et moment M = (CoP - o) x F + moment libre (N.m) au point o (origine du pied),
    tournes dans le repere du pied : grfm_<left|right>_foot = [R^T F, R^T M], (T, 6). Pas de normalisation par le
    poids du corps ici (masse dans mass_kg) ;
  * angles : q (T, n_ddl) dans l'ordre et les noms du modele (q_columns_json). Pour le bassin, ce sont la rotation
    (tilt, list, rotation) et la translation (tx, ty, tz) dans le repere du labo ;
  * masque usable (T,) : GRF fiables (getMissingGRF == notMissingGRF) ET aucun autre corps que les deux calcaneus
    en charge (> --load-bw fois le poids du corps) ;
  * CoP brut (--raw-cop-sources, Carter2023 par defaut) : le CoP des passages de traitement de Carter2023 reste
    fige pendant l'appui ; CoP de la plateforme brute qui porte la force du pied, moment libre vertical transporte a
    ce CoP (raw_cop dans check_addbiomechanics_grfm.py ; raw_cop_frac = part des contacts en charge remplaces) ;
  * decalage des plateformes (--zero-offset, par defaut) : pour chaque pied, mediane du torseur au point origine du
    labo (force et moment) sur les frames utilisables ou le pied est en l'air (> --airborne m au-dessus de sa hauteur
    posee, au moins --min-air-frames frames), retranchee sur tout l'essai (grf_offset_<cote>_world, (6,) : F puis
    M0). vanderZee2022 : jusqu'a ~30 N sous un pied en l'air ;
  * masque clean (T,) : usable ET, sur chaque frame, les tests du check GRFM (check_addbiomechanics_grfm.py, memes
    seuils) : CoP de chaque pied en charge (> --cop-load fois le poids du corps) a moins de --off-foot m de son pied
    et plus pres de son pied que de l'autre, CoP des deux pieds separes de plus de --merged m, pas de force
    (> --load-bw) sur un pied en l'air (> --airborne m). Calcule a la frequence native, puis ramene a --fps ;
  * trial_ok : verdict du check GRFM pour l'essai entier (1 ok, 0 pas ok, -1 absent du CSV ou pas de --check-csv) ;
  * pour les verifications seulement (pas des entrees) : torseur d'origine de chaque pied dans le repere monde
    (y vertical) au point origine du labo (force_<cote>_world, moment_origin_<cote>_world), pose des pieds
    (foot_<cote>_rot (T, 3, 3), foot_<cote>_pos (T, 3)).

Frequence ramenee a --fps (Han2023 est a 250 Hz) : interpolation lineaire des angles, des forces et des moments a
l'origine du labo (continus, contrairement au CoP qui saute a chaque pose du pied) ; masques au plus proche voisin.
La pose des pieds et le passage au repere pied sont calcules a la nouvelle frequence. Tous les essais sont convertis
(sauf --exclude-tasks) des qu'ils ont un morceau d'au moins --min-run frames consecutives utilisables.

Deux selections pour l'entrainement, a partir d'une seule conversion :
  * essais propres : fenetres dans les essais trial_ok == 1 (et usable) ;
  * frames propres : fenetres entierement dans clean, sur tous les essais.

Repartition par sujet (colonne split de variant_splits.csv ; le split officiel d'AddBiomechanics est dans
split_official) : sujets strates par source et par presence de squats (le split officiel met presque tous les squats
en test), tires dans un ordre fixe (md5 du nom), --test-fraction en test et --val-fraction en validation par strate
(au moins un sujet de test a partir de 3 sujets, un de validation a partir de 4).

Sorties dans --out : <bras>/<source>/<sujet>/<morceau>_<NNN>_<essai>.npz, variant_splits.csv (subject, split,
split_official, file, source, task, trial, trial_index, trial_ok, frames, usable_frames, clean_frames, longest_run,
longest_clean_run, mass_kg, raw_cop_frac, round_trip_error) et skipped.csv.

Environnement : nimblephysics, numpy < 2, pandas.
  python process_data/convert_addbiomechanics.py --root /pfcalcul/datasets/AddBiomechanics \\
      --out /pfcalcul/datasets/AddBiomechanics_npz --check-csv results/addb_inventory/addb_grfm_check.csv
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import nimblephysics as nimble
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_addbiomechanics_grfm import H, airborne_offset, dist_to_segment, foot_height, raw_cop  # noqa: E402
from count_addbiomechanics import task_of  # noqa: E402

VALID = nimble.biomechanics.MissingGRFReason.notMissingGRF
KIN = nimble.biomechanics.ProcessingPassType.KINEMATICS
SIDES = {"left": "calcn_l", "right": "calcn_r"}


def runs(mask):
    """Longueurs des morceaux de True consecutifs."""
    m = np.r_[False, mask, False].astype(int)
    d = np.diff(m)
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)


def resample(x, t_old, t_new, nearest=False):
    if nearest:
        idx = np.clip(np.searchsorted(t_old, t_new), 0, len(t_old) - 1)
        return x[idx]
    flat = x.reshape(len(x), -1)
    out = np.stack([np.interp(t_new, t_old, flat[:, j]) for j in range(flat.shape[1])], axis=1)
    return out.reshape((len(t_new),) + x.shape[1:])


def ankle_offsets_in_foot(skel):
    """Vecteur calcaneus -> talus (centre de cheville) exprime dans calcn_<cote>, a q = 0."""
    saved = np.array(skel.getPositions(), dtype=float)
    skel.setPositions(np.zeros(skel.getNumDofs()))
    out = {}
    for side, calcn_name in SIDES.items():
        talus_name = calcn_name.replace("calcn", "talus")
        calcn = skel.getBodyNode(calcn_name)
        talus = skel.getBodyNode(talus_name)
        if calcn is not None and talus is not None:
            Tc = calcn.getWorldTransform()
            Tt = talus.getWorldTransform()
            out[f"ankle_{side}_in_foot"] = (Tc.rotation().T @ (Tt.translation() - Tc.translation())).astype(np.float32)
    skel.setPositions(saved)
    return out


def foot_kinematics(skel, q, include_talus=False):
    """Pose des calcaneus (rotation, position) et position des orteils, pieds dans l'ordre de SIDES : (2, n, ...)."""
    n = len(q)
    heels = [skel.getBodyNode(b) for b in SIDES.values()]
    toes = [skel.getBodyNode(b.replace("calcn", "toes")) for b in SIDES.values()]
    taluses = [skel.getBodyNode(b.replace("calcn", "talus")) for b in SIDES.values()] if include_talus else None
    rot, pos, toe_pos = np.zeros((2, n, 3, 3)), np.zeros((2, n, 3)), np.zeros((2, n, 3))
    talus_pos = np.zeros((2, n, 3)) if include_talus else None
    for k in range(n):
        skel.setPositions(q[k])
        for j in range(2):
            W = heels[j].getWorldTransform()
            rot[j, k], pos[j, k] = W.rotation(), W.translation()
            toe_pos[j, k] = toes[j].getWorldTransform().translation()
            if include_talus:
                talus_pos[j, k] = taluses[j].getWorldTransform().translation()
    if include_talus:
        return rot, pos, toe_pos, talus_pos
    return rot, pos, toe_pos


def clean_frames(F, P, pos, toe_pos, mass_kg, args):
    """Frames ou les GRFM des deux pieds passent les tests du check GRFM (memes seuils). F, P (n, 2, 3) repere labo."""
    mg = mass_kg * 9.81
    load = np.linalg.norm(F, axis=2) > args.load_bw * mg
    cop_on = np.linalg.norm(F, axis=2) > args.cop_load * mg
    bad = np.zeros(len(F), bool)
    for j, o in ((0, 1), (1, 0)):
        d_own = dist_to_segment(P[:, j], pos[j], toe_pos[j], args.heel_margin, args.toe_margin)
        d_other = dist_to_segment(P[:, j], pos[o], toe_pos[o], args.heel_margin, args.toe_margin)
        bad |= cop_on[:, j] & ((d_own > args.off_foot) | (d_other < d_own))
        bad |= load[:, j] & (foot_height(pos[j], toe_pos[j]) > args.airborne)
    sep = np.linalg.norm(P[:, 0][:, H] - P[:, 1][:, H], axis=1)
    bad |= cop_on.all(1) & (sep < args.merged)
    return ~bad


def convert_trial(s, t, skel, k_pass, args, raw=False):
    contacts = list(s.getGroundForceBodies())
    if not all(c in contacts for c in SIDES.values()):
        return None, "pas les deux pieds en contact"
    use_talus = args.moment_point == "talus"
    if use_talus and any(skel.getBodyNode(b.replace("calcn", "talus")) is None for b in SIDES.values()):
        return None, "corps talus manquant pour --moment-point talus"
    frames = s.readFrames(t, 0, s.getTrialLength(t), includeSensorData=raw, includeProcessingPasses=True)
    n = len(frames)
    pp = [f.processingPasses[k_pass] for f in frames]
    q = np.array([p.pos for p in pp])
    F = np.array([p.groundContactForce for p in pp]).reshape(n, -1, 3)
    P = np.array([p.groundContactCenterOfPressure for p in pp]).reshape(n, -1, 3)
    T = np.array([p.groundContactTorque for p in pp]).reshape(n, -1, 3)
    raw_frac = 0.0
    if raw:  # CoP fige dans les passages (Carter2023) : CoP et moment libre vertical des plateformes brutes
        P, T, raw_frac = raw_cop(frames, F, P, T)
    # statut lu sur l'essai : Frame.missingGRFReason n'est rempli que si on lit aussi les donnees capteurs
    valid = np.array([m == VALID for m in s.getMissingGRF(t)])[:n]
    others = [i for i, c in enumerate(contacts) if c not in SIDES.values()]
    other = ((np.linalg.norm(F[:, others], axis=2) > args.load_bw * s.getMassKg() * 9.81).any(1) if others
             else np.zeros(n, bool))
    usable = valid & ~other
    # torseur de chaque pied au point origine du labo : continu (nul quand le pied ne porte rien, alors que le CoP
    # saute), donc on peut l'interpoler sans casser la coherence force / moment
    feet = [contacts.index(b) for b in SIDES.values()]
    F, P = F[:, feet], P[:, feet]
    M0 = np.cross(P, F) + T[:, feet]
    M0[np.linalg.norm(F, axis=2) <= 1e-6] = 0

    # a la frequence native : decalage des plateformes puis tests par frame (le CoP ne s'interpole pas)
    ankle_offs = ankle_offsets_in_foot(skel)
    rot, pos, toe_pos = foot_kinematics(skel, q)
    offsets = {}
    for j, side in enumerate(SIDES):
        o = np.zeros(6)
        if args.zero_offset:
            o = airborne_offset(np.c_[F[:, j], M0[:, j]][usable], foot_height(pos[j], toe_pos[j])[usable],
                                args.airborne, args.min_air_frames)
            F[:, j] -= o[:3]
            M0[:, j] -= o[3:]
        offsets[f"grf_offset_{side}_world"] = o
    clean = usable & clean_frames(F, P, pos, toe_pos, s.getMassKg(), args)

    dt = s.getTrialTimestep(t)
    resampled = abs(dt * args.fps - 1) > 0.01
    if resampled:
        t_old = np.arange(n) * dt
        t_new = np.arange(0, t_old[-1] + 1e-9, 1 / args.fps)
        q, F, M0 = (resample(x, t_old, t_new) for x in (q, F, M0))
        usable, clean = (resample(x, t_old, t_new, nearest=True) for x in (usable, clean))
    if use_talus:
        rot, pos, _, talus_pos = foot_kinematics(skel, q, include_talus=True)
    elif resampled:
        rot, pos, _ = foot_kinematics(skel, q)  # pose des pieds a la nouvelle frequence

    out = {"q": q, "usable": usable, "clean": clean, "raw_cop_frac": np.float32(raw_frac),
           "moment_point": np.array(args.moment_point), **offsets, **ankle_offs}
    for j, side in enumerate(SIDES):
        Rt = np.transpose(rot[j], (0, 2, 1))
        m_origin = talus_pos[j] if use_talus else pos[j]
        M = M0[:, j] - np.cross(m_origin, F[:, j])  # moment au point de reference (calcn ou talus), repere monde
        out[f"grfm_{side}_foot"] = np.c_[np.einsum("nij,nj->ni", Rt, F[:, j]), np.einsum("nij,nj->ni", Rt, M)]
        out[f"force_{side}_world"], out[f"moment_origin_{side}_world"] = F[:, j], M0[:, j]
        out[f"foot_{side}_rot"], out[f"foot_{side}_pos"] = rot[j], pos[j]
        if use_talus:
            out[f"ankle_{side}_pos"] = talus_pos[j]
    out = {k: (v.astype(np.float32) if v.dtype == np.float64 else v) for k, v in out.items()}
    return out, None


def make_split(df, test_fraction, val_fraction):
    """Split par sujet, strate = (source, fait des squats) ; ordre fixe par md5 du nom du sujet."""
    subj = df.groupby("subject").agg(source=("source", "first"),
                                     squat=("task", lambda v: bool((v == "squat").any())))
    split = {}
    for _, g in subj.groupby(["source", "squat"]):
        names = sorted(g.index, key=lambda x: hashlib.md5(x.encode()).hexdigest())
        n = len(names)
        n_test = max(round(n * test_fraction), 1 if n >= 3 else 0)
        n_val = max(round(n * val_fraction), 1 if n >= 4 else 0)
        for i, x in enumerate(names):
            split[x] = "test" if i < n_test else "validation" if i < n_test + n_val else "train"
    return df.subject.map(split)


def round_trip_error(z):
    """Erreur max relative (en part du poids du corps) entre le torseur d'origine (repere monde, au point origine du
    labo) et celui recalcule depuis le repere du pied."""
    err, w = 0.0, float(z["mass_kg"]) * 9.81 if "mass_kg" in z else 1.0
    use_talus = str(z["moment_point"]) == "talus" if "moment_point" in z else False
    for side in SIDES:
        R = z[f"foot_{side}_rot"].astype(float)
        o = z[f"ankle_{side}_pos"].astype(float) if (use_talus and f"ankle_{side}_pos" in z) else z[f"foot_{side}_pos"].astype(float)
        g = z[f"grfm_{side}_foot"].astype(float)
        F, M0 = z[f"force_{side}_world"].astype(float), z[f"moment_origin_{side}_world"].astype(float)
        F_back = np.einsum("nij,nj->ni", R, g[:, :3])
        M0_back = np.einsum("nij,nj->ni", R, g[:, 3:]) + np.cross(o, F_back)
        err = max(err, np.abs(F_back - F).max() / w, np.abs(M0_back - M0).max() / w)
    return err


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--arms", default="With_Arm", choices=["With_Arm", "No_Arm"])
    p.add_argument("--moment-point", default="calcn", choices=["calcn", "talus"],
                   help="point de reduction des moments dans le repere du pied : calcn (defaut, compatibilite "
                        "train_fm_addb.py) ou talus (centre de cheville, convention zenno_v1)")
    p.add_argument("--exclude-tasks", nargs="*", default=["sit-to-stand"])
    p.add_argument("--fps", type=float, default=100.0)
    p.add_argument("--load-bw", type=float, default=0.08,
                   help="part du poids du corps au-dessus de laquelle un autre corps compte (comme le check)")
    p.add_argument("--zero-offset", action=argparse.BooleanOptionalAction, default=True,
                   help="retrancher le decalage de chaque plateforme, mesure quand le pied est en l'air")
    p.add_argument("--airborne", type=float, default=0.05, help="pied en l'air : hauteur (m) au-dessus de sa pose")
    p.add_argument("--min-air-frames", type=int, default=50, help="frames en l'air minimales pour mesurer le decalage")
    p.add_argument("--raw-cop-sources", nargs="*", default=["Carter2023"],
                   help="sources dont le CoP est pris sur les plateformes brutes (CoP des passages fige)")
    p.add_argument("--cop-load", type=float, default=0.10, help="tests du CoP au-dessus de cette part du poids du corps")
    p.add_argument("--off-foot", type=float, default=0.10, help="CoP hors du pied au-dela de cette distance (m)")
    p.add_argument("--heel-margin", type=float, default=0.04, help="prolongement (m) du pied derriere le calcaneus")
    p.add_argument("--toe-margin", type=float, default=0.07, help="prolongement (m) du pied devant les orteils")
    p.add_argument("--merged", type=float, default=0.05, help="CoP des deux pieds confondus en deca (m)")
    p.add_argument("--min-run", type=int, default=30, help="morceau utilisable minimal (frames) pour garder l'essai ; la fenetre W se choisit a l'entrainement (W <= ce seuil pour toutes les donnees)")
    p.add_argument("--test-fraction", type=float, default=0.15)
    p.add_argument("--val-fraction", type=float, default=0.10)
    p.add_argument("--check-csv", type=Path, default=None,
                   help="addb_grfm_check.csv du check GRFM (meme --root) : verdict de chaque essai -> trial_ok")
    args = p.parse_args()
    verdict = {}  # (fichier relatif a --root, indice d'essai) -> essai « ok » ?
    if args.check_csv is not None:
        chk = pd.read_csv(args.check_csv, dtype=str, keep_default_na=False)
        if "trial_index" not in chk:
            sys.exit("--check-csv sans colonne trial_index : relancer check_addbiomechanics_grfm.py")
        chk = chk[chk.trial_index != ""]
        verdict = dict(zip(zip(chk.file, chk.trial_index.astype(float).astype(int)), chk.problems == "ok"))

    rows, skipped = [], []
    files = sorted(f for f in args.root.rglob("*.b3d") if args.arms in f.parts)
    for k, f in enumerate(files, 1):
        parts = f.parts
        src_dir = next((x for x in parts if "_Formatted" in x), f.stem)
        source = src_dir.split("_Formatted")[0]
        split_official = next((x for x in parts if x in ("train", "test")), "train")
        subject_dir = parts[parts.index(src_dir) + 1] if src_dir in parts and parts.index(src_dir) + 2 < len(parts) \
            else f.stem
        subject = source + "/" + re.sub(r"_split\d+$", "", subject_dir)
        try:
            s = nimble.biomechanics.SubjectOnDisk(str(f))
        except Exception:
            skipped.append((str(f), "", "fichier illisible"))
            continue
        skels = {}  # un squelette par passage, lu une seule fois par sujet
        for t in range(s.getNumTrials()):
            name = s.getTrialOriginalName(t) or s.getTrialName(t)
            task = task_of(name, source)
            if task in args.exclude_tasks:
                skipped.append((str(f), name, f"tache exclue ({task})"))
                continue
            types = [s.getProcessingPassType(i) for i in range(s.getTrialNumProcessingPasses(t))]
            if KIN not in types:
                skipped.append((str(f), name, "pas de passage KINEMATICS"))
                continue
            k_pass = types.index(KIN)
            skel = skels.get(k_pass) or skels.setdefault(k_pass, s.readSkel(k_pass, ignoreGeometry=True))
            z, why = convert_trial(s, t, skel, k_pass, args, raw=source in args.raw_cop_sources)
            if z is None:
                skipped.append((str(f), name, why))
                continue
            longest = int(runs(z["usable"]).max(initial=0))
            if longest < args.min_run:
                skipped.append((str(f), name, f"plus long morceau utilisable {longest} < {args.min_run}"))
                continue
            key = (str(f.relative_to(args.root)), t)
            trial_ok = int(verdict[key]) if key in verdict else -1
            rel = Path(args.arms) / source / subject.split("/")[1] / \
                f"{subject_dir}_{t:03d}_{re.sub(r'[^A-Za-z0-9_-]', '_', name)}.npz"
            dest = args.out / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dofs = [skel.getDofByIndex(i).getName() for i in range(skel.getNumDofs())]
            np.savez_compressed(dest, **z, q_columns_json=json.dumps(dofs), dt=1 / args.fps, mass_kg=s.getMassKg(),
                                subject=subject, source=source, task=task, trial=name, trial_index=t,
                                trial_ok=np.int8(trial_ok))
            rows.append(dict(subject=subject, split_official=split_official, file=str(rel), source=source, task=task,
                             trial=name, trial_index=t, trial_ok=trial_ok, frames=len(z["usable"]),
                             usable_frames=int(z["usable"].sum()), clean_frames=int(z["clean"].sum()),
                             longest_run=longest, longest_clean_run=int(runs(z["clean"]).max(initial=0)),
                             mass_kg=round(s.getMassKg(), 2), raw_cop_frac=float(z["raw_cop_frac"]),
                             round_trip_error=round_trip_error(dict(z, mass_kg=s.getMassKg()))))
        print(f"[{k}/{len(files)}] {f.name}: {sum(r['subject'] == subject for r in rows)} essais gardes", flush=True)

    df = pd.DataFrame(rows)
    if len(df):
        df.insert(1, "split", make_split(df, args.test_fraction, args.val_fraction))
    df.to_csv(args.out / "variant_splits.csv", index=False)
    pd.DataFrame(skipped, columns=["file", "trial", "reason"]).to_csv(args.out / "skipped.csv", index=False)
    print(f"{len(df)} essais convertis, {len(skipped)} ecartes (skipped.csv)")
    if len(df):
        mins = lambda v: v.sum() / args.fps / 60
        ok = df.trial_ok == 1
        print(df.assign(ok_trials_min=df.usable_frames.where(ok, 0)).groupby(["split", "task"]).agg(
            subjects=("subject", "nunique"), trials=("trial", "size"), usable_min=("usable_frames", mins),
            ok_trials_min=("ok_trials_min", mins), clean_min=("clean_frames", mins)).round(1).to_string())
        print(f"erreur max aller-retour repere pied -> monde : {df.round_trip_error.max():.1e} poids du corps")


if __name__ == "__main__":
    main()
