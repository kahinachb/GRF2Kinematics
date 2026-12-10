"""Verification des GRFM AddBiomechanics : 6D par pied, pieds separes, aucun autre contact (#17).

On ne veut que des essais ou chaque pied a sa propre mesure (force, CoP, moment) et ou rien d'autre ne touche le
sol (pas de chaise sur le bassin). Pour chaque essai, sur les frames aux GRF fiables (getMissingGRF ==
notMissingGRF), une frame sur --stride, passage KINEMATICS (IK sur marqueurs seuls) :

  * autre contact : part des frames ou un corps autre que calcn_r / calcn_l recoit plus de --load-bw fois le poids
    du corps (par ex. le
    bassin sur une chaise instrumentee). Ces frames sont a exclure ; tous les tests suivants ne portent que sur les
    frames ou seuls les pieds touchent le sol ;
  * double appui : part des frames ou les deux pieds sont en charge (> --load-bw fois le poids du corps) ;
Les tests sur le CoP (confondus, hors du pied, inverses) ne portent que sur les frames ou le pied porte plus de
--cop-load fois le poids du corps : sous quelques dizaines de N, le CoP est trop bruite.

  * CoP confondus : en double appui, part des frames ou les deux CoP sont a moins de --merged m l'un de l'autre
    (une seule mesure pour les deux pieds, par ex. tapis a une seule bande) ;
  * CoP hors du pied : part des frames en charge ou le CoP d'un pied est a plus de --off-foot m (dans le plan
    horizontal) du segment calcaneus - orteils de ce pied (d'apres la cinematique), prolonge de --heel-margin
    derriere et --toe-margin devant (les origines des corps ne couvrent ni le talon ni la pointe du pied) ;
  * pieds inverses : part des frames en charge ou le CoP d'un pied est plus proche de l'autre pied que du sien ;
  * force sur pied en l'air : part des frames ou un pied est a plus de --airborne m au-dessus de sa propre hauteur
    pose au sol (5e centile, sur l'essai, du point le plus bas entre calcaneus et orteils) mais recoit plus de
    --load-bw fois le poids du corps.

CoP brut (--raw-cop-sources, Carter2023 par defaut) : le CoP des passages de traitement de Carter2023 reste fige
pendant l'appui ; on prend celui de la plateforme brute qui porte la force du pied (fonction raw_cop). Colonne
raw_cop_frac : part des contacts en charge ainsi remplaces.

Decalage des plateformes (--zero-offset, par defaut) : certaines plateformes ne sont pas remises a zero (vanderZee2022 :
jusqu'a ~30 N sous un pied en l'air). Pour chaque pied, le decalage est la mediane de sa force sur les frames ou il est
en l'air (plus de --airborne m au-dessus de sa hauteur posee, au moins --min-air-frames frames) ; on le retranche avant
les tests. Colonnes offset_r_N / offset_l_N (composante verticale).

Verdict par essai : « ok » si chaque taux est sous --tol, sinon la liste des problemes. Un essai avec un autre
contact sur une partie des frames reste « ok » pour ses frames « pieds seuls » (colonne note). Sorties dans --out : addb_grfm_check.csv (une ligne par essai) et addb_grfm_check.md (bilan par source).

Environnement : nimblephysics, numpy < 2, pandas.
  python process_data/check_addbiomechanics_grfm.py --root /pfcalcul/datasets/AddBiomechanics --out results/addb_inventory
"""
import argparse
from pathlib import Path

import nimblephysics as nimble
import numpy as np
import pandas as pd

VALID = nimble.biomechanics.MissingGRFReason.notMissingGRF
KIN = nimble.biomechanics.ProcessingPassType.KINEMATICS
FEET = {"calcn_r": "toes_r", "calcn_l": "toes_l"}
H = [0, 2]  # axes horizontaux (y vertical dans AddBiomechanics)


def dist_to_segment(p, a, b, back=0.0, front=0.0):
    """Distance horizontale de p au segment [a, b] (tableaux (n, 3)), prolonge de back avant a et front apres b."""
    p, a, b = p[:, H], a[:, H], b[:, H]
    d = (b - a) / np.maximum(np.linalg.norm(b - a, axis=1, keepdims=True), 1e-9)
    a, b = a - back * d, b + front * d
    ab = b - a
    u = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1)
    return np.linalg.norm(p - (a + u[:, None] * ab), axis=1)


def foot_height(heel, toes):
    """Hauteur (m) du point le plus bas du pied (calcaneus ou orteils) au-dessus de ce pied pose (5e centile)."""
    low = np.minimum(heel[:, 1], toes[:, 1])
    return low - np.percentile(low, 5)


def airborne_offset(x, height, airborne, min_frames):
    """Decalage d'une voie de plateforme : mediane de x (n, ...) sur les frames ou le pied est a plus de airborne m
    au-dessus de sa hauteur posee ; zero s'il y en a moins de min_frames (pied jamais en l'air, par ex. debout)."""
    air = height > airborne
    return np.median(x[air], axis=0) if air.sum() >= min_frames else np.zeros(x.shape[1:])


def raw_cop(frames, F, P, T=None, tol=0.01):
    """Remplace le CoP de chaque contact par celui de la plateforme brute qui porte exactement sa force.

    Carter2023 : le CoP des passages de traitement reste fige pendant l'appui, le CoP brut suit le pied (voir
    docs/research/addbiomechanics.md). frames lues avec includeSensorData=True ; F, P, T (n, contacts, 3), repere du
    labo (y vertical). Un contact prend la plateforme dont la force est a moins de tol * |F| + 1 N de la sienne (le
    passage KINEMATICS garde les forces brutes) ; sinon (une plateforme pour deux pieds en double appui) il garde le
    CoP du passage. Le moment libre devient vertical : composante verticale du moment du passage, transportee au CoP
    brut (elle egale alors le moment vertical brut) ; les composantes horizontales, perdues par le passage, sont nulles
    au CoP par definition. Renvoie P, T et la part des contacts en charge (> 1 N) remplaces."""
    P = P.copy()
    T = None if T is None else T.copy()
    n_on = n_raw = 0
    for j, fr in enumerate(frames):
        RF = np.array(fr.rawForcePlateForces).reshape(-1, 3)
        RP = np.array(fr.rawForcePlateCenterOfPressures).reshape(-1, 3)
        for c in range(F.shape[1]):
            nf = np.linalg.norm(F[j, c])
            if nf <= 1:
                continue
            n_on += 1
            if not len(RF):
                continue
            d = np.linalg.norm(RF - F[j, c], axis=1)
            p = int(np.argmin(d))
            if d[p] <= tol * nf + 1:
                if T is not None:
                    T[j, c] = [0.0, T[j, c, 1] + np.cross(P[j, c] - RP[p], F[j, c])[1], 0.0]
                P[j, c] = RP[p]
                n_raw += 1
    return P, T, n_raw / max(n_on, 1)


def check_trial(s, t, skel, k_pass, args, raw=False):
    contacts = list(s.getGroundForceBodies())
    feet = [c for c in contacts if c in FEET]
    others = [i for i, c in enumerate(contacts) if c not in FEET]
    frames = list(s.readFrames(t, 0, s.getTrialLength(t), includeSensorData=raw,
                               includeProcessingPasses=True))[::args.stride]
    # statut lu sur l'essai : Frame.missingGRFReason n'est rempli que si on lit aussi les donnees capteurs
    valid = [m == VALID for m in s.getMissingGRF(t)][::args.stride]
    frames = [f for f, ok in zip(frames, valid) if ok]
    out = dict(valid_frames_checked=len(frames), contacts=" ".join(contacts))
    if len(feet) != 2:
        out["problems"] = "pas deux pieds en contact"
        return out
    if not frames:
        out["problems"] = "aucune frame fiable"
        return out
    i_r, i_l = contacts.index("calcn_r"), contacts.index("calcn_l")
    F = np.array([f.processingPasses[k_pass].groundContactForce for f in frames]).reshape(len(frames), -1, 3)
    P = np.array([f.processingPasses[k_pass].groundContactCenterOfPressure for f in frames]).reshape(len(frames), -1, 3)
    if raw:
        P, _, out["raw_cop_frac"] = raw_cop(frames, F, P)
    bodies = {n: skel.getBodyNode(n) for n in ["calcn_r", "toes_r", "calcn_l", "toes_l"]}
    pos = {n: np.zeros((len(frames), 3)) for n in bodies}
    for k, f in enumerate(frames):
        skel.setPositions(f.processingPasses[k_pass].pos)
        for n, b in bodies.items():
            pos[n][k] = b.getWorldTransform().translation()
    for side in "rl":
        out[f"offset_{side}_N"] = 0.0
        if args.zero_offset:
            i = contacts.index(f"calcn_{side}")
            o = airborne_offset(F[:, i], foot_height(pos[f"calcn_{side}"], pos[f"toes_{side}"]), args.airborne,
                                args.min_air_frames)
            F[:, i] -= o
            out[f"offset_{side}_N"] = float(o[1])
    load = np.linalg.norm(F, axis=2) > args.load_bw * s.getMassKg() * 9.81  # (n, corps)
    cop_ok = np.linalg.norm(F, axis=2) > args.cop_load * s.getMassKg() * 9.81  # CoP assez charge pour etre fiable
    other = load[:, others].any(1) if others else np.zeros(len(frames), bool)
    out["other_contact"] = other.mean()
    out["feet_only_frames"] = int((~other).sum())
    if other.all():
        out["problems"] = "autre contact sur toutes les frames"
        return out
    # la suite ne porte que sur les frames ou seuls les pieds touchent le sol (celles qu'on gardera)
    keep = ~other
    F, P, load, cop_ok = F[keep], P[keep], load[keep], cop_ok[keep]
    pos = {n: x[keep] for n, x in pos.items()}
    both = load[:, i_r] & load[:, i_l]
    out["double_support"] = both.mean()
    sep = np.linalg.norm(P[:, i_r][:, H] - P[:, i_l][:, H], axis=1)
    both_cop = cop_ok[:, i_r] & cop_ok[:, i_l]
    out["cop_merged"] = (sep[both_cop] < args.merged).mean() if both_cop.any() else 0.0
    off, swapped, air = [], [], []
    for side, other in [("r", "l"), ("l", "r")]:
        i = contacts.index(f"calcn_{side}")
        on = cop_ok[:, i]
        m = (args.heel_margin, args.toe_margin)
        d_own = dist_to_segment(P[:, i], pos[f"calcn_{side}"], pos[f"toes_{side}"], *m)
        d_other = dist_to_segment(P[:, i], pos[f"calcn_{other}"], pos[f"toes_{other}"], *m)
        off.append(d_own[on] > args.off_foot)
        swapped.append(d_other[on] < d_own[on])
        air.append(load[:, i] & (foot_height(pos[f"calcn_{side}"], pos[f"toes_{side}"]) > args.airborne))
        out[f"cop_to_foot_median_{side}"] = float(np.median(d_own[on])) if on.any() else np.nan
    out["cop_off_foot"] = np.concatenate(off).mean() if sum(map(len, off)) else 0.0
    out["feet_swapped"] = np.concatenate(swapped).mean() if sum(map(len, swapped)) else 0.0
    out["force_on_airborne_foot"] = np.concatenate(air).mean()
    problems = []
    for key, label in [("cop_merged", "CoP confondus"), ("cop_off_foot", "CoP hors du pied"),
                       ("feet_swapped", "pieds inverses"), ("force_on_airborne_foot", "force sur pied en l'air")]:
        if out[key] > args.tol:
            problems.append(label)
    out["problems"] = ", ".join(problems) or "ok"
    if out["other_contact"] > 0:
        out["note"] = f"{out['other_contact']:.0%} des frames avec un autre contact, a exclure"
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("results/addb_inventory"))
    p.add_argument("--stride", type=int, default=5)
    p.add_argument("--load-bw", type=float, default=0.08,
                   help="part du poids du corps au-dessus de laquelle un corps est en charge (vanderZee2022 : bruit "
                        "de plateforme de +-40 a 60 N sous un pied en l'air)")
    p.add_argument("--zero-offset", action=argparse.BooleanOptionalAction, default=True,
                   help="retrancher le decalage de chaque plateforme, mesure quand le pied est en l'air")
    p.add_argument("--min-air-frames", type=int, default=10, help="frames analysees en l'air minimales pour le decalage")
    p.add_argument("--raw-cop-sources", nargs="*", default=["Carter2023"],
                   help="sources dont le CoP est pris sur les plateformes brutes (CoP des passages fige)")
    p.add_argument("--cop-load", type=float, default=0.10,
                   help="tests sur le CoP seulement si le pied porte plus de cette part du poids du corps")
    p.add_argument("--merged", type=float, default=0.05)
    p.add_argument("--off-foot", type=float, default=0.10)
    p.add_argument("--heel-margin", type=float, default=0.04, help="prolongement (m) du pied derriere le calcaneus")
    p.add_argument("--toe-margin", type=float, default=0.07, help="prolongement (m) du pied devant les orteils")
    p.add_argument("--airborne", type=float, default=0.05)
    p.add_argument("--tol", type=float, default=0.05, help="part de frames toleree pour chaque probleme")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows = []
    files = sorted(args.root.rglob("*.b3d"))
    for k, f in enumerate(files, 1):
        parts = f.parts  # <split>/<No_Arm|With_Arm>/<Source>_Formatted_.../... ; racine quelconque
        src = next((x for x in parts if "_Formatted" in x), f.stem)
        base = dict(split=next((x for x in parts if x in ("train", "test")), ""),
                    arms=next((x for x in parts if x in ("No_Arm", "With_Arm")), ""),
                    source=src.split("_Formatted")[0], file=str(f.relative_to(args.root)))
        try:
            s = nimble.biomechanics.SubjectOnDisk(str(f))
        except Exception as e:  # fichier vide ou tronque (il y en a dans l'archive)
            rows.append(dict(base, trial="", problems=f"fichier illisible: {str(e)[:60]}"))
            continue
        skels = {}  # un squelette par passage, lu une seule fois par sujet
        for t in range(s.getNumTrials()):
            types = [s.getProcessingPassType(i) for i in range(s.getTrialNumProcessingPasses(t))]
            if KIN not in types:
                rows.append(dict(base, trial=s.getTrialOriginalName(t), trial_index=t, problems="pas de passage KINEMATICS"))
                continue
            k_pass = types.index(KIN)
            skel = skels.get(k_pass) or skels.setdefault(k_pass, s.readSkel(k_pass, ignoreGeometry=True))
            r = dict(base, trial=s.getTrialOriginalName(t) or s.getTrialName(t), trial_index=t, frames=s.getTrialLength(t),
                     dt=s.getTrialTimestep(t),
                     **check_trial(s, t, skel, k_pass, args, raw=base["source"] in args.raw_cop_sources))
            r["valid_minutes"] = r["valid_frames_checked"] * args.stride * r["dt"] / 60
            r["feet_only_minutes"] = r.get("feet_only_frames", 0) * args.stride * r["dt"] / 60
            rows.append(r)
        print(f"[{k}/{len(files)}] {f.name}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(args.out / "addb_grfm_check.csv", index=False, float_format="%.4f")

    rates = ["other_contact", "double_support", "cop_merged", "cop_off_foot", "feet_swapped",
             "force_on_airborne_foot"]
    df["ok"] = df.problems == "ok"
    df["offset_N"] = df.reindex(columns=["offset_r_N", "offset_l_N"]).abs().max(axis=1)
    src = df.groupby(["arms", "source"]).agg(
        trials=("trial", "size"), trials_ok=("ok", "sum"),
        valid_minutes=("valid_minutes", "sum"),
        feet_only_minutes_ok=("feet_only_minutes", lambda v: v[df.loc[v.index, "ok"]].sum()),
        **{r: (r, "mean") for r in rates}, offset_N_median=("offset_N", "median")).reset_index()
    prob = (df[~df.ok].assign(problem=df.problems.str.split(", ")).explode("problem")
            .groupby(["source", "problem"]).size().reset_index(name="trials"))

    def md(t):
        lines = ["| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)]
        fmt = lambda v: f"{v:.2f}" if isinstance(v, float) else str(v)
        return "\n".join(lines + ["| " + " | ".join(fmt(v) for v in r) + " |" for r in t.itertuples(index=False)])

    text = f"""# Verification des GRFM AddBiomechanics (6D par pied, pieds separes, aucun autre contact)

Script : `process_data/check_addbiomechanics_grfm.py`. Racine `{args.root}`. Frames aux GRF fiables, une sur
{args.stride}, passage KINEMATICS. En charge : force > {args.load_bw:.0%} du poids du corps, decalage des plateformes
{"retranche" if args.zero_offset else "garde"}. Seuils : CoP confondus < {args.merged} m,
CoP hors du pied > {args.off_foot} m, pied en l'air > {args.airborne} m ; tolerance {args.tol:.0%} des frames
; frames avec un autre contact exclues des tests et des minutes « pieds seuls ». Les taux sont des moyennes sur les
essais.

## Par source

{md(src)}

## Problemes (nombre d'essais)

{md(prob) if len(prob) else "Aucun."}
"""
    (args.out / "addb_grfm_check.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
