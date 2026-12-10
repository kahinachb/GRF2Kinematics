"""Inventaire du jeu AddBiomechanics telecharge (#17) : tache x sujets x duree avec GRF valides.

Lit tous les .b3d sous --root (organisation de l'archive : <split>/<No_Arm|With_Arm>/<Source>_Formatted_.../...).
Les fichiers n'ont pas d'etiquette d'activite (getTrialTags vide) : la tache est deduite du nom d'origine de l'essai
(getTrialOriginalName) par mots-cles (TASKS ci-dessous, dans l'ordre). Les noms non reconnus vont dans « other » et
sont listes dans la sortie pour affiner les mots-cles.

Frame valide : getMissingGRF == notMissingGRF (forces fiables sur toute la frame).

Sorties dans --out :
  * addb_trials.csv : une ligne par essai (segment) : split, bras, source, sujet, nom, tache, frames, frames valides,
    dt, nombre de DDL, masse ;
  * addb_inventory.md : par tache (sujets, essais, minutes, minutes avec GRF valides), par source x tache, noms d'essais
    non reconnus.

Lecture : nimblephysics (Python 3.7-3.11), par ex. ~/Documents/THESE/addb_env.
  python process_data/count_addbiomechanics.py --root /pfcalcul/datasets/AddBiomechanics --out results/addb_inventory
"""
import argparse
import re
from pathlib import Path

import nimblephysics as nimble
import pandas as pd

# premier motif qui correspond (nom d'origine en minuscules) ; l'ordre compte (sit-to-stand avant stand, etc.)
TASKS = [
    ("squat", r"squat"),
    ("lunge", r"lunge"),
    ("jump", r"jump|hop|drop|cmj|leap|^dj"),
    ("balance / yoga / dance", r"tree|warrior|worrier|yoga|tai_?chi|ballet|whirl|kick|dance"),
    ("sit-to-stand", r"sts|sit|chair|stand_?up"),
    ("stairs", r"stair|step_?up|step_?down|ascen|descen"),
    ("ramp", r"ramp|incline|decline|slope"),
    ("running", r"run|jog|sprint"),
    ("walking", r"walk|gait|treadmill|tm_|level|normal|fast|slow|speed"),
    ("standing", r"stand|static|quiet|balance|calib|idl"),
    ("stairs", r"_step_"),  # Han2023 : 20220513_step_2 = descente d'une marche
    ("sport", r"tennis|serve"),
    ("balance / yoga / dance", r"stretch"),
]
# Sources dont les noms d'essais ne disent pas la tache (T016, t12, Trial29...). D'apres les protocoles publies et les
# etiquettes source_task de ForceBody (manifest.csv de kwonjoon/ForceBody sur Hugging Face, memes fichiers .b3d).
SOURCE_TASK = {
    "Moore2015": "walking",     # marche sur tapis, avec et sans perturbations
    "Fregly2012": "walking",    # variantes de marche (bouncy, crouch, medial thrust, smooth) et virages
    "Tiziana2019": "walking",   # marche, sur les talons, sur la pointe ; quelques escaliers, numeros differents par sujet
    "vanderZee2022": "walking", # marche sur tapis (trial1, trial10...) ; l'essai « standing » reste debout
}
LI2021 = {"Trial29": "squat", "Trial30": "squat", "Trial34": "standing", "Trial35": "standing",  # flexion du genou
          "Trial36": "standing"}  # transfert de poids ; les autres essais de Li2021 sont de la marche
VALID = nimble.biomechanics.MissingGRFReason.notMissingGRF


def task_of(name, source=None):
    if source in SOURCE_TASK and not re.search(r"stand|static", name.lower()):
        return SOURCE_TASK[source]
    if source == "Li2021":
        return LI2021.get(name, "walking")
    n = name.lower()
    for task, pat in TASKS:
        if re.search(pat, n):
            return task
    return "other"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("results/addb_inventory"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    files = sorted(args.root.rglob("*.b3d"))
    print(f"{len(files)} fichiers .b3d", flush=True)
    rows = []
    for k, f in enumerate(files, 1):
        rel = f.relative_to(args.root).parts
        split, arms, source = rel[0], rel[1], rel[2].split("_Formatted")[0]
        subject = f"{source}/{rel[3] if len(rel) > 4 else f.stem}"
        try:
            s = nimble.biomechanics.SubjectOnDisk(str(f))
        except Exception as e:  # fichier tronque ou illisible
            print(f"ERREUR {f}: {e}", flush=True)
            continue
        for t in range(s.getNumTrials()):
            name = s.getTrialOriginalName(t) or s.getTrialName(t)
            missing = s.getMissingGRF(t)
            rows.append(dict(split=split, arms=arms, source=source, subject=subject, file=str(f.relative_to(args.root)),
                             trial=name, task=task_of(name, source), frames=s.getTrialLength(t),
                             valid=sum(1 for m in missing if m == VALID), dt=s.getTrialTimestep(t),
                             dofs=s.getNumDofs(), mass=s.getMassKg()))
        if k % 20 == 0:
            print(f"[{k}/{len(files)}]", flush=True)
    df = pd.DataFrame(rows)
    df["minutes"] = df.frames * df.dt / 60
    df["valid_minutes"] = df.valid * df.dt / 60
    df.to_csv(args.out / "addb_trials.csv", index=False, float_format="%.4f")

    def table(g, keys):
        t = g.groupby(keys).agg(subjects=("subject", "nunique"), trials=("trial", "size"),
                                minutes=("minutes", "sum"), valid_minutes=("valid_minutes", "sum"))
        return t.round(1).reset_index()

    def md(t):
        cols = list(t.columns)
        lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in t.itertuples(index=False)]
        return "\n".join(lines)

    by_task = {a: table(g, ["task"]).sort_values("valid_minutes", ascending=False) for a, g in df.groupby("arms")}
    other = (df[df.task == "other"].assign(prefix=lambda d: d.trial.str.replace(r"[\d_\-]+$", "", regex=True))
             .groupby(["source", "prefix"]).size().reset_index(name="trials").sort_values("trials", ascending=False))
    names = (df.assign(prefix=lambda d: d.trial.str.replace(r"[\d_\-]+$", "", regex=True))
             .groupby(["source", "task"]).prefix.agg(lambda s: ", ".join(sorted(set(s))[:12])).reset_index())
    text = ["# Inventaire AddBiomechanics", "",
            f"Racine : `{args.root}`. {df.file.nunique()} fichiers, {df.subject.nunique()} sujets (par source), "
            f"{len(df)} essais (segments). Tache deduite du nom d'origine de l'essai (mots-cles de "
            f"`process_data/count_addbiomechanics.py`). Minutes valides : frames ou getMissingGRF == notMissingGRF.",
            "", "## DDL du modele", "", md(df.groupby(["arms", "dofs"]).subject.nunique().reset_index(name="subjects"))]
    for a, t in by_task.items():
        text += ["", f"## Par tache ({a})", "", md(t)]
    text += ["", "## Par source et tache (tous les bras)", "", md(table(df, ["arms", "source", "task"])),
             "", "## Noms d'essais par source et tache (12 premiers prefixes)", "", md(names),
             "", "## Noms non reconnus (tache « other »)", "", md(other.head(80))]
    (args.out / "addb_inventory.md").write_text("\n".join(text) + "\n")
    print("\n".join(text[:40]))


if __name__ == "__main__":
    main()
