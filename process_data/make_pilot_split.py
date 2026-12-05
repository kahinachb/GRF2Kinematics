"""Construit le split de l'experience « pilot » (#20) a partir de l'index fourni par l'equipe qui genere les donnees
(DATA/Kahina_flow_matching_handoff/candidate_training_index.csv).

* train : les lignes de l'index, 350 variantes originales + 35 variantes « pilot » de ContinuousDepth 90-110 par sujet,
  avec leurs poids de perte debout / squat (colonnes fm_100_frame_targets_{standing,squat}_weight de l'index) ;
* validation et test : ceux du dataset original, inchanges (poids 1), comme pour le controle `loso`.

L'index designe chaque fichier par (archive, membre) : l'archive <nom>.zip correspond au dossier <nom>/ extrait a cote
des autres datasets. Le CSV est ecrit avec des chemins relatifs (../<dataset>/GRF2Kinematics_bilateral/...) : il marche
partout ou les dossiers sont cote a cote (DATA/ en local, /datasets/GRF2Kine sur pfcalcul).
--data-root <out> --frame-weights --match-updates-source original pour train_fm_causal_bilateral.py.

Usage:
  python process_data/make_pilot_split.py \
      --index DATA/Kahina_flow_matching_handoff/candidate_training_index.csv \
      --original DATA/GRF2Kinematics_AllSubjects_3500_complete/GRF2Kinematics_bilateral \
      --out DATA/GRF2Kinematics_pilot_weighted
"""
import argparse
import csv
import os
from collections import Counter
from pathlib import Path

FIELDS = ["subject", "trial", "variant", "file", "split", "source", "source_dataset",
          "standing_weight", "squat_weight"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--index", type=Path, required=True, help="candidate_training_index.csv de l'equipe")
    p.add_argument("--original", type=Path, required=True,
                   help="dataset original (dossier contenant variant_splits.csv) : validation et test")
    p.add_argument("--out", type=Path, required=True, help="dossier de sortie, frere des datasets")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = args.original.resolve().parent.parent  # dossier qui contient les datasets extraits

    rows = []
    for r in csv.DictReader(open(args.index)):
        if r["split"] != "train":
            raise ValueError(f"ligne {r['member']} : split {r['split']}, l'index ne doit contenir que du train")
        dataset = r["archive"].removesuffix(".zip")
        f = data / dataset / r["member"]
        if not f.exists():
            raise FileNotFoundError(f)
        rows.append(dict(subject=r["subject"], trial=r["trial"], variant=r["variant"],
                         file=os.path.relpath(f, args.out.resolve()), split="train", source=r["source"],
                         source_dataset=dataset, standing_weight=r["fm_100_frame_targets_standing_weight"],
                         squat_weight=r["fm_100_frame_targets_squat_weight"]))

    rel = Path(os.path.relpath(args.original.resolve(), args.out.resolve()))
    for r in csv.DictReader(open(args.original / "variant_splits.csv")):
        if r["split"] == "train":
            continue
        f = args.original / r["file"]
        if not f.exists():
            raise FileNotFoundError(f)
        rows.append(dict(subject=r["subject"], trial=r["trial"], variant=r["variant"], file=str(rel / r["file"]),
                         split=r["split"], source="original", source_dataset=args.original.resolve().parent.name,
                         standing_weight=1.0, squat_weight=1.0))

    with open(args.out / "variant_splits.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        w.writerows(rows)

    n = Counter((r["split"], r["source"]) for r in rows)
    n_subjects = len({r["subject"] for r in rows})
    print(f"-> {args.out / 'variant_splits.csv'} ({len(rows)} variantes, {n_subjects} sujets)")
    for (split, src), k in sorted(n.items()):
        print(f"  {split:10s} {src:9s} {k:5d} ({k // n_subjects} par sujet)")


if __name__ == "__main__":
    main()
