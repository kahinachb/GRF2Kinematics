"""Construit un variant_splits.csv qui reunit deux datasets bilateraux (memes sujets, memes essais reels), sans retirer
de variantes : train = train A + train B, validation = validation A + validation B, test = test A + test B.

Le CSV est ecrit dans un dossier frere des deux datasets (<out>/variant_splits.csv), avec des chemins relatifs
(../<dataset>/GRF2Kinematics_bilateral/<Sujet>/variants/...). Il marche donc partout ou les trois dossiers sont
cote a cote : DATA/ en local, /datasets/GRF2Kine sur pfcalcul. --data-root <out> pour train_fm_causal_bilateral.py.

Usage:
  python process_data/make_combined_split.py \
      --a DATA/GRF2Kinematics_AllSubjects_3500_complete/GRF2Kinematics_bilateral \
      --b DATA/GRF2Kinematics_AllSubjects_5600_ContinuousDepth_90_110/GRF2Kinematics_bilateral \
      --out DATA/GRF2Kinematics_combined_original_ContinuousDepth
"""
import argparse
import csv
import os
from collections import Counter
from pathlib import Path

FIELDS = ["subject", "trial", "variant", "file", "split", "source_seed", "source_variant_id", "source_dataset"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a", type=Path, required=True, help="dataset A (dossier contenant variant_splits.csv)")
    p.add_argument("--b", type=Path, required=True, help="dataset B")
    p.add_argument("--out", type=Path, required=True, help="dossier de sortie, frere des datasets")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    rows, trials = [], {}
    for root in (args.a, args.b):
        rel = Path(os.path.relpath(root.resolve(), args.out.resolve()))
        name = root.resolve().parent.name
        for r in csv.DictReader(open(root / "variant_splits.csv")):
            f = root / r["file"]
            if not f.exists():
                raise FileNotFoundError(f)
            if trials.setdefault(r["subject"], r["trial"]) != r["trial"]:
                raise ValueError(f"{r['subject']}: essai {r['trial']} different entre les deux datasets")
            rows.append({**{k: r.get(k, "") for k in FIELDS[:-1]}, "file": str(rel / r["file"]), "source_dataset": name})

    with open(args.out / "variant_splits.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS)
        w.writeheader()
        w.writerows(rows)

    n = Counter((r["source_dataset"], r["split"]) for r in rows)
    print(f"-> {args.out / 'variant_splits.csv'} ({len(rows)} variantes)")
    for (src, split), k in sorted(n.items()):
        print(f"  {src:55s} {split:10s} {k:5d} ({k // len(trials)} par sujet)")


if __name__ == "__main__":
    main()
