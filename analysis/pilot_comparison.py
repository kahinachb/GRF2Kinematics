"""Comparaison par sujet demandee par l'equipe qui genere les donnees (#20) : controle (`loso`) contre candidat
(`loso_pilot`), sur l'essai reel du sujet tenu a l'ecart (a partir de la frame 199, un tirage par frame).

Quatre metriques, en degres : RMSE temporelle moyenne sur les 12 DDL des jambes, genou droit, et moyenne des 6 flexions
(hanche, genou, cheville, des deux cotes) sur les frames debout (genou droit mesure < 15 deg) et en squat. RMSE par DDL
sur le temps, moyennee sur les DDL, puis sujets ponderes egalement dans la ligne « mean ».

Sortie : un CSV par sujet (original, candidat, difference candidat - original) et le meme tableau en Markdown, avec le
critere de l'equipe : bascule seulement si les jambes ET le genou droit s'ameliorent et que la phase debout tient.

Usage:
  python analysis/pilot_comparison.py --control loso --candidate loso_pilot
  python analysis/pilot_comparison.py --control loso --candidate loso_pilot_seed1 --out results/.../pilot_seed1.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # racine du repo
from paths import FM_BILATERAL  # noqa: E402

SUBJECTS = ["Christine", "Jovana", "Jeremy", "Maria", "Serge", "Subject1", "Vincent"]
FLEX = ["Rhip_flex_ext", "Rknee_flex_ext", "Rankle_flex_ext", "Lhip_flex_ext", "Lknee_flex_ext", "Lankle_flex_ext"]
STAND_DEG = 15.
METRICS = ["legs_12", "right_knee", "standing_6_flexions", "squat_6_flexions"]


def scores(results, tag, subject, window):
    z = np.load(results / f"{tag}_{subject.lower()}" / f"window_{window}" / f"predictions_{subject}_real.npz")
    names = [str(n) for n in z["joint_names"]]
    ref, err = np.degrees(z["q_ref"]), np.degrees(z["q_pred"] - z["q_ref"])
    rmse = lambda e: np.sqrt((e ** 2).mean(0))  # noqa: E731
    stand = ref[:, names.index("Rknee_flex_ext")] < STAND_DEG
    ff = [names.index(n) for n in FLEX]
    return dict(legs_12=rmse(err[:, :12]).mean(), right_knee=rmse(err[:, names.index("Rknee_flex_ext")]),
                standing_6_flexions=rmse(err[stand][:, ff]).mean(), squat_6_flexions=rmse(err[~stand][:, ff]).mean(),
                standing_fraction=stand.mean())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=FM_BILATERAL)
    p.add_argument("--control", default="loso")
    p.add_argument("--candidate", default="loso_pilot")
    p.add_argument("--window", type=int, default=100)
    p.add_argument("--out", type=Path, default=None, help="defaut : <results>/<candidate>_tables/pilot_comparison.csv")
    args = p.parse_args()
    out = args.out or args.results / f"{args.candidate}_tables" / "pilot_comparison.csv"
    out.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for s in SUBJECTS:
        a, b = scores(args.results, args.control, s, args.window), scores(args.results, args.candidate, s, args.window)
        row = dict(subject=s, standing_fraction=a["standing_fraction"])
        for m in METRICS:
            row.update({f"{m}_original": a[m], f"{m}_candidate": b[m], f"{m}_difference": b[m] - a[m]})
        rows.append(row)
    t = pd.DataFrame(rows)
    t = pd.concat([t, pd.DataFrame([dict(subject="mean", **t.drop(columns="subject").mean())])], ignore_index=True)
    t.to_csv(out, index=False, float_format="%.3f")

    mean = t.iloc[-1]
    better = {m: mean[f"{m}_difference"] < 0 for m in METRICS}
    verdict = ("switch" if better["legs_12"] and better["right_knee"] and better["standing_6_flexions"] else
               "keep the original")
    lines = [f"# Pilot comparison: `{args.control}` (original) vs `{args.candidate}` (candidate)", "",
             "Real trial of the held-out subject from frame 199, one sample per frame. RMSE in degrees; "
             "difference = candidate − original (negative = candidate better). Standing = measured right knee < 15°.",
             "", "| subject | " + " | ".join(f"{m} orig / cand / Δ" for m in METRICS) + " |",
             "|---|" + "---:|" * len(METRICS)]
    for _, r in t.iterrows():
        lines.append(f"| {r['subject']} | " + " | ".join(
            f"{r[f'{m}_original']:.2f} / {r[f'{m}_candidate']:.2f} / {r[f'{m}_difference']:+.2f}" for m in METRICS)
            + " |")
    lines += ["", f"Team criterion (legs and right knee improve, standing holds): **{verdict}**."]
    out.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"-> {out}\n-> {out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
