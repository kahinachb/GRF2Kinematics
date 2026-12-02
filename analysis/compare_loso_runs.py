"""Compare deux runs LOSO du FM causal sur l'essai reel du sujet tenu a l'ecart : RMSE des 12 DDL des jambes et
RMSE de la flexion du genou droit, par sujet et moyenne sur les 7 sujets.

Lit results/fm_causal_bilateral/<tag>_<sujet>/summary.csv (role=test, domain=real_full, window=--window), soit
exactement les chiffres du rapport LOSO (evaluation a partir de la frame 199, un tirage par frame).

Usage: python analysis/compare_loso_runs.py --runs loso loso_mixed --labels original "50/50 mix"
       python analysis/compare_loso_runs.py --runs loso loso_bilstm --results-b results/lstm_bilateral --window 100 40 --labels FM Bi-LSTM
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # racine du repo (paths)
from paths import FM_BILATERAL  # noqa: E402

SUBJECTS = ["Christine", "Jovana", "Jeremy", "Maria", "Serge", "Subject1", "Vincent"]


def load(results, tag, window):
    rows = {}
    for s in SUBJECTS:
        f = results / f"{tag}_{s.lower()}" / "summary.csv"
        if not f.exists():
            print(f"absent : {f}")
            continue
        d = pd.read_csv(f)
        r = d[(d.role == "test") & (d.domain == "real_full") & (d.window == window)].iloc[0]
        rows[s] = dict(legs=r.rmse_legs, rknee=r.rmse_rknee)
    if len(rows) < len(SUBJECTS):  # une moyenne sur des folds differents ne serait pas comparable
        sys.exit(f"run {tag} incomplet ({len(rows)}/{len(SUBJECTS)} folds dans {results})")
    return pd.DataFrame(rows).T


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=FM_BILATERAL)
    p.add_argument("--runs", nargs=2, default=["loso", "loso_mixed"])
    p.add_argument("--labels", nargs=2, default=None)
    p.add_argument("--window", type=int, nargs="+", default=[100], help="une fenetre, ou une par run")
    p.add_argument("--results-b", type=Path, default=None, help="dossier du 2e run s'il differe (ex. results/lstm_bilateral)")
    p.add_argument("--out", type=Path, default=None, help="fichier markdown de sortie (optionnel)")
    args = p.parse_args()
    labels = args.labels or args.runs

    wins = args.window * 2 if len(args.window) == 1 else args.window
    roots = [args.results, args.results_b or args.results]
    a, b = (load(r, t, w) for r, t, w in zip(roots, args.runs, wins))
    t = pd.concat({labels[0]: a, labels[1]: b}, axis=1).reindex(SUBJECTS)
    lines = ["| Held-out subject | Legs RMSE, " + labels[0] + " (deg) | Legs RMSE, " + labels[1] + " (deg) | Δ legs | "
             "Right knee RMSE, " + labels[0] + " (deg) | Right knee RMSE, " + labels[1] + " (deg) | Δ right knee |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    rows = list(t.iterrows()) + [("**Mean (7)**", t.mean())]
    for s, r in rows:
        la, lb, ka, kb = r[(labels[0], "legs")], r[(labels[1], "legs")], r[(labels[0], "rknee")], r[(labels[1], "rknee")]
        lines.append(f"| {s} | {la:.2f} | {lb:.2f} | {lb - la:+.2f} | {ka:.2f} | {kb:.2f} | {kb - ka:+.2f} |")
    text = "\n".join(lines)
    print(text)
    if args.out:
        args.out.write_text(text + "\n")


if __name__ == "__main__":
    main()
