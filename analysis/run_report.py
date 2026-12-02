"""Analyse standard d'un run LOSO, a lancer apres chaque entrainement (FM, Bi-LSTM, autre dataset...).

Lit <results>/<tag>_<sujet>/window_<W>/metrics_per_dof_<Sujet>_{synth_test,real_full}.csv et
predictions_<Sujet>_real.npz, et produit :
  * Table 1 : RMSE et CC moyens par region (bas du corps 12 DDL, haut du corps 17, corps entier 29), synth et reel ;
  * Table 2 : pires et meilleurs DDL par region (RMSE la plus haute / basse, CC le plus bas / haut), synth et reel ;
  * Table 3 : par fold (sujet tenu a l'ecart), reel : jambes, genou droit, haut du corps, 29, CC jambes ;
  * les tables par DDL de make_loso_tables.py (<tag>_tables/loso_tables.md) ;
  * les figures par DDL sur l'essai reel, bas et haut du corps, pour les 7 sujets
    (figures/<tag>_real_dof/<Sujet>_real_{lower,upper}_body.png).

Moyennes sur les 7 sujets tenus a l'ecart ; CC = moyenne des correlations de Pearson par DDL.
Sortie : <results>/<tag>_tables/run_summary.md (loso_tables/ pour le run de reference « loso »).

Usage:
  python analysis/run_report.py --tag loso_mixed --label "trained on the 50/50 mix"
  python analysis/run_report.py --results results/lstm_bilateral --tag loso_bilstm --window 40 --model Bi-LSTM-MLP --label "with anthropometry"
"""
import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "visualization")]
from paths import FM_BILATERAL  # noqa: E402

SUBJECTS = ["Christine", "Jovana", "Jeremy", "Maria", "Serge", "Subject1", "Vincent"]
REGIONS = {"Lower body (12 DoF)": slice(0, 12), "Upper body (17 DoF)": slice(12, 29), "Full body (29 DoF)": slice(0, 29)}
DOMAINS = {"synth_test": "synth", "real_full": "real"}


def load(results, tag, window):
    rows = []
    for s in SUBJECTS:
        for dom in DOMAINS:
            f = results / f"{tag}_{s.lower()}" / f"window_{window}" / f"metrics_per_dof_{s}_{dom}.csv"
            if not f.exists():
                sys.exit(f"absent : {f} (run incomplet ?)")
            m = pd.read_csv(f); m["subject"] = s; m["domain"] = DOMAINS[dom]
            rows.append(m)
    return pd.concat(rows, ignore_index=True)


def md(df, fmt="{:.2f}"):
    out = ["| " + " | ".join([df.index.name or ""] + list(df.columns)) + " |",
           "|---|" + "".join("---:|" if pd.api.types.is_numeric_dtype(df[c]) else "---|" for c in df.columns)]
    for i, r in df.iterrows():
        out.append("| " + " | ".join([str(i)] + [fmt.format(v) if isinstance(v, float) else str(v) for v in r]) + " |")
    return "\n".join(out)


def extremes(mean, region, sl):
    """Pires et meilleurs DDL d'une region ; si le DDL differe entre synth et reel, les deux sont nommes."""
    rows = []
    for crit, metric, fn in (("Highest RMSE", "rmse_deg", "idxmax"), ("Lowest RMSE", "rmse_deg", "idxmin"),
                             ("Lowest CC", "cc", "idxmin"), ("Highest CC", "cc", "idxmax")):
        t = mean[metric].iloc[sl]
        ds, dr = getattr(t["synth"], fn)(), getattr(t["real"], fn)()
        name = ds if ds == dr else f"{ds} (synth), {dr} (real)"
        unit = "°" if metric == "rmse_deg" else ""
        rows.append({"Region": region, "Criterion": crit, "DoF": name,
                     "Synth": f"{t.loc[ds, 'synth']:.2f}{unit}", "Real": f"{t.loc[dr, 'real']:.2f}{unit}"})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=FM_BILATERAL)
    ap.add_argument("--tag", default="loso")
    ap.add_argument("--window", type=int, default=100)
    ap.add_argument("--label", default=None, help="description du run (titres des figures et du resume)")
    ap.add_argument("--model", default="Causal FM", help="nom du modele dans les figures (ex. Bi-LSTM-MLP)")
    ap.add_argument("--no-figures", action="store_true")
    args = ap.parse_args()
    out = args.results / ("loso_tables" if args.tag == "loso" else f"{args.tag}_tables")
    out.mkdir(parents=True, exist_ok=True)

    d = load(args.results, args.tag, args.window)
    names = list(dict.fromkeys(d.dof))
    mean = d.pivot_table(index="dof", columns="domain", values=["rmse_deg", "cc"]).reindex(names)

    t1 = pd.DataFrame({r: {"RMSE synth (deg)": mean["rmse_deg"]["synth"].iloc[sl].mean(),
                           "RMSE real (deg)": mean["rmse_deg"]["real"].iloc[sl].mean(),
                           "CC synth": mean["cc"]["synth"].iloc[sl].mean(),
                           "CC real": mean["cc"]["real"].iloc[sl].mean()} for r, sl in REGIONS.items()}).T
    t1.index.name = "Region"
    t2 = pd.DataFrame(extremes(mean, "Lower body", REGIONS["Lower body (12 DoF)"])
                      + extremes(mean, "Upper body", REGIONS["Upper body (17 DoF)"])).set_index("Region")
    real = d[d.domain == "real"]
    rows = []
    for s in SUBJECTS:
        m = real[real.subject == s].set_index("dof").reindex(names)
        rows.append({"Held-out subject": s, "RMSE lower body": m.rmse_deg.iloc[:12].mean(),
                     "RMSE right knee": m.loc["Rknee_flex_ext", "rmse_deg"],
                     "RMSE upper body": m.rmse_deg.iloc[12:].mean(), "RMSE all 29": m.rmse_deg.mean(),
                     "CC lower body": m.cc.iloc[:12].mean(), "CC upper body": m.cc.iloc[12:].mean()})
    t3 = pd.DataFrame(rows).set_index("Held-out subject")
    t3.loc["**Mean**"] = t3.mean()

    title = f"`{args.tag}`" + (f" ({args.label})" if args.label else "")
    doc = [f"# Run summary: {title}", "",
           f"W = {args.window}. Averages over the 7 subjects held out of training (one per LOSO fold). "
           "Synth = their 75 synthetic test variants (every 5th frame); real = their full real trial (from frame 199). "
           "CC = mean of the per-DoF Pearson correlations. RMSE in degrees.", "",
           "## Table 1: RMSE and CC by body region", "", md(t1), "",
           "## Table 2: Hardest and easiest DoF per region", "", md(t2), "",
           "## Table 3: Per held-out subject (real trial)", "", md(t3), "",
           f"Per-DoF tables: `{out.name}/loso_tables.md`. Figures: `figures/{args.tag}_real_dof/`.", ""]
    (out / "run_summary.md").write_text("\n".join(doc))
    print("\n".join(doc))

    subprocess.run([sys.executable, str(ROOT / "analysis" / "make_loso_tables.py"), "--results", str(args.results),
                    "--window", str(args.window), "--tag", args.tag], check=True, stdout=subprocess.DEVNULL)
    if not args.no_figures:
        cmd = [sys.executable, str(ROOT / "visualization" / "plot_loso_real_dof.py"), "--results", str(args.results),
               "--window", str(args.window), "--tag", args.tag, "--all", "--model", args.model]
        subprocess.run(cmd + (["--label", args.label] if args.label else []), check=True, stdout=subprocess.DEVNULL)
    print(f"-> {out / 'run_summary.md'}, {out / 'loso_tables.md'}, {args.results / 'figures' / (args.tag + '_real_dof')}/")


if __name__ == "__main__":
    main()
