"""Per-DoF tables (RMSE in deg, CC) of the causal FM LOSO runs, for each fold, on the held-out subject.

Reads results/fm_causal_bilateral/loso_<subject>/window_<W>/metrics_per_dof_<Subject>_{synth_test,real_full}.csv
and writes to <results>/loso_tables/:
  * loso_per_dof.csv : long format (fold, domain, dof, rmse_deg, cc)
  * rmse_per_dof.csv : DoF x (subject, domain) + mean over folds
  * cc_per_dof.csv   : same for the correlation coefficient
  * loso_tables.md   : one table per fold (29 DoF + means), then two summary tables

Means: legs (12 DoF), upper body (17 DoF), all 29 DoF. Mean CC = mean of the per-DoF CCs.

Usage: python analysis/make_loso_tables.py [--results results/fm_causal_bilateral] [--window 100] [--tag loso]
       python analysis/make_loso_tables.py --results results/lstm_bilateral --window 40 --tag loso_bilstm
"""
import argparse
from pathlib import Path
import sys  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # racine du repo (paths)
from paths import FM_BILATERAL  # noqa: E402

import pandas as pd

SUBJECTS = ["Christine", "Jovana", "Jeremy", "Maria", "Serge", "Subject1", "Vincent"]
DOMAINS = {"synth_test": "synth", "real_full": "real"}
GROUPS = {"mean legs (12)": slice(0, 12), "mean upper body (17)": slice(12, 29), "mean all 29 DoF": slice(0, 29)}
MEAN_COL = "mean over folds"


def load(results, window, tag="loso"):
    rows = []
    for s in SUBJECTS:
        d = results / f"{tag}_{s.lower()}" / f"window_{window}"
        for dom, lab in DOMAINS.items():
            f = d / f"metrics_per_dof_{s}_{dom}.csv"
            if not f.exists():
                print(f"missing: {f}")
                continue
            m = pd.read_csv(f)
            m.insert(0, "domain", lab); m.insert(0, "fold", s)
            rows.append(m)
    return pd.concat(rows, ignore_index=True)


def with_means(t):
    """Appends the group means (legs, upper body, all 29 DoF) to a DoF x columns table."""
    extra = pd.DataFrame({name: t.iloc[sl].mean() for name, sl in GROUPS.items()}).T
    return pd.concat([t, extra])


def md(t, fmt):
    cols = [str(c) if not isinstance(c, tuple) else " ".join(c) for c in t.columns]
    lines = ["| DoF | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
    for i, (name, r) in enumerate(t.iterrows()):
        cells = [fmt.format(v) if pd.notna(v) else "–" for v in r]
        if i == len(t) - len(GROUPS):
            lines.append("| | " + " | ".join([""] * len(cols)) + " |")
        if name in GROUPS:
            name, cells = f"**{name}**", [f"**{c}**" for c in cells]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=FM_BILATERAL)
    ap.add_argument("--window", type=int, default=100)
    ap.add_argument("--tag", default="loso", help="dossiers <tag>_<sujet> (ex. loso_bilstm dans results/lstm_bilateral)")
    args = ap.parse_args()
    out = args.results / ("loso_tables" if args.tag == "loso" else f"{args.tag}_tables"); out.mkdir(parents=True, exist_ok=True)

    long = load(args.results, args.window, args.tag)
    long.to_csv(out / "loso_per_dof.csv", index=False)
    dofs = list(dict.fromkeys(long["dof"]))
    folds = [s for s in SUBJECTS if s in set(long["fold"])]

    wide = {}
    for metric in ("rmse_deg", "cc"):
        t = long.pivot_table(index="dof", columns=["fold", "domain"], values=metric, sort=False)
        t = t.reindex(index=dofs, columns=pd.MultiIndex.from_product([folds, list(DOMAINS.values())]))
        for lab in DOMAINS.values():
            t[(MEAN_COL, lab)] = t.xs(lab, axis=1, level=1).mean(1)
        wide[metric] = with_means(t)
        wide[metric].to_csv(out / f"{metric.split('_')[0]}_per_dof.csv", float_format="%.4f")

    doc = [f"# Causal FM, leave-one-subject-out (W={args.window}): per-DoF results on the held-out subject",
           "", "Each fold holds out one subject (the fold name). "
           "**synth** = the 75 synthetic `test` variants of the held-out subject (every 5th frame). "
           "**real** = the held-out subject's full real trial (every frame from frame 199 on). "
           "RMSE in degrees; CC = Pearson correlation per DoF. "
           "DoF order: right leg (6), left leg (6), upper body (17).", "",
           "Contents: one table per fold, then two summary tables over all folds (RMSE, CC).", ""]
    for s in folds:
        t = pd.concat({"RMSE (deg)": wide["rmse_deg"][s], "CC": wide["cc"][s]}, axis=1)
        t = t[[("RMSE (deg)", "synth"), ("RMSE (deg)", "real"), ("CC", "synth"), ("CC", "real")]]
        t.columns = ["RMSE synth (deg)", "RMSE real (deg)", "CC synth", "CC real"]
        body = md(t[["RMSE synth (deg)", "RMSE real (deg)"]], "{:.2f}").splitlines()
        cc = md(t[["CC synth", "CC real"]], "{:.2f}").splitlines()
        merged = [a + b.split("|", 2)[2] for a, b in zip(body, cc)]
        doc += [f"## Fold {s} (held-out subject: {s})", "", *merged, ""]
    for metric, title, fmt in (("rmse_deg", "RMSE (deg)", "{:.1f}"), ("cc", "CC", "{:.2f}")):
        doc += [f"## Summary {title}: all folds", "", md(wide[metric], fmt), ""]
    (out / "loso_tables.md").write_text("\n".join(doc))

    print("RMSE (deg)\n" + wide["rmse_deg"].loc[list(GROUPS)].round(2).to_string() +
          "\n\nCC\n" + wide["cc"].loc[list(GROUPS)].round(2).to_string())
    print(f"\n-> {out}/")


if __name__ == "__main__":
    main()
