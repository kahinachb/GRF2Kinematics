"""Decomposition de l'erreur du FM LOSO en biais constant et partie variable, par sujet et par DDL.

Pour chaque sujet tenu a l'ecart et chaque DDL, avec e(t) = q predit(t) - q mesure(t) sur l'essai reel :
    RMSE^2 = biais^2 + ecart-type^2,   biais = moyenne de e(t),   ecart-type = std de e(t)
La part du biais (biais^2 / RMSE^2) dit quelle fraction de l'erreur est un offset de posture constant, propre au
sujet ; la RMSE sans biais (= ecart-type) est l'erreur qui resterait si l'on connaissait la posture du sujet.

Diagnostic uniquement : n'utilise aucune cinematique du sujet comme entree, il decrit l'erreur a posteriori.

Lit loso_<s>/window_<W>/predictions_<S>_real_n<N>.npz (fm_multisample.py) ; ecrit
<results>/loso_tables/error_decomposition.csv et error_decomposition.md.

Usage: python analysis/error_decomposition.py [--n 20]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # racine du repo (paths)
from paths import FM_BILATERAL  # noqa: E402

SUBJECTS = ["Christine", "Jovana", "Jeremy", "Maria", "Serge", "Subject1", "Vincent"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", type=Path, default=FM_BILATERAL)
    p.add_argument("--window", type=int, default=100)
    p.add_argument("--n", type=int, default=20)
    args = p.parse_args()

    rows = []
    for s in SUBJECTS:
        f = args.results / f"loso_{s.lower()}" / f"window_{args.window}" / f"predictions_{s}_real_n{args.n}.npz"
        with np.load(f) as z:
            e = np.degrees(z["q_pred"] - z["q_ref"]); names = [str(n) for n in z["joint_names"]]
        rows.append(pd.DataFrame(dict(subject=s, dof=names, bias_deg=e.mean(0), std_deg=e.std(0),
                                      rmse_deg=np.sqrt((e ** 2).mean(0)))))
    df = pd.concat(rows, ignore_index=True)
    df["bias_share"] = df.bias_deg ** 2 / df.rmse_deg ** 2

    obs = pd.read_csv(args.results / "loso_tables" / "observability_summary.csv", index_col=0).observable
    sets = {"legs (12)": names[:12], "upper body (17)": names[12:], "all 29": names,
            f"observable ({int(obs.sum())})": list(obs[obs].index)}
    lines = ["| DoF set | RMSE (deg) | \\|bias\\| (deg) | RMSE without bias (deg) | bias share of MSE |",
             "|---|---:|---:|---:|---:|"]
    for name, dofs in sets.items():
        sub = df[df.dof.isin(dofs)]
        mse, b2 = (sub.rmse_deg ** 2).mean(), (sub.bias_deg ** 2).mean()
        lines.append(f"| {name} | {sub.rmse_deg.mean():.2f} | {sub.bias_deg.abs().mean():.2f} | "
                     f"{sub.std_deg.mean():.2f} | {b2 / mse:.0%} |")
    per = df.groupby("dof", sort=False).agg(rmse=("rmse_deg", "mean"), bias=("bias_deg", lambda b: b.abs().mean()),
                                            std=("std_deg", "mean"))
    per["share"] = df.groupby("dof", sort=False).apply(lambda g: (g.bias_deg ** 2).sum() / (g.rmse_deg ** 2).sum())
    dof_lines = ["| DoF | RMSE | \\|bias\\| | without bias | bias share |", "|---|---:|---:|---:|---:|"]
    for n, r in per.iterrows():
        dof_lines.append(f"| {n} | {r.rmse:.2f} | {r.bias:.2f} | {r['std']:.2f} | {r.share:.0%} |")

    text = f"""# Causal FM, LOSO: error = constant bias + time-varying part

Script: `analysis/error_decomposition.py`. Real trial of the held-out subject, from frame 199, N = {args.n} samples
averaged. For each subject and DoF, with e(t) = predicted − measured: RMSE² = bias² + std². Means over the 7
subjects. "Bias share" = share of the mean squared error due to the constant bias.

Diagnostic only: no kinematics of the tested subject is used as input. The "without bias" column is the error that
would remain if the subject's own posture offset were known.

## Per DoF set

{chr(10).join(lines)}

## Per DoF

{chr(10).join(dof_lines)}
"""
    out = args.results / "loso_tables"
    df.to_csv(out / "error_decomposition.csv", index=False, float_format="%.4f")
    (out / "error_decomposition.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
