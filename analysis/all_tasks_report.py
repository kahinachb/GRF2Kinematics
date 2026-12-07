"""Synthese : posture a partir du CoM (analysis/posture_all_tasks.py) et FM causal (analysis/fm_all_trials.py) sur
tous les essais reels, squat de reference et autres taches separes.

Sortie : results/all_tasks/all_tasks.md

Usage: python analysis/all_tasks_report.py
"""
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "analysis")]
from paths import FM_BILATERAL, RESULTS  # noqa: E402
from train_linear_christine_npz import JOINT_NAMES  # noqa: E402

OUT = RESULTS / "all_tasks"
ORDER = ["mean", "true_c_cop", "est_c_cop", "est_c_cop_sq", "FM"]
LABEL = {"mean": "posture moyenne (a priori toutes tâches)", "true_c_cop": "pieds CoP + **vrai** CoM",
         "est_c_cop": "pieds CoP + CoM estimé (a priori toutes tâches)",
         "est_c_cop_sq": "pieds CoP + CoM estimé (a priori squats seuls)", "FM": "FM causal LOSO"}


def set_means(df, sets):
    """Moyenne sur les DDL de chaque ensemble, puis sur les essais, puis sur les sujets."""
    out = {}
    for name, dofs in sets.items():
        g = df[df.dof.isin(dofs)].groupby(["variant", "subject", "trial"]).rmse_deg.mean()
        out[name] = g.groupby(["variant", "subject"]).mean().groupby("variant").mean()
    return pd.DataFrame(out)


def table(df, sets, title):
    m = set_means(df, sets)
    lines = [f"### {title}", "", "| estimation | " + " | ".join(sets) + " |", "|---|" + "---:|" * len(sets)]
    for v in ORDER:
        if v in m.index:
            lines.append(f"| {LABEL[v]} | " + " | ".join(f"{m.loc[v, k]:.2f}" for k in sets) + " |")
    return lines


def main():
    post = pd.read_csv(OUT / "posture_all_tasks.csv")
    fm = pd.read_csv(OUT / "fm_all_trials.csv").assign(variant="FM")
    df = pd.concat([post, fm], ignore_index=True)
    df = df[df.subject.isin(post.subject.unique())]
    obs = pd.read_csv(FM_BILATERAL / "loso_tables" / "observability_summary.csv", index_col=0).observable
    sets = {"jambes (12)": JOINT_NAMES[:12], "haut du corps (17)": JOINT_NAMES[12:], "29 DDL": JOINT_NAMES,
            "flexions jambes (6)": [d for d in JOINT_NAMES[:12] if "flex" in d],
            "tronc et cou (5)": ["Lumbar_flex_ext", "Lumbar_lateral_flex", "Cervical_flex_ext", "Cervical_lat_bend",
                                 "Cervical_int_ext_rot"],
            f"DDL observables du squat ({int(obs.sum())})": list(obs[obs].index)}

    legs = df[df.dof.isin(JOINT_NAMES[:12])].groupby(["subject", "trial", "is_ref", "variant"]).rmse_deg.mean()
    legs = legs.unstack()
    upper = df[df.dof.isin(JOINT_NAMES[12:])].groupby(["subject", "trial", "is_ref", "variant"]).rmse_deg.mean()
    upper = upper.unstack()
    cols = [v for v in ORDER if v in legs.columns]
    per = ["| sujet | essai | tâche | " + " | ".join(f"jambes, {v}" for v in cols) + " | " +
           " | ".join(f"haut, {v}" for v in cols) + " |", "|---|---|---|" + "---:|" * (2 * len(cols))]
    for (s, t, ref), r in legs.iterrows():
        per.append(f"| {s} | {t} | {'squat' if ref else 'autre'} | " + " | ".join(f"{r[v]:.2f}" for v in cols) +
                   " | " + " | ".join(f"{upper.loc[(s, t, ref), v]:.2f}" for v in cols) + " |")

    feet = pd.read_csv(OUT / "feet_all_tasks.csv")
    fe = feet.groupby("is_ref")[["dist_cm", "angle_deg"]].mean()

    fm_pipe = pd.read_csv(FM_BILATERAL / "loso_tables" / "loso_per_dof.csv")
    fm_pipe = fm_pipe[fm_pipe.domain == "real"]
    fp = {k: fm_pipe[fm_pipe.dof.isin(d)].groupby("fold").rmse_deg.mean().mean() for k, d in sets.items()}

    text = "\n".join([
        "# Posture à partir du CoM et FM causal sur tous les essais réels",
        "",
        "Scripts : `analysis/posture_all_tasks.py`, `analysis/fm_all_trials.py`. 7 sujets, 30 essais : 7 squats (les",
        "essais de référence du dataset synthétique) et 23 essais d'autres tâches, debout, les deux pieds sur les",
        "plateformes. LOSO : a priori et correction des pieds appris sur les 6 autres sujets ; FM entraîné sur les",
        "variantes synthétiques (squat) des 6 autres sujets. Mêmes GRFM pour les deux méthodes",
        "(kinetics_glob_filtered_.csv, filtrées à 2 Hz). RMSE en degrés à partir de la frame 199 : moyenne sur les",
        "DDL de l'ensemble, puis sur les essais d'un sujet, puis sur les sujets.",
        "",
        *table(df[df.is_ref], sets, "Squat (essai de référence)"),
        "",
        "FM sur le squat avec les GRFM corrigées par le pipeline de génération (loso_per_dof.csv) : " +
        ", ".join(f"{k} {v:.2f}" for k, v in fp.items()) + ". L'écart vient de la correction de Mz du pipeline,",
        "qu'on ne peut pas reproduire sur les autres essais ; la méthode par le CoM n'utilise pas Mz.",
        "",
        *table(df[~df.is_ref], sets, "Autres tâches"),
        "",
        *table(df, sets, "Tous les essais"),
        "",
        "## Pieds tirés du CoP (erreur moyenne par pied)",
        "",
        f"Squat : {fe.loc[True, 'dist_cm']:.1f} cm, {fe.loc[True, 'angle_deg']:.1f}° ; "
        f"autres tâches : {fe.loc[False, 'dist_cm']:.1f} cm, {fe.loc[False, 'angle_deg']:.1f}°.",
        "",
        "## Par essai (RMSE moyenne des DDL)",
        "",
        *per,
        "",
    ])
    (OUT / "all_tasks.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
