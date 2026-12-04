"""Main table of the EMBC paper (#12): models vs constant posture vs oracle, in angles and in positions.

Every model is read from its LOSO run in the standard layout (<results>/<tag>_<subject>/window_<W>/
predictions_<Subject>_real<suffix>.npz), so the table is regenerated with one command when the runs change
(new training data, new seeds...). Held-out subject's real trial, mean over the 7 folds.

  * Table 1, angles, full real trial from frame 199: RMSE and mean per-DoF CC on the legs (12), upper body (17),
    all 29 and observable DoF (loso_tables/observability_summary.csv). Constant = mean real posture of the
    6 training subjects (no CC).
  * Table 2, observable DoF on the real 2nd half: the subject-specific oracle (Ridge trained on the 1st half of the
    subject's own real trial) and constant (its 1st-half mean), from loso_tables/observability.csv, vs the models.
  * Table 3, positions (eval_loso_fk.py, <tag>_tables/fk_sota<suffix>.csv): root-relative MPJPE (all, legs),
    PA-MPJPE, leg MPJVE, frames with a foot > 2 cm below the reference; raw prediction on the reference pelvis, and
    the post-hoc IK rows found in those files (--ik).

Offset calibration (T7) is not in the table: it needs a kinematic measurement of the subject and applies to 5 of the
7 subjects only.

Runs: --run "label=<results dir>:<tag>[:<window>[:<prediction suffix>]]" (repeatable). Default: causal FM,
causal FM mean of 20 samples, Bi-LSTM-MLP, Ridge.

Usage:
  python analysis/make_main_table.py
  python analysis/make_main_table.py --run "Causal FM (mix)=results/fm_causal_bilateral:loso_combined" \
      --run "Ridge=results/ridge_bilateral:loso_ridge"
Output: results/main_table/main_table.md, main_table_per_fold.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT)]
from paths import FM_BILATERAL, REAL_REFS, RESULTS  # noqa: E402
from train_linear_christine_npz import JOINT_NAMES, correlation_columns  # noqa: E402

SUBJECTS = ["Christine", "Jovana", "Jeremy", "Maria", "Serge", "Subject1", "Vincent"]
DEFAULT_RUNS = ["Causal FM=results/fm_causal_bilateral:loso",
                "Causal FM, mean of 20 samples=results/fm_causal_bilateral:loso:100:_n20",
                "Bi-LSTM-MLP=results/lstm_bilateral:loso_bilstm_noanthro_w100",
                "Ridge=results/ridge_bilateral:loso_ridge"]


def parse_run(s):
    label, spec = s.split("=", 1)
    p = spec.split(":")
    return dict(label=label, results=ROOT / p[0], tag=p[1], window=int(p[2]) if len(p) > 2 and p[2] else 100,
                suffix=p[3] if len(p) > 3 else "")


def tables_dir(run):
    return run["results"] / ("loso_tables" if run["tag"] == "loso" else f"{run['tag']}_tables")


def md(df, fmt="{:.2f}"):
    out = ["| " + " | ".join([df.index.name or ""] + list(df.columns)) + " |", "|---|" + "---:|" * len(df.columns)]
    for i, r in df.iterrows():
        out.append("| " + " | ".join([str(i)] + ["–" if pd.isna(v) else fmt.format(v) for v in r]) + " |")
    return "\n".join(out)


def scores(ref, pred, groups, cc=True):
    rmse = np.sqrt(((pred - ref) ** 2).mean(0))
    cc = correlation_columns(ref, pred) if cc else np.full(ref.shape[1], np.nan)  # no CC for a constant
    return {**{f"rmse_{g}": rmse[i].mean() for g, i in groups.items()},
            **{f"cc_{g}": np.nanmean(cc[i]) for g, i in groups.items()}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", default=None, help='"label=<results dir>:<tag>[:<W>[:<suffix>]]"')
    ap.add_argument("--ik", nargs="*", default=["ik_feet_com_grfmfeet"], help="IK settings of fk_sota.csv to report")
    ap.add_argument("--observability", type=Path, default=FM_BILATERAL / "loso_tables")
    ap.add_argument("--out", type=Path, default=RESULTS / "main_table")
    args = ap.parse_args()
    runs = [parse_run(r) for r in (args.run or DEFAULT_RUNS)]

    summ = pd.read_csv(args.observability / "observability_summary.csv")
    obs = [d for d in JOINT_NAMES if d in set(summ[summ.observable].dof)]
    groups = {"legs": np.arange(12), "upper": np.arange(12, 29), "all": np.arange(29),
              "obs": np.array([JOINT_NAMES.index(d) for d in obs])}
    reals = {}
    for s in SUBJECTS:
        from train_fm_causal_bilateral import load_real
        reals[s] = np.degrees(load_real(REAL_REFS, s, "foot", True)[1])

    rows = []
    for s in SUBJECTS:
        n = len(reals[s])
        for run in runs:
            d = run["results"] / f"{run['tag']}_{s.lower()}" / f"window_{run['window']}"
            with np.load(d / f"predictions_{s}_real{run['suffix']}.npz") as z:
                frames, ref, pred = z["frames"], np.degrees(z["q_ref"]), np.degrees(z["q_pred"])
            assert np.abs(ref - reals[s][frames]).max() < 1e-3, (run["label"], s)
            half = frames >= int(n * .5)
            rows.append(dict(subject=s, model=run["label"], **scores(ref, pred, groups),
                             **{f"h2_{k}": v for k, v in scores(ref[half], pred[half], groups).items()}))
        const = np.concatenate([reals[o] for o in SUBJECTS if o != s]).mean(0)
        ref = reals[s][frames]
        rows.append(dict(subject=s, model="Constant mean posture (6 training subjects)",
                         **scores(ref, np.broadcast_to(const, ref.shape), groups, cc=False)))
    per_fold = pd.DataFrame(rows)
    order = [r["label"] for r in runs] + ["Constant mean posture (6 training subjects)"]
    mean = per_fold.groupby("model", sort=False).mean(numeric_only=True).reindex(order)

    t1 = mean[["rmse_legs", "rmse_upper", "rmse_all", "rmse_obs", "cc_legs", "cc_obs"]].rename(columns={
        "rmse_legs": "RMSE legs (12)", "rmse_upper": "RMSE upper body (17)", "rmse_all": "RMSE all (29)",
        "rmse_obs": f"RMSE observable ({len(obs)})", "cc_legs": "CC legs", "cc_obs": "CC observable"})
    t1.index.name = "Model"

    o = pd.read_csv(args.observability / "observability.csv")
    o = o[o.dof.isin(obs)].groupby("subject")[["rmse_const_deg", "rmse_oracle_deg"]].mean().reindex(SUBJECTS).mean()
    t2 = pd.DataFrame({"RMSE observable, real 2nd half": pd.concat([
        pd.Series({"Constant (subject's own 1st-half mean)": o.rmse_const_deg,
                   "Oracle (Ridge trained on the subject's own 1st half)": o.rmse_oracle_deg}),
        mean["h2_rmse_obs"].drop(order[-1])]),
        "CC observable, real 2nd half": pd.concat([pd.Series({"Constant (subject's own 1st-half mean)": np.nan,
                                                              "Oracle (Ridge trained on the subject's own 1st half)":
                                                                  np.nan}), mean["h2_cc_obs"].drop(order[-1])])})
    t2.index.name = "Model"

    cart = []
    for run in runs:
        f = tables_dir(run) / f"fk_sota{run['suffix']}.csv"
        if not f.exists():
            print(f"absent (lancer eval_loso_fk.py) : {f}")
            continue
        c = pd.read_csv(f)
        for setting in ["shared"] + args.ik:
            x = c[c.setting == setting]
            if len(x) == len(SUBJECTS):
                lab = run["label"] if setting == "shared" else f"{run['label']} + IK ({setting[3:]})"
                cart.append(pd.Series(x.mean(numeric_only=True), name=lab))
    t3 = pd.DataFrame(cart)
    if len(t3):
        t3["frac_frames_foot_below_ref_2cm"] *= 100
        t3 = t3[["rr_mpjpe_cm", "rr_mpjpe_legs_cm", "pa_mpjpe_cm", "mpjve_legs_cm_s", "pelvis_pos_cm",
                 "frac_frames_foot_below_ref_2cm"]].rename(columns={
            "rr_mpjpe_cm": "RR-MPJPE all (cm)", "rr_mpjpe_legs_cm": "RR-MPJPE legs (cm)",
            "pa_mpjpe_cm": "PA-MPJPE (cm)", "mpjve_legs_cm_s": "MPJVE legs (cm/s)",
            "pelvis_pos_cm": "pelvis error (cm)", "frac_frames_foot_below_ref_2cm": "foot > 2 cm below ref (%)"})
        t3.index.name = "Model"

    runs_txt = "\n".join(f"- {r['label']}: `{r['results'].relative_to(ROOT)}/{r['tag']}_<subject>/window_{r['window']}`"
                         + (f", predictions suffix `{r['suffix']}`" if r["suffix"] else "") for r in runs)
    doc = ["# Main table (EMBC)", "",
           "Generated by `analysis/make_main_table.py`. Held-out subject's real trial, mean over the 7 LOSO folds.", "",
           "Runs:", runs_txt, "",
           f"Observable DoF ({len(obs)}): " + ", ".join(f"`{d}`" for d in obs) + ".", "",
           "## Table 1. Joint angles, full real trial from frame 199 (RMSE in degrees)", "", md(t1), "",
           "## Table 2. Observable DoF vs the subject-specific oracle, real 2nd half (degrees)", "",
           "The oracle and the constant use the subject's own 1st half: an optimistic bound, not a LOSO result.", "",
           md(t2), ""]
    if len(t3):
        doc += ["## Table 3. Positions (forward kinematics on the subject's scaled model)", "",
                "Raw rows: the model's angles on the reference pelvis. IK rows: post-hoc IK with the feet placed from "
                "the GRFM, no reference kinematics (pelvis estimated).", "", md(t3), ""]
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "main_table.md").write_text("\n".join(doc))
    per_fold.to_csv(args.out / "main_table_per_fold.csv", index=False, float_format="%.4f")
    print("\n".join(doc))
    print(f"-> {args.out / 'main_table.md'}")


if __name__ == "__main__":
    main()
