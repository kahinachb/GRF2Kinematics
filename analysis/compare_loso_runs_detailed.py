"""Comparaison detaillee de deux runs LOSO du FM causal (meme protocole, donnees d'entrainement differentes).

Reprend les analyses du rapport LOSO (results/fm_causal_bilateral/LOSO_causal_FM_report.md) pour les deux runs,
cote a cote, sur l'essai reel du sujet tenu a l'ecart (a partir de la frame 199, un tirage par frame) :
  1. entrainement : epoque retenue, loss de validation finale ;
  2. moyennes sur les 7 folds (synth, reel ; jambes, haut du corps, 29, observables ; RMSE et CC moyen) ;
  3. par fold : jambes, genou droit, CC jambes ; 2e moitie et dernier tiers ;
  4. par DDL : RMSE et CC reel, les deux runs, ecart ;
  5. sujets vus / non vus (memes frames reelles : 2e moitie) ;
  6. haut du corps contre la posture moyenne constante des 6 sujets d'entrainement ;
  7. erreur = biais constant + partie variable (jambes, haut du corps, observables) ;
  8. flexions des jambes par phase (debout : genou reel < 15 deg ; squat), pente predit/reel, retard ;
  9. DDL observables : FM contre l'oracle Ridge (observability.csv) ;
 10. erreurs cartesiennes (fk_errors.csv de eval_loso_fk.py, si present pour les deux runs) ;
 11. (option --mixed-splits) distance des GRFM reelles du sujet tenu a l'ecart aux variantes d'entrainement
     d'origine et nouvelles des 6 autres sujets.

Usage:
  python analysis/compare_loso_runs_detailed.py --runs loso loso_mixed --labels original mix \\
      --mixed-splits DATA/GRF2Kinematics_AllSubjects_3500_DepthSpeed_v2/GRF2Kinematics_mixed
Sortie : <results>/<run B>_tables/comparison_<A>_vs_<B>.md (et .csv des tables par DDL)
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # racine du repo
from paths import FM_BILATERAL, REAL_REFS  # noqa: E402

SUBJECTS = ["Christine", "Jovana", "Jeremy", "Maria", "Serge", "Subject1", "Vincent"]
OBS = ["Rhip_flex_ext", "Rknee_flex_ext", "Rankle_flex_ext", "Lhip_flex_ext", "Lknee_flex_ext", "Lankle_flex_ext",
       "Lumbar_lateral_flex"]
FLEX = OBS[:6]
STAND_DEG = 15.


def md(df, fmt="{:.2f}", index=True):
    cols = ([df.index.name or ""] if index else []) + [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * (1 if index else 0) + "---:|" * len(df.columns)]
    for i, r in df.iterrows():
        cells = [fmt.format(v) if isinstance(v, (float, np.floating)) and pd.notna(v) else
                 ("–" if (isinstance(v, float) and pd.isna(v)) else str(v)) for v in r]
        out.append("| " + " | ".join(([str(i)] if index else []) + cells) + " |")
    return "\n".join(out)


RUNS = {}  # tag -> (dossier des runs, fenetre), rempli dans main


def fold_dir(tag, s):
    root, w = RUNS[tag]
    return root / f"{tag}_{s.lower()}"


def win_dir(tag, s):
    return fold_dir(tag, s) / f"window_{RUNS[tag][1]}"


def per_dof(results, tag, s, dom):
    return pd.read_csv(win_dir(tag, s) / f"metrics_per_dof_{s}_{dom}.csv")


def groups(names):
    legs, upper = names[:12], names[12:]
    return {"legs (12)": legs, "upper body (17)": upper, "all 29": names, "observable (7)": OBS}


def preds(results, tag, s):
    z = np.load(win_dir(tag, s) / f"predictions_{s}_real.npz")
    return list(z["joint_names"]), np.degrees(z["q_ref"]), np.degrees(z["q_pred"]), z["frames"]


def lag_slope(r, p, max_lag=100):
    lags = range(-max_lag, max_lag + 1)
    cut = slice(max_lag, -max_lag)
    best = min(lags, key=lambda L: np.mean((np.roll(p, -L)[cut] - r[cut]) ** 2))
    return best * 10, np.polyfit(r, p, 1)[0]  # ms (100 Hz)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=FM_BILATERAL)
    ap.add_argument("--runs", nargs=2, default=["loso", "loso_mixed"])
    ap.add_argument("--labels", nargs=2, default=None)
    ap.add_argument("--real-root", type=Path, default=REAL_REFS)
    ap.add_argument("--results-b", type=Path, default=None, help="dossier du 2e run s'il differe (ex. results/lstm_bilateral)")
    ap.add_argument("--window", type=int, nargs="+", default=[100], help="une fenetre, ou une par run")
    ap.add_argument("--mixed-splits", type=Path, default=None,
                    help="dossier du dataset mixte (variant_splits.csv) pour l'analyse 11")
    args = ap.parse_args()
    A, B = args.runs
    la, lb = args.labels or args.runs
    R = args.results
    wins = args.window * 2 if len(args.window) == 1 else args.window
    RUNS[A] = (R, wins[0]); RUNS[B] = (args.results_b or R, wins[1])
    RB = RUNS[B][0]
    tables = RB / (f"{B}_tables" if B != "loso" else "loso_tables")
    tables.mkdir(parents=True, exist_ok=True)
    doc = [f"# Detailed comparison: {la} (`{A}`) vs {lb} (`{B}`)", "",
           "Real trial of the held-out subject, from frame 199, one sample per frame, unless stated otherwise.", ""]

    # 1. entrainement
    rows = []
    for s in SUBJECTS:
        r = {"held-out": s}
        for tag, lab in ((A, la), (B, lb)):
            h = pd.read_csv(win_dir(tag, s) / "history.csv")
            sm = pd.read_csv(fold_dir(tag, s) / "summary.csv")
            r[f"best epoch, {lab}"] = str(int(sm.best_epoch.iloc[0]))
            r[f"val loss, {lab}"] = h.val_loss.min()
            r[f"train loss (last), {lab}"] = h.train_loss.iloc[-1]
        rows.append(r)
    doc += ["## 1. Training", "", md(pd.DataFrame(rows).set_index("held-out"), "{:.4f}"), ""]

    # 2-4. metriques par DDL
    long = []
    for tag, lab in ((A, la), (B, lb)):
        for s in SUBJECTS:
            for dom in ("synth_test", "real_full", "real_2nd_half", "real_last_third"):
                m = per_dof(R, tag, s, dom); m["run"] = lab; m["subject"] = s; m["domain"] = dom
                long.append(m)
    long = pd.concat(long)
    names = list(dict.fromkeys(long.dof))
    G = groups(names)
    rows = []
    for dom in ("synth_test", "real_full"):
        for lab in (la, lb):
            d = long[(long.domain == dom) & (long.run == lab)]
            fold = d.pivot(index="dof", columns="subject", values="rmse_deg")
            ccf = d.pivot(index="dof", columns="subject", values="cc")
            r = {"set": f"{dom.split('_')[0]}, {lab}"}
            for g, dofs in G.items():
                r[f"RMSE {g}"] = fold.loc[dofs].mean().mean()
            for g, dofs in G.items():
                r[f"CC {g}"] = ccf.loc[dofs].mean().mean()
            rows.append(r)
    doc += ["## 2. Means over the 7 folds (held-out subject)", "",
            "synth = 75 synthetic `test` variants of the held-out subject, every 5th frame. **Not comparable between "
            "runs** when the test variants differ (the mixed split tests on new variants only).", "",
            md(pd.DataFrame(rows).set_index("set")), ""]

    rows = []
    for s in SUBJECTS:
        r = {"held-out": s}
        for lab in (la, lb):
            d = long[(long.run == lab) & (long.subject == s)].set_index(["domain", "dof"])
            r[f"legs real, {lab}"] = d.loc["real_full"].rmse_deg.iloc[:12].mean()
        r["Δ legs"] = r[f"legs real, {lb}"] - r[f"legs real, {la}"]
        for lab in (la, lb):
            d = long[(long.run == lab) & (long.subject == s) & (long.domain == "real_full")].set_index("dof")
            r[f"R knee, {lab}"] = d.loc["Rknee_flex_ext", "rmse_deg"]
        r["Δ R knee"] = r[f"R knee, {lb}"] - r[f"R knee, {la}"]
        for lab in (la, lb):
            d = long[(long.run == lab) & (long.subject == s) & (long.domain == "real_full")].set_index("dof")
            r[f"observable, {lab}"] = d.loc[OBS, "rmse_deg"].mean()
            r[f"upper body, {lab}"] = d.rmse_deg.iloc[12:].mean()
            r[f"CC legs, {lab}"] = d.cc.iloc[:12].mean()
        rows.append(r)
    t = pd.DataFrame(rows).set_index("held-out")
    t.loc["**Mean**"] = t.mean()
    doc += ["## 3. Per fold (real trial)", "", md(t), ""]
    rows = []
    for dom in ("real_full", "real_2nd_half", "real_last_third"):
        r = {"segment": dom}
        for lab in (la, lb):
            d = long[(long.run == lab) & (long.domain == dom)]
            r[f"RMSE legs, {lab}"] = d.groupby("subject").rmse_deg.apply(lambda v: v.iloc[:12].mean()).mean()
        rows.append(r)
    doc += ["Restricted segments of the real trial (mean over folds):", "",
            md(pd.DataFrame(rows).set_index("segment")), ""]

    d = long[long.domain == "real_full"]
    rm = d.pivot_table(index="dof", columns="run", values="rmse_deg", sort=False).reindex(names)[[la, lb]]
    cc = d.pivot_table(index="dof", columns="run", values="cc", sort=False).reindex(names)[[la, lb]]
    t = pd.concat({"RMSE": rm, "CC": cc}, axis=1)
    t[("RMSE", "Δ")] = rm[lb] - rm[la]
    t[("CC", "Δ")] = cc[lb] - cc[la]
    t = t[[("RMSE", la), ("RMSE", lb), ("RMSE", "Δ"), ("CC", la), ("CC", lb), ("CC", "Δ")]]
    for g, dofs in G.items():
        t.loc[f"**mean {g}**"] = t.loc[dofs].mean()
    t.columns = [f"{a} {b}" for a, b in t.columns]
    t.index.name = "DoF"
    t.to_csv(tables / f"comparison_{A}_vs_{B}_per_dof.csv", float_format="%.4f")
    doc += ["## 4. Per DoF (real trial, mean over folds)", "", md(t), ""]

    # 5. vus / non vus
    rows = []
    for s in SUBJECTS:
        r = {"subject": s}
        for tag, lab in ((A, la), (B, lb)):
            seen = []
            for o in SUBJECTS:
                sm = pd.read_csv(fold_dir(tag, o) / "summary.csv")
                x = sm[(sm.subject == s) & (sm.domain == "real_2nd_half")].iloc[0]
                (seen.append(x.rmse_legs) if o != s else r.__setitem__(f"unseen, {lab}", x.rmse_legs))
            r[f"seen, {lab}"] = np.mean(seen)
            r[f"gap, {lab}"] = r[f"unseen, {lab}"] - r[f"seen, {lab}"]
        rows.append(r)
    t = pd.DataFrame(rows).set_index("subject")
    t.loc["**Mean**"] = t.mean()
    doc += ["## 5. Seen vs unseen subjects (RMSE legs, real 2nd half)", "",
            "Same real frames; 'seen' = mean over the 6 folds where the subject is a training subject.", "",
            md(t), ""]

    # 6-8 a partir des predictions
    from train_fm_causal_bilateral import load_real  # noqa: E402
    reals = {s: np.degrees(load_real(args.real_root, s, "foot", True)[1]) for s in SUBJECTS}
    rows_base, rows_dec, rows_phase, rows_lag = [], [], [], []
    for s in SUBJECTS:
        const = np.concatenate([reals[o] for o in SUBJECTS if o != s]).mean(0)
        for tag, lab in ((A, la), (B, lb)):
            nm, ref, pred, _ = preds(R, tag, s)
            idx = {n: i for i, n in enumerate(nm)}
            e = pred - ref
            rmse_c = np.sqrt(((const - ref) ** 2).mean(0))
            rmse_p = np.sqrt((e ** 2).mean(0))
            bias, sd = np.abs(e.mean(0)), e.std(0)
            for g, dofs in G.items():
                ii = [idx[n] for n in dofs]
                rows_base.append(dict(subject=s, run=lab, group=g, fm=rmse_p[ii].mean(), const=rmse_c[ii].mean()))
                rows_dec.append(dict(subject=s, run=lab, group=g, bias=bias[ii].mean(), std=sd[ii].mean(),
                                     bias_share=(bias[ii] ** 2).sum() / (rmse_p[ii] ** 2).sum()))
            k = idx["Rknee_flex_ext"]
            stand = ref[:, k] < STAND_DEG
            ff = [idx[n] for n in FLEX]
            rows_phase.append(dict(subject=s, run=lab, stand_frac=stand.mean(),
                                   stand=np.sqrt((e[stand][:, ff] ** 2).mean(0)).mean(),
                                   squat=np.sqrt((e[~stand][:, ff] ** 2).mean(0)).mean(),
                                   knee_stand_pred_med=np.median(pred[stand, k]),
                                   knee_stand_real_med=np.median(ref[stand, k]),
                                   knee_bottom_real=np.percentile(ref[:, k], 99),
                                   knee_bottom_pred=np.percentile(pred[:, k], 99)))
            ls = [lag_slope(ref[:, i], pred[:, i]) for i in ff]
            rows_lag.append(dict(subject=s, run=lab, lag_ms=np.median([x[0] for x in ls]),
                                 slope=np.mean([x[1] for x in ls]),
                                 knee_lag_ms=lag_slope(ref[:, k], pred[:, k])[0],
                                 knee_slope=lag_slope(ref[:, k], pred[:, k])[1]))
    b = pd.DataFrame(rows_base).groupby(["group", "run"])[["fm", "const"]].mean().unstack("run")
    b.columns = [f"{'model' if a == 'fm' else 'constant mean posture'}, {r}" for a, r in b.columns]
    b = b.loc[:, ~b.columns.duplicated()].reindex(list(G))
    b = b[[f"model, {la}", f"model, {lb}", f"constant mean posture, {la}"]]
    b = b.rename(columns={f"model, {la}": la, f"model, {lb}": lb})
    b = b.rename(columns={f"constant mean posture, {la}": "constant mean posture"})
    doc += ["## 6. Model vs constant mean posture (RMSE, real trial)", "",
            "Constant = mean real angles of the 6 training subjects (whole trials), predicted at every frame.", "",
            md(b), ""]
    dec = pd.DataFrame(rows_dec).groupby(["group", "run"])[["bias", "std", "bias_share"]].mean().unstack("run")
    dec = dec[[(a, r) for a in ("bias", "std", "bias_share") for r in (la, lb)]]
    dec.columns = [f"{a}, {r}" for a, r in dec.columns]
    doc += ["## 7. Error = constant bias + time-varying part", "",
            "Per DoF and subject: |mean error| (bias) and std of the error over time; bias share = Σbias²/ΣRMSE². "
            "Mean over DoF of the set and over folds.", "", md(dec.reindex(list(G))), ""]
    ph = pd.DataFrame(rows_phase)
    t = ph.pivot(index="subject", columns="run").reindex(SUBJECTS)
    keep = [("stand_frac", la), ("stand", la), ("stand", lb), ("squat", la), ("squat", lb),
            ("knee_stand_real_med", la), ("knee_stand_pred_med", la), ("knee_stand_pred_med", lb),
            ("knee_bottom_real", la), ("knee_bottom_pred", la), ("knee_bottom_pred", lb)]
    t = t[keep]
    t.loc["**Mean**"] = t.mean()
    t.columns = ["standing frac", f"RMSE stand, {la}", f"RMSE stand, {lb}", f"RMSE squat, {la}",
                 f"RMSE squat, {lb}", "R knee standing real (med)", f"R knee standing pred (med), {la}",
                 f"R knee standing pred (med), {lb}", "R knee bottom real (p99)", f"R knee bottom pred (p99), {la}",
                 f"R knee bottom pred (p99), {lb}"]
    doc += ["## 8. Leg flexions by phase", "",
            f"Standing = frames where the real right knee is below {STAND_DEG:.0f}°. RMSE = mean over the 6 hip, knee "
            "and ankle flexions. Bottom = 99th percentile of the right knee angle.", "", md(t, "{:.1f}"), ""]
    lg = pd.DataFrame(rows_lag).pivot(index="subject", columns="run").reindex(SUBJECTS)
    lg = lg[[("lag_ms", la), ("lag_ms", lb), ("slope", la), ("slope", lb), ("knee_slope", la), ("knee_slope", lb)]]
    lg.loc["**Mean**"] = lg.mean()
    lg.columns = [f"lag (ms), {la}", f"lag (ms), {lb}", f"slope flexions, {la}", f"slope flexions, {lb}",
                  f"slope R knee, {la}", f"slope R knee, {lb}"]
    doc += ["Lag = shift of the prediction that minimises its MSE to the reference (positive = prediction late), "
            "median over the 6 flexions. Slope = least-squares slope of predicted vs real angle (1 = right "
            "amplitude, < 1 = squat depth underestimated).", "", md(lg, "{:.2f}"), ""]

    # 9. oracle
    obs = pd.read_csv(FM_BILATERAL / "loso_tables" / "observability.csv")  # depend des donnees, pas du run
    obs = obs[obs.dof.isin(OBS)].groupby("dof")[["rmse_const_deg", "rmse_oracle_deg"]].mean()
    fm = {}
    for tag, lab in ((A, la), (B, lb)):
        v = []
        for s in SUBJECTS:
            nm, ref, pred, _ = preds(R, tag, s)
            h = len(reals[s]) // 2
            z = np.load(win_dir(tag, s) / f"predictions_{s}_real.npz")["frames"]
            m = z >= h
            v.append(pd.Series(np.sqrt(((pred[m] - ref[m]) ** 2).mean(0)), index=nm))
        fm[lab] = pd.concat(v, axis=1).mean(1)
    t = obs.reindex(OBS).rename(columns={"rmse_const_deg": "constant (subject's 1st half)",
                                        "rmse_oracle_deg": "oracle Ridge"})
    t[la] = fm[la].reindex(OBS); t[lb] = fm[lb].reindex(OBS)
    t.loc["**mean**"] = t.mean()
    doc += ["## 9. Observable DoF: model vs oracle (real 2nd half, RMSE)", "",
            "Oracle and constant from `loso_tables/observability.csv` (subject-specific, trained on the 1st half of "
            "the subject's own real trial).", "", md(t), ""]

    # 10. cartesien
    tdir = lambda tag: RUNS[tag][0] / ("loso_tables" if tag == "loso" else f"{tag}_tables")
    fa, fb = tdir(A) / "fk_errors.csv", tdir(B) / "fk_errors.csv"
    if fa.exists() and fb.exists():
        f = pd.concat([pd.read_csv(fa).assign(run=la), pd.read_csv(fb).assign(run=lb)])
        t = f.groupby(["setting", "run"])[["feet_cm", "wrists_cm", "foot_dz_min_mean_cm",
                                           "frac_frames_foot_below_ref_2cm"]].mean()
        t["frac_frames_foot_below_ref_2cm"] *= 100
        t.columns = ["feet error (cm)", "wrist error (cm)", "lowest sole marker vs ref (cm)",
                     "frames foot > 2 cm below ref (%)"]
        t.index = [f"{a}, {b}" for a, b in t.index]
        doc += ["## 10. Cartesian errors (eval_loso_fk.py)", "", md(t), ""]

    # 11. distance aux variantes d'origine / nouvelles
    if args.mixed_splits is not None:
        rows_s = list(csv.DictReader(open(args.mixed_splits / "variant_splits.csv")))
        rng = np.random.default_rng(0)
        rows = []
        for s in SUBJECTS:
            xr = load_real(args.real_root, s, "foot", True)[0][199:]
            bank = {"original": [], "new": []}
            for r in rows_s:
                if r["subject"] != s and r["split"] == "train":
                    orig = r["source"] == "original" if r.get("source") else "Original_training_subset" in r["file"]
                    bank["original" if orig else "new"].append(r["file"])
            out = {"held-out": s}
            allx = {}
            for k, files in bank.items():
                pick = rng.choice(len(files), 60, replace=False)
                xs = []
                for i in pick:
                    with np.load(args.mixed_splits / files[i]) as z:
                        x = np.c_[z["grfm_left_world"], z["grfm_right_world"]].astype(float)
                    xs.append(x / (x[:, 2] + x[:, 8]).mean())
                allx[k] = np.concatenate(xs)
            m, sd = np.concatenate(list(allx.values())).mean(0), np.concatenate(list(allx.values())).std(0) + 1e-9
            q = ((xr - m) / sd)[::20]
            for k, x in allx.items():
                bk = ((x - m) / sd)[rng.choice(len(x), 30000, replace=False)]
                d = np.sqrt(((q[:, None] - bk[None]) ** 2).sum(-1).min(1))
                out[f"NN distance to {k} variants (median)"] = np.median(d)
            rows.append(out)
        t = pd.DataFrame(rows).set_index("held-out")
        t["ratio new / original"] = t.iloc[:, 1] / t.iloc[:, 0]
        t.loc["**Mean**"] = t.mean()
        doc += ["## 11. Real GRFM of the held-out subject vs training variants", "",
                "Median nearest-neighbour distance (z-scored 12-channel GRFM, body-weight normalised, one frame "
                "out of 20 from frame 199) to 60 original and 60 new training variants of the 6 other subjects.", "",
                md(t, "{:.3f}"), ""]

    out = tables / f"comparison_{A}_vs_{B}.md"
    out.write_text("\n".join(doc) + "\n")
    print("\n".join(doc))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
