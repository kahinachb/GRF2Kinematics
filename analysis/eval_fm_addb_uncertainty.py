"""Evaluation de l'aspect generatif d'un FM causal AddBiomechanics (#17) : incertitude, calibration, appui/vol et Best-of-N.

Sans reentrainer : charge window_<W>/best.pth et evalue sur le split test (par tache et sur tout le test), en excluant
les 8 DDL figes a 0 (subtalar, mtp, wrist_flex, wrist_dev) des moyennes regionales pour des chiffres non biaises.

Mesures calculees (N tirages, defaut N=20, Heun 20 pas, contexte Transformer encode une seule fois) :
  1. Calibration et incertitude (tirages N par frame) :
     - std des N tirages (deg), RMSE de leur moyenne (deg), ratio std / RMSE (1 = bien calibre) ;
     - couverture [min, max] (90,5 % theorique pour N = 20) ;
     - Spearman(std, |erreur|) au fil des frames, et rapport |erreur| top 20 % std / bottom 20 % std ;
     - sur la course : comparaison phase d'appui (Fy_L + Fy_R >= 0.1 BW) vs phase de vol (< 0.1 BW).
  2. Trajectoires coherentes (fixed-z : un meme vecteur z ~ N(0, I) par essai) :
     - RMSE z=0, RMSE moyenne des N trajectoires fixed-z, et Best-of-N par essai (meilleure trajectoire complete
       parmi N pour chaque essai, moyennee sur les essais ponderee par le nombre de frames).

Sorties dans --output-dir (defaut <run>_uncertainty) :
  uncertainty_summary.csv, uncertainty_per_dof_<tache>.csv, stance_vs_flight_running.csv, uncertainty_report.md.

  python analysis/eval_fm_addb_uncertainty.py --run results/fm_addb/baseline --data-root /datasets/AddBiomechanics_npz
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ADDB_NPZ  # noqa: E402
from train_fm_causal_bilateral import Frames  # noqa: E402
from train_fm_causal_windows_christine_npz import CausalFlowModel  # noqa: E402
from utils.addb_data import GRAVITY_NAMES, load_addb  # noqa: E402

LOCKED_PREFIXES = ("subtalar_", "mtp_", "wrist_")


def active_regions(names):
    """Indices des DDL actifs (non figes a 0) par region."""
    ang = [i for i, n in enumerate(names) if n not in GRAVITY_NAMES and not n.startswith(LOCKED_PREFIXES)]
    legs = [i for i in ang if n_startswith(names[i], ("hip_", "knee_", "ankle_"))]
    trunk = [i for i in ang if names[i].startswith("lumbar_")]
    arms = [i for i in ang if n_startswith(names[i], ("arm_", "elbow_", "pro_sup_"))]
    out = {"legs_active": legs, "trunk": trunk, "arms_active": arms, "all_active": ang}
    return {k: v for k, v in out.items() if v}


def n_startswith(s, prefixes):
    return any(s.startswith(p) for p in prefixes)


@torch.no_grad()
def encode_contexts(model, frames, batch_size, stride):
    """Encode toutes les fenetres (stride) une seule fois -> (ctx (T, dim), ref_norm (T, D), raw_x_last (T, 12))."""
    model.eval()
    ctxs, refs, xlast = [], [], []
    for cond, target in frames.iterate(batch_size, stride):
        ctx = model.encoder(model.cond_in(cond) + model.pos[:, :cond.shape[1]])[:, -1]
        ctxs.append(ctx)
        refs.append(target.cpu().numpy())
        xlast.append(cond[:, -1, :].cpu().numpy())
    return torch.cat(ctxs), np.concatenate(refs), np.concatenate(xlast)


@torch.no_grad()
def integrate_from_ctx(model, ctx, x0, steps, batch_size=8192):
    """Integre le flux Heun depuis x0 (T, D) conditionne par ctx (T, dim), par paquets."""
    T = len(ctx)
    dt = 1.0 / steps
    out = []
    for a in range(0, T, batch_size):
        b = min(a + batch_size, T)
        c = ctx[a:b]
        x = x0[a:b].to(c.device)
        for i in range(steps):
            t0 = model.time(torch.full((b - a,), i / steps, device=c.device))
            t1 = model.time(torch.full((b - a,), (i + 1) / steps, device=c.device))
            v0 = model.out(torch.cat((model.x_in(x), t0, c), dim=1))
            v1 = model.out(torch.cat((model.x_in(x + dt * v0), t1, c), dim=1))
            x = x + 0.5 * dt * (v0 + v1)
        out.append(x.cpu().numpy())
    return np.concatenate(out)


def per_dof_uncertainty(draws_deg, ref_deg):
    """Calcule les metriques d'incertitude par DDL sur draws_deg (N, T, D_ang) et ref_deg (T, D_ang)."""
    mean_deg = draws_deg.mean(axis=0)
    std_deg = draws_deg.std(axis=0)
    abs_err = np.abs(mean_deg - ref_deg)
    rmse = np.sqrt(np.mean((mean_deg - ref_deg) ** 2, axis=0))
    std_mean = std_deg.mean(axis=0)
    cov = ((ref_deg >= draws_deg.min(axis=0)) & (ref_deg <= draws_deg.max(axis=0))).mean(axis=0) * 100.0
    D = ref_deg.shape[1]
    sp = np.full(D, np.nan)
    ratio_tb = np.full(D, np.nan)
    for j in range(D):
        s, e = std_deg[:, j], abs_err[:, j]
        if np.std(s) > 1e-8 and np.std(e) > 1e-8:
            sp[j] = float(spearmanr(s, e).statistic)
        q20, q80 = np.quantile(s, [0.2, 0.8])
        bot = e[s <= q20]
        top = e[s >= q80]
        if len(bot) and len(top) and bot.mean() > 1e-8:
            ratio_tb[j] = float(top.mean() / bot.mean())
    return dict(std=std_mean, rmse=rmse, std_over_rmse=std_mean / np.maximum(rmse, 1e-8),
                coverage=cov, spearman=sp, err_top20_bot20=ratio_tb)


def eval_task(model, segs, window, stats, names, regs, args, device, task_name):
    """Evalue incertitude (N tirages/frame) + Best-of-N fixed-z par essai sur une liste de segments."""
    ym, ys = stats[2:]
    xm, xs = stats[:2]
    ang_idx = [i for i, n in enumerate(names) if n not in GRAVITY_NAMES]
    D = len(names)

    # 1. Contextes par segment pour pouvoir faire fixed-z proprement par essai
    all_ctx, all_ref, all_xlast, seg_slices = [], [], [], []
    cursor = 0
    for s in segs:
        if len(s.x) < window:
            continue
        fr = Frames([(s.x, s.y)], window, stats, device)
        if not len(fr.idx):
            continue
        ctx_s, ref_s, xl_s = encode_contexts(model, fr, args.eval_batch_size, args.eval_stride)
        all_ctx.append(ctx_s)
        all_ref.append(ref_s)
        all_xlast.append(xl_s)
        seg_slices.append((cursor, cursor + len(ref_s)))
        cursor += len(ref_s)

    if not all_ctx:
        return [], {}, None

    ctx = torch.cat(all_ctx)
    ref_norm = np.concatenate(all_ref)
    xlast_raw = np.concatenate(all_xlast) * xs + xm  # (T, 12) en poids du corps
    T = len(ctx)
    ref_deg = np.degrees((ref_norm * ys + ym)[:, ang_idx])

    # Tirage z=0
    pred_z0 = integrate_from_ctx(model, ctx, torch.zeros((T, D)), args.steps)
    z0_deg = np.degrees((pred_z0 * ys + ym)[:, ang_idx])

    # N tirages fixed-z par segment (meme z constant dans un segment, independant d'un segment a l'autre)
    # Note : marginalement a chaque frame t, chaque tirage est aussi un tirage i.i.d. de N(0, I), donc
    # ces N tirages servent A LA FOIS pour l'incertitude par frame (std, cov, Spearman) ET pour Best-of-N par essai !
    gen = torch.Generator().manual_seed(args.seed)
    draws_deg = np.empty((args.n_samples, T, len(ang_idx)), dtype=np.float32)
    for n in range(args.n_samples):
        x0 = torch.empty((T, D))
        for a, b in seg_slices:
            z_seg = torch.randn((1, D), generator=gen)
            x0[a:b] = z_seg
        pred_n = integrate_from_ctx(model, ctx, x0, args.steps)
        draws_deg[n] = np.degrees((pred_n * ys + ym)[:, ang_idx])

    dof_m = per_dof_uncertainty(draws_deg, ref_deg)

    # Agrégation par région (DDL actifs) + Best-of-N trajectoire par essai
    rows = []
    for reg, idxs in regs.items():
        # Mapping vers ang_idx
        a_idxs = [ang_idx.index(i) for i in idxs]
        rmse_z0 = float(np.sqrt(np.mean((z0_deg[:, a_idxs] - ref_deg[:, a_idxs]) ** 2, axis=0)).mean())
        # Moyenne et Best-of-N par segment (pondere par nombre de frames du segment)
        best_sq_sum = np.zeros(len(a_idxs), dtype=np.float64)
        avg_rmse_list, weights = [], []
        for a, b in seg_slices:
            r_seg = ref_deg[a:b, :][:, a_idxs]        # (L, K)
            d_seg = draws_deg[:, a:b, :][:, :, a_idxs]  # (N, L, K)
            per_traj_rmse = np.sqrt(np.mean((d_seg - r_seg[None]) ** 2, axis=1)).mean(axis=1)  # (N,)
            best_n = int(np.argmin(per_traj_rmse))
            best_sq_sum += np.sum((d_seg[best_n] - r_seg) ** 2, axis=0)
            avg_rmse_list.append(float(per_traj_rmse.mean()))
            weights.append(b - a)
        rmse_best_traj = float(np.sqrt(best_sq_sum / T).mean())
        rmse_fixed_avg = float(np.average(avg_rmse_list, weights=weights))
        rows.append(dict(
            window=window, task=task_name, region=reg, frames=T, n_trials=len(seg_slices),
            std_deg=float(np.nanmean(dof_m["std"][a_idxs])),
            rmse_z0=rmse_z0,
            rmse_mean_N=float(np.nanmean(dof_m["rmse"][a_idxs])),
            rmse_fixed_avg=rmse_fixed_avg,
            rmse_best_of_N_traj=rmse_best_traj,
            std_over_rmse=float(np.nanmean(dof_m["std"][a_idxs]) / max(np.nanmean(dof_m["rmse"][a_idxs]), 1e-8)),
            coverage_pct=float(np.nanmean(dof_m["coverage"][a_idxs])),
            spearman_frames=float(np.nanmean(dof_m["spearman"][a_idxs])),
            err_top20_bot20=float(np.nanmean(dof_m["err_top20_bot20"][a_idxs])),
        ))

    # Stance vs flight sur running (Fy_left = col 1, Fy_right = col 7, en poids du corps)
    sf_rows = None
    if task_name == "running":
        fy_tot = xlast_raw[:, 1] + xlast_raw[:, 7]
        sf_rows = []
        for phase, mask in [("stance (Fy>=0.1 BW)", fy_tot >= 0.1), ("flight (Fy<0.1 BW)", fy_tot < 0.1)]:
            if mask.sum() < 20:
                continue
            dm = per_dof_uncertainty(draws_deg[:, mask, :], ref_deg[mask, :])
            for reg, idxs in regs.items():
                a_idxs = [ang_idx.index(i) for i in idxs]
                sf_rows.append(dict(
                    window=window, phase=phase, region=reg, frames=int(mask.sum()),
                    std_deg=float(np.nanmean(dm["std"][a_idxs])),
                    rmse_mean_N=float(np.nanmean(dm["rmse"][a_idxs])),
                    std_over_rmse=float(np.nanmean(dm["std"][a_idxs]) / max(np.nanmean(dm["rmse"][a_idxs]), 1e-8)),
                    coverage_pct=float(np.nanmean(dm["coverage"][a_idxs])),
                ))

    per_dof = {names[i]: {k: float(v[k_i]) for k, v in dof_m.items()} for k_i, i in enumerate(ang_idx)}
    return rows, per_dof, sf_rows


def write_report(out_root, rows, sf_rows, n_samples):
    lines = [
        f"# Evaluation de l'aspect generatif du FM causal AddBiomechanics (N = {n_samples}, fixed-z par essai)",
        "",
        "DDL figes a 0 (`subtalar`, `mtp`, `wrist`) exclus des moyennes regionales.",
        f"Couverture theorique `[min, max]` pour N = {n_samples} : **{100 * (n_samples - 1) / (n_samples + 1):.1f} %**.",
        "",
        "## Par tache et region (split test)",
        "",
        "| W | Tache | Region | Frames | std (deg) | RMSE z=0 | RMSE moy N | Best-of-N traj | std/RMSE | Couv. (%) | Spearman | Err top20/bot20 |",
        "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r['window']} | {r['task']} | {r['region']} | {r['frames']} | {r['std_deg']:.2f} | "
            f"{r['rmse_z0']:.2f} | {r['rmse_mean_N']:.2f} | {r['rmse_best_of_N_traj']:.2f} | "
            f"{r['std_over_rmse']:.2f} | {r['coverage_pct']:.1f} | {r['spearman_frames']:.2f} | "
            f"{r['err_top20_bot20']:.2f} |"
        )
    if sf_rows:
        lines += [
            "",
            "## Course : phase d'appui vs phase de vol (Fy_L + Fy_R < 0.1 BW)",
            "",
            "| W | Phase | Region | Frames | std (deg) | RMSE moy N | std/RMSE | Couv. (%) |",
            "|---:|---|---|---:|---:|---:|---:|---:|",
        ]
        for r in sf_rows:
            lines.append(
                f"| {r['window']} | {r['phase']} | {r['region']} | {r['frames']} | {r['std_deg']:.2f} | "
                f"{r['rmse_mean_N']:.2f} | {r['std_over_rmse']:.2f} | {r['coverage_pct']:.1f} |"
            )
    (out_root / "uncertainty_report.md").write_text("\n".join(lines) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--data-root", type=Path, default=ADDB_NPZ)
    p.add_argument("--output-dir", type=Path, default=None, help="defaut : <run>_uncertainty")
    p.add_argument("--windows", type=int, nargs="+", default=[100])
    p.add_argument("--split", default="test")
    p.add_argument("--n-samples", type=int, default=20)
    p.add_argument("--eval-stride", type=int, default=10)
    p.add_argument("--eval-batch-size", type=int, default=4096)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    out_root = args.output_dir or args.run.with_name(f"{args.run.name}_uncertainty")
    out_root.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    print(f"device={device}, run={args.run}, out={out_root}, N={args.n_samples}", flush=True)

    first_ckpt = torch.load(args.run / f"window_{args.windows[0]}" / "best.pth",
                            map_location="cpu", weights_only=False)
    ca = first_ckpt["args"]
    tic = time.time()
    data = load_addb(args.data_root, (args.split,), ca.get("selection", "trials"),
                     exclude_tasks=ca.get("exclude_tasks", ()), arms=not ca.get("no_arms", False))
    segs_all = data.splits[args.split]
    print(f"donnees chargees en {time.time() - tic:.0f}s : {len(segs_all)} morceaux ({args.split})", flush=True)

    all_rows, all_sf = [], []
    for window in args.windows:
        ckpt = torch.load(args.run / f"window_{window}" / "best.pth", map_location=device, weights_only=False)
        a, names = ckpt["args"], ckpt["output_names"]
        stats = tuple(np.asarray(ckpt["stats"][k], np.float32) for k in ("xm", "xs", "ym", "ys"))
        model = CausalFlowModel(window, a["dim"], a["heads"], a["layers"], out_dim=len(names)).to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()
        regs = active_regions(names)

        tasks = sorted({s.task for s in segs_all}) + ["all"]
        for task in tasks:
            segs = segs_all if task == "all" else [s for s in segs_all if s.task == task]
            rows, per_dof, sf = eval_task(model, segs, window, stats, names, regs, args, device, task)
            all_rows.extend(rows)
            if sf:
                all_sf.extend(sf)
            if task in ("all", "walking", "running", "squat", "standing") and per_dof:
                fname = out_root / f"uncertainty_per_dof_W{window}_{task.replace(' / ', '_').replace(' ', '_')}.csv"
                with fname.open("w", newline="") as f:
                    keys = ["dof", "std", "rmse", "std_over_rmse", "coverage", "spearman", "err_top20_bot20"]
                    w = csv.DictWriter(f, keys)
                    w.writeheader()
                    for dof, vals in per_dof.items():
                        w.writerow({"dof": dof, **vals})
            for r in rows:
                if r["region"] in ("legs_active", "arms_active"):
                    print(f"[W={window}] {task:22s} {r['region']:11s} std={r['std_deg']:5.2f} "
                          f"z0={r['rmse_z0']:5.2f} moyN={r['rmse_mean_N']:5.2f} bestN={r['rmse_best_of_N_traj']:5.2f} "
                          f"cov={r['coverage_pct']:4.1f}% sp={r['spearman_frames']:.2f} tb={r['err_top20_bot20']:.2f}",
                          flush=True)

    if all_rows:
        with (out_root / "uncertainty_summary.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, list(all_rows[0].keys()))
            w.writeheader()
            w.writerows(all_rows)
    if all_sf:
        with (out_root / "stance_vs_flight_running.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, list(all_sf[0].keys()))
            w.writeheader()
            w.writerows(all_sf)
    write_report(out_root, all_rows, all_sf, args.n_samples)
    print(f"Rapport ecrit dans {out_root / 'uncertainty_report.md'}", flush=True)


if __name__ == "__main__":
    main()
