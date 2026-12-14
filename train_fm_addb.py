"""Flow Matching causal GRFM[t-W+1:t] -> q[t] sur AddBiomechanics (#17).

Meme reseau et meme boucle que train_fm_causal_bilateral.py (Transformer sur l'historique des GRFM, dernier token ->
MLP de vitesse, EMA, Heun), sur les donnees de utils/addb_data.py :
  * entrees : GRFM 6D de chaque pied dans le repere de ce pied (comme une semelle), divisees par le poids du corps ;
  * sorties : angles Rajagopal sans les coordonnees du bassin dans le labo, plus la verticale dans le repere du bassin
    (--no-arms : sans les 14 DDL des bras) ;
  * selection : essais propres (trial_ok, frames usable) par defaut, --selection windows pour les frames clean ;
  * splits : colonne split de variant_splits.csv (par sujet, strates par source et squats).

Selection du modele sur la perte FM de la validation. Evaluation finale sur la validation et le test, par tache et en
tout : RMSE (deg) par DDL et par region (jambes, tronc, bras), CC median, erreur d'inclinaison du bassin (deg).
Aucun reequilibrage des taches (course et marche ~97 % des fenetres) : premier run de reference.

Sorties dans --output-dir/window_<W>/ : best.pth, history.csv, metrics_per_dof_<split>_<tache>.csv ;
--output-dir/summary.csv (une ligne par fenetre, split et tache).

  python train_fm_addb.py --data-root /pfcalcul/datasets/AddBiomechanics_npz --windows 1 50 100
  python train_fm_addb.py --data-root ... --windows 100 --no-arms --output-dir results/fm_addb/no_arms
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from paths import ADDB_NPZ, FM_ADDB
from train_fm_causal_bilateral import Frames, fm_loss, predict
from train_fm_causal_windows_christine_npz import EMA, CausalFlowModel, seed_all
from utils.addb_data import GRAVITY_NAMES, load_addb

FPS = 100.0
LEG_JOINTS = ("hip_", "knee_", "ankle_", "subtalar_", "mtp_")


def regions(names):
    """Indices des colonnes de chaque region (angles seulement)."""
    out = {"legs": [i for i, n in enumerate(names) if n.startswith(LEG_JOINTS)],
           "trunk": [i for i, n in enumerate(names) if n.startswith("lumbar_")],
           "arms": [i for i, n in enumerate(names) if n.startswith(("arm_", "elbow_", "pro_sup_", "wrist_"))]}
    out["all"] = [i for i, n in enumerate(names) if n not in GRAVITY_NAMES]
    return {k: v for k, v in out.items() if v}


def correlations(ref, pred):
    r, p = ref - ref.mean(0), pred - pred.mean(0)
    den = np.sqrt((r ** 2).sum(0) * (p ** 2).sum(0))
    return np.divide((r * p).sum(0), den, out=np.full(ref.shape[1], np.nan), where=den > 1e-12)


def metrics(ref, pred, ym, ys, names):
    """RMSE (deg) et CC de chaque angle, resume par region, et erreur d'inclinaison du bassin (deg) : angle entre la
    verticale predite (normalisee) et la verticale de reference, dans le repere du bassin."""
    ref, pred = ref * ys + ym, pred * ys + ym
    ang = [i for i, n in enumerate(names) if n not in GRAVITY_NAMES]
    rmse = np.full(len(names), np.nan); cc = np.full(len(names), np.nan)
    rmse[ang] = np.degrees(np.sqrt(((pred[:, ang] - ref[:, ang]) ** 2).mean(0)))
    cc[ang] = correlations(ref[:, ang], pred[:, ang])
    summ = {"frames": len(ref)}
    for reg, idx in regions(names).items():
        summ[f"rmse_{reg}"] = float(np.nanmean(rmse[idx]))
        summ[f"cc_{reg}_median"] = float(np.nanmedian(cc[idx]))
    if all(n in names for n in GRAVITY_NAMES):
        g = [names.index(n) for n in GRAVITY_NAMES]
        gp = pred[:, g] / np.linalg.norm(pred[:, g], axis=1, keepdims=True)
        gr = ref[:, g] / np.linalg.norm(ref[:, g], axis=1, keepdims=True)
        summ["pelvis_tilt_err_deg"] = float(np.degrees(np.arccos(np.clip((gp * gr).sum(1), -1, 1))).mean())
    return rmse, cc, summ


def train_window(args, window, data, stats, device):
    out = args.output_dir / f"window_{window}"; out.mkdir(parents=True, exist_ok=True)
    names, (ym, ys) = data.output_names, stats[2:]
    train = Frames(data.records("train"), window, stats, device)
    val = Frames(data.records("validation"), window, stats, device)
    evals = {}
    for split in args.eval_splits:
        segs = data.splits[split]
        for task in sorted({s.task for s in segs}) + ["all"]:
            recs = [(s.x, s.y) for s in segs if task in (s.task, "all")]
            frames = Frames(recs, window, stats, device)
            if len(frames.idx):
                evals[(split, task)] = frames

    model = CausalFlowModel(window, args.dim, args.heads, args.layers, out_dim=len(names)).to(device)
    ema = EMA(model, args.ema)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = len(train.idx) // args.frame_stride // args.batch_size + 1
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=args.epochs * steps_per_epoch, pct_start=.05)
    print(f"[W={window}] train={len(train.idx)} fenetres ({len(train.idx) / FPS / 60:.0f} min), val={len(val.idx)}, "
          f"{steps_per_epoch} pas/epoch, {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params", flush=True)

    best, history = float("inf"), []
    for epoch in range(args.epochs):
        tic = time.time(); model.train(); total, nb = 0., 0
        offset = int(torch.randint(args.frame_stride, (1,)))
        for cond, target in train.iterate(args.batch_size, args.frame_stride, True, offset):
            if len(target) < 2:
                continue
            loss = fm_loss(model, cond, target, loss=args.loss)
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step(); sched.step()
            ema.update(model); total += loss.item(); nb += 1

        raw = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(ema.shadow); model.eval()
        gen = torch.Generator(device=device).manual_seed(args.seed)
        with torch.no_grad():
            vl = [fm_loss(model, c, t, gen, args.loss).item() for c, t in val.iterate(args.batch_size, args.val_stride)]
        row = dict(epoch=epoch, train_loss=total / max(nb, 1), val_loss=float(np.mean(vl)))
        if row["val_loss"] < best:
            best = row["val_loss"]
            torch.save({"model": model.state_dict(), "window": window, "epoch": epoch, "args": vars(args),
                        "input_names": data.input_names, "output_names": names,
                        "stats": {k: v.tolist() for k, v in zip(("xm", "xs", "ym", "ys"), stats)}}, out / "best.pth")
        if args.eval_every and (epoch % args.eval_every == 0 or epoch == args.epochs - 1):
            ref, pred = predict(model, evals[("validation", "all")], args.monitor_steps, args.eval_batch_size,
                                args.monitor_stride, args.seed, args.loss)
            row["val_rmse_legs"] = metrics(ref, pred, ym, ys, names)[2]["rmse_legs"]  # suivi seulement
        model.load_state_dict(raw)
        history.append(row)
        print(f"W={window} ep={epoch:03d} " + " ".join(f"{k}={v:.4f}" for k, v in row.items() if k != "epoch")
              + f" ({time.time() - tic:.0f}s)", flush=True)

    keys = sorted({k for r in history for k in r}, key=lambda k: (k != "epoch", k))
    with (out / "history.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(history)

    ckpt = torch.load(out / "best.pth", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    results = []
    for (split, task), frames in evals.items():
        ref, pred = predict(model, frames, args.steps, args.eval_batch_size, args.eval_stride, args.seed, args.loss)
        rmse, cc, summ = metrics(ref, pred, ym, ys, names)
        results.append(dict(window=window, split=split, task=task, best_epoch=ckpt["epoch"], **summ))
        with (out / f"metrics_per_dof_{split}_{task.replace(' / ', '_').replace(' ', '_')}.csv").open("w", newline="") as f:
            w = csv.writer(f); w.writerow(["dof", "rmse_deg", "cc"]); w.writerows(zip(names, rmse, cc))
        print(f"[W={window}] {split:10s} {task:24s} n={summ['frames']:7d} RMSE jambes={summ.get('rmse_legs', np.nan):.2f} "
              f"tronc={summ.get('rmse_trunk', np.nan):.2f} bras={summ.get('rmse_arms', np.nan):.2f} "
              f"CC jambes med={summ.get('cc_legs_median', np.nan):.2f} "
              f"bassin={summ.get('pelvis_tilt_err_deg', np.nan):.2f}deg", flush=True)
    return results


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, default=ADDB_NPZ, help="dossier --out de convert_addbiomechanics.py")
    p.add_argument("--output-dir", type=Path, default=FM_ADDB / "baseline")
    p.add_argument("--selection", choices=["trials", "windows"], default="trials")
    p.add_argument("--no-arms", action="store_true", help="retire les 14 DDL des bras des sorties")
    p.add_argument("--exclude-tasks", nargs="*", default=[])
    p.add_argument("--windows", type=int, nargs="+", default=[1, 50, 100])
    p.add_argument("--eval-splits", nargs="+", default=["validation", "test"])
    p.add_argument("--loss", choices=["fm", "mse"], default="fm")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--frame-stride", type=int, default=10,
                   help="Sous-echantillonnage des frames par epoch (decalage aleatoire a chaque epoch).")
    p.add_argument("--val-stride", type=int, default=20)
    p.add_argument("--eval-stride", type=int, default=5, help="Stride des frames evaluees a la fin.")
    p.add_argument("--eval-every", type=int, default=10, help="Suivi de la RMSE de validation tous les N epochs.")
    p.add_argument("--monitor-stride", type=int, default=20)
    p.add_argument("--monitor-steps", type=int, default=10)
    p.add_argument("--eval-batch-size", type=int, default=4096)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--ema", type=float, default=.999)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args(); seed_all(args.seed); args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    print(f"device={device}" + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else
                                " -- ATTENTION: pas de GPU, l'entrainement sera tres lent"), flush=True)
    tic = time.time()
    data = load_addb(args.data_root, ("train", "validation", *args.eval_splits), args.selection,
                     exclude_tasks=args.exclude_tasks, arms=not args.no_arms)
    X = np.concatenate([s.x for s in data.splits["train"]])
    Y = np.concatenate([s.y for s in data.splits["train"]])
    stats = (X.mean(0), X.std(0) + 1e-6, Y.mean(0), Y.std(0) + 1e-6)
    del X, Y
    print(f"donnees chargees en {time.time() - tic:.0f}s : selection={args.selection}, "
          + " ".join(f"{k}={len(v)} morceaux" for k, v in data.splits.items())
          + f" ; {len(data.output_names)} sorties", flush=True)
    (args.output_dir / "config.json").write_text(json.dumps(
        {**{k: str(v) for k, v in vars(args).items()}, "output_names": data.output_names}, indent=1))

    rows = []
    for window in args.windows:
        rows += train_window(args, window, data, stats, device)
        with (args.output_dir / "summary.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
            w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
