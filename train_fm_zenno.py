"""Flow Matching causal GRFM[t-W+1:t] -> q[t] sur zenno_v1 (60 Hz, rig cosmik 38 DDL).

Meme reseau que train_fm_addb.py (CausalFlowModel : Transformer sur l'historique des GRFM, dernier token -> MLP de
vitesse, EMA, Heun), adapte aux shards .npz/.json de /pfcalcul/datasets/zenno/zenno_v1 (337 Go, 3551 shards) :
  * entrees (12) : grf6_foot_bw [T, 2, 6] (pied gauche puis droit, repere anatomique du pied, normalise par BW_nom) ;
  * sorties (41) : q_joint (38 DDL cosmik, rad) + gravity_in_pelvis (3 composantes de la verticale monde +Z dans le
    repere du bassin, depuis root_quat wxyz) ;
  * filtre qualite : max_body_err_L <= 0.50 (recommande par DATASET_CARD.md, conserve 98.7 % des rollouts) ;
  * split par morphologie (identity_name) : 32 train / 4 validation / 4 test (aucune fuite d'identite) ;
  * streaming par paquets de shards (--shards-per-chunk) pour tenir en RAM meme sur tout le corpus (--max-shards 0) ;
  * evaluation finale en mode deterministe z=0 (Heun depuis x_0=0, encodeur execute une fois par batch) par activite
    et par region (jambes, tronc, bras, tous, inclinaison bassin).

  python train_fm_zenno.py --data-root /pfcalcul/datasets/zenno/zenno_v1 --windows 30 60 --max-shards 200
  python train_fm_zenno.py --data-root /pfcalcul/datasets/zenno/zenno_v1 --windows 30 --max-shards 0  # tout le corpus
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from paths import FM_ZENNO, ZENNO_V1
from train_fm_causal_bilateral import Frames, fm_loss, regress
from train_fm_causal_windows_christine_npz import EMA, CausalFlowModel, seed_all

FPS = 60.0
GRAVITY_NAMES = ["gravity_in_pelvis_x", "gravity_in_pelvis_y", "gravity_in_pelvis_z"]
COSMIK_DOFS = [
    "left_hip_Z", "left_hip_X", "left_hip_Y", "left_knee_Z", "left_ankle_Z", "left_ankle_X", "left_mtp_flexion",
    "right_hip_Z", "right_hip_X", "right_hip_Y", "right_knee_Z", "right_ankle_Z", "right_ankle_X", "right_mtp_flexion",
    "middle_lumbar_Z", "middle_lumbar_X",
    "middle_thoracic_Z", "middle_thoracic_X", "middle_thoracic_Y",
    "middle_cervical_Z", "middle_cervical_X", "middle_cervical_Y",
    "left_clavicle_joint_X", "left_shoulder_Z", "left_shoulder_X", "left_shoulder_Y",
    "left_elbow_Z", "left_elbow_Y", "left_wrist_Z", "left_wrist_X",
    "right_clavicle_joint_X", "right_shoulder_Z", "right_shoulder_X", "right_shoulder_Y",
    "right_elbow_Z", "right_elbow_Y", "right_wrist_Z", "right_wrist_X",
]
INPUT_NAMES = [f"{side}_{k}" for side in ("left", "right") for k in ("Fx", "Fy", "Fz", "Mx", "My", "Mz")]


def gravity_from_quat_wxyz(quat):
    """Verticale monde +Z exprimee dans le repere du bassin (R^T e_z) depuis root_quat (T, 4) en wxyz."""
    q = np.asarray(quat, dtype=np.float64)
    q = q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-8)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.c_[2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)].astype(np.float32)


def regions(names):
    out = {
        "legs": [i for i, n in enumerate(names) if any(k in n for k in ("_hip_", "_knee_", "_ankle_", "_mtp_"))],
        "trunk": [i for i, n in enumerate(names) if n.startswith("middle_")],
        "arms": [i for i, n in enumerate(names) if any(k in n for k in ("clavicle", "shoulder", "elbow", "wrist"))],
        "all": [i for i, n in enumerate(names) if n not in GRAVITY_NAMES],
    }
    return {k: v for k, v in out.items() if v}


def correlations(ref, pred):
    r, p = ref - ref.mean(0), pred - pred.mean(0)
    den = np.sqrt((r ** 2).sum(0) * (p ** 2).sum(0))
    return np.divide((r * p).sum(0), den, out=np.full(ref.shape[1], np.nan), where=den > 1e-12)


def metrics(ref, pred, ym, ys, names):
    ref, pred = ref * ys + ym, pred * ys + ym
    ang = [i for i, n in enumerate(names) if n not in GRAVITY_NAMES]
    rmse = np.full(len(names), np.nan)
    cc = np.full(len(names), np.nan)
    rmse[ang] = np.degrees(np.sqrt(((pred[:, ang] - ref[:, ang]) ** 2).mean(0)))
    cc[ang] = correlations(ref[:, ang], pred[:, ang])
    summ = {"frames": len(ref)}
    for reg, idx in regions(names).items():
        summ[f"rmse_{reg}"] = float(np.nanmean(rmse[idx]))
        summ[f"cc_{reg}_median"] = float(np.nanmedian(cc[idx]))
    g = [names.index(n) for n in GRAVITY_NAMES]
    gp = pred[:, g] / np.maximum(np.linalg.norm(pred[:, g], axis=1, keepdims=True), 1e-8)
    gr = ref[:, g] / np.maximum(np.linalg.norm(ref[:, g], axis=1, keepdims=True), 1e-8)
    summ["pelvis_tilt_err_deg"] = float(np.degrees(np.arccos(np.clip((gp * gr).sum(1), -1.0, 1.0))).mean())
    return rmse, cc, summ


def list_shards(data_root, max_shards):
    """Liste les sidecars shard_*.json tries ; si max_shards > 0, sous-echantillonne uniformement sur tout le corpus."""
    all_sc = sorted((Path(data_root) / "kept" / "cosmik").glob("shard_*.json"))
    if not all_sc:
        raise FileNotFoundError(f"Aucun shard_*.json dans {Path(data_root) / 'kept' / 'cosmik'}")
    if max_shards > 0 and max_shards < len(all_sc):
        idx = np.linspace(0, len(all_sc) - 1, max_shards, dtype=int)
        all_sc = [all_sc[i] for i in idx]
    return all_sc


def build_identity_split(shards, n_val=4, n_test=4, seed=0):
    """Decoupe deterministe des identites (morphologies) en train / val / test sans fuite."""
    ids = set()
    # Parcourir jusqu'a 40 shards espaces pour collecter les 40 identites
    probe = shards if len(shards) <= 40 else [shards[i] for i in np.linspace(0, len(shards) - 1, 40, dtype=int)]
    for sc_path in probe:
        sc = json.loads(sc_path.read_text())
        for m in sc["rollouts"]:
            ids.add(m["identity_name"])
    ids = sorted(ids)
    rng = np.random.default_rng(seed)
    perm = [str(x) for x in rng.permutation(ids)]
    val_ids = set(perm[:n_val])
    test_ids = set(perm[n_val:n_val + n_test])
    train_ids = set(perm[n_val + n_test:])
    return train_ids, val_ids, test_ids


def load_shard_records(sc_path, keep_ids, max_body_err_l=0.50, min_frames=1, return_activities=False):
    """Charge les rollouts d'un shard appartenant a keep_ids -> liste de (x (T,12), y (T,41)) [+ activity]."""
    sc = json.loads(sc_path.read_text())
    rollouts = sc["rollouts"]
    sel = [
        (row, m) for row, m in enumerate(rollouts)
        if m["identity_name"] in keep_ids
        and m.get("max_body_err_L", 0.0) <= max_body_err_l
        and m.get("n_frames", 0) >= min_frames
    ]
    if not sel:
        return []
    recs = []
    with np.load(sc_path.with_suffix(".npz"), allow_pickle=False) as z:
        offsets = z["rollout_offsets"]
        grf = z["grf6_foot_bw"]
        qj = z["q_joint"]
        rq = z["root_quat"]
        for row, m in sel:
            s0, s1 = int(offsets[row]), int(offsets[row + 1])
            if s1 - s0 < min_frames:
                continue
            x = np.asarray(grf[s0:s1], dtype=np.float32).reshape(-1, 12)
            y_q = np.asarray(qj[s0:s1], dtype=np.float32)
            y_g = gravity_from_quat_wxyz(rq[s0:s1])
            y = np.concatenate([y_q, y_g], axis=1)
            if not (np.isfinite(x).all() and np.isfinite(y).all()):
                continue
            if return_activities:
                recs.append((x, y, m.get("activity", "unknown")))
            else:
                recs.append((x, y))
    return recs


def compute_stats(shards, train_ids, max_body_err_l, stats_shards=20):
    """Moyenne et ecart-type (xm, xs, ym, ys) sur un echantillon uniforme de shards train."""
    probe = shards if len(shards) <= stats_shards else [
        shards[i] for i in np.linspace(0, len(shards) - 1, stats_shards, dtype=int)
    ]
    xs_l, ys_l = [], []
    for sc in probe:
        for x, y in load_shard_records(sc, train_ids, max_body_err_l, min_frames=10):
            xs_l.append(x[::4])
            ys_l.append(y[::4])
    X = np.concatenate(xs_l, axis=0)
    Y = np.concatenate(ys_l, axis=0)
    return (X.mean(0).astype(np.float32), (X.std(0) + 1e-6).astype(np.float32),
            Y.mean(0).astype(np.float32), (Y.std(0) + 1e-6).astype(np.float32))


def collect_eval_records(shards, keep_ids, max_body_err_l, min_frames, max_frames_total):
    """Charge un jeu fixe de validation ou test (borne par max_frames_total) depuis des shards espaces."""
    by_act = {}
    total = 0
    for sc in shards:
        for x, y, act in load_shard_records(sc, keep_ids, max_body_err_l, min_frames, return_activities=True):
            by_act.setdefault(act, []).append((x, y))
            total += len(x)
            if max_frames_total > 0 and total >= max_frames_total:
                return by_act, total
    return by_act, total


@torch.no_grad()
def predict_eval(model, frames, steps, batch_size, stride, loss="fm"):
    """Evaluation deterministe : regress() si MSE, ou Heun z=0 (encodeur execute 1 fois par batch) si FM."""
    model.eval()
    refs, preds = [], []
    dt = 1.0 / steps
    for cond, target in frames.iterate(batch_size, stride):
        if loss == "mse":
            pred = regress(model, cond)
        else:
            ctx = model.encoder(model.cond_in(cond) + model.pos[:, :cond.shape[1]])[:, -1]
            x = torch.zeros((len(cond), model.out_dim), device=cond.device)
            for i in range(steps):
                t0 = model.time(torch.full((len(x),), i / steps, device=x.device))
                t1 = model.time(torch.full((len(x),), (i + 1) / steps, device=x.device))
                v0 = model.out(torch.cat((model.x_in(x), t0, ctx), dim=1))
                v1 = model.out(torch.cat((model.x_in(x + dt * v0), t1, ctx), dim=1))
                x = x + 0.5 * dt * (v0 + v1)
            pred = x
        preds.append(pred.cpu().numpy())
        refs.append(target.cpu().numpy())
    return np.concatenate(refs), np.concatenate(preds)


def train_window(args, window, shards, train_ids, val_by_act, test_by_act, stats, names, device):
    out = args.output_dir / f"window_{window}"
    out.mkdir(parents=True, exist_ok=True)
    ym, ys = stats[2:]

    val_all_recs = [r for recs in val_by_act.values() for r in recs]
    val_frames = Frames(val_all_recs, window, stats, device)

    model = CausalFlowModel(window, args.dim, args.heads, args.layers, out_dim=len(names)).to(device)
    ema = EMA(model, args.ema)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Estimation du nombre de pas par epoch pour OneCycleLR
    est_frames_per_shard = 120000 * (len(train_ids) / 40.0)
    est_steps_per_epoch = max(1, int(len(shards) * est_frames_per_shard / args.frame_stride / args.batch_size))
    total_sched_steps = max(10, int(args.epochs * est_steps_per_epoch * 1.15))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=total_sched_steps, pct_start=0.05)
    print(f"[W={window}] {len(shards)} shards, val={len(val_frames.idx)} fenetres, "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params", flush=True)

    best, history = float("inf"), []
    rng = np.random.default_rng(args.seed + window)
    step_count = 0
    max_sched_steps = total_sched_steps - 1

    for epoch in range(args.epochs):
        tic = time.time()
        model.train()
        total_loss, nb = 0.0, 0
        shard_order = list(rng.permutation(shards))
        offset = int(rng.integers(args.frame_stride))

        for c0 in range(0, len(shard_order), args.shards_per_chunk):
            chunk_shards = shard_order[c0:c0 + args.shards_per_chunk]
            recs = []
            for sc in chunk_shards:
                recs.extend(load_shard_records(sc, train_ids, args.max_body_err_l, min_frames=window))
            if not recs:
                continue
            chunk_frames = Frames(recs, window, stats, device)
            for cond, target in chunk_frames.iterate(args.batch_size, args.frame_stride, True, offset):
                if len(target) < 2:
                    continue
                loss = fm_loss(model, cond, target, loss=args.loss)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                if step_count < max_sched_steps:
                    sched.step()
                    step_count += 1
                ema.update(model)
                total_loss += loss.item()
                nb += 1
            del chunk_frames, recs

        # Validation sur les poids EMA
        raw = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(ema.shadow)
        model.eval()
        gen = torch.Generator(device=device).manual_seed(args.seed)
        with torch.no_grad():
            vl = [fm_loss(model, c, t, gen, args.loss).item()
                  for c, t in val_frames.iterate(args.batch_size, args.val_stride)]
        row = dict(epoch=epoch, steps=nb, train_loss=total_loss / max(nb, 1), val_loss=float(np.mean(vl)))
        if row["val_loss"] < best:
            best = row["val_loss"]
            torch.save({
                "model": model.state_dict(), "window": window, "epoch": epoch,
                "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "input_names": INPUT_NAMES, "output_names": names,
                "stats": {k: v.tolist() for k, v in zip(("xm", "xs", "ym", "ys"), stats)},
            }, out / "best.pth")
        if args.eval_every and (epoch % args.eval_every == 0 or epoch == args.epochs - 1):
            ref, pred = predict_eval(model, val_frames, args.monitor_steps, args.eval_batch_size,
                                     args.monitor_stride, args.loss)
            row["val_rmse_legs_z0"] = metrics(ref, pred, ym, ys, names)[2]["rmse_legs"]
        model.load_state_dict(raw)
        history.append(row)
        print(f"W={window} ep={epoch:03d} " + " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
              for k, v in row.items() if k != "epoch") + f" ({time.time() - tic:.0f}s)", flush=True)

    keys = sorted({k for r in history for k in r}, key=lambda k: (k != "epoch", k))
    with (out / "history.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(history)

    # Evaluation finale z=0 (ou MSE) sur validation et test par activite
    ckpt = torch.load(out / "best.pth", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    results = []
    for split_name, by_act in (("validation", val_by_act), ("test", test_by_act)):
        all_recs = [r for recs in by_act.values() for r in recs]
        for act in sorted(by_act.keys()) + ["all"]:
            recs = all_recs if act == "all" else by_act[act]
            fr = Frames(recs, window, stats, device)
            if not len(fr.idx):
                continue
            ref, pred = predict_eval(model, fr, args.steps, args.eval_batch_size, args.eval_stride, args.loss)
            rmse, cc, summ = metrics(ref, pred, ym, ys, names)
            results.append(dict(window=window, split=split_name, task=act, best_epoch=ckpt["epoch"], **summ))
            fname = f"metrics_per_dof_{split_name}_{act.replace(' / ', '_').replace(' ', '_')}.csv"
            with (out / fname).open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["dof", "rmse_deg", "cc"])
                w.writerows(zip(names, rmse, cc))
            print(f"[W={window} z0] {split_name:10s} {act:16s} n={summ['frames']:7d} "
                  f"RMSE jambes={summ['rmse_legs']:.2f} tronc={summ['rmse_trunk']:.2f} "
                  f"bras={summ['rmse_arms']:.2f} CC jambes={summ['cc_legs_median']:.2f} "
                  f"bassin={summ['pelvis_tilt_err_deg']:.2f}deg", flush=True)
    return results


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, default=ZENNO_V1)
    p.add_argument("--output-dir", type=Path, default=FM_ZENNO / "baseline")
    p.add_argument("--windows", type=int, nargs="+", default=[30, 60], help="fenetres a 60 Hz (30=0.5s, 60=1.0s)")
    p.add_argument("--loss", choices=["fm", "mse"], default="fm")
    p.add_argument("--max-shards", type=int, default=200,
                   help="nombre de shards espaces uniformement sur les 3551 (0 = tout le corpus)")
    p.add_argument("--shards-per-chunk", type=int, default=8, help="shards charges en RAM par paquet")
    p.add_argument("--max-body-err-l", type=float, default=0.50, help="filtre qualite DATASET_CARD.md")
    p.add_argument("--max-eval-frames", type=int, default=400000, help="plafond de frames val/test (0 = tout)")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--frame-stride", type=int, default=6, help="stride par epoch (~10 Hz effectif)")
    p.add_argument("--val-stride", type=int, default=12)
    p.add_argument("--eval-stride", type=int, default=4)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--monitor-stride", type=int, default=16)
    p.add_argument("--monitor-steps", type=int, default=10)
    p.add_argument("--eval-batch-size", type=int, default=4096)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--dim", type=int, default=128)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


def main():
    args = parse_args()
    seed_all(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    print(f"device={device}" + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""),
          flush=True)

    names = COSMIK_DOFS + GRAVITY_NAMES
    shards = list_shards(args.data_root, args.max_shards)
    train_ids, val_ids, test_ids = build_identity_split(shards, n_val=4, n_test=4, seed=0)
    print(f"{len(shards)} shards selectionnes ; identites : {len(train_ids)} train, "
          f"{len(val_ids)} val ({sorted(val_ids)}), {len(test_ids)} test ({sorted(test_ids)})", flush=True)

    tic = time.time()
    stats = compute_stats(shards, train_ids, args.max_body_err_l)
    min_w = max(args.windows)
    val_by_act, n_val = collect_eval_records(shards, val_ids, args.max_body_err_l, min_w, args.max_eval_frames)
    test_by_act, n_test = collect_eval_records(shards, test_ids, args.max_body_err_l, min_w, args.max_eval_frames)
    print(f"stats + val ({n_val} frames, {len(val_by_act)} activites) + test ({n_test} frames, "
          f"{len(test_by_act)} activites) prets en {time.time() - tic:.0f}s", flush=True)

    (args.output_dir / "config.json").write_text(json.dumps({
        **{k: str(v) for k, v in vars(args).items()},
        "n_shards": len(shards),
        "train_identities": sorted(train_ids),
        "val_identities": sorted(val_ids),
        "test_identities": sorted(test_ids),
        "input_names": INPUT_NAMES,
        "output_names": names,
    }, indent=1))

    rows = []
    for window in args.windows:
        rows += train_window(args, window, shards, train_ids, val_by_act, test_by_act, stats, names, device)
        with (args.output_dir / "summary.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
