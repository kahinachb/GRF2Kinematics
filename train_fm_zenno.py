"""Flow Matching causal GRFM[t-W+1:t] -> q[t] sur zenno_v1 (60 Hz, rig cosmik 38 DDL).

Meme reseau que train_fm_addb.py (CausalFlowModel : Transformer sur l'historique des GRFM, dernier token -> MLP de
vitesse, EMA, Heun), adapte aux shards .npz/.json de /pfcalcul/datasets/zenno/zenno_v1 (337 Go, 3551 shards) :
  * entrees (12) : grf6_foot_bw [T, 2, 6] (pied gauche puis droit, repere anatomique du pied, normalise par BW_nom) ;
  * sorties (41) : q_joint (38 DDL cosmik, rad) + gravity_in_pelvis (3 composantes de la verticale monde +Z dans le
    repere du bassin, depuis root_quat wxyz) ;
  * filtre qualite : max_body_err_L <= 0.50 (recommande par DATASET_CARD.md, conserve 98.7 % des rollouts) ;
  * split deterministe sur tout le corpus : par morphologie (identity_name) ET, si les sidecars contiennent un
    identifiant de clip source (--split-mode identity_and_clip), par clip stratifie par activite (0 fuite d'identite
    et 0 fuite de clip) ;
  * streaming par paquets de shards (--shards-per-chunk) pour tenir en RAM meme sur tout le corpus (--max-shards 0) ;
  * statistiques de normalisation en accumulateurs float64 streaming avec plancher --min-y-std (evite de sur-ponderer
    gravity_in_pelvis_z et les poignets dans fm_loss) ;
  * reequilibrage par activite (--activity-balance none|sqrt|uniform, defaut sqrt) avec validation non ponderee ;
  * comptage exact des pas par epoch depuis les sidecars JSON pour OneCycleLR et EMA adaptative (--ema-auto) ;
  * evaluation uniforme sur tous les shards en mode deterministe z=0 (ou moyenne de --eval-samples tirages fixed-z).

  python train_fm_zenno.py --data-root /pfcalcul/datasets/zenno/zenno_v1 --windows 30 60 --max-shards 200
  python train_fm_zenno.py --data-root /pfcalcul/datasets/zenno/zenno_v1 --windows 30 --max-shards 0  # tout le corpus
"""
import argparse
import csv
import json
import math
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from paths import FM_ZENNO, ZENNO_V1
from train_fm_causal_bilateral import Frames, fm_loss, regress
from train_fm_causal_windows_christine_npz import EMA, CausalFlowModel, seed_all

FPS = 60.0
CLIP_KEYS = (
    "source_clip_id", "clip_id", "source_clip", "motion_id",
    "clip_name", "motion_name", "source_motion", "ref_id", "seq_id",
)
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


def extract_clip_id(rollout):
    """Retourne (cle, valeur) pour le premier identifiant de clip source non vide du rollout, sinon (None, None)."""
    for key in CLIP_KEYS:
        val = rollout.get(key)
        if val is not None and str(val).strip() != "":
            return key, str(val)
    return None, None


def list_all_shards(data_root):
    """Liste tous les sidecars shard_*.json tries du corpus."""
    all_sc = sorted((Path(data_root) / "kept" / "cosmik").glob("shard_*.json"))
    if not all_sc:
        raise FileNotFoundError(f"Aucun shard_*.json dans {Path(data_root) / 'kept' / 'cosmik'}")
    return all_sc


def list_shards(data_root, max_shards):
    """Liste les sidecars shard_*.json tries ; si max_shards > 0, sous-echantillonne uniformement sur tout le corpus."""
    all_sc = list_all_shards(data_root)
    if max_shards > 0 and max_shards < len(all_sc):
        idx = np.linspace(0, len(all_sc) - 1, max_shards, dtype=int)
        all_sc = [all_sc[i] for i in idx]
    return all_sc


def build_identity_split(all_shards, n_val=4, n_test=4, seed=0, max_probe=200):
    """Decoupe deterministe des identites (morphologies) en train / val / test, independante de --max-shards."""
    probe = all_shards if len(all_shards) <= max_probe else [
        all_shards[i] for i in np.linspace(0, len(all_shards) - 1, max_probe, dtype=int)
    ]
    ids = set()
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


def scan_sidecars(shards, max_body_err_l=0.50):
    """Lecture legere JSON seule des shards selectionnes : metadonnees rollouts + cle de clip detectee."""
    by_shard = {}
    clip_key = None
    for sc_path in shards:
        sc = json.loads(sc_path.read_text())
        items = []
        for row, m in enumerate(sc["rollouts"]):
            if m.get("max_body_err_L", 0.0) > max_body_err_l:
                continue
            ck, cv = extract_clip_id(m)
            if ck is not None and clip_key is None:
                clip_key = ck
            items.append((row, m["identity_name"], cv, m.get("activity", "unknown"), int(m.get("n_frames", 0))))
        by_shard[sc_path] = items
    return by_shard, clip_key


def build_split(all_shards, selected_meta, clip_key, split_mode="identity_and_clip",
                n_val=4, n_test=4, seed=0, min_frames=1):
    """Construit les splits identites et (si possible) clips stratifies par activite sans fuite."""
    train_ids, val_ids, test_ids = build_identity_split(all_shards, n_val=n_val, n_test=n_test, seed=seed)
    all_rows = [item for items in selected_meta.values() for item in items if item[4] >= min_frames]

    diag = {"clip_key": clip_key, "requested_mode": split_mode, "effective_mode": "identity",
            "val_clip_overlap_raw": None, "test_clip_overlap_raw": None,
            "val_clip_overlap_final": None, "test_clip_overlap_final": None}

    if clip_key is None:
        if split_mode == "identity_and_clip":
            print(f"[WARN] Aucune cle de clip ({', '.join(CLIP_KEYS)}) dans les sidecars ; "
                  f"repli sur --split-mode identity (fuite de clip non verifiable).", flush=True)
        return train_ids, val_ids, test_ids, None, None, None, diag

    # Diagnostic de fuite de clip sous split par identite seule
    tr_clips_raw = {c for _, ident, c, _, _ in all_rows if ident in train_ids and c is not None}
    for sp_name, sp_ids in (("val", val_ids), ("test", test_ids)):
        sp_rows = [c for _, ident, c, _, _ in all_rows if ident in sp_ids and c is not None]
        if sp_rows:
            ov = sum(c in tr_clips_raw for c in sp_rows) / len(sp_rows)
            diag[f"{sp_name}_clip_overlap_raw"] = float(ov)
            print(f"[audit split] fuite de clip brute ({clip_key}) {sp_name}->{ 'train' }: "
                  f"{ov:.1%} ({sum(c in tr_clips_raw for c in sp_rows)}/{len(sp_rows)} rollouts)", flush=True)

    if split_mode != "identity_and_clip":
        return train_ids, val_ids, test_ids, None, None, None, diag

    # Partitionnement deterministe des clips uniques stratifie par activite majoritaire (80 / 10 / 10)
    clip_act_counts = defaultdict(lambda: defaultdict(int))
    for _, _, c, act, nf in all_rows:
        if c is not None:
            clip_act_counts[c][act] += max(nf, 1)
    by_act = defaultdict(list)
    for c, ac in clip_act_counts.items():
        dom_act = max(sorted(ac), key=lambda a: ac[a])
        by_act[dom_act].append(c)

    rng = np.random.default_rng(seed + 1009)
    train_clips, val_clips, test_clips = set(), set(), set()
    for act in sorted(by_act):
        perm = [str(x) for x in rng.permutation(sorted(by_act[act]))]
        n = len(perm)
        if n < 3:
            train_clips.update(perm)
            continue
        nv = max(1, round(n * 0.10))
        nt = max(1, round(n * 0.10))
        if nv + nt >= n:
            nv, nt = 1, 1
        val_clips.update(perm[:nv])
        test_clips.update(perm[nv:nv + nt])
        train_clips.update(perm[nv + nt:])

    # Verifier qu'aucune intersection (identity, clip) n'est vide
    n_tr = sum(1 for _, ident, c, _, _ in all_rows if ident in train_ids and c in train_clips)
    n_va = sum(1 for _, ident, c, _, _ in all_rows if ident in val_ids and c in val_clips)
    n_te = sum(1 for _, ident, c, _, _ in all_rows if ident in test_ids and c in test_clips)
    if n_tr == 0 or n_va == 0 or n_te == 0:
        print(f"[WARN] Intersection (identite, clip) vide (train={n_tr}, val={n_va}, test={n_te}) ; "
              f"repli sur --split-mode identity.", flush=True)
        return train_ids, val_ids, test_ids, None, None, None, diag

    diag["effective_mode"] = "identity_and_clip"
    diag["val_clip_overlap_final"] = float(len(val_clips & train_clips) / max(len(val_clips), 1))
    diag["test_clip_overlap_final"] = float(len(test_clips & train_clips) / max(len(test_clips), 1))
    print(f"[split identity_and_clip] clips: {len(train_clips)} train / {len(val_clips)} val / {len(test_clips)} test ; "
          f"rollouts: {n_tr} train / {n_va} val / {n_te} test ; "
          f"fuite clip val={diag['val_clip_overlap_final']:.1%}, test={diag['test_clip_overlap_final']:.1%}", flush=True)
    return train_ids, val_ids, test_ids, train_clips, val_clips, test_clips, diag


def compute_activity_weights(selected_meta, train_ids, train_clips, min_frames, mode="sqrt", max_weight=15.0):
    """Poids par activite sur les fenetres train (moyenne ponderee ~1.0, plafonnee par max_weight)."""
    counts = defaultdict(int)
    for items in selected_meta.values():
        for _, ident, cv, act, nf in items:
            if ident not in train_ids or nf < min_frames:
                continue
            if train_clips is not None and cv not in train_clips:
                continue
            counts[act] += max(0, nf - min_frames + 1)
    total = sum(counts.values())
    if not counts or total == 0:
        return {}, counts
    if mode == "none":
        return {a: 1.0 for a in sorted(counts)}, counts
    alpha = 0.5 if mode == "sqrt" else 1.0
    probs = {a: c / total for a, c in counts.items()}
    raw = {a: probs[a] ** (-alpha) for a in probs}
    mean_w = sum(probs[a] * raw[a] for a in probs)
    weights = {a: float(min(raw[a] / mean_w, max_weight)) for a in sorted(counts)}
    print(f"[activity balance={mode}, max_w={max_weight:.1f}]", flush=True)
    for a in sorted(counts, key=lambda k: counts[k]):
        print(f"  {a:16s}: {counts[a]:10d} fen ({100.0 * probs[a]:5.2f}%)  w={weights[a]:.3f}", flush=True)
    return weights, counts


def load_shard_records(sc_path, keep_ids, max_body_err_l=0.50, min_frames=1,
                       return_activities=False, keep_clips=None, act_weights=None):
    """Charge les rollouts d'un shard appartenant a keep_ids (et keep_clips si fourni)."""
    sc = json.loads(sc_path.read_text())
    rollouts = sc["rollouts"]
    sel = []
    for row, m in enumerate(rollouts):
        if m["identity_name"] not in keep_ids:
            continue
        if m.get("max_body_err_L", 0.0) > max_body_err_l or m.get("n_frames", 0) < min_frames:
            continue
        if keep_clips is not None:
            _, cv = extract_clip_id(m)
            if cv not in keep_clips:
                continue
        sel.append((row, m))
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
            act = m.get("activity", "unknown")
            if return_activities:
                recs.append((x, y, act))
            elif act_weights is not None:
                w = np.full(len(x), float(act_weights.get(act, 1.0)), dtype=np.float32)
                recs.append((x, y, w))
            else:
                recs.append((x, y))
    return recs


def compute_stats(shards, train_ids, max_body_err_l, stats_shards=100, keep_clips=None, min_y_std=0.05):
    """Moyenne et ecart-type (xm, xs, ym, ys) par accumulateurs streaming float64 sur stats_shards shards train."""
    if stats_shards > 0 and stats_shards < len(shards):
        probe = [shards[i] for i in np.linspace(0, len(shards) - 1, stats_shards, dtype=int)]
    else:
        probe = list(shards)
    n_total = 0
    sx = np.zeros(12, dtype=np.float64)
    sx2 = np.zeros(12, dtype=np.float64)
    sy = None
    sy2 = None
    for sc in probe:
        for x, y in load_shard_records(sc, train_ids, max_body_err_l, min_frames=10, keep_clips=keep_clips):
            xd = x[::4].astype(np.float64)
            yd = y[::4].astype(np.float64)
            if sy is None:
                sy = np.zeros(yd.shape[1], dtype=np.float64)
                sy2 = np.zeros(yd.shape[1], dtype=np.float64)
            n_total += len(xd)
            sx += xd.sum(0)
            sx2 += np.square(xd).sum(0)
            sy += yd.sum(0)
            sy2 += np.square(yd).sum(0)
    if n_total == 0:
        raise RuntimeError("Aucune frame train disponible pour calculer les statistiques de normalisation.")
    xm = sx / n_total
    xs = np.sqrt(np.maximum(sx2 / n_total - xm * xm, 0.0)) + 1e-6
    ym = sy / n_total
    ys_raw = np.sqrt(np.maximum(sy2 / n_total - ym * ym, 0.0)) + 1e-6
    ys = np.maximum(ys_raw, float(min_y_std))
    floored = int((ys_raw < float(min_y_std)).sum())
    print(f"[stats] {len(probe)} shards, {n_total} frames (stride 4, float64), "
          f"{floored} sorties relevees au plancher min_y_std={min_y_std:.3f}", flush=True)
    return (xm.astype(np.float32), xs.astype(np.float32), ym.astype(np.float32), ys.astype(np.float32))


def collect_eval_records(shards, keep_ids, max_body_err_l, min_frames, max_frames_total, keep_clips=None):
    """Charge un jeu fixe de validation ou test reparti uniformement sur TOUS les shards selectionnes."""
    by_act = {}
    total = 0
    shards_used = 0
    per_shard_cap = max(min_frames, math.ceil(max_frames_total / max(len(shards), 1))) if max_frames_total > 0 else 0
    for sc in shards:
        recs = load_shard_records(sc, keep_ids, max_body_err_l, min_frames,
                                  return_activities=True, keep_clips=keep_clips)
        if not recs:
            continue
        shard_frames = 0
        used_this = False
        for x, y, act in recs:
            by_act.setdefault(act, []).append((x, y))
            total += len(x)
            shard_frames += len(x)
            used_this = True
            if per_shard_cap > 0 and shard_frames >= per_shard_cap:
                break
        if used_this:
            shards_used += 1
    return by_act, total, shards_used


def count_epoch_steps(selected_meta, train_ids, train_clips, shard_order, window,
                      shards_per_chunk, frame_stride, batch_size, offset):
    """Compte exact de mises a jour de l'optimiseur pour une epoch depuis les sidecars JSON."""
    steps = 0
    for c0 in range(0, len(shard_order), shards_per_chunk):
        n_win = 0
        for sc in shard_order[c0:c0 + shards_per_chunk]:
            for _, ident, cv, _, nf in selected_meta[sc]:
                if ident not in train_ids or nf < window:
                    continue
                if train_clips is not None and cv not in train_clips:
                    continue
                n_win += nf - window + 1
        if n_win <= offset:
            continue
        n_strided = (n_win - offset + frame_stride - 1) // frame_stride
        full, rem = divmod(n_strided, batch_size)
        steps += full + (1 if rem >= 2 else 0)
    return steps


@torch.no_grad()
def predict_eval(model, frames, steps, batch_size, stride, loss="fm", n_samples=1, seed=42):
    """Evaluation deterministe : regress() si MSE ; Heun z=0 (n_samples<=1) ou moyenne de N tirages fixed-z si FM."""
    model.eval()
    refs, preds = [], []
    dt = 1.0 / steps
    for bi, (cond, target) in enumerate(frames.iterate(batch_size, stride)):
        if loss == "mse":
            pred = regress(model, cond)
        else:
            ctx = model.encoder(model.cond_in(cond) + model.pos[:, :cond.shape[1]])[:, -1]
            if n_samples <= 1:
                x = torch.zeros((len(cond), model.out_dim), device=cond.device)
                for i in range(steps):
                    t0 = model.time(torch.full((len(x),), i / steps, device=x.device))
                    t1 = model.time(torch.full((len(x),), (i + 1) / steps, device=x.device))
                    v0 = model.out(torch.cat((model.x_in(x), t0, ctx), dim=1))
                    v1 = model.out(torch.cat((model.x_in(x + dt * v0), t1, ctx), dim=1))
                    x = x + 0.5 * dt * (v0 + v1)
                pred = x
            else:
                gen = torch.Generator(device=cond.device).manual_seed(seed + bi)
                acc = torch.zeros((len(cond), model.out_dim), device=cond.device)
                for _ in range(n_samples):
                    x = torch.randn((1, model.out_dim), generator=gen, device=cond.device).expand(len(cond), -1).clone()
                    for i in range(steps):
                        t0 = model.time(torch.full((len(x),), i / steps, device=x.device))
                        t1 = model.time(torch.full((len(x),), (i + 1) / steps, device=x.device))
                        v0 = model.out(torch.cat((model.x_in(x), t0, ctx), dim=1))
                        v1 = model.out(torch.cat((model.x_in(x + dt * v0), t1, ctx), dim=1))
                        x = x + 0.5 * dt * (v0 + v1)
                    acc += x
                pred = acc / float(n_samples)
        preds.append(pred.cpu().numpy())
        refs.append(target.cpu().numpy())
    return np.concatenate(refs), np.concatenate(preds)


def train_window(args, window, shards, selected_meta, train_ids, train_clips,
                 val_by_act, test_by_act, stats, names, act_weights, device):
    out = args.output_dir / f"window_{window}"
    out.mkdir(parents=True, exist_ok=True)
    ym, ys = stats[2:]

    val_all_recs = [r for recs in val_by_act.values() for r in recs]
    val_frames = Frames(val_all_recs, window, stats, device)

    use_weights = args.activity_balance != "none" and bool(act_weights)
    rng = np.random.default_rng(args.seed + window)
    epoch_plans = []
    for _ in range(args.epochs):
        shard_order = list(rng.permutation(shards))
        offset = int(rng.integers(args.frame_stride))
        ep_steps = count_epoch_steps(selected_meta, train_ids, train_clips, shard_order, window,
                                     args.shards_per_chunk, args.frame_stride, args.batch_size, offset)
        epoch_plans.append((shard_order, offset, ep_steps))

    est_steps_per_epoch = max(1, int(round(np.mean([s for _, _, s in epoch_plans]))))
    total_sched_steps = max(2, sum(s for _, _, s in epoch_plans))
    pct_start = 0.05 if total_sched_steps >= 40 else 0.3
    eff_ema = (max(args.ema, min(0.9999, 1.0 - 2.0 / max(est_steps_per_epoch, 1)))
               if args.ema_auto else args.ema)

    model = CausalFlowModel(window, args.dim, args.heads, args.layers, out_dim=len(names)).to(device)
    ema = EMA(model, eff_ema)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=total_sched_steps, pct_start=pct_start)
    print(f"[W={window}] {len(shards)} shards, val={len(val_frames.idx)} fenetres, "
          f"est_steps/ep={est_steps_per_epoch}, total_sched_steps={total_sched_steps}, ema={eff_ema:.5f}, "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params", flush=True)

    best, history = float("inf"), []
    step_count = 0

    for epoch, (shard_order, offset, _) in enumerate(epoch_plans):
        tic = time.time()
        model.train()
        total_loss, nb = 0.0, 0

        for c0 in range(0, len(shard_order), args.shards_per_chunk):
            chunk_shards = shard_order[c0:c0 + args.shards_per_chunk]
            recs = []
            for sc in chunk_shards:
                recs.extend(load_shard_records(
                    sc, train_ids, args.max_body_err_l, min_frames=window,
                    keep_clips=train_clips, act_weights=act_weights if use_weights else None,
                ))
            if not recs:
                continue
            chunk_frames = Frames(recs, window, stats, device)
            for batch in chunk_frames.iterate(args.batch_size, args.frame_stride, True, offset, weights=use_weights):
                cond, target = batch[0], batch[1]
                if len(target) < 2:
                    continue
                w = batch[2] if use_weights else None
                loss = fm_loss(model, cond, target, loss=args.loss, weight=w)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                if step_count < total_sched_steps - 1:
                    sched.step()
                step_count += 1
                ema.update(model)
                total_loss += loss.item()
                nb += 1
            del chunk_frames, recs

        # Validation non ponderee sur les poids EMA
        raw = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(ema.shadow)
        model.eval()
        gen = torch.Generator(device=device).manual_seed(args.seed)
        with torch.no_grad():
            vl = [fm_loss(model, c, t, gen, args.loss).item()
                  for c, t in val_frames.iterate(args.batch_size, args.val_stride)]
        row = dict(epoch=epoch, steps=nb, lr=float(opt.param_groups[0]["lr"]),
                   train_loss=total_loss / max(nb, 1), val_loss=float(np.mean(vl)))
        if row["val_loss"] < best:
            best = row["val_loss"]
            torch.save({
                "model": model.state_dict(), "window": window, "epoch": epoch,
                "ema_decay": eff_ema,
                "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "input_names": INPUT_NAMES, "output_names": names,
                "stats": {k: v.tolist() for k, v in zip(("xm", "xs", "ym", "ys"), stats)},
            }, out / "best.pth")
        if args.eval_every and (epoch % args.eval_every == 0 or epoch == args.epochs - 1):
            ref, pred = predict_eval(model, val_frames, args.monitor_steps, args.eval_batch_size,
                                     args.monitor_stride, args.loss, n_samples=1, seed=args.seed)
            row["val_rmse_legs_z0"] = metrics(ref, pred, ym, ys, names)[2]["rmse_legs"]
        model.load_state_dict(raw)
        history.append(row)
        print(f"W={window} ep={epoch:03d} " + " ".join(f"{k}={v:.4f}" if isinstance(v, float) and k != "lr"
              else (f"{k}={v:.2e}" if k == "lr" else f"{k}={v}")
              for k, v in row.items() if k != "epoch") + f" ({time.time() - tic:.0f}s)", flush=True)

    keys = sorted({k for r in history for k in r}, key=lambda k: (k != "epoch", k))
    with (out / "history.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(history)

    # Evaluation finale z=0 (ou moyenne de N tirages fixed-z / MSE) sur validation et test par activite
    ckpt = torch.load(out / "best.pth", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    tag = "mse" if args.loss == "mse" else ("z0" if args.eval_samples <= 1 else f"n{args.eval_samples}")
    results = []
    for split_name, by_act in (("validation", val_by_act), ("test", test_by_act)):
        all_recs = [r for recs in by_act.values() for r in recs]
        for act in sorted(by_act.keys()) + ["all"]:
            recs = all_recs if act == "all" else by_act[act]
            fr = Frames(recs, window, stats, device)
            if not len(fr.idx):
                continue
            ref, pred = predict_eval(model, fr, args.steps, args.eval_batch_size, args.eval_stride,
                                     args.loss, n_samples=args.eval_samples, seed=args.seed)
            rmse, cc, summ = metrics(ref, pred, ym, ys, names)
            results.append(dict(window=window, split=split_name, task=act, best_epoch=ckpt["epoch"], **summ))
            fname = f"metrics_per_dof_{split_name}_{act.replace(' / ', '_').replace(' ', '_')}.csv"
            with (out / fname).open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["dof", "rmse_deg", "cc"])
                w.writerows(zip(names, rmse, cc))
            print(f"[W={window} {tag}] {split_name:10s} {act:16s} n={summ['frames']:7d} "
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
    p.add_argument("--split-mode", choices=["identity", "identity_and_clip"], default="identity_and_clip",
                   help="split par identite seule ou par (identite, clip source) sans fuite")
    p.add_argument("--activity-balance", choices=["none", "sqrt", "uniform"], default="sqrt",
                   help="ponderation des fenetres train par activite (validation toujours non ponderee)")
    p.add_argument("--max-activity-weight", type=float, default=15.0,
                   help="plafond des poids par activite (apres normalisation a moyenne 1)")
    p.add_argument("--max-shards", type=int, default=200,
                   help="nombre de shards espaces uniformement sur les 3551 (0 = tout le corpus)")
    p.add_argument("--stats-shards", type=int, default=100,
                   help="shards espaces utilises pour calculer xm/xs/ym/ys en float64 (0 = tous les shards)")
    p.add_argument("--min-y-std", type=float, default=0.05,
                   help="plancher sur ys pour eviter que gravity_in_pelvis_z / poignets dominent fm_loss")
    p.add_argument("--shards-per-chunk", type=int, default=8, help="shards charges en RAM par paquet")
    p.add_argument("--max-body-err-l", type=float, default=0.50, help="filtre qualite DATASET_CARD.md")
    p.add_argument("--max-eval-frames", type=int, default=400000,
                   help="plafond de frames val/test reparti uniformement sur tous les shards (0 = tout)")
    p.add_argument("--eval-samples", type=int, default=1,
                   help="1 = evaluation deterministe z=0 ; >1 = moyenne de N tirages fixed-z")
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
    p.add_argument("--ema-auto", action=argparse.BooleanOptionalAction, default=True,
                   help="adapte la decroissance EMA au nombre de pas/epoch : max(ema, min(0.9999, 1 - 2/steps))")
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
    all_shards = list_all_shards(args.data_root)
    shards = list_shards(args.data_root, args.max_shards)
    min_w = max(args.windows)

    tic = time.time()
    selected_meta, clip_key = scan_sidecars(shards, args.max_body_err_l)
    train_ids, val_ids, test_ids, train_clips, val_clips, test_clips, split_diag = build_split(
        all_shards, selected_meta, clip_key, split_mode=args.split_mode,
        n_val=4, n_test=4, seed=0, min_frames=min_w,
    )
    print(f"{len(shards)}/{len(all_shards)} shards selectionnes ; identites : {len(train_ids)} train, "
          f"{len(val_ids)} val ({sorted(val_ids)}), {len(test_ids)} test ({sorted(test_ids)}) ; "
          f"split_mode={split_diag['effective_mode']}", flush=True)

    act_weights, act_counts = compute_activity_weights(
        selected_meta, train_ids, train_clips, min_w, mode=args.activity_balance, max_weight=args.max_activity_weight,
    )
    stats = compute_stats(shards, train_ids, args.max_body_err_l,
                          stats_shards=args.stats_shards, keep_clips=train_clips, min_y_std=args.min_y_std)
    val_by_act, n_val, n_val_sh = collect_eval_records(
        shards, val_ids, args.max_body_err_l, min_w, args.max_eval_frames, keep_clips=val_clips,
    )
    test_by_act, n_test, n_test_sh = collect_eval_records(
        shards, test_ids, args.max_body_err_l, min_w, args.max_eval_frames, keep_clips=test_clips,
    )
    print(f"stats + val ({n_val} frames, {n_val_sh} shards, {len(val_by_act)} activites) + "
          f"test ({n_test} frames, {n_test_sh} shards, {len(test_by_act)} activites) "
          f"prets en {time.time() - tic:.0f}s", flush=True)

    (args.output_dir / "config.json").write_text(json.dumps({
        **{k: str(v) for k, v in vars(args).items()},
        "n_shards": len(shards),
        "n_all_shards": len(all_shards),
        "split_diag": split_diag,
        "val_shards_used": n_val_sh,
        "test_shards_used": n_test_sh,
        "train_identities": sorted(train_ids),
        "val_identities": sorted(val_ids),
        "test_identities": sorted(test_ids),
        "train_clips_count": len(train_clips) if train_clips is not None else None,
        "val_clips_count": len(val_clips) if val_clips is not None else None,
        "test_clips_count": len(test_clips) if test_clips is not None else None,
        "activity_counts": dict(act_counts),
        "activity_weights": act_weights,
        "input_names": INPUT_NAMES,
        "output_names": names,
    }, indent=1))

    rows = []
    for window in args.windows:
        rows += train_window(args, window, shards, selected_meta, train_ids, train_clips,
                             val_by_act, test_by_act, stats, names, act_weights, device)
        with (args.output_dir / "summary.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
