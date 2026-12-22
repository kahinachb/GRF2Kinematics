"""Evaluation zero-shot reproductible d'un modele zenno_v1 (train_fm_zenno.py) sur donnees reelles.

Compare les conventions de conversion (repere, point de reduction des moments, normalisation BW,
filtrage anti-aliasing 100 -> 60 Hz, signes et sommes rachidiennes cosmik <-> Rajagopal / Vinc,
gravite bassin ISB -> Z-up, inference z=0 vs moyenne fixed-z) sur :
  * Partie A : AddBiomechanics (Moore2015/subject10 T063 local, figures Uhlrich2023/subject4 si presentes,
    et tout le split test si --addb-root contient variant_splits.csv) ;
  * Partie B : les 7 squats reels de DATA/GRF2Kine_real_refs_all/.

Sorties dans --output-dir (defaut <run>/real_eval) :
  addb_t063_ablation.csv, addb_t063_per_dof.csv, real_squats_ablation.csv,
  real_squats_per_subject.csv, real_squats_per_dof.csv, [addb_full_test.csv], real_eval_report.md.

  python3 analysis/eval_fm_zenno_real.py --run results/fm_zenno/baseline --windows 30 60
"""
import argparse
import csv
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, filtfilt

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from paths import ADDB_NPZ, DATA, REAL_REFS, SUBJECTS_META, URDF_DIR  # noqa: E402
from train_fm_causal_windows_christine_npz import CausalFlowModel  # noqa: E402
from utils.addb_data import gravity_in_pelvis, runs  # noqa: E402

SUBJECTS = ["Christine", "Jovana", "Jeremy", "Maria", "Serge", "Subject1", "Vincent"]
DEFAULT_T063 = ADDB_NPZ / "With_Arm" / "Moore2015" / "subject10" / "subject10_074_T063.npz"
DEFAULT_UHLRICH_FIGS = REPO / "results" / "fm_addb" / "baseline" / "figures_test_W100_uhlrich_subject4"
DEFAULT_B3D_ROOT = DATA / "AddBiomechanics"

# (rajagopal_name, (cosmik_dof, ...), sign, region)
# Les 8 DDL figes a 0 dans AddBiomechanics With_Arm (subtalar, mtp, wrist_flex, wrist_dev) sont exclus.
ADDB_COSMIK_MAP = [
    ("hip_flexion_r", ("right_hip_Z",), +1.0, "legs_active"),
    ("hip_flexion_l", ("left_hip_Z",), +1.0, "legs_active"),
    ("hip_adduction_r", ("right_hip_X",), -1.0, "legs_active"),
    ("hip_adduction_l", ("left_hip_X",), -1.0, "legs_active"),
    ("hip_rotation_r", ("right_hip_Y",), +1.0, "legs_active"),
    ("hip_rotation_l", ("left_hip_Y",), +1.0, "legs_active"),
    ("knee_angle_r", ("right_knee_Z",), +1.0, "legs_active"),
    ("knee_angle_l", ("left_knee_Z",), +1.0, "legs_active"),
    ("ankle_angle_r", ("right_ankle_Z",), +1.0, "legs_active"),
    ("ankle_angle_l", ("left_ankle_Z",), +1.0, "legs_active"),
    ("lumbar_extension", ("middle_lumbar_Z", "middle_thoracic_Z"), -1.0, "trunk"),
    ("lumbar_bending", ("middle_lumbar_X", "middle_thoracic_X"), +1.0, "trunk"),
    ("lumbar_rotation", ("middle_thoracic_Y",), +1.0, "trunk"),
    ("arm_flex_r", ("right_shoulder_Z",), +1.0, "arms_active"),
    ("arm_add_r", ("right_shoulder_X",), -1.0, "arms_active"),
    ("arm_rot_r", ("right_shoulder_Y",), +1.0, "arms_active"),
    ("elbow_flex_r", ("right_elbow_Z",), +1.0, "arms_active"),
    ("pro_sup_r", ("right_elbow_Y",), +1.0, "arms_active"),
    ("arm_flex_l", ("left_shoulder_Z",), +1.0, "arms_active"),
    ("arm_add_l", ("left_shoulder_X",), -1.0, "arms_active"),
    ("arm_rot_l", ("left_shoulder_Y",), +1.0, "arms_active"),
    ("elbow_flex_l", ("left_elbow_Z",), +1.0, "arms_active"),
    ("pro_sup_l", ("left_elbow_Y",), +1.0, "arms_active"),
]

# 29 DDL partages entre GRF2Kine_real_refs_all et cosmik (tous signe +1 ; rachis = lombaire + thoracique)
REAL_LEG_MAP = [
    ("Lhip_flex_ext", ("left_hip_Z",)), ("Lhip_abd_add", ("left_hip_X",)), ("Lhip_int_ext_rot", ("left_hip_Y",)),
    ("Lknee_flex_ext", ("left_knee_Z",)), ("Lankle_flex_ext", ("left_ankle_Z",)), ("Lankle_abd_add", ("left_ankle_X",)),
    ("Rhip_flex_ext", ("right_hip_Z",)), ("Rhip_abd_add", ("right_hip_X",)), ("Rhip_int_ext_rot", ("right_hip_Y",)),
    ("Rknee_flex_ext", ("right_knee_Z",)), ("Rankle_flex_ext", ("right_ankle_Z",)), ("Rankle_abd_add", ("right_ankle_X",)),
]
REAL_ALL29_MAP = REAL_LEG_MAP + [
    ("Lumbar_flex_ext", ("middle_lumbar_Z", "middle_thoracic_Z")),
    ("Lumbar_lateral_flex", ("middle_lumbar_X", "middle_thoracic_X")),
    ("Cervical_flex_ext", ("middle_cervical_Z",)),
    ("Cervical_lat_bend", ("middle_cervical_X",)),
    ("Cervical_int_ext_rot", ("middle_cervical_Y",)),
    ("Lcalvicule_x", ("left_clavicle_joint_X",)),
    ("Lshoulder_flex_ext", ("left_shoulder_Z",)),
    ("Lshoulder_abd_add", ("left_shoulder_X",)),
    ("Lshoulder_int_ext_rot", ("left_shoulder_Y",)),
    ("Lelbow_flex_ext", ("left_elbow_Z",)),
    ("Lelbow_pron_supi", ("left_elbow_Y",)),
    ("rcalvicule_x", ("right_clavicle_joint_X",)),
    ("Rshoulder_flex_ext", ("right_shoulder_Z",)),
    ("Rshoulder_abd_add", ("right_shoulder_X",)),
    ("Rshoulder_int_ext_rot", ("right_shoulder_Y",)),
    ("Relbow_flex_ext", ("right_elbow_Z",)),
    ("Relbow_pron_supi", ("right_elbow_Y",)),
]


def load_zenno_checkpoint(run_dir, window, device):
    ckpt = torch.load(Path(run_dir) / f"window_{window}" / "best.pth", map_location=device, weights_only=False)
    a = ckpt["args"]
    names = list(ckpt["output_names"])
    stats = tuple(np.asarray(ckpt["stats"][k], dtype=np.float32) for k in ("xm", "xs", "ym", "ys"))
    model = CausalFlowModel(window, int(a["dim"]), int(a["heads"]), int(a["layers"]), out_dim=len(names)).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, stats, names, ckpt


def resample_to_60hz(arr, dt, anti_alias=True, cutoff_hz=24.0, is_mask=False, normalize_unit=False):
    """Re-echantillonne (T, ...) vers 60 Hz avec filtre passe-bas zero-phase anti-aliasing optionnel."""
    arr = np.asarray(arr)
    if abs(dt * 60.0 - 1.0) <= 0.01:
        return arr.copy()
    t_old = np.arange(len(arr), dtype=np.float64) * float(dt)
    t_new = np.arange(0.0, t_old[-1] + 1e-9, 1.0 / 60.0, dtype=np.float64)
    if is_mask:
        idx = np.clip(np.round(t_new / float(dt)).astype(int), 0, len(arr) - 1)
        return arr[idx]
    flat = arr.reshape(len(arr), -1).astype(np.float64)
    fs = 1.0 / float(dt)
    if anti_alias and fs > 65.0 and len(flat) > 30:
        b, a = butter(4, min(cutoff_hz, 0.45 * fs) / (0.5 * fs), btype="low")
        flat = filtfilt(b, a, flat, axis=0)
    out = np.stack([np.interp(t_new, t_old, flat[:, j]) for j in range(flat.shape[1])], axis=1)
    out = out.reshape((len(t_new),) + arr.shape[1:])
    if normalize_unit:
        out /= np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-8)
    return out.astype(np.float32)


@torch.no_grad()
def predict_zenno(model, x60, stats, window, steps=20, n_samples=1, pad_start=False, seed=42, batch_size=4096):
    """Inference causale sur sequence 60 Hz : z=0 (n_samples=1) ou moyenne/std de N tirages fixed-z."""
    xm, xs, ym, ys = stats
    seq = np.r_[np.repeat(x60[:1], window - 1, axis=0), x60] if pad_start else x60
    if len(seq) < window:
        return np.array([], dtype=int), np.empty((0, model.out_dim), np.float32), None
    xz = (seq - xm) / xs
    idx_pad = np.arange(window - 1, len(xz))
    lags = np.arange(-window + 1, 1)
    out_idx = np.arange(len(x60)) if pad_start else np.arange(window - 1, len(x60))
    device = next(model.parameters()).device
    dt = 1.0 / steps

    means, stds = [], []
    gen = torch.Generator(device=device).manual_seed(seed)
    z_fixed = (torch.randn((n_samples, 1, model.out_dim), generator=gen, device=device)
               if n_samples > 1 else None)

    for a in range(0, len(idx_pad), batch_size):
        b = min(a + batch_size, len(idx_pad))
        cond = torch.from_numpy(xz[idx_pad[a:b, None] + lags]).float().to(device)
        ctx = model.encoder(model.cond_in(cond) + model.pos[:, :cond.shape[1]])[:, -1]
        bsz = b - a
        if n_samples <= 1:
            x = torch.zeros((bsz, model.out_dim), device=device)
            for i in range(steps):
                t0 = model.time(torch.full((bsz,), i / steps, device=device))
                t1 = model.time(torch.full((bsz,), (i + 1) / steps, device=device))
                v0 = model.out(torch.cat((model.x_in(x), t0, ctx), dim=1))
                v1 = model.out(torch.cat((model.x_in(x + dt * v0), t1, ctx), dim=1))
                x = x + 0.5 * dt * (v0 + v1)
            means.append((x.cpu().numpy() * ys + ym).astype(np.float32))
        else:
            x = z_fixed.expand(n_samples, bsz, model.out_dim).reshape(n_samples * bsz, model.out_dim).clone()
            c_rep = ctx.unsqueeze(0).expand(n_samples, bsz, -1).reshape(n_samples * bsz, -1)
            for i in range(steps):
                t0 = model.time(torch.full((n_samples * bsz,), i / steps, device=device))
                t1 = model.time(torch.full((n_samples * bsz,), (i + 1) / steps, device=device))
                v0 = model.out(torch.cat((model.x_in(x), t0, c_rep), dim=1))
                v1 = model.out(torch.cat((model.x_in(x + dt * v0), t1, c_rep), dim=1))
                x = x + 0.5 * dt * (v0 + v1)
            draws = x.reshape(n_samples, bsz, model.out_dim).cpu().numpy() * ys + ym
            means.append(draws.mean(axis=0).astype(np.float32))
            stds.append(draws.std(axis=0).astype(np.float32))
    return out_idx, np.concatenate(means, axis=0), (np.concatenate(stds, axis=0) if stds else None)


def osim_to_zenno6(g):
    """Rotation propre Rx(+90 deg) : OpenSim (+X avant, +Y haut, +Z droite) -> zenno (+X avant, +Y gauche, +Z haut)."""
    return np.c_[g[:, 0], -g[:, 2], g[:, 1], g[:, 3], -g[:, 5], g[:, 4]]


def isb_gravity_to_zenno(g):
    """Verticale bassin ISB (+X avant, +Y haut, +Z droite) -> Z-up (+X avant, +Y gauche, +Z haut)."""
    return np.c_[g[:, 0], -g[:, 2], g[:, 1]]


def extract_talus_offsets_from_b3d(b3d_path):
    """Lit le XML OpenSim embarque dans un .b3d (sans nimblephysics) -> p_talus - p_calcn dans calcn."""
    with Path(b3d_path).open("rb") as f:
        head = f.read(5 * 1024 * 1024)
    s = head.find(b"<?xml")
    e = head.find(b"</OpenSimDocument>")
    if s < 0 or e < 0:
        return None
    root = ET.fromstring(head[s:e + len(b"</OpenSimDocument>")].decode("utf-8"))
    out = {}
    for j in root.iter("PinJoint"):
        jn = j.attrib.get("name", "")
        if jn not in ("subtalar_r", "subtalar_l"):
            continue
        for pof in j.findall(".//PhysicalOffsetFrame"):
            if "talus" in pof.attrib.get("name", ""):
                tr = [float(v) for v in pof.findtext("translation").split()]
                side = "right" if jn.endswith("_r") else "left"
                out[side] = -np.array(tr, dtype=np.float64)
    return out if len(out) == 2 else None


def find_b3d_for_subject(subject, b3d_root):
    if b3d_root is None or not Path(b3d_root).exists():
        return None
    parts = str(subject).split("/")
    if len(parts) == 2:
        src, sub = parts
        matches = sorted(Path(b3d_root).rglob(f"{src}_Formatted_With_Arm/{sub}/{sub}.b3d"))
        if matches:
            return matches[0]
        matches = sorted(Path(b3d_root).rglob(f"{src}_Formatted_With_Arm/{sub}_split*/{sub}_split*.b3d"))
        if matches:
            return matches[0]
    return None


def get_ankle_offsets(z, subject, b3d_root, mass_kg):
    if "ankle_left_in_foot" in z.files and "ankle_right_in_foot" in z.files:
        return {"left": np.asarray(z["ankle_left_in_foot"], np.float64),
                "right": np.asarray(z["ankle_right_in_foot"], np.float64)}, "npz"
    b3d = find_b3d_for_subject(subject, b3d_root)
    if b3d is not None:
        offs = extract_talus_offsets_from_b3d(b3d)
        if offs is not None:
            return offs, f"b3d:{b3d.name}"
    scale = (float(mass_kg) / 75.0) ** (1.0 / 3.0)
    return {"left": np.array([0.04877, 0.04195, +0.00792]) * scale,
            "right": np.array([0.04877, 0.04195, -0.00792]) * scale}, "rajagopal_scaled"


def safe_cc(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if np.std(a) <= 1e-8 or np.std(b) <= 1e-8:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def eval_addb_trial(z, model, stats, names, window, b3d_root, shift_ankle, bw_mode, anti_alias, n_samples, steps,
                    use_usable=True):
    cols = json.loads(str(z["q_columns_json"]))
    mass_kg = float(z["mass_kg"])
    dt = float(z["dt"])
    subject = str(z["subject"])
    g_l = np.asarray(z["grfm_left_foot"], dtype=np.float64).copy()
    g_r = np.asarray(z["grfm_right_foot"], dtype=np.float64).copy()
    mask = (np.asarray(z["usable"], dtype=bool)
            if (use_usable and "usable" in z.files) else np.ones(len(g_l), dtype=bool))
    segs = runs(mask)
    if not segs:
        return None, None
    off_src = "none"
    if shift_ankle:
        offs, off_src = get_ankle_offsets(z, subject, b3d_root, mass_kg)
        g_l[mask, 3:] -= np.cross(offs["left"], g_l[mask, :3])
        g_r[mask, 3:] -= np.cross(offs["right"], g_r[mask, :3])
    if bw_mode == "mass_g":
        bw = mass_kg * 9.81
    elif bw_mode == "mean_fz":
        bw = float((z["force_left_world"][mask, 1] + z["force_right_world"][mask, 1]).mean())
    else:
        raise ValueError(f"bw_mode inconnu : {bw_mode!r}")
    if not np.isfinite(bw) or bw <= 1e-6:
        return None, None

    q_all = np.asarray(z["q"], dtype=np.float64)
    qrs, preds, pstds, x60s = [], [], [], []
    for a, b in segs:
        x100_seg = np.c_[osim_to_zenno6(g_l[a:b]), osim_to_zenno6(g_r[a:b])] / bw
        if not (np.isfinite(x100_seg).all() and np.isfinite(q_all[a:b]).all()):
            continue
        x60_seg = resample_to_60hz(x100_seg, dt, anti_alias=anti_alias)
        if len(x60_seg) < window:
            continue
        q60_seg = resample_to_60hz(q_all[a:b], dt, anti_alias=False)
        idx_seg, pred_seg, pstd_seg = predict_zenno(model, x60_seg, stats, window, steps=steps, n_samples=n_samples)
        if len(idx_seg) == 0:
            continue
        qrs.append(q60_seg[idx_seg])
        preds.append(pred_seg)
        if pstd_seg is not None:
            pstds.append(pstd_seg)
        x60s.append(x60_seg)
    if not preds:
        return None, None
    qr = np.concatenate(qrs, axis=0)
    pred = np.concatenate(preds, axis=0)
    pstd = np.concatenate(pstds, axis=0) if pstds else None
    x60 = np.concatenate(x60s, axis=0)

    dof_rows = []
    by_reg = {}
    for rn, c_tuple, sgn, reg in ADDB_COSMIK_MAP:
        if rn not in cols or not all(c in names for c in c_tuple):
            continue
        r = qr[:, cols.index(rn)]
        p = sgn * sum(pred[:, names.index(c)] for c in c_tuple)
        raw = float(np.degrees(np.sqrt(np.mean((p - r) ** 2))))
        cen = float(np.degrees(np.sqrt(np.mean(((p - p.mean()) - (r - r.mean())) ** 2))))
        cc = safe_cc(r, p)
        dof_rows.append(dict(rajagopal_dof=rn, cosmik_dofs="+".join(c_tuple), sign=sgn, region=reg,
                             rmse_raw=raw, rmse_cen=cen, cc=cc,
                             ref_mean_deg=float(np.degrees(r.mean())), pred_mean_deg=float(np.degrees(p.mean()))))
        by_reg.setdefault(reg, []).append((raw, cen, cc))

    # Pelvis tilt (ISB brut vs converti Z-up) et angle absolu de cuisse dans le plan sagittal
    g_osim = gravity_in_pelvis(qr[:, cols.index("pelvis_tilt")],
                               qr[:, cols.index("pelvis_list")],
                               qr[:, cols.index("pelvis_rotation")])
    g_zen = isb_gravity_to_zenno(g_osim)
    gp = pred[:, -3:] / np.maximum(np.linalg.norm(pred[:, -3:], axis=1, keepdims=True), 1e-8)
    tilt_raw_isb = float(np.degrees(np.arccos(np.clip((gp * g_osim).sum(1), -1.0, 1.0))).mean())
    tilt_zen = float(np.degrees(np.arccos(np.clip((gp * g_zen).sum(1), -1.0, 1.0))).mean())
    ant_ref = np.arcsin(np.clip(-g_zen[:, 0], -1.0, 1.0))
    ant_pred = np.arcsin(np.clip(-gp[:, 0], -1.0, 1.0))
    tilt_cen = float(np.degrees(np.std(ant_pred - ant_ref)))

    thigh_metrics = {}
    for side, an, cn in (("r", "hip_flexion_r", "right_hip_Z"), ("l", "hip_flexion_l", "left_hip_Z")):
        th_r = qr[:, cols.index(an)] - ant_ref
        th_p = pred[:, names.index(cn)] - ant_pred
        thigh_metrics[f"world_thigh_{side}_raw"] = float(np.degrees(np.sqrt(np.mean((th_p - th_r) ** 2))))
        thigh_metrics[f"world_thigh_{side}_cc"] = safe_cc(th_r, th_p)

    zmean = (x60.mean(0) - stats[0]) / stats[1]
    summ = dict(
        frames=len(pred), usable_frac=float(mask.mean()), bw_mode=bw_mode,
        off_src=off_src, bw_ratio=float(bw / (mass_kg * 9.81)),
        pelvis_tilt_raw_isb=tilt_raw_isb, pelvis_tilt_zenno=tilt_zen, pelvis_pitch_cen=tilt_cen,
        z_mx_abs_mean=float(0.5 * (abs(zmean[3]) + abs(zmean[9]))),
        z_my_mean=float(0.5 * (zmean[4] + zmean[10])),
        post_std_knee_deg=(float(np.degrees(pstd[:, names.index("right_knee_Z")].mean())) if pstd is not None else float("nan")),
        **thigh_metrics,
    )
    all_vals = []
    for reg, vals in by_reg.items():
        summ[f"{reg}_raw"] = float(np.mean([v[0] for v in vals]))
        summ[f"{reg}_cen"] = float(np.mean([v[1] for v in vals]))
        summ[f"{reg}_cc_med"] = float(np.nanmedian([v[2] for v in vals]))
        all_vals.extend(vals)
    summ["all_active_raw"] = float(np.mean([v[0] for v in all_vals]))
    summ["all_active_cen"] = float(np.mean([v[1] for v in all_vals]))
    summ["all_active_cc_med"] = float(np.nanmedian([v[2] for v in all_vals]))
    by_name = {r["rajagopal_dof"]: r for r in dof_rows}
    for k in ("hip_flexion_r", "hip_flexion_l", "hip_adduction_r", "hip_adduction_l",
              "knee_angle_r", "knee_angle_l", "ankle_angle_r", "ankle_angle_l"):
        summ[f"{k}_raw"] = by_name[k]["rmse_raw"]
        summ[f"{k}_cen"] = by_name[k]["rmse_cen"]
        summ[f"{k}_cc"] = by_name[k]["cc"]
    return summ, dof_rows


def eval_uhlrich_figs(figs_dir, model, stats, names, window, b3d_root, steps, bw_mode="mass_g"):
    figs_dir = Path(figs_dir)
    if not figs_dir.is_dir():
        return []
    offs = None
    b3d = find_b3d_for_subject("Uhlrich2023/subject4", b3d_root)
    if b3d is not None:
        offs = extract_talus_offsets_from_b3d(b3d)
    if offs is None:
        offs = {"left": np.array([0.04877, 0.04195, +0.00792]), "right": np.array([0.04877, 0.04195, -0.00792])}
    rows = []
    for task in ("squat", "standing", "walking", "jump"):
        fpath = figs_dir / f"{task}.npz"
        if not fpath.is_file():
            continue
        z = np.load(fpath, allow_pickle=True)
        snames = [str(x) for x in z["names"]]
        g_l = z["grfm"][:, :6].astype(np.float64).copy()
        g_r = z["grfm"][:, 6:].astype(np.float64).copy()
        g_l[:, 3:] -= np.cross(offs["left"], g_l[:, :3])
        g_r[:, 3:] -= np.cross(offs["right"], g_r[:, :3])
        # figures_test_*/*.npz contient deja grfm normalise par mass_kg * 9.81 (utils/addb_data.py)
        scale = float((g_l[:, 1] + g_r[:, 1]).mean()) if bw_mode == "mean_fz" else 1.0
        scale = max(scale, 1e-6)
        x60 = resample_to_60hz(np.c_[osim_to_zenno6(g_l), osim_to_zenno6(g_r)] / scale, 0.01, True)
        q60 = resample_to_60hz(z["q_ref"], 0.01, False)
        if len(x60) < window:
            continue
        idx, pz0, _ = predict_zenno(model, x60, stats, window, steps=steps, n_samples=1)
        idx_n, pn, pstd = predict_zenno(model, x60, stats, window, steps=steps, n_samples=20)
        qr = q60[idx]
        ki_r, hi_r = names.index("right_knee_Z"), names.index("right_hip_Z")
        kr_ref = qr[:, snames.index("knee_angle_r")]
        hr_ref = qr[:, snames.index("hip_flexion_r")]
        rows.append(dict(
            window=window, task=task, bw_mode=bw_mode, frames=len(idx),
            fz_tot_std=float((g_l[:, 1] + g_r[:, 1]).std() / scale),
            knee_r_z0=float(np.degrees(np.sqrt(np.mean((pz0[:, ki_r] - kr_ref) ** 2)))),
            knee_r_n20=float(np.degrees(np.sqrt(np.mean((pn[:, ki_r] - kr_ref) ** 2)))),
            knee_r_cc_z0=safe_cc(kr_ref, pz0[:, ki_r]),
            knee_r_post_std=float(np.degrees(pstd[:, ki_r].mean())),
            hip_r_z0=float(np.degrees(np.sqrt(np.mean((pz0[:, hi_r] - hr_ref) ** 2)))),
            hip_r_cc_z0=safe_cc(hr_ref, pz0[:, hi_r]),
        ))
    return rows


def load_antisym_fxy(zr, vinc_dir):
    if "antisym_fxy_left_world" in zr.files and "antisym_fxy_right_world" in zr.files:
        return np.asarray(zr["antisym_fxy_left_world"], np.float64), np.asarray(zr["antisym_fxy_right_world"], np.float64)
    trial = str(zr["trial"])
    subject = str(zr["subject"])
    fcsv = Path(vinc_dir) / subject / f"{trial}_forces.csv"
    sfi = np.asarray(zr["source_frame_index"], dtype=int)
    df = pd.read_csv(fcsv)
    anti_r = np.array([
        0.5 * (df["FX1"].values[sfi].mean() - df["FX2"].values[sfi].mean()),
        0.5 * (df["FY1"].values[sfi].mean() - df["FY2"].values[sfi].mean()),
        0.0,
    ], dtype=np.float64)
    return -anti_r, anti_r


def cop_and_tz(go):
    fz = go[:, 2]
    ok = np.abs(fz) > 1e-6
    cop = np.zeros((len(go), 3), np.float64)
    cop[ok, 0] = -go[ok, 4] / fz[ok]
    cop[ok, 1] = go[ok, 3] / fz[ok]
    tz = np.where(ok, go[:, 5] - (cop[:, 0] * go[:, 1] - cop[:, 1] * go[:, 0]), 0.0)
    return cop, tz


def build_real_squat_input(zr, mode, vinc_dir, urdf_dir):
    if mode == "1_baseline_naive_world_pfoot":
        pl = zr["p_left_world"].mean(0)
        pr = zr["p_right_world"].mean(0)
        lr = pl - pr
        lr[2] = 0.0
        y_ax = lr / np.linalg.norm(lr)
        z_ax = np.array([0.0, 0.0, 1.0])
        R_wf = np.column_stack([np.cross(y_ax, z_ax), y_ax, z_ax])
        gl, gr = zr["grfm_left_world"], zr["grfm_right_world"]
        bw = float((gl[:, 2] + gr[:, 2]).mean())
        xl = np.c_[gl[:, :3] @ R_wf, gl[:, 3:] @ R_wf] / bw
        xr = np.c_[gr[:, :3] @ R_wf, gr[:, 3:] @ R_wf] / bw
        return np.c_[xl, xr], False

    if mode == "2_fixed_sensor_only":
        anti_l, anti_r = load_antisym_fxy(zr, vinc_dir)
        go_l, go_r = zr["grfm_left_origin_world"], zr["grfm_right_origin_world"]
        cop_l, tz_l = cop_and_tz(go_l)
        cop_r, tz_r = cop_and_tz(go_r)
        f_l, f_r = go_l[:, :3] + anti_l, go_r[:, :3] + anti_r
        bw = float((f_l[:, 2] + f_r[:, 2]).mean())
        p_l = zr["p_left_world"].mean(0) + np.array([0.0, 0.0, 0.063])
        p_r = zr["p_right_world"].mean(0) + np.array([0.0, 0.0, 0.063])
        lr = p_l - p_r
        lr[2] = 0.0
        y_ax = lr / np.linalg.norm(lr)
        z_ax = np.array([0.0, 0.0, 1.0])
        x_base = np.cross(y_ax, z_ax)
        th = np.radians(11.5)
        rz_l = np.array([[np.cos(th), -np.sin(th), 0.0], [np.sin(th), np.cos(th), 0.0], [0.0, 0.0, 1.0]])
        rz_r = np.array([[np.cos(-th), -np.sin(-th), 0.0], [np.sin(-th), np.cos(-th), 0.0], [0.0, 0.0, 1.0]])
        x_l, x_r = rz_l @ x_base, rz_r @ x_base
        r_l = np.column_stack([x_l, np.cross(z_ax, x_l), z_ax])
        r_r = np.column_stack([x_r, np.cross(z_ax, x_r), z_ax])
        m_l = np.cross(cop_l - p_l, f_l) + np.c_[np.zeros(len(f_l)), np.zeros(len(f_l)), tz_l]
        m_r = np.cross(cop_r - p_r, f_r) + np.c_[np.zeros(len(f_r)), np.zeros(len(f_r)), tz_r]
        return np.c_[f_l @ r_l, m_l @ r_l, f_r @ r_r, m_r @ r_r] / bw, True

    # 3_fixed_anatomical_fk / 4_fixed_anatomical_fk_n20
    if "grfm_left_foot_zenno" in zr.files and "grfm_right_foot_zenno" in zr.files:
        gl, gr = zr["grfm_left_foot_zenno"], zr["grfm_right_foot_zenno"]
        bw = float((gl[:, 2] + gr[:, 2]).mean())
        return np.c_[gl, gr] / bw, True

    import pinocchio as pin

    subject = str(zr["subject"])
    anti_l, anti_r = load_antisym_fxy(zr, vinc_dir)
    go_l, go_r = zr["grfm_left_origin_world"], zr["grfm_right_origin_world"]
    cop_l, tz_l = cop_and_tz(go_l)
    cop_r, tz_r = cop_and_tz(go_r)
    f_l, f_r = go_l[:, :3] + anti_l, go_r[:, :3] + anti_r
    bw = float((f_l[:, 2] + f_r[:, 2]).mean())
    pm = pin.buildModelFromUrdf(str(Path(urdf_dir) / f"{subject}_scaled.urdf"), pin.JointModelFreeFlyer())
    pd_h = pm.createData()
    q = np.asarray(zr["q"], np.float64).copy()
    q[:, 3:7] /= np.maximum(np.linalg.norm(q[:, 3:7], axis=1, keepdims=True), 1e-8)
    lf_id, rf_id = pm.getFrameId("left_foot"), pm.getFrameId("right_foot")
    xl, xr = np.zeros((len(q), 6)), np.zeros((len(q), 6))
    z_u = np.array([0.0, 0.0, 1.0])
    for t in range(len(q)):
        pin.framesForwardKinematics(pm, pd_h, q[t])
        p_l, p_r = pd_h.oMf[lf_id].translation, pd_h.oMf[rf_id].translation
        v_l, v_r = pd_h.oMf[lf_id].rotation[:, 0], pd_h.oMf[rf_id].rotation[:, 0]
        x_l = np.array([v_l[0], v_l[1], 0.0]); x_l /= np.linalg.norm(x_l)
        x_r = np.array([v_r[0], v_r[1], 0.0]); x_r /= np.linalg.norm(x_r)
        r_l = np.column_stack([x_l, np.cross(z_u, x_l), z_u])
        r_r = np.column_stack([x_r, np.cross(z_u, x_r), z_u])
        xl[t] = np.r_[r_l.T @ f_l[t], r_l.T @ (np.cross(cop_l[t] - p_l, f_l[t]) + [0.0, 0.0, tz_l[t]])] / bw
        xr[t] = np.r_[r_r.T @ f_r[t], r_r.T @ (np.cross(cop_r[t] - p_r, f_r[t]) + [0.0, 0.0, tz_r[t]])] / bw
    return np.c_[xl, xr], True


def eval_real_squats(real_root, vinc_dir, urdf_dir, model, stats, names, window, mode, n_samples, steps):
    subj_rows = []
    dof_accum = {rn: [] for rn, _ in REAL_ALL29_MAP}
    for s in SUBJECTS:
        path, = sorted(Path(real_root).glob(f"{s}_*_reference.npz"))
        zr = np.load(path, allow_pickle=False)
        rcols = json.loads(str(zr["q_columns_json"]))
        x100, aa = build_real_squat_input(zr, mode, vinc_dir, urdf_dir)
        dt = float(zr["dt"])
        x60 = resample_to_60hz(x100, dt, anti_alias=aa)
        q60 = resample_to_60hz(zr["q"], dt, anti_alias=False)

        # Unpadded [W-1:] (protocole docs/research/zenno-v1.md) et padded [120:] (t >= 2.0 s, 1s calib)
        idx_u, pred_u, _ = predict_zenno(model, x60, stats, window, steps=steps, n_samples=n_samples, pad_start=False)
        _, pred_p, _ = predict_zenno(model, x60, stats, window, steps=steps, n_samples=n_samples, pad_start=True)

        ri_leg = [rcols.index(rn) for rn, _ in REAL_LEG_MAP]
        yr_u = q60[idx_u][:, ri_leg]
        yp_u = np.column_stack([sum(pred_u[:, names.index(c)] for c in cs) for _, cs in REAL_LEG_MAP])
        rmse_u = np.degrees(np.sqrt(np.mean((yp_u - yr_u) ** 2, axis=0)))
        cc_u = [safe_cc(yr_u[:, j], yp_u[:, j]) for j in range(12)]

        yr_all = q60[:, ri_leg]
        yp_all = np.column_stack([sum(pred_p[:, names.index(c)] for c in cs) for _, cs in REAL_LEG_MAP])
        off = (yr_all[:60] - yp_all[:60]).mean(axis=0)
        yr_2s, yp_2s = yr_all[120:], yp_all[120:]
        err_2s = np.degrees(yp_2s - yr_2s)
        rmse_2s = np.sqrt((err_2s ** 2).mean(axis=0))
        cal_2s = np.degrees(np.sqrt(((yp_2s + off - yr_2s) ** 2).mean(axis=0)))
        cen_2s = err_2s.std(axis=0)
        bias_sh = float((err_2s.mean(0) ** 2).sum() / np.maximum((err_2s ** 2).mean(0).sum(), 1e-12) * 100.0)
        cc_2s = [safe_cc(yr_2s[:, j], yp_2s[:, j]) for j in range(12)]

        # Gravite bassin : ISB brut vs converti Z-up
        qu = q60[idx_u]
        qn = qu[:, 3:7] / np.maximum(np.linalg.norm(qu[:, 3:7], axis=1, keepdims=True), 1e-8)
        qx, qy, qz, qw = qn.T
        g_isb = np.c_[2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy)]
        g_zen = isb_gravity_to_zenno(g_isb)
        gp = pred_u[:, -3:] / np.maximum(np.linalg.norm(pred_u[:, -3:], axis=1, keepdims=True), 1e-8)
        tilt_isb = float(np.degrees(np.arccos(np.clip((gp * g_isb).sum(1), -1.0, 1.0))).mean())
        tilt_zen = float(np.degrees(np.arccos(np.clip((gp * g_zen).sum(1), -1.0, 1.0))).mean())

        zm = (x60.mean(0) - stats[0]) / stats[1]
        subj_rows.append(dict(
            window=window, mode=mode, subject=s,
            legs12_unpad=float(rmse_u.mean()), rknee_unpad=float(rmse_u[9]),
            rknee_cc_unpad=cc_u[9], leg_cc_med_unpad=float(np.nanmedian(cc_u)),
            legs12_raw_2s=float(rmse_2s.mean()), legs12_cal1s_2s=float(cal_2s.mean()),
            legs12_cen_2s=float(cen_2s.mean()), bias_mse_pct=bias_sh,
            rknee_raw_2s=float(rmse_2s[9]), rknee_cen_2s=float(cen_2s[9]),
            rknee_cc_2s=cc_2s[9], leg_cc_med_2s=float(np.nanmedian(cc_2s)),
            pelvis_tilt_raw_isb=tilt_isb, pelvis_tilt_zenno=tilt_zen,
            z_mx_abs_mean=float(0.5 * (abs(zm[3]) + abs(zm[9]))),
            z_my_mean=float(0.5 * (zm[4] + zm[10])),
            fz_tot_std=float((x60[:, 2] + x60[:, 8]).std()),
        ))

        for rn, cs in REAL_ALL29_MAP:
            r = qu[:, rcols.index(rn)]
            p = sum(pred_u[:, names.index(c)] for c in cs)
            dof_accum[rn].append((
                float(np.degrees(np.sqrt(np.mean((p - r) ** 2)))),
                float(np.degrees(np.std(p - r))),
                safe_cc(r, p),
                "+".join(cs),
            ))

    dof_rows = []
    for rn, vals in dof_accum.items():
        dof_rows.append(dict(
            window=window, mode=mode, real_dof=rn, cosmik_dofs=vals[0][3],
            rmse_raw_mean=float(np.mean([v[0] for v in vals])),
            rmse_cen_mean=float(np.mean([v[1] for v in vals])),
            cc_mean=float(np.nanmean([v[2] for v in vals])),
        ))

    keys = [k for k in subj_rows[0] if k not in ("window", "mode", "subject")]
    agg = dict(window=window, mode=mode, n_subjects=len(subj_rows),
               **{k: float(np.nanmean([r[k] for r in subj_rows])) for k in keys})
    return agg, subj_rows, dof_rows


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open("w", newline="") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def fmt_md_table(rows, cols):
    lines = ["| " + " | ".join(label for _, label, _ in cols) + " |",
             "|" + "|".join("---:" if fmt else "---" for _, _, fmt in cols) + "|"]
    for r in rows:
        vals = []
        for k, _, fmt in cols:
            v = r.get(k, "")
            if isinstance(v, (float, np.floating)) and fmt:
                vals.append(f"{v:{fmt}}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True, help="dossier run train_fm_zenno.py (ex. results/fm_zenno/baseline)")
    p.add_argument("--windows", type=int, nargs="+", default=[30, 60])
    p.add_argument("--output-dir", type=Path, default=None, help="defaut : <run>/real_eval")
    p.add_argument("--addb-t063", type=Path, default=DEFAULT_T063)
    p.add_argument("--addb-root", type=Path, default=ADDB_NPZ,
                   help="dossier AddBiomechanics_npz complet (evalue tout le test si variant_splits.csv existe)")
    p.add_argument("--addb-split-col", choices=["split_official", "split"], default="split_official",
                   help="colonne de variant_splits.csv pour le test AddB (defaut split_official : 0 fuite avec zenno_v1)")
    p.add_argument("--addb-bw-mode", choices=["mass_g", "mean_fz"], default="mass_g",
                   help="normalisation BW pour addb_full_test et Uhlrich (defaut mass_g = mass_kg * 9.81)")
    p.add_argument("--uhlrich-figs", type=Path, default=DEFAULT_UHLRICH_FIGS)
    p.add_argument("--b3d-root", type=Path, default=DEFAULT_B3D_ROOT)
    p.add_argument("--real-root", type=Path, default=REAL_REFS)
    p.add_argument("--vinc-dir", type=Path, default=SUBJECTS_META)
    p.add_argument("--urdf-dir", type=Path, default=URDF_DIR)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    out = args.output_dir or (args.run / "real_eval")
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    print(f"device={device}, run={args.run}, out={out}", flush=True)

    t063_ablation, t063_dofs, uhlrich_rows = [], [], []
    squat_ablation, squat_subj, squat_dofs = [], [], []
    addb_full_rows = []

    t063_stages = [
        ("1_baseline_calcn_massg_noaa", False, "mass_g", False, 1),
        ("2_ankle_shift_massg_noaa", True, "mass_g", False, 1),
        ("3_ankle_shift_massg_aa24hz", True, "mass_g", True, 1),
        ("4_ankle_shift_meanfz_aa24hz", True, "mean_fz", True, 1),
        ("5_ankle_shift_massg_aa24hz_n20", True, "mass_g", True, 20),
    ]
    squat_stages = [
        ("1_baseline_naive_world_pfoot", 1),
        ("2_fixed_sensor_only", 1),
        ("3_fixed_anatomical_fk", 1),
        ("4_fixed_anatomical_fk_n20", 20),
    ]

    for w in args.windows:
        model, stats, names, _ = load_zenno_checkpoint(args.run, w, device)
        print(f"\n=== Window W={w} ===", flush=True)

        if args.addb_t063.is_file():
            z = np.load(args.addb_t063, allow_pickle=False)
            for stage, sh, bw_m, aa, ns in t063_stages:
                summ, dro = eval_addb_trial(z, model, stats, names, w, args.b3d_root, sh, bw_m, aa, ns, args.steps)
                t063_ablation.append(dict(window=w, stage=stage, **summ))
                for r in dro:
                    t063_dofs.append(dict(window=w, stage=stage, **r))
                print(f"  [T063 W={w}] {stage:28s} legs={summ['legs_active_raw']:5.2f} (cen={summ['legs_active_cen']:4.2f}) "
                      f"knee_r={summ['knee_angle_r_raw']:5.2f} knee_l={summ['knee_angle_l_raw']:5.2f} "
                      f"thigh=({summ['world_thigh_r_raw']:.2f},{summ['world_thigh_l_raw']:.2f}) "
                      f"tilt={summ['pelvis_tilt_zenno']:.2f} (raw_isb={summ['pelvis_tilt_raw_isb']:.1f})", flush=True)

        uhr = eval_uhlrich_figs(args.uhlrich_figs, model, stats, names, w, args.b3d_root, args.steps,
                                bw_mode=args.addb_bw_mode)
        uhlrich_rows.extend(uhr)
        for r in uhr:
            print(f"  [Uhlrich W={w}] {r['task']:10s} n={r['frames']:4d} knee_r z0={r['knee_r_z0']:5.2f} "
                  f"n20={r['knee_r_n20']:5.2f} cc={r['knee_r_cc_z0']:+.2f} std={r['knee_r_post_std']:4.1f}", flush=True)

        if args.real_root.is_dir():
            for mode, ns in squat_stages:
                agg, srows, drows = eval_real_squats(
                    args.real_root, args.vinc_dir, args.urdf_dir, model, stats, names, w, mode, ns, args.steps,
                )
                squat_ablation.append(agg)
                squat_subj.extend(srows)
                squat_dofs.extend(drows)
                print(f"  [Squats W={w}] {mode:29s} legs_unpad={agg['legs12_unpad']:5.2f} "
                      f"cal1s={agg['legs12_cal1s_2s']:5.2f} cen={agg['legs12_cen_2s']:5.2f} "
                      f"rknee={agg['rknee_unpad']:5.2f} (cc={agg['rknee_cc_unpad']:+.2f}) "
                      f"cc_med={agg['leg_cc_med_unpad']:+.2f} |Mx_z|={agg['z_mx_abs_mean']:.2f}", flush=True)

        splits_csv = args.addb_root / "variant_splits.csv"
        if splits_csv.is_file():
            df_sp = pd.read_csv(splits_csv)
            split_col = args.addb_split_col if args.addb_split_col in df_sp.columns else "split"
            test_df = df_sp[(df_sp[split_col] == "test") & (df_sp["trial_ok"] == 1)]
            print(f"  [AddB full test W={w}] split_col={split_col}, {test_df['subject'].nunique()} sujets, "
                  f"{len(test_df)} essais ok, bw_mode={args.addb_bw_mode}", flush=True)
            by_task = {}
            for row in test_df.itertuples(index=False):
                npz_path = args.addb_root / row.file
                if not npz_path.is_file():
                    continue
                with np.load(npz_path, allow_pickle=False) as zt:
                    summ, _ = eval_addb_trial(zt, model, stats, names, w, args.b3d_root, True,
                                              args.addb_bw_mode, True, 1, args.steps, use_usable=True)
                if summ is None:
                    continue
                by_task.setdefault(row.task, []).append(summ)
            for task in sorted(by_task):
                vals = by_task[task]
                wt = np.array([v["frames"] for v in vals], dtype=np.float64)
                addb_full_rows.append(dict(
                    window=w, task=task, split_col=split_col, bw_mode=args.addb_bw_mode,
                    trials=len(vals), frames=int(wt.sum()),
                    legs_active_raw=float(np.average([v["legs_active_raw"] for v in vals], weights=wt)),
                    legs_active_cen=float(np.average([v["legs_active_cen"] for v in vals], weights=wt)),
                    legs_active_cc_med=float(np.average([v["legs_active_cc_med"] for v in vals], weights=wt)),
                    trunk_raw=float(np.average([v["trunk_raw"] for v in vals], weights=wt)),
                    arms_active_raw=float(np.average([v["arms_active_raw"] for v in vals], weights=wt)),
                    all_active_raw=float(np.average([v["all_active_raw"] for v in vals], weights=wt)),
                    world_thigh_r_raw=float(np.average([v["world_thigh_r_raw"] for v in vals], weights=wt)),
                    world_thigh_l_raw=float(np.average([v["world_thigh_l_raw"] for v in vals], weights=wt)),
                    pelvis_tilt_zenno=float(np.average([v["pelvis_tilt_zenno"] for v in vals], weights=wt)),
                ))

    write_csv(out / "addb_t063_ablation.csv", t063_ablation)
    write_csv(out / "addb_t063_per_dof.csv", t063_dofs)
    write_csv(out / "uhlrich_subject4_eval.csv", uhlrich_rows)
    write_csv(out / "real_squats_ablation.csv", squat_ablation)
    write_csv(out / "real_squats_per_subject.csv", squat_subj)
    write_csv(out / "real_squats_per_dof.csv", squat_dofs)
    if addb_full_rows:
        write_csv(out / "addb_full_test.csv", addb_full_rows)

    md = [f"# Zero-shot real-data evaluation: `{args.run}`\n"]
    if t063_ablation:
        md.append("## AddBiomechanics `Moore2015/subject10` `T063`\n")
        md.append(fmt_md_table(t063_ablation, [
            ("window", "W", ""), ("stage", "Stage", ""),
            ("legs_active_raw", "Legs10 raw", ".2f"), ("legs_active_cen", "Legs10 cen", ".2f"),
            ("hip_flexion_r_cen", "HipR cen", ".2f"), ("hip_flexion_l_cen", "HipL cen", ".2f"),
            ("knee_angle_r_raw", "KneeR raw", ".2f"), ("knee_angle_l_raw", "KneeL raw", ".2f"),
            ("world_thigh_r_raw", "ThighR", ".2f"), ("world_thigh_l_raw", "ThighL", ".2f"),
            ("pelvis_tilt_raw_isb", "Tilt ISB", ".1f"), ("pelvis_tilt_zenno", "Tilt Z-up", ".2f"),
        ]) + "\n")
    if uhlrich_rows:
        md.append("## AddBiomechanics `Uhlrich2023/subject4`\n")
        md.append(fmt_md_table(uhlrich_rows, [
            ("window", "W", ""), ("task", "Task", ""), ("frames", "Frames", ""),
            ("fz_tot_std", "Fz std", ".3f"),
            ("knee_r_z0", "KneeR z=0", ".2f"), ("knee_r_n20", "KneeR N=20", ".2f"),
            ("knee_r_cc_z0", "KneeR CC", "+.2f"), ("knee_r_post_std", "Post std", ".1f"),
        ]) + "\n")
    if squat_ablation:
        md.append("## 7 Real Squats (`DATA/GRF2Kine_real_refs_all`)\n")
        md.append(fmt_md_table(squat_ablation, [
            ("window", "W", ""), ("mode", "Mode", ""),
            ("legs12_unpad", "Legs12 [W-1:]", ".2f"), ("legs12_cal1s_2s", "Cal 1s", ".2f"),
            ("legs12_cen_2s", "Cen", ".2f"), ("bias_mse_pct", "Bias%", ".1f"),
            ("rknee_unpad", "KneeR", ".2f"), ("rknee_cc_unpad", "KneeR CC", "+.2f"),
            ("leg_cc_med_unpad", "CC med", "+.2f"), ("z_mx_abs_mean", "|Mx z|", ".2f"),
            ("pelvis_tilt_raw_isb", "Tilt ISB", ".1f"), ("pelvis_tilt_zenno", "Tilt Z-up", ".1f"),
        ]) + "\n")
    if addb_full_rows:
        scol = addb_full_rows[0].get("split_col", args.addb_split_col)
        md.append(f"## Full AddBiomechanics `test` split (`{scol} == 'test'`, `trial_ok == 1`)\n")
        md.append(fmt_md_table(addb_full_rows, [
            ("window", "W", ""), ("task", "Task", ""), ("trials", "Trials", ""), ("frames", "Frames", ""),
            ("legs_active_raw", "Legs10 raw", ".2f"), ("legs_active_cen", "Legs10 cen", ".2f"),
            ("legs_active_cc_med", "Legs CC", ".2f"), ("trunk_raw", "Trunk", ".2f"),
            ("arms_active_raw", "Arms10", ".2f"), ("pelvis_tilt_zenno", "Tilt Z-up", ".2f"),
        ]) + "\n")
    (out / "real_eval_report.md").write_text("\n".join(md))
    print(f"\nRapport ecrit dans {out / 'real_eval_report.md'}", flush=True)


if __name__ == "__main__":
    main()
