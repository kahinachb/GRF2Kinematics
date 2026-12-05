"""Flow Matching causal GRFM[t-W+1:t] -> q[t] sur le dataset GRF2Kinematics_bilateral.

Meme architecture que train_fm_causal_windows_christine_npz.py (Transformer sur
l'historique des GRFM, dernier token -> MLP de vitesse, Heun a 20 pas).

* Entrainement sur les variantes ``train`` de variant_splits.csv des sujets
  choisis (--subjects, parmi les 7 sujets du dataset).
* Mode leave-one-subject-out (--test-subject S): entrainement sur les 6 autres
  sujets, selection sur leurs variantes ``validation``. S n'intervient jamais
  dans l'entrainement ni dans la selection; il est evalue sur son essai reel
  complet (aucune fuite: ni sa cinematique ni ses forces n'ont ete vues) et sur
  ses variantes synthetiques ``test``. Les sujets d'entrainement sont evalues
  sur la 2e moitie de leur essai reel, pour comparaison.
* Selection du modele sur la loss FM des variantes ``validation``.
* Le reel n'intervient jamais dans la selection: il est seulement evalue
  (suivi tous les --eval-every epochs, puis evaluation finale).
* Evaluation finale par sujet: variantes ``test`` synthetiques, et essai reel
  complet / 2e moitie / dernier tiers. Le generateur synthetique a ete calibre
  sur les premieres repetitions de l'essai reel: le dernier tiers est le
  chiffre le plus propre.

* --loss mse (ablation, #19): meme reseau (encodeur Transformer + tete MLP), mais regression directe : l'entree
  bruitee x_t et le temps t de la tete sont fixes a 0, la tete sort directement les angles z-scores, perte MSE,
  selection sur la MSE de validation, prediction deterministe. Meme nombre de parametres que le FM.

* --predict-pelvis: le modele predit en plus 4 grandeurs de la pose du bassin, celles qui sont observables a
  partir des efforts au sol: sa hauteur au-dessus du sol et la verticale exprimee dans son repere (roulis et
  tangage par rapport a la gravite). La position horizontale et le lacet ne sont pas predits. Sorties dans
  results/fm_causal_bilateral/loso_pelvis_<sujet>.

* --frame-weights et --match-updates-source (#20, experience « pilot ») : perte de chaque fenetre ponderee selon sa
  frame cible (debout / squat, poids du split de process_data/make_pilot_split.py), et meme nombre de mises a jour
  de l'optimiseur que le controle entraine sur les seules variantes `original`.

Les essais reels viennent de prepare_real_references_all.py (--real-root).

Exemples:
  python train_fm_causal_bilateral.py --subjects Christine --output-dir results/fm_causal_bilateral/christine
  python train_fm_causal_bilateral.py --subjects Jovana --output-dir results/fm_causal_bilateral/jovana
  python train_fm_causal_bilateral.py --subjects Christine Jovana --output-dir results/fm_causal_bilateral/both
  python train_fm_causal_bilateral.py --test-subject Vincent --bw-normalize --windows 100
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from paths import BILATERAL, FM_BILATERAL, REAL_REFS
from train_fm_causal_windows_christine_npz import CausalFlowModel, EMA, heun, seed_all
from train_linear_christine_npz import JOINT_NAMES, NPZ_TO_CANONICAL, correlation_columns

ALL_SUBJECTS = ["Christine", "Jovana", "Jeremy", "Maria", "Serge", "Subject1", "Vincent"]
LEGS = slice(0, 12)  # ordre canonique: jambe D (6), jambe G (6), haut du corps (17)
N_ANGLES = 29
PELVIS_NAMES = ["pelvis_height", "gravity_in_pelvis_x", "gravity_in_pelvis_y", "gravity_in_pelvis_z"]


def pelvis_features(q):
    """Composantes de la pose du bassin observables a partir des GRFM (4 colonnes).

    * hauteur du bassin au-dessus du sol (m): q[:, 2], le sol est en z = 0;
    * direction de la verticale exprimee dans le repere du bassin, R^T e_z (vecteur unitaire): encode le roulis et
      le tangage du bassin par rapport a la gravite, sans le lacet ni la position horizontale, qui ne sont pas
      observables a partir des efforts au sol.
    q[:, 3:7] est le quaternion (x, y, z, w) de la base flottante (repere monde -> bassin).
    """
    x, y, z, w = (q[:, 3:7] / np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)).T
    g = np.c_[2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]  # 3e ligne de R = R^T e_z
    return np.c_[q[:, 2], g]


# ---------------------------------------------------------------- donnees
def to_xy(z, prefix, moment, bw_normalize, pelvis=False):
    suffix = "world" if moment == "foot" else "origin_world"
    x = np.c_[z[f"{prefix}left_{suffix}"], z[f"{prefix}right_{suffix}"]].astype(np.float32)
    if bw_normalize:  # poids du corps ~ Fz total moyen de l'enregistrement
        x = x / (x[:, 2] + x[:, 8]).mean()
    y = np.asarray(z["q"][:, 7:36], dtype=np.float32)[:, NPZ_TO_CANONICAL]
    if pelvis:
        y = np.c_[y, pelvis_features(np.asarray(z["q"], dtype=np.float64))].astype(np.float32)
    return x, y


STANDING_KNEE = np.pi / 12  # genou droit < 15 deg : frame « debout » (poids de perte, #20)


def frame_weights(z, row):
    """Poids de perte par frame (#20) : standing_weight si l'angle brut du genou droit (lu par nom dans
    q_columns_json) est sous 15 deg, squat_weight sinon. Poids 1 si le split n'a pas ces colonnes."""
    knee = np.asarray(z["q"])[:, json.loads(str(z["q_columns_json"])).index("Rknee_flex_ext")]
    standing, squat = float(row.get("standing_weight") or 1), float(row.get("squat_weight") or 1)
    return np.where(knee < STANDING_KNEE, standing, squat).astype(np.float32)


def load_split(root, subjects, moment, bw, splits=("train", "validation", "test"), pelvis=False, meta=False):
    """{(split, sujet): [(x, y), ...]} ; avec meta=True : [(x, y, poids par frame, source), ...], la source etant la
    colonne `source` du split (vide si absente)."""
    rows = list(csv.DictReader(open(root / "variant_splits.csv")))
    out = {}
    for split in splits:
        for s in subjects:
            sel = [r for r in rows if r["subject"] == s and r["split"] == split]
            if not sel:
                raise FileNotFoundError(f"Aucune variante {split} pour {s} dans {root}")
            print(f"chargement {s}/{split}: {len(sel)} fichiers...", flush=True)
            arrays = []
            for r in sel:
                with np.load(root / r["file"]) as z:
                    xy = to_xy(z, "grfm_", moment, bw, pelvis)
                    arrays.append((*xy, frame_weights(z, r), r.get("source", "")) if meta else xy)
            out[(split, s)] = arrays
    return out


def load_real(real_root, subject, moment, bw, pelvis=False):
    path, = sorted(real_root.glob(f"{subject}_*_reference.npz"))
    with np.load(path) as z:
        return to_xy(z, "grfm_", moment, bw, pelvis)


class Frames:
    """Enregistrements concatenes sur le device; fenetres construites par indexation.

    Un enregistrement est (x, y) ou (x, y, poids par frame, ...) : les poids (1 par defaut) ne servent que si
    iterate(..., weights=True)."""

    def __init__(self, recordings, window, stats, device, first=0, last_fraction=None):
        xm, xs, ym, ys = stats
        xs_, ys_, ws_, idx, offset = [], [], [], [], 0
        for rec in recordings:
            x, y = rec[:2]
            n = len(x)
            start = max(window - 1, first)
            if last_fraction is not None:
                start = max(start, int(n * (1 - last_fraction)))
            idx.append(np.arange(start, n) + offset)
            xs_.append((x - xm) / xs); ys_.append((y - ym) / ys); offset += n
            ws_.append(rec[2] if len(rec) > 2 else np.ones(n, np.float32))
        self.x = torch.from_numpy(np.concatenate(xs_)).float().to(device)
        self.y = torch.from_numpy(np.concatenate(ys_)).float().to(device)
        self.w = torch.from_numpy(np.concatenate(ws_)).float().to(device)
        self.idx = torch.from_numpy(np.concatenate(idx)).long().to(device)
        self.lags = torch.arange(-window + 1, 1, device=device)

    def batch(self, t, weights=False):
        out = self.x[t[:, None] + self.lags], self.y[t]
        return (*out, self.w[t]) if weights else out

    def iterate(self, batch_size, stride=1, shuffle=False, offset=0, weights=False):
        idx = self.idx[offset::stride]
        if shuffle:
            idx = idx[torch.randperm(len(idx), device=idx.device)]
        for i in range(0, len(idx), batch_size):
            yield self.batch(idx[i:i + batch_size], weights)


# ---------------------------------------------------------------- metriques
def regress(model, cond):
    """Prediction directe (--loss mse) : la tete du FM avec x_t = 0 et t = 0."""
    z = torch.zeros((len(cond), model.out_dim), device=cond.device)
    return model(z, torch.zeros(len(cond), device=cond.device), cond)


def fm_loss(model, cond, target, gen=None, loss="fm", weight=None):
    """Perte FM (ou MSE directe). weight : poids par fenetre (#20), qui multiplie la MSE de la fenetre avant la
    moyenne du batch ; None = moyenne simple (identique au calcul d'origine)."""
    if loss == "mse":
        pred, goal = regress(model, cond), target
    else:
        x0 = torch.randn(target.shape, generator=gen, device=target.device)
        t = torch.rand(len(target), generator=gen, device=target.device)
        xt = t[:, None] * target + (1 - t[:, None]) * x0
        pred, goal = model(xt, t, cond), target - x0
    if weight is None:
        return nn.functional.mse_loss(pred, goal)
    return (weight * ((pred - goal) ** 2).mean(1)).mean()


@torch.no_grad()
def predict(model, frames, steps, batch_size, stride, seed, loss="fm"):
    torch.manual_seed(seed)
    model.eval(); refs, preds = [], []
    for cond, target in frames.iterate(batch_size, stride):
        pred = regress(model, cond) if loss == "mse" else heun(model, cond, steps)
        preds.append(pred.cpu().numpy()); refs.append(target.cpu().numpy())
    return np.concatenate(refs), np.concatenate(preds)


def metrics(ref, pred, ym, ys):
    """Metriques des 29 angles (deg) et, si la cible contient le bassin, de sa hauteur (cm) et de son inclinaison
    (angle entre la verticale predite et la verticale de reference dans le repere du bassin, deg)."""
    ref, pred = ref * ys + ym, pred * ys + ym
    a_ref, a_pred = ref[:, :N_ANGLES], pred[:, :N_ANGLES]
    rmse = np.degrees(np.sqrt(((a_pred - a_ref) ** 2).mean(0)))
    cc = correlation_columns(a_ref, a_pred)
    summ = dict(rmse_all=float(rmse.mean()), rmse_legs=float(rmse[LEGS].mean()),
                cc_median=float(np.nanmedian(cc)), cc_legs_median=float(np.nanmedian(cc[LEGS])),
                rmse_rknee=float(rmse[JOINT_NAMES.index("Rknee_flex_ext")]))
    if ref.shape[1] > N_ANGLES:
        h_ref, h_pred = ref[:, N_ANGLES], pred[:, N_ANGLES]
        g_ref, g_pred = ref[:, N_ANGLES + 1:], pred[:, N_ANGLES + 1:]
        g_pred = g_pred / np.linalg.norm(g_pred, axis=1, keepdims=True)
        tilt = np.degrees(np.arccos(np.clip((g_ref * g_pred).sum(1) / np.linalg.norm(g_ref, axis=1), -1, 1)))
        summ.update(pelvis_height_rmse_cm=float(np.sqrt(((h_pred - h_ref) ** 2).mean()) * 100),
                    pelvis_height_cc=float(np.corrcoef(h_ref, h_pred)[0, 1]),
                    pelvis_tilt_err_deg=float(tilt.mean()))
    return rmse, cc, summ


# ---------------------------------------------------------------- entrainement
def train_window(args, window, data, reals, stats, device):
    out = args.output_dir / f"window_{window}"; out.mkdir(parents=True, exist_ok=True)
    ym, ys = stats[2], stats[3]
    train = Frames([r for s in args.subjects for r in data[("train", s)]], window, stats, device)
    val = Frames([r for s in args.subjects for r in data[("validation", s)]], window, stats, device)
    evals = {}
    full = args.subjects if args.test_subject is None else [args.test_subject]
    for s in full:  # sujets test (LOSO) ou sujets entraines (mode standard): toutes les evaluations
        evals[(s, "synth_test")] = Frames(data[("test", s)], window, stats, device, args.first_eval_frame)
        evals[(s, "real_full")] = Frames([reals[s]], window, stats, device, args.first_eval_frame)
        evals[(s, "real_2nd_half")] = Frames([reals[s]], window, stats, device, last_fraction=.5)
        evals[(s, "real_last_third")] = Frames([reals[s]], window, stats, device, last_fraction=1 / 3)
    if args.test_subject is not None:  # LOSO: sujets d'entrainement, pour comparaison
        for s in args.subjects:
            evals[(s, "real_2nd_half")] = Frames([reals[s]], window, stats, device, last_fraction=.5)

    model = CausalFlowModel(window, args.dim, args.heads, args.layers,
                            out_dim=N_ANGLES + (len(PELVIS_NAMES) if args.predict_pelvis else 0)).to(device)
    ema = EMA(model, args.ema)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = len(train.idx) // args.frame_stride // args.batch_size + 1
    n_steps, n_epochs = args.epochs * steps_per_epoch, args.epochs
    if args.match_updates_source:  # #20 : autant de mises a jour que le controle entraine sur cette seule source
        ctrl = [r for s in args.subjects for r in data[("train", s)] if r[3] == args.match_updates_source]
        if not ctrl:
            raise ValueError(f"aucune variante train de source {args.match_updates_source!r} dans {args.data_root}")
        ctrl_frames = sum(max(len(r[0]) - (window - 1), 0) for r in ctrl)
        n_steps = args.epochs * (ctrl_frames // args.frame_stride // args.batch_size + 1)
        n_epochs = -(-n_steps // steps_per_epoch)
        print(f"[W={window}] mises a jour alignees sur le controle ({args.match_updates_source}, {len(ctrl)} "
              f"variantes, {ctrl_frames} frames) : {n_steps} mises a jour, {n_epochs} epochs", flush=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, total_steps=n_steps, pct_start=.05)
    print(f"[W={window}] train={len(train.idx)} frames, val={len(val.idx)}, "
          f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params"
          + (", perte ponderee debout / squat" if args.frame_weights else ""), flush=True)

    best, history, n_updates = float("inf"), [], 0
    for epoch in range(n_epochs):
        tic = time.time(); model.train(); total, nb = 0., 0
        offset = int(torch.randint(args.frame_stride, (1,)))
        for batch in train.iterate(args.batch_size, args.frame_stride, True, offset, weights=args.frame_weights):
            cond, target = batch[:2]
            if len(target) < 2:
                continue
            if n_updates == n_steps:  # derniere epoch tronquee (--match-updates-source)
                break
            loss = fm_loss(model, cond, target, loss=args.loss, weight=batch[2] if args.frame_weights else None)
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step(); sched.step()
            ema.update(model); total += loss.item(); nb += 1; n_updates += 1

        raw = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(ema.shadow); model.eval()
        gen = torch.Generator(device=device).manual_seed(args.seed)
        with torch.no_grad():
            vl = [fm_loss(model, c, t, gen, args.loss).item() for c, t in val.iterate(args.batch_size, args.val_stride)]
        vloss, tloss = float(np.mean(vl)), total / max(nb, 1)
        row = dict(epoch=epoch, train_loss=tloss, val_loss=vloss)
        if vloss < best:
            best = vloss
            torch.save({"model": model.state_dict(), "window": window, "epoch": epoch, "args": vars(args),
                        "stats": {k: v.tolist() for k, v in zip(("xm", "xs", "ym", "ys"), stats)}},
                       out / "best.pth")
        if args.eval_every and (epoch % args.eval_every == 0 or epoch == n_epochs - 1):
            for s in full:  # suivi uniquement, jamais utilise pour choisir le modele
                ref, pred = predict(model, evals[(s, "real_full")], args.monitor_steps,
                                    args.eval_batch_size, args.monitor_stride, args.seed, args.loss)
                summ = metrics(ref, pred, ym, ys)[2]
                row[f"{s}_real_rmse_legs"] = summ["rmse_legs"]
                if args.predict_pelvis:
                    row[f"{s}_real_pelvis_height_cm"] = summ["pelvis_height_rmse_cm"]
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
    for (s, domain), frames in evals.items():
        stride = args.eval_stride if domain == "synth_test" else 1
        ref, pred = predict(model, frames, args.steps, args.eval_batch_size, stride, args.seed, args.loss)
        rmse, cc, summ = metrics(ref, pred, ym, ys)
        role = "test" if s == args.test_subject else "train"
        results.append(dict(window=window, subject=s, role=role, domain=domain, best_epoch=ckpt["epoch"], **summ))
        with (out / f"metrics_per_dof_{s}_{domain}.csv").open("w", newline="") as f:
            w = csv.writer(f); w.writerow(["dof", "rmse_deg", "cc"]); w.writerows(zip(JOINT_NAMES, rmse, cc))
        if domain == "real_full":
            ref, pred = ref * ys + ym, pred * ys + ym
            extra = {}
            if args.predict_pelvis:
                extra = dict(pelvis_ref=ref[:, N_ANGLES:], pelvis_pred=pred[:, N_ANGLES:],
                             pelvis_names=np.array(PELVIS_NAMES))
            np.savez(out / f"predictions_{s}_real.npz", q_ref=ref[:, :N_ANGLES], q_pred=pred[:, :N_ANGLES],
                     frames=frames.idx.cpu().numpy(), joint_names=np.array(JOINT_NAMES), **extra)
        pelv = (f" bassin: hauteur={summ['pelvis_height_rmse_cm']:.2f}cm (CC {summ['pelvis_height_cc']:.2f}) "
                f"inclinaison={summ['pelvis_tilt_err_deg']:.2f}deg" if args.predict_pelvis else "")
        print(f"[W={window}] {s:9s} ({role}) {domain:16s} RMSE jambes={summ['rmse_legs']:.2f} "
              f"tous={summ['rmse_all']:.2f} genouD={summ['rmse_rknee']:.2f} CC med={summ['cc_median']:.2f}{pelv}",
              flush=True)
    return results


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, default=BILATERAL)
    p.add_argument("--real-root", type=Path, default=REAL_REFS)
    p.add_argument("--subjects", nargs="+", default=None, choices=ALL_SUBJECTS,
                   help="Sujets d'entrainement (defaut: Christine; en LOSO: les 7 sauf --test-subject).")
    p.add_argument("--test-subject", default=None, choices=ALL_SUBJECTS,
                   help="Leave-one-subject-out: sujet exclu de l'entrainement et de la selection.")
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--windows", type=int, nargs="+", default=[1, 50, 100])
    p.add_argument("--moment", choices=["foot", "origin"], default="foot",
                   help="Moments au point pied (convention precedente) ou a l'origine monde.")
    p.add_argument("--bw-normalize", action=argparse.BooleanOptionalAction, default=False,
                   help="Divise les GRFM par le Fz total moyen de chaque enregistrement.")
    p.add_argument("--predict-pelvis", action="store_true",
                   help="Predit aussi la hauteur du bassin et son inclinaison par rapport a la gravite (4 sorties).")
    p.add_argument("--loss", choices=["fm", "mse"], default="fm",
                   help="fm : flow matching (defaut) ; mse : meme reseau en regression directe (ablation)")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--frame-weights", action="store_true",
                   help="#20 : perte de chaque fenetre multipliee par le poids debout / squat de sa frame cible "
                        "(colonnes standing_weight / squat_weight du split, genou droit brut < 15 deg = debout). "
                        "Validation non ponderee.")
    p.add_argument("--match-updates-source", default=None,
                   help="#20 : nombre total de mises a jour = celui de --epochs epochs sur les seules variantes train "
                        "de cette source (colonne source du split, ex. original) ; la derniere epoch est tronquee.")
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--frame-stride", type=int, default=10,
                   help="Sous-echantillonnage des frames par epoch (decalage aleatoire a chaque epoch).")
    p.add_argument("--val-stride", type=int, default=20)
    p.add_argument("--eval-stride", type=int, default=5, help="Stride sur les variantes synth de test.")
    p.add_argument("--first-eval-frame", type=int, default=199,
                   help="Premiere frame evaluee (identique pour toutes les fenetres).")
    p.add_argument("--eval-every", type=int, default=10, help="Suivi du reel tous les N epochs (0 = jamais).")
    p.add_argument("--monitor-stride", type=int, default=5)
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
    args = p.parse_args()
    if args.subjects is None:
        args.subjects = ALL_SUBJECTS if args.test_subject else ["Christine"]
    if args.test_subject is not None:
        args.subjects = [s for s in args.subjects if s != args.test_subject]
    if args.output_dir is None:
        name = (f"loso_{args.test_subject.lower()}" if args.test_subject
                else "_".join(s.lower() for s in args.subjects))
        if args.predict_pelvis:
            name = name.replace("loso_", "loso_pelvis_", 1) if args.test_subject else name + "_pelvis"
        args.output_dir = FM_BILATERAL / name
    return args


def main():
    args = parse_args(); seed_all(args.seed); args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    print(f"device={device}" + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else
                                " -- ATTENTION: pas de GPU, l'entrainement sera tres lent"), flush=True)
    meta = args.frame_weights or bool(args.match_updates_source)  # poids par frame et source de chaque variante
    data = load_split(args.data_root, args.subjects, args.moment, args.bw_normalize, pelvis=args.predict_pelvis,
                      meta=meta)
    evaluated = list(args.subjects)
    if args.test_subject is not None:  # sujet test: seulement ses variantes test, jamais train/validation
        data.update(load_split(args.data_root, [args.test_subject], args.moment, args.bw_normalize, ("test",),
                               pelvis=args.predict_pelvis))
        evaluated.append(args.test_subject)
    reals = {s: load_real(args.real_root, s, args.moment, args.bw_normalize, args.predict_pelvis) for s in evaluated}
    X = np.concatenate([r[0] for s in args.subjects for r in data[("train", s)]])
    Y = np.concatenate([r[1] for s in args.subjects for r in data[("train", s)]])
    stats = (X.mean(0), X.std(0) + 1e-6, Y.mean(0), Y.std(0) + 1e-6)
    del X, Y
    print(f"subjects={args.subjects} test_subject={args.test_subject} moment={args.moment} bw={args.bw_normalize} " +
          " ".join(f"{k[1]}/{k[0]}={len(v)}" for k, v in data.items()), flush=True)
    (args.output_dir / "config.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=1))

    rows = []
    for window in args.windows:
        rows += train_window(args, window, data, reals, stats, device)
        with (args.output_dir / "summary.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
