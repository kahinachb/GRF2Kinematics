"""Baseline (Bi-)LSTM-MLP GRFM[t-W+1:t] -> q[t] sur le dataset GRF2Kinematics_bilateral, protocole identique au FM.

Modele de Chalabi et al. 2024 (Humanoids) : LSTM bidirectionnel a 3 couches (32 unites) sur une fenetre de GRFM des
deux pieds, etats finaux des deux directions -> MLP 128-64 (BatchNorm, ReLU, dropout 0.25) -> angles. Entree
d'origine : 12 GRFM + 5 grandeurs anthropometriques (poids en N, longueurs femur/tibia G et D), fenetre de 0.4 s
(W=40 a 100 Hz). Ici le modele predit les 29 angles du FM (ou seulement les 12 des jambes, --legs-only).

Le LSTM bidirectionnel ne voit que la fenetre passee : la prediction de q[t] reste causale.

Protocole repris de train_fm_causal_bilateral.py (memes fonctions de chargement, de normalisation et de metriques) :
  * LOSO (--test-subject S) : entrainement sur les variantes ``train`` des 6 autres sujets, selection sur la MSE de
    leurs variantes ``validation`` ; S est evalue sur son essai reel complet a partir de la frame 199 ;
  * normalisation par le poids (--bw-normalize) et z-score sur les donnees d'entrainement du fold ;
  * memes sorties (summary.csv, window_<W>/metrics_per_dof_*.csv, predictions_<S>_real.npz), lisibles par
    analysis/make_loso_tables.py et analysis/compare_loso_runs.py.

Anthropometrie (--anthro, defaut) : lue dans <--meta-root>/<Sujet>/<Sujet>.yaml, constante sur l'enregistrement, ajoutee
comme 5 canaux d'entree. Avec 6 sujets d'entrainement elle ne prend que 6 valeurs : --no-anthro pour l'ablation.

Exemples:
  python train_lstm_bilateral.py --test-subject Vincent --bw-normalize
  python train_lstm_bilateral.py --test-subject Vincent --bw-normalize --arch lstm --windows 40 100
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

from paths import BILATERAL, LSTM_BILATERAL, REAL_REFS, SUBJECTS_META
from train_fm_causal_bilateral import ALL_SUBJECTS, N_ANGLES, Frames, load_real, load_split, metrics
from train_fm_causal_windows_christine_npz import seed_all
from train_linear_christine_npz import JOINT_NAMES

ANTHRO_KEYS = ["weight_N", "left_femur_mm", "left_tibia_mm", "right_femur_mm", "right_tibia_mm"]


class LSTM_MLP(nn.Module):
    """(Bi-)LSTM sur la fenetre, etat final de la derniere couche (les deux directions si bidirectionnel) -> MLP."""

    def __init__(self, in_dim, out_dim, hidden=32, layers=3, bidirectional=True, dropout=.25):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden, num_layers=layers, batch_first=True, bidirectional=bidirectional)
        h = hidden * (2 if bidirectional else 1)
        self.n_dir = 2 if bidirectional else 1
        self.mlp = nn.Sequential(nn.Linear(h, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(128, 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(64, out_dim))

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.mlp(torch.cat(list(h[-self.n_dir:]), dim=1))


def anthropometry(meta_root, subject):
    d = yaml.safe_load(open(meta_root / subject / f"{subject}.yaml"))
    return np.array([d[k] for k in ANTHRO_KEYS], dtype=np.float32)


def with_anthro(recordings, a):
    return [(np.c_[x, np.broadcast_to(a, (len(x), len(a)))], y) for x, y in recordings]


@torch.no_grad()
def predict(model, frames, batch_size, stride=1):
    model.eval(); refs, preds = [], []
    for x, y in frames.iterate(batch_size, stride):
        preds.append(model(x).cpu().numpy()); refs.append(y.cpu().numpy())
    return np.concatenate(refs), np.concatenate(preds)


@torch.no_grad()
def val_loss(model, frames, batch_size, stride):
    model.eval(); tot, n = 0., 0
    for x, y in frames.iterate(batch_size, stride):
        tot += nn.functional.mse_loss(model(x), y, reduction="sum").item(); n += y.numel()
    return tot / n


def train_window(args, window, data, reals, stats, device):
    out = args.output_dir / f"window_{window}"; out.mkdir(parents=True, exist_ok=True)
    ym, ys = stats[2], stats[3]
    train = Frames([r for s in args.subjects for r in data[("train", s)]], window, stats, device)
    val = Frames([r for s in args.subjects for r in data[("validation", s)]], window, stats, device)
    evals = {}
    full = args.subjects if args.test_subject is None else [args.test_subject]
    for s in full:
        evals[(s, "synth_test")] = Frames(data[("test", s)], window, stats, device, args.first_eval_frame)
        evals[(s, "real_full")] = Frames([reals[s]], window, stats, device, args.first_eval_frame)
        evals[(s, "real_2nd_half")] = Frames([reals[s]], window, stats, device, last_fraction=.5)
        evals[(s, "real_last_third")] = Frames([reals[s]], window, stats, device, last_fraction=1 / 3)
    if args.test_subject is not None:
        for s in args.subjects:
            evals[(s, "real_2nd_half")] = Frames([reals[s]], window, stats, device, last_fraction=.5)

    model = LSTM_MLP(train.x.shape[1], train.y.shape[1], args.hidden, args.layers, args.arch == "bilstm",
                     args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=.5, patience=args.patience)
    print(f"[W={window}] {args.arch} train={len(train.idx)} frames, val={len(val.idx)}, "
          f"{sum(p.numel() for p in model.parameters()) / 1e3:.1f}k params", flush=True)

    best, history = float("inf"), []
    for epoch in range(args.epochs):
        tic = time.time(); model.train(); total, nb = 0., 0
        offset = int(torch.randint(args.frame_stride, (1,)))
        for x, y in train.iterate(args.batch_size, args.frame_stride, True, offset):
            if len(y) < 2:  # BatchNorm
                continue
            loss = nn.functional.mse_loss(model(x), y)
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step()
            total += loss.item(); nb += 1
        vloss = val_loss(model, val, args.eval_batch_size, args.val_stride)
        sched.step(vloss)
        row = dict(epoch=epoch, train_loss=total / max(nb, 1), val_loss=vloss, lr=opt.param_groups[0]["lr"])
        if vloss < best:
            best = vloss
            torch.save({"model": model.state_dict(), "window": window, "epoch": epoch, "args": vars(args),
                        "stats": {k: v.tolist() for k, v in zip(("xm", "xs", "ym", "ys"), stats)}}, out / "best.pth")
        if args.eval_every and (epoch % args.eval_every == 0 or epoch == args.epochs - 1):
            for s in full:  # suivi uniquement, jamais utilise pour choisir le modele
                ref, pred = predict(model, evals[(s, "real_full")], args.eval_batch_size, args.monitor_stride)
                row[f"{s}_real_rmse_legs"] = metrics(ref, pred, ym, ys)[2]["rmse_legs"]
        history.append(row)
        print(f"W={window} ep={epoch:03d} " + " ".join(f"{k}={v:.4g}" for k, v in row.items() if k != "epoch")
              + f" ({time.time() - tic:.0f}s)", flush=True)

    keys = sorted({k for r in history for k in r}, key=lambda k: (k != "epoch", k))
    with (out / "history.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(history)

    ckpt = torch.load(out / "best.pth", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    results = []
    for (s, domain), frames in evals.items():
        stride = args.eval_stride if domain == "synth_test" else 1
        ref, pred = predict(model, frames, args.eval_batch_size, stride)
        rmse, cc, summ = metrics(ref, pred, ym, ys)
        role = "test" if s == args.test_subject else "train"
        results.append(dict(window=window, subject=s, role=role, domain=domain, best_epoch=ckpt["epoch"], **summ))
        names = JOINT_NAMES[:len(rmse)]
        with (out / f"metrics_per_dof_{s}_{domain}.csv").open("w", newline="") as f:
            w = csv.writer(f); w.writerow(["dof", "rmse_deg", "cc"]); w.writerows(zip(names, rmse, cc))
        if domain == "real_full":
            np.savez(out / f"predictions_{s}_real.npz", q_ref=ref * ys + ym, q_pred=pred * ys + ym,
                     frames=frames.idx.cpu().numpy(), joint_names=np.array(names))
        print(f"[W={window}] {s:9s} ({role}) {domain:16s} RMSE jambes={summ['rmse_legs']:.2f} "
              f"tous={summ['rmse_all']:.2f} genouD={summ['rmse_rknee']:.2f} CC med={summ['cc_median']:.2f}",
              flush=True)
    return results


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, default=BILATERAL)
    p.add_argument("--real-root", type=Path, default=REAL_REFS)
    p.add_argument("--meta-root", type=Path, default=SUBJECTS_META, help="<Sujet>/<Sujet>.yaml (anthropometrie)")
    p.add_argument("--subjects", nargs="+", default=None, choices=ALL_SUBJECTS)
    p.add_argument("--test-subject", default=None, choices=ALL_SUBJECTS)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--arch", choices=["bilstm", "lstm"], default="bilstm")
    p.add_argument("--windows", type=int, nargs="+", default=[40], help="40 = 0.4 s, comme Chalabi et al. 2024")
    p.add_argument("--anthro", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--legs-only", action="store_true", help="Predit seulement les 12 angles des jambes.")
    p.add_argument("--moment", choices=["foot", "origin"], default="foot")
    p.add_argument("--bw-normalize", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--frame-stride", type=int, default=10)
    p.add_argument("--val-stride", type=int, default=20)
    p.add_argument("--eval-stride", type=int, default=5)
    p.add_argument("--first-eval-frame", type=int, default=199)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--monitor-stride", type=int, default=5)
    p.add_argument("--eval-batch-size", type=int, default=8192)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--hidden", type=int, default=32)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--dropout", type=float, default=.25)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if args.subjects is None:
        args.subjects = ALL_SUBJECTS if args.test_subject else ["Christine"]
    if args.test_subject is not None:
        args.subjects = [s for s in args.subjects if s != args.test_subject]
    if args.output_dir is None:
        name = f"loso_{args.arch}_{args.test_subject.lower()}" if args.test_subject else \
            f"{args.arch}_" + "_".join(s.lower() for s in args.subjects)
        if not args.anthro:
            name = name.replace(args.arch, f"{args.arch}_noanthro", 1)
        args.output_dir = LSTM_BILATERAL / name
    return args


def main():
    args = parse_args(); seed_all(args.seed); args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    print(f"device={device}" + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""), flush=True)
    data = load_split(args.data_root, args.subjects, args.moment, args.bw_normalize)
    evaluated = list(args.subjects)
    if args.test_subject is not None:
        data.update(load_split(args.data_root, [args.test_subject], args.moment, args.bw_normalize, ("test",)))
        evaluated.append(args.test_subject)
    reals = {s: load_real(args.real_root, s, args.moment, args.bw_normalize) for s in evaluated}
    if args.legs_only:
        data = {k: [(x, y[:, :12]) for x, y in v] for k, v in data.items()}
        reals = {s: (x, y[:, :12]) for s, (x, y) in reals.items()}
    if args.anthro:
        anthro = {s: anthropometry(args.meta_root, s) for s in evaluated}
        data = {k: with_anthro(v, anthro[k[1]]) for k, v in data.items()}
        reals = {s: with_anthro([r], anthro[s])[0] for s, r in reals.items()}
    X = np.concatenate([x for s in args.subjects for x, _ in data[("train", s)]])
    Y = np.concatenate([y for s in args.subjects for _, y in data[("train", s)]])
    stats = (X.mean(0), X.std(0) + 1e-6, Y.mean(0), Y.std(0) + 1e-6)
    del X, Y
    print(f"subjects={args.subjects} test_subject={args.test_subject} arch={args.arch} anthro={args.anthro} "
          f"bw={args.bw_normalize} out={N_ANGLES if not args.legs_only else 12}", flush=True)
    (args.output_dir / "config.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=1))

    rows = []
    for window in args.windows:
        rows += train_window(args, window, data, reals, stats, device)
        with (args.output_dir / "summary.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
