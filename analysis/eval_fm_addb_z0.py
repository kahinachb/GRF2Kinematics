"""Evalue un run FM causal AddBiomechanics (train_fm_addb.py) en mode deterministe z=0 (x_0 = 0, Heun).

Meme protocole exact que l'evaluation finale de train_fm_addb.py (memes splits, taches, eval_stride=5, steps=20,
metriques par DDL et par region), sans reentrainer. Le contexte GRFM est encode une seule fois par batch.

Sorties dans --output-dir (defaut <run>_z0) : summary.csv et window_<W>/metrics_per_dof_<split>_<tache>.csv.

  python analysis/eval_fm_addb_z0.py --run results/fm_addb/baseline --data-root /pfcalcul/datasets/AddBiomechanics_npz
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paths import ADDB_NPZ  # noqa: E402
from train_fm_addb import metrics  # noqa: E402
from train_fm_causal_bilateral import Frames  # noqa: E402
from train_fm_causal_windows_christine_npz import CausalFlowModel  # noqa: E402
from utils.addb_data import load_addb  # noqa: E402


@torch.no_grad()
def predict_z0(model, frames, steps, batch_size, stride):
    """Heun deterministe depuis x_0 = 0 ; encodeur Transformer execute une seule fois par batch."""
    model.eval()
    refs, preds = [], []
    dt = 1.0 / steps
    for cond, target in frames.iterate(batch_size, stride):
        ctx = model.encoder(model.cond_in(cond) + model.pos[:, :cond.shape[1]])[:, -1]
        x = torch.zeros((len(cond), model.out_dim), device=cond.device)
        for i in range(steps):
            t0 = model.time(torch.full((len(x),), i / steps, device=x.device))
            t1 = model.time(torch.full((len(x),), (i + 1) / steps, device=x.device))
            v0 = model.out(torch.cat((model.x_in(x), t0, ctx), dim=1))
            v1 = model.out(torch.cat((model.x_in(x + dt * v0), t1, ctx), dim=1))
            x = x + 0.5 * dt * (v0 + v1)
        preds.append(x.cpu().numpy())
        refs.append(target.cpu().numpy())
    return np.concatenate(refs), np.concatenate(preds)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True, help="dossier d'un run FM (ex. results/fm_addb/baseline)")
    p.add_argument("--data-root", type=Path, default=ADDB_NPZ)
    p.add_argument("--output-dir", type=Path, default=None, help="defaut : <run>_z0")
    p.add_argument("--windows", type=int, nargs="+", default=[1, 50, 100])
    p.add_argument("--eval-splits", nargs="+", default=["validation", "test"])
    p.add_argument("--eval-stride", type=int, default=5)
    p.add_argument("--eval-batch-size", type=int, default=4096)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    out_root = args.output_dir or args.run.with_name(f"{args.run.name}_z0")
    out_root.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    print(f"device={device}, run={args.run}, out={out_root}", flush=True)

    # Lire la config du premier checkpoint pour la selection / arms / exclude_tasks
    first_ckpt = torch.load(args.run / f"window_{args.windows[0]}" / "best.pth",
                            map_location="cpu", weights_only=False)
    ca = first_ckpt["args"]
    tic = time.time()
    data = load_addb(args.data_root, tuple(args.eval_splits), ca.get("selection", "trials"),
                     exclude_tasks=ca.get("exclude_tasks", ()), arms=not ca.get("no_arms", False))
    print(f"donnees chargees en {time.time() - tic:.0f}s : "
          + " ".join(f"{k}={len(v)} morceaux" for k, v in data.splits.items()), flush=True)

    rows = []
    for window in args.windows:
        ckpt = torch.load(args.run / f"window_{window}" / "best.pth", map_location=device, weights_only=False)
        a, names = ckpt["args"], ckpt["output_names"]
        stats = tuple(np.asarray(ckpt["stats"][k], np.float32) for k in ("xm", "xs", "ym", "ys"))
        ym, ys = stats[2:]
        model = CausalFlowModel(window, a["dim"], a["heads"], a["layers"], out_dim=len(names)).to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()

        out_w = out_root / f"window_{window}"
        out_w.mkdir(parents=True, exist_ok=True)
        for split in args.eval_splits:
            segs = data.splits[split]
            for task in sorted({s.task for s in segs}) + ["all"]:
                recs = [(s.x, s.y) for s in segs if task in (s.task, "all")]
                frames = Frames(recs, window, stats, device)
                if not len(frames.idx):
                    continue
                ref, pred = predict_z0(model, frames, args.steps, args.eval_batch_size, args.eval_stride)
                rmse, cc, summ = metrics(ref, pred, ym, ys, names)
                rows.append(dict(window=window, split=split, task=task, best_epoch=ckpt["epoch"], **summ))
                fname = f"metrics_per_dof_{split}_{task.replace(' / ', '_').replace(' ', '_')}.csv"
                with (out_w / fname).open("w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["dof", "rmse_deg", "cc"])
                    w.writerows(zip(names, rmse, cc))
                print(f"[W={window} z=0] {split:10s} {task:24s} n={summ['frames']:7d} "
                      f"RMSE jambes={summ.get('rmse_legs', np.nan):.2f} "
                      f"tronc={summ.get('rmse_trunk', np.nan):.2f} "
                      f"bras={summ.get('rmse_arms', np.nan):.2f} "
                      f"CC jambes med={summ.get('cc_legs_median', np.nan):.2f} "
                      f"bassin={summ.get('pelvis_tilt_err_deg', np.nan):.2f}deg", flush=True)

        with (out_root / "summary.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
