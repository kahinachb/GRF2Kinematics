"""Cross-subject test of the causal FM models: a model trained on one subject, tested on the other.

The Christine model is evaluated on Jovana (real trial + held-out synthetic
variants) and the Jovana model on Christine. The other subject's real trial was
never used to calibrate the generator of the training subject, so the real
score here is free of calibration leakage.

Usage: python analysis/cross_subject_eval.py [--results results/fm_causal_bilateral] [--n-synth 5]
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

import sys  # noqa: E402
from pathlib import Path as _Path  # noqa: E402
_REPO = _Path(__file__).resolve().parents[1]  # racine du repo (modules train_*, utils)
sys.path[:0] = [str(_REPO), str(_REPO / "visualization")]
from paths import FM_BILATERAL  # noqa: E402
from plot_fm_bilateral_per_dof import best_window
from train_fm_causal_bilateral import Frames, metrics, predict, to_xy, load_real
from train_fm_causal_windows_christine_npz import CausalFlowModel

CROSS = {"christine": "Jovana", "jovana": "Christine"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=FM_BILATERAL)
    p.add_argument("--data-root", type=Path,
                   default=Path("DATA/GRF2Kinematics_Christine_Jovana_1000/GRF2Kinematics_bilateral"))
    p.add_argument("--real-root", type=Path, default=Path("DATA/GRF2Kine_real_refs"))
    p.add_argument("--windows", type=int, nargs="+", default=[1, 50, 100])
    p.add_argument("--n-synth", type=int, default=5)
    p.add_argument("--synth-stride", type=int, default=5)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows_csv = list(csv.DictReader(open(args.data_root / "variant_splits.csv")))
    out_rows = []
    for exp, target in CROSS.items():
        chosen = best_window(args.results, exp)
        test_files = [args.data_root / r["file"] for r in rows_csv
                      if r["subject"] == target and r["split"] == "test"][:args.n_synth]
        for w in args.windows:
            ckpt = torch.load(args.results / exp / f"window_{w}" / "best.pth", map_location=device, weights_only=False)
            a = ckpt["args"]
            stats = tuple(np.asarray(ckpt["stats"][k], dtype=np.float32) for k in ("xm", "xs", "ym", "ys"))
            model = CausalFlowModel(w, a["dim"], a["heads"], a["layers"]).to(device)
            model.load_state_dict(ckpt["model"]); model.eval()
            synth = []
            for f in test_files:
                with np.load(f) as z:
                    synth.append(to_xy(z, "grfm_", a["moment"], a["bw_normalize"]))
            real = load_real(args.real_root, target, a["moment"], a["bw_normalize"])
            evals = {"synth_test": (Frames(synth, w, stats, device, a["first_eval_frame"]), args.synth_stride),
                     "real_full": (Frames([real], w, stats, device, a["first_eval_frame"]), 1),
                     "real_last_third": (Frames([real], w, stats, device, last_fraction=1 / 3), 1)}
            for dom, (frames, stride) in evals.items():
                ref, pred = predict(model, frames, args.steps, 2048, stride, args.seed)
                _, _, s = metrics(ref, pred, stats[2], stats[3])
                out_rows.append(dict(trained_on=exp, tested_on=target, window=w, chosen=w == chosen,
                                     domain=dom, **s))
                print(f"{exp:9s} -> {target:9s} W={w:3d}{'*' if w == chosen else ' '} {dom:15s} "
                      f"legs={s['rmse_legs']:.2f} all={s['rmse_all']:.2f} knee={s['rmse_rknee']:.1f} "
                      f"CC med={s['cc_median']:.2f} CC legs={s['cc_legs_median']:.2f}", flush=True)
    out = args.results / "cross_subject.csv"
    with out.open("w", newline="") as f:
        wr = csv.DictWriter(f, list(out_rows[0])); wr.writeheader(); wr.writerows(out_rows)
    print("->", out)


if __name__ == "__main__":
    main()
