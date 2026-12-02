"""Verification d'un dataset synthetique au format GRF2Kinematics_bilateral.

1. Integrite: valeurs finies, L+R = effort RNEA, transport des moments
   pied -> origine, contact (Fz > 0), variantes distinctes.
2. Comparaison au reel: moyennes et ecarts-types des 12 canaux GRFM,
   repartition G/D de Fz, effort total, distance au plus proche voisin,
   couverture des angles.
3. Ridge (12 DDL des jambes, deg): synth->synth, synth->reel (2e moitie et
   dernier tiers, pour s'eloigner des repetitions de calibration), oracle
   reel->reel (1re moitie -> 2e moitie).

Les essais reels viennent de prepare_real_references.py.

Usage: python process_data/check_bilateral_synth.py [--data-root ...] [--real-root ...] [--subjects Christine Jovana]
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # racine du repo (paths)
from paths import BILATERAL_CJ1000, REAL_REFS_CJ  # noqa: E402

LEGS_NPZ = np.r_[0:6, 23:29]  # dans q[:,7:]: jambe G = 0:6, jambe D = 23:29
CH = ["FxL", "FyL", "FzL", "MxL", "MyL", "MzL", "FxR", "FyR", "FzR", "MxR", "MyR", "MzR"]
np.set_printoptions(precision=2, suppress=True, linewidth=220)


def real(real_root, subject):
    path, = sorted(real_root.glob(f"{subject}_*_reference.npz"))
    with np.load(path) as d:
        g = lambda k: np.c_[d[f"grfm_left_{k}"], d[f"grfm_right_{k}"]].astype(float)
        return dict(foot=g("world"), origin=g("origin_world"), q=d["q"][:, 7:].astype(float),
                    total=d["wrench_measured_world"].astype(float))


def load(path):
    with np.load(path) as z:
        return dict(foot=np.c_[z["grfm_left_world"], z["grfm_right_world"]].astype(float),
                    origin=np.c_[z["grfm_left_origin_world"], z["grfm_right_origin_world"]].astype(float),
                    q=z["q"][:, 7:].astype(float), total=z["wrench_rnea_world"].astype(float),
                    pl=z["p_left_world"].astype(float), pr=z["p_right_world"].astype(float),
                    meta=str(z["variant_metadata_json"]))


def ridge(a, b, lam=1e-2):
    m, s = a.mean(0), a.std(0) + 1e-9
    an = np.c_[(a - m) / s, np.ones(len(a))]
    w = np.linalg.solve(an.T @ an + lam * np.eye(an.shape[1]), an.T @ b)
    return lambda z: np.c_[(z - m) / s, np.ones(len(z))] @ w


def leg_rmse(p, t):
    return np.degrees(np.sqrt(((p - t) ** 2).mean(0)))[LEGS_NPZ].mean()


def nn(queries, bank, m, s, every=20):
    q = ((queries - m) / s)[::every]
    return np.median(np.sqrt(((q[:, None] - bank[None]) ** 2).sum(-1).min(1)))


def run(subject, splits, root, real_root):
    print(f"\n{'=' * 30} {subject}")
    files = {k: [root / r["file"] for r in splits if r["subject"] == subject and r["split"] == k]
             for k in ("train", "validation", "test")}
    print("split:", {k: len(v) for k, v in files.items()})
    tr = [load(p) for p in files["train"]]
    te = [load(p) for p in files["test"][:5]]
    R = real(real_root, subject)

    # 1. Integrite
    bad = 0; res = 0; tra = 0; fzmin = 1e9; qdup = set()
    for v in tr + te:
        bad += sum(not np.isfinite(v[k]).all() for k in ("foot", "origin", "q", "total"))
        s = v["origin"][:, :6] + v["origin"][:, 6:]
        res = max(res, np.abs(s - v["total"]).max())
        for side, p in ((slice(0, 6), v["pl"]), (slice(6, 12), v["pr"])):
            F, Mf, Mo = v["foot"][:, side][:, :3], v["foot"][:, side][:, 3:], v["origin"][:, side][:, 3:]
            tra = max(tra, np.abs(Mf + np.cross(p, F) - Mo).max())
        fzmin = min(fzmin, v["foot"][:, [2, 8]].min())
        qdup.add(np.round(v["q"][::100, 9], 4).tobytes())
    print(f"[integrite] non-finis={bad} | max |L+R-RNEA|={res:.2e} | max transport pied->origine={tra:.2e} "
          f"| Fz min={fzmin:.1f} N | q distincts={len(qdup)}/{len(tr) + len(te)}")
    print("  exemples meta:", tr[0]["meta"], "|", tr[1]["meta"])

    X = np.concatenate([v["foot"] for v in tr]); Y = np.concatenate([v["q"] for v in tr])
    W = np.concatenate([v["total"] for v in tr])
    xm, xs = X.mean(0), X.std(0)

    # 2. Stats vs reel
    print("canaux              ", "  ".join(f"{c:>5s}" for c in CH))
    print("moyenne synth       ", xm); print("moyenne reel        ", R["foot"].mean(0))
    print("ratio std reel/synth", R["foot"].std(0) / xs)
    sh = lambda a: a[:, 2] / (a[:, 2] + a[:, 8])
    print(f"part Fz pied G: moy synth={sh(X).mean():.3f} reel={sh(R['foot']).mean():.3f} | "
          f"std synth={sh(X).std():.3f} reel={sh(R['foot']).std():.3f}")
    print("std effort total synth", W.std(0), "| reel", R["total"].std(0))
    # correlation temporelle moyenne variante vs reel (memes 4300 frames, time-warp leger)
    cc = [np.corrcoef(v["foot"][:, c], R["foot"][:, c])[0, 1] for v in te[:1] for c in range(12)]
    print("corr temporelle canal par canal (1 variante test vs reel):", np.array(cc))

    bank = (X - xm) / xs
    bank = bank[np.random.default_rng(0).choice(len(bank), 30000, replace=False)]
    print(f"NN distance (GRFM norm.): test synth={nn(te[0]['foot'], bank, xm, xs):.2f} | reel={nn(R['foot'], bank, xm, xs):.2f}")

    names = json.loads(str(np.load(files['train'][0])["q_columns_json"]))[7:]
    lo, hi = np.percentile(Y, .5, 0), np.percentile(Y, 99.5, 0)
    out = ((R["q"] < lo) | (R["q"] > hi)).mean(0) * 100
    w = np.argsort(out)[::-1][:5]
    print("reel hors enveloppe synth:", ", ".join(f"{names[i]} {out[i]:.0f}%" for i in w))
    sr = R["q"].std(0) / Y.std(0)
    print("ratio std angle reel/synth (jambes):", ", ".join(f"{names[i]} {sr[i]:.2f}" for i in LEGS_NPZ))

    # 3. Ridge
    half = len(R["q"]) // 2
    sx = np.concatenate([v["foot"] for v in te]); sy = np.concatenate([v["q"] for v in te])
    print("\nRMSE jambes (deg)      synth->synth  synth->reel(2e moitie)  synth->reel(dernier tiers)  oracle reel->reel")
    for key in ("foot", "origin"):
        A = X if key == "foot" else np.concatenate([v["origin"] for v in tr])
        a_s = np.concatenate([v[key] for v in te]); a_r = R[key]
        m = ridge(A, Y); o = ridge(a_r[:half], R["q"][:half]); t3 = 2 * len(a_r) // 3
        print(f"  {key:20s} {leg_rmse(m(a_s), sy):12.2f} {leg_rmse(m(a_r[half:]), R['q'][half:]):22.2f} "
              f"{leg_rmse(m(a_r[t3:]), R['q'][t3:]):26.2f} {leg_rmse(o(a_r[half:]), R['q'][half:]):18.2f}")
    m = ridge(W, Y)
    print(f"  {'effort total':20s} {leg_rmse(m(np.concatenate([v['total'] for v in te])), sy):12.2f} "
          f"{leg_rmse(m(R['total'][half:]), R['q'][half:]):22.2f}")
    p = ridge(X, Y)(R["foot"])
    kn = names.index("Rknee_flex_ext")
    print(f"  genou D synth->reel: RMSE {np.degrees(np.sqrt(((p[:, kn] - R['q'][:, kn]) ** 2).mean())):.1f} deg, "
          f"CC {np.corrcoef(p[:, kn], R['q'][:, kn])[0, 1]:.2f}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=Path, default=BILATERAL_CJ1000)
    p.add_argument("--real-root", type=Path, default=REAL_REFS_CJ)
    p.add_argument("--subjects", nargs="+", default=["Christine", "Jovana"])
    args = p.parse_args()
    splits = list(csv.DictReader(open(args.data_root / "variant_splits.csv")))
    for s in args.subjects:
        run(s, splits, args.data_root, args.real_root)


if __name__ == "__main__":
    main()
