"""Experience 1 (docs/research/formulation-grfm-cinematique.md, section 8) : posture a partir du centre de masse.

Etape B de la note, dans sa forme la plus simple : a chaque frame, la posture q (bassin 6 DDL + 29 angles) est le
maximum a posteriori de

    sum_axes (c(q; beta) - c*)^2 / sigma_c^2              centre de masse (si la variante en a un)
  + sum_pieds ||log6(T_pied^-1 FK_pied(q))||^2_sigma_f       pieds poses sur les plateformes
  + (theta - mu)^T Sigma^-1 (theta - mu)                     a priori gaussien sur les 29 angles
  + ||q - q_prec||^2_sigma_s                                 continuite faible avec la frame precedente

resolu par Gauss-Newton amorti (Pinocchio). A chaque frame, deux departs : la solution de la frame precedente et la
posture a priori (mu), cette derniere sans terme de continuite ; on garde la solution dont le cout sans le terme de
continuite est le plus bas. Le depart de la frame precedente seul reste piege dans une autre
posture de meme centre de masse (Subject1 : jambes 14,4 deg au lieu de 5,5 deg) : c'est l'espace nul.

LOSO : l'a priori (mu, Sigma) est appris sur la cinematique des essais reels des 6 autres sujets (angles seuls, aucune
GRFM). Le modele (beta) est l'URDF mis a l'echelle du sujet. La pose des pieds est leur pose moyenne dans la mocap
du sujet sur l'essai : les pieds sont supposes poses a un endroit connu (protocole avec plateformes). L'orientation
initiale du bassin est la moyenne de celle des 6 autres sujets.

Variantes :
  * mean      : theta = mu, sans optimisation (posture moyenne des autres sujets) ;
  * feet_only : pieds + a priori, sans centre de masse (ce que donnent les pieds seuls) ;
  * true_c    : pieds + a priori + c* = c(q_mocap ; beta), le vrai CoM. Borne superieure de ce que l'information
                centroidale (sans L_G) permet avec cet a priori ;
  * est_c     : pieds + a priori + c* estime a partir des GRFM seules (variante zupt_stand de
                analysis/centroidal_from_grfm.py), meme sigma de 0,5 cm. Un sigma lache sur z (3 cm) laisse
                l'a priori ramener la profondeur vers la moyenne (Christine : jambes 9,4 deg au lieu de 4,7 deg).
                Chaine complete, sans apprentissage au-dela de l'a priori.

Evaluation comme le rapport LOSO du FM : essai reel complet a partir de la frame --first-eval-frame, RMSE et CC par
DDL, moyennes par ensemble (jambes, haut du corps, 29, DDL observables). Le FM (loso_per_dof.csv) est rappele.

Sorties : results/posture_from_com/posture_from_com.csv (sujet x variante x DDL), posture_from_com.md, et
<Sujet>_<variante>.npz (q estime complet, ordre du npz de reference).

Usage: python analysis/posture_from_com.py [--subjects Christine] [--variants true_c est_c]
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pinocchio as pin

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "visualization"), str(REPO / "analysis")]
from centroidal_from_grfm import G, estimate, standing_height, static_mask  # noqa: E402
from paths import FM_BILATERAL, REAL_REFS, RESULTS, URDF_DIR  # noqa: E402
from train_linear_christine_npz import JOINT_NAMES, NPZ_TO_CANONICAL, correlation_columns  # noqa: E402
from viz_synth_bilateral import load_model, normalize_quat  # noqa: E402

SUBJECTS = ["Christine", "Jovana", "Jeremy", "Maria", "Serge", "Subject1", "Vincent"]
VARIANTS = ["mean", "feet_only", "true_c", "est_c"]
FEET = ["left_foot", "right_foot"]
SIGMA_C = {"true_c": np.array([0.005, 0.005, 0.005]), "est_c": np.array([0.005, 0.005, 0.005])}
SIGMA_FOOT = np.r_[[0.005] * 3, [np.radians(1)] * 3]          # m, rad
SIGMA_STEP = np.r_[[0.02] * 3, [np.radians(5)] * 3, [np.radians(5)] * 29]
PRIOR_JITTER = np.radians(1) ** 2


def load_ref(s):
    path, = sorted(REAL_REFS.glob(f"{s}_*_reference.npz"))
    z = np.load(path)
    return normalize_quat(z["q"].astype(float)), z["wrench_measured_world"].astype(float), float(z["dt"])


def prior(others):
    th = np.concatenate([load_ref(o)[0][:, 7:] for o in others])
    mu, cov = th.mean(0), np.cov(th.T) + PRIOR_JITTER * np.eye(th.shape[1])
    W = np.linalg.inv(np.linalg.cholesky(cov))            # ||W (theta - mu)||^2 = (theta - mu)^T Sigma^-1 (...)
    quats = np.array([load_ref(o)[0][0, 3:7] for o in others])
    quats *= np.sign(quats @ quats[0])[:, None]
    quat = quats.mean(0) / np.linalg.norm(quats.mean(0))
    return mu, W, quat


def mean_pose(Ms):
    t = np.mean([M.translation for M in Ms], axis=0)
    U, _, Vt = np.linalg.svd(np.mean([M.rotation for M in Ms], axis=0))
    R = U @ Vt
    if np.linalg.det(R) < 0:
        R = U @ np.diag([1, 1, -1]) @ Vt
    return pin.SE3(R, t)


class Solver:
    def __init__(self, model, feet_target, mu, W, sigma_c):
        self.model, self.data = model, model.createData()
        self.fids = [model.getFrameId(f) for f in FEET]
        self.feet, self.mu, self.W, self.sigma_c = feet_target, mu, W, sigma_c
        nv = model.nv
        self.Jp = np.zeros((len(mu), nv))
        self.Jp[:, 6:] = W

    def residual(self, q, c_star, q_prev):
        m, d = self.model, self.data
        pin.computeJointJacobians(m, d, q)
        pin.updateFramePlacements(m, d)
        rs, Js = [], []
        for fid, T in zip(self.fids, self.feet):
            M = T.actInv(d.oMf[fid])
            rs.append(pin.log6(M).vector / SIGMA_FOOT)
            Js.append((pin.Jlog6(M) @ pin.getFrameJacobian(m, d, fid, pin.LOCAL)) / SIGMA_FOOT[:, None])
        if c_star is not None:
            Jc = pin.jacobianCenterOfMass(m, d, q, False)
            rs.append((d.com[0] - c_star) / self.sigma_c)
            Js.append(Jc / self.sigma_c[:, None])
        rs.append(self.W @ (q[7:] - self.mu))
        Js.append(self.Jp)
        if q_prev is not None:
            rs.append(pin.difference(m, q_prev, q) / SIGMA_STEP)
            Js.append(np.diag(1 / SIGMA_STEP))
        return np.concatenate(rs), np.vstack(Js)

    def cost(self, q, c_star, q_prev):
        return float((self.residual(q, c_star, q_prev)[0] ** 2).sum())

    def solve(self, q, c_star, q_prev, iters, damping=1e-6):
        for _ in range(iters):
            r, J = self.residual(q, c_star, q_prev)
            H = J.T @ J + damping * np.eye(J.shape[1])
            dv = -np.linalg.solve(H, J.T @ r)
            q = pin.integrate(self.model, q, dv)
            if np.linalg.norm(dv) < 1e-6:
                break
        return q


def run(s, variants, args):
    others = [o for o in SUBJECTS if o != s]
    mu, W, quat0 = prior(others)
    model, _, _ = load_model(URDF_DIR / f"{s}_scaled.urdf")
    data = model.createData()
    q_ref, Wr, dt = load_ref(s)
    T = len(q_ref)
    fids = [model.getFrameId(f) for f in FEET]
    feet_poses = [[], []]
    c_true = np.zeros((T, 3))
    for t in range(T):
        pin.framesForwardKinematics(model, data, q_ref[t])
        c_true[t] = pin.centerOfMass(model, data, q_ref[t])
        for k, fid in enumerate(fids):
            feet_poses[k].append(data.oMf[fid].copy())
    feet = [mean_pose(p) for p in feet_poses]
    m = Wr[:, 2].mean() / G
    static = static_mask(Wr[:, :3], m * G, dt)
    c_est, _ = estimate(Wr, m, static, dt, "zupt_stand", c_true, standing_height(model))
    targets = {"feet_only": None, "true_c": c_true, "est_c": c_est}

    q_init = np.r_[(feet[0].translation + feet[1].translation) / 2 + [0, 0, 0.9], quat0, mu]
    out = {}
    for v in variants:
        t0 = time.time()
        if v == "mean":
            q_est = q_ref.copy()
            q_est[:, 7:] = mu
        else:
            solver = Solver(model, feet, mu, W, SIGMA_C.get(v))
            c = targets[v]
            q_est = np.zeros_like(q_ref)
            q_cold = solver.solve(q_init.copy(), None if c is None else c[0], None, 200)
            q = q_cold
            for t in range(T):
                ct, prev = None if c is None else c[t], q_est[t - 1] if t else None
                cands = [solver.solve(q, ct, prev, args.iters), solver.solve(q_cold, ct, None, args.cold_iters)]
                q = min(cands, key=lambda x: solver.cost(x, ct, None))
                q_est[t] = q
        np.savez(args.out / f"{s}_{v}.npz", q=q_est, q_ref=q_ref)
        out[v] = q_est
        print(f"  {s} {v}: {time.time() - t0:.0f} s", flush=True)
    return out, q_ref


def scores(s, out, q_ref, first):
    rows = []
    ref = q_ref[first:, 7:][:, NPZ_TO_CANONICAL]
    for v, q in out.items():
        est = q[first:, 7:][:, NPZ_TO_CANONICAL]
        rmse = np.degrees(np.sqrt(((est - ref) ** 2).mean(0)))
        cc = correlation_columns(ref, est) if v != "mean" else np.full(len(JOINT_NAMES), np.nan)
        rows.append(pd.DataFrame(dict(subject=s, variant=v, dof=JOINT_NAMES, rmse_deg=rmse, cc=cc)))
    return pd.concat(rows, ignore_index=True)


def summary(df, observable):
    sets = {"legs (12)": JOINT_NAMES[:12], "upper body (17)": JOINT_NAMES[12:], "all 29": JOINT_NAMES,
            f"observable ({len(observable)})": observable}
    fm = pd.read_csv(FM_BILATERAL / "loso_tables" / "loso_per_dof.csv")
    fm = fm[fm.domain == "real"].rename(columns={"fold": "subject"}).assign(variant="FM (loso)")
    allr = pd.concat([df, fm[["subject", "variant", "dof", "rmse_deg", "cc"]]], ignore_index=True)
    order = VARIANTS + ["FM (loso)"]
    head = "| estimate | " + " | ".join(f"RMSE {k}" for k in sets) + " | " + " | ".join(f"CC {k}" for k in sets) + " |"
    lines = [head, "|---|" + "---:|" * (2 * len(sets))]
    for v in order:
        g = allr[allr.variant == v]
        if g.empty:
            continue
        r = [g[g.dof.isin(d)].groupby("subject").rmse_deg.mean().mean() for d in sets.values()]
        c = [g[g.dof.isin(d)].groupby("subject").cc.mean().mean() for d in sets.values()]
        lines.append(f"| {v} | " + " | ".join(f"{x:.2f}" for x in r) + " | " +
                     " | ".join("–" if np.isnan(x) else f"{x:.2f}" for x in c) + " |")
    obs = list(sets.values())[3]
    per = allr[allr.dof.isin(JOINT_NAMES[:12])].groupby(["subject", "variant"]).rmse_deg.mean().unstack()
    per_o = allr[allr.dof.isin(obs)].groupby(["subject", "variant"]).rmse_deg.mean().unstack()
    cols = [v for v in order if v in per.columns]
    fl = ["| subject | " + " | ".join(f"legs, {v}" for v in cols) + " | " + " | ".join(f"obs., {v}" for v in cols)
          + " |", "|---|" + "---:|" * (2 * len(cols))]
    for s in per.index:
        fl.append(f"| {s} | " + " | ".join(f"{per.loc[s, v]:.2f}" for v in cols) + " | " +
                  " | ".join(f"{per_o.loc[s, v]:.2f}" for v in cols) + " |")
    pd_ = allr.groupby(["dof", "variant"]).rmse_deg.mean().unstack().reindex(JOINT_NAMES)
    dl = ["| DoF | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
    dl += [f"| {d} | " + " | ".join(f"{pd_.loc[d, v]:.2f}" for v in cols) + " |" for d in JOINT_NAMES]
    return lines, fl, dl


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subjects", nargs="+", default=SUBJECTS, choices=SUBJECTS)
    p.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    p.add_argument("--iters", type=int, default=10, help="iterations depuis la frame precedente")
    p.add_argument("--cold-iters", type=int, default=40, help="iterations depuis la posture a priori")
    p.add_argument("--first-eval-frame", type=int, default=199)
    p.add_argument("--out", type=Path, default=RESULTS / "posture_from_com")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    obs = pd.read_csv(FM_BILATERAL / "loso_tables" / "observability_summary.csv", index_col=0).observable
    observable = list(obs[obs].index)
    dfs = []
    for s in args.subjects:
        out, q_ref = run(s, args.variants, args)
        dfs.append(scores(s, out, q_ref, args.first_eval_frame))
        pd.concat(dfs).to_csv(args.out / "posture_from_com.csv", index=False, float_format="%.4f")
    df = pd.concat(dfs, ignore_index=True)
    lines, fl, dl = summary(df, observable)
    text = f"""# Posture from the centre of mass (experiment 1)

Script: `analysis/posture_from_com.py`. Per-frame MAP of the posture (pelvis + 29 angles) under: feet on the
platforms (mean mocap pose), Gaussian prior on the angles learned on the real kinematics of the 6 other subjects
(LOSO), weak continuity, and, depending on the variant, the centre of mass. Each frame is solved from the previous solution and
from the prior posture; the one with the lower cost without the continuity term is kept.

- `mean`: prior mean (mean posture of the other subjects), no optimisation;
- `feet_only`: feet + prior, no centre of mass;
- `true_c`: feet + prior + **true** centre of mass from the mocap (σ = 0.5 cm). Upper bound of the centroidal
  information (without L_G) with this prior;
- `est_c`: feet + prior + centre of mass estimated **from the GRFM alone** (`zupt_stand`, σ = 0.5 cm).
- `FM (loso)`: the causal FM, single sample, from `loso_per_dof.csv`.

Real trial of each subject, from frame 199 (as the FM LOSO report). RMSE in degrees, means over DoF of the set then
over subjects ({len(df.subject.unique())} subjects).

## Per DoF set

{chr(10).join(lines)}

## Per subject

{chr(10).join(fl)}

## Per DoF (mean over subjects)

{chr(10).join(dl)}
"""
    (args.out / "posture_from_com.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
