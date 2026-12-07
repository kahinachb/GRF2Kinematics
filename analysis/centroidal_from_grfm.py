"""Experience 2 (docs/research/formulation-grfm-cinematique.md) : etat centroidal estime depuis les GRFM seules.

Question : a partir du torseur total mesure au sol (F, M_O) et de l'anthropometrie (modele mis a l'echelle), avec quelle
precision retrouve-t-on la trajectoire du centre de masse c(t) et le moment cinetique centroidal L_G(t) ? La
reference est c(q) et L_G(q, q') calcules par Pinocchio sur la cinematique mesuree (mocap) et l'URDF du sujet.

Les hypotheses sont generiques (sol plan, masse constante, phases immobiles detectees sur les forces), sauf
« immobile => debout » de la variante zupt_stand, qui est un a priori de tache, signale comme tel.

Estimation (par axe, lisseur de Kalman RTS, etat [c, c', biais d'acceleration]) :
  * masse : m = moyenne(F_z) / g sur tout l'essai (exacte a m * delta(c'_z) / (g T) pres) ;
  * entree : acceleration mesuree a = F / m + g (equation de Newton, generale) ;
  * phases immobiles : fenetre de 0,5 s ou l'ecart-type de |F| est < 1 % du poids ;
  * c_z, selon la variante :
      - integ     : double integration, c(0) et c'(0) pris sur la mocap (oracle), sans autre mesure ;
      - zupt      : c' = 0 aux phases immobiles ; c_z(0) pris sur la mocap (oracle) ;
      - zupt_stand: c' = 0 et c_z = h_debout(beta) aux phases immobiles, sans aucune mocap. h_debout = hauteur du
        CoM au-dessus des marqueurs de semelle, modele aux angles nuls, + 3 cm de marqueur. A priori de tache
        (« immobile => debout ») : faux si le sujet s'arrete en position basse ;
  * c_x, c_y (sauf integ) : droite d'action du torseur, c x F = M_O - L_G' ~ M_O, donc
        c_x = (c_z F_x - M_y) / F_z,   c_y = (M_x + c_z F_y) / F_z
    avec le c_z de la variante (exact si L_G' = 0 ; sigma 1 cm), plus c' = 0 aux phases immobiles ;
  * moment cinetique : L_G' = M_O - c x F, avec le c de zupt_stand, integre avec L_G = 0 aux phases immobiles.

Diagnostic par mouvement : entre deux phases immobiles, double integration de F / m + g a partir de c et c' de la
mocap au debut du mouvement ; erreur au point bas et a la fin. Mesure ce que les forces disent des deplacements du
CoM, independamment de l'ancrage de la hauteur absolue.

Sorties : results/centroidal/centroidal_from_grfm.csv, centroidal_segments.csv, centroidal_from_grfm.md, et une
figure par sujet (<Sujet>_com.png).

Usage: python analysis/centroidal_from_grfm.py [--subjects Christine Maria]
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pinocchio as pin  # noqa: E402
from scipy.ndimage import label  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "visualization")]
from paths import REAL_REFS, RESULTS, URDF_DIR  # noqa: E402
from viz_synth_bilateral import load_model, normalize_quat  # noqa: E402

SUBJECTS = ["Christine", "Jovana", "Jeremy", "Maria", "Serge", "Subject1", "Vincent"]
G = 9.81
SOLE = ["L_calc_study", "L_toe_study", "L_5meta_study", "r_calc_study", "r_toe_study", "r_5meta_study"]
MARKER_HEIGHT = 0.03  # m, hauteur typique d'un marqueur de semelle au-dessus du sol
VARIANTS = ("integ", "zupt", "zupt_stand")
MIN_SEGMENT = 0.5     # s, duree minimale d'un mouvement pour le diagnostic par mouvement


def reference(model, q, dt):
    """c (T, 3) et L_G (T, 3) de la mocap ; vitesses par differences finies sur la variete."""
    data = model.createData()
    T = len(q)
    v = np.zeros((T, model.nv))
    for t in range(1, T - 1):
        v[t] = pin.difference(model, q[t - 1], q[t + 1]) / (2 * dt)
    v[0], v[-1] = v[1], v[-2]
    c, L = np.zeros((T, 3)), np.zeros((T, 3))
    for t in range(T):
        c[t] = pin.centerOfMass(model, data, q[t])
        L[t] = pin.computeCentroidalMomentum(model, data, q[t], v[t]).angular
    return c, L


def standing_height(model):
    """Hauteur du CoM au-dessus des marqueurs de semelle, modele aux angles nuls, le long de l'axe pieds -> C7."""
    data = model.createData()
    q0 = pin.neutral(model)
    pin.framesForwardKinematics(model, data, q0)
    sole = np.mean([data.oMf[model.getFrameId(n)].translation for n in SOLE], axis=0)
    c7 = data.oMf[model.getFrameId("C7_study")].translation
    u = (c7 - sole) / np.linalg.norm(c7 - sole)
    return float((pin.centerOfMass(model, data, q0) - sole) @ u) + MARKER_HEIGHT


def static_mask(F, weight, dt, win=0.5, tol=0.01):
    n = max(int(round(win / dt)), 2)
    s = pd.Series(np.linalg.norm(F, axis=1)).rolling(n, center=True, min_periods=n // 2).std().to_numpy()
    return s < tol * weight


def rts(a, dt, meas, x0, P0, sa=0.05, sb=1e-3):
    """Lisseur RTS, etat [c, c', b], c'' = a - b. meas : liste de (H (3,), valeurs (T,) avec NaN, sigma).

    Renvoie c lisse et son ecart-type."""
    T = len(a)
    Fm = np.array([[1, dt, -dt ** 2 / 2], [0, 1, -dt], [0, 0, 1]])
    B = np.array([dt ** 2 / 2, dt, 0])
    Q = sa ** 2 * np.outer(B, B) + np.diag([0, 0, sb ** 2 * dt])
    xs, Ps, xp, Pp = np.zeros((T, 3)), np.zeros((T, 3, 3)), np.zeros((T, 3)), np.zeros((T, 3, 3))
    x, P = np.asarray(x0, float), np.asarray(P0, float)
    for t in range(T):
        if t:
            x, P = Fm @ x + B * a[t - 1], Fm @ P @ Fm.T + Q
        xp[t], Pp[t] = x, P
        for H, y, s in meas:
            if np.isfinite(y[t]):
                S = H @ P @ H + s ** 2
                K = P @ H / S
                x = x + K * (y[t] - H @ x)
                P = P - np.outer(K, H @ P)
        xs[t], Ps[t] = x, P
    for t in range(T - 2, -1, -1):
        C = Ps[t] @ Fm.T @ np.linalg.inv(Pp[t + 1])
        xs[t] = xs[t] + C @ (xs[t + 1] - xp[t + 1])
        Ps[t] = Ps[t] + C @ (Ps[t + 1] - Pp[t + 1]) @ C.T
    return xs[:, 0], np.sqrt(Ps[:, 0, 0])


def estimate(W, m, static, dt, variant, c_ref, h_stand):
    F, M = W[:, :3], W[:, 3:]
    acc = F / m + np.array([0, 0, -G])
    pos, vel = np.array([1., 0, 0]), np.array([0., 1, 0])
    zupt = np.where(static, 0.0, np.nan)
    if variant == "integ":
        x0z, P0z, mz = [c_ref[0, 2], 0, 0], np.diag([1e-6, 1e-6, 1e-6]), []
    elif variant == "zupt":
        x0z, P0z, mz = [c_ref[0, 2], 0, 0], np.diag([1e-6, 1e-2, 0.05 ** 2]), [(vel, zupt, 0.01)]
    else:
        x0z, P0z = [h_stand, 0, 0], np.diag([0.1 ** 2, 1e-2, 0.05 ** 2])
        mz = [(vel, zupt, 0.01), (pos, np.where(static, h_stand, np.nan), 0.01)]
    c, sig = np.zeros((len(F), 3)), np.zeros((len(F), 3))
    c[:, 2], sig[:, 2] = rts(acc[:, 2], dt, mz, x0z, P0z)
    if variant == "integ":
        for k in range(2):
            c[:, k], sig[:, k] = rts(acc[:, k], dt, [], [c_ref[0, k], 0, 0], np.diag([1e-6] * 3))
    else:
        cz = c[:, 2]
        line = {0: (cz * F[:, 0] - M[:, 1]) / F[:, 2], 1: (M[:, 0] + cz * F[:, 1]) / F[:, 2]}
        for k in range(2):
            c[:, k], sig[:, k] = rts(acc[:, k], dt, [(pos, line[k], 0.01), (vel, zupt, 0.01)],
                                     [line[k][0], 0, 0], np.diag([1.0, 1.0, 0.05]))
    return c, sig


def angular_momentum(W, c, static, dt):
    F, M = W[:, :3], W[:, 3:]
    Ldot = M - np.cross(c, F)
    zero = np.where(static, 0.0, np.nan)
    L = np.zeros_like(c)
    for k in range(3):
        L[:, k], _ = rts(Ldot[:, k], dt, [(np.array([1., 0, 0]), zero, 0.05)], [0, 0, 0],
                         np.diag([1.0, 1e-2, 1e-2]), sa=0.5)
    return L


def segments(W, m, static, dt, c_ref, s):
    """Double integration de F_z / m - g sur chaque mouvement, depuis l'etat mocap au debut du mouvement."""
    az = W[:, 2] / m - G
    lab, n = label(~static)
    rows = []
    for k in range(1, n + 1):
        idx = np.where(lab == k)[0]
        if len(idx) * dt < MIN_SEGMENT or idx[0] == 0 or idx[-1] == len(az) - 1:
            continue
        i0 = idx[0]
        v = (c_ref[i0 + 1, 2] - c_ref[i0 - 1, 2]) / (2 * dt) + np.cumsum(az[idx]) * dt
        p = c_ref[i0, 2] + np.cumsum(v) * dt
        ref = c_ref[idx, 2]
        rows.append(dict(subject=s, t0=i0 * dt, duration=len(idx) * dt, excursion=ref.max() - ref.min(),
                         err_bottom=p.min() - ref.min(), err_end=p[-1] - ref[-1]))
    return rows


def metrics(est, ref):
    e = est - ref
    rows = {}
    for k, ax in enumerate("xyz"):
        r, p = ref[:, k], est[:, k]
        slope = np.polyfit(r - r.mean(), p - p.mean(), 1)[0] if r.std() > 0 else np.nan
        rows.update({f"rmse_{ax}": np.sqrt((e[:, k] ** 2).mean()), f"bias_{ax}": e[:, k].mean(),
                     f"rmse_centered_{ax}": (e[:, k] - e[:, k].mean()).std(),
                     f"cc_{ax}": np.corrcoef(r, p)[0, 1], f"slope_{ax}": slope, f"ref_std_{ax}": r.std()})
    return rows


def run(s, out):
    model, _, _ = load_model(URDF_DIR / f"{s}_scaled.urdf")
    path, = sorted(REAL_REFS.glob(f"{s}_*_reference.npz"))
    z = np.load(path)
    q, W, dt = normalize_quat(z["q"].astype(float)), z["wrench_measured_world"].astype(float), float(z["dt"])
    c_ref, L_ref = reference(model, q, dt)
    m = W[:, 2].mean() / G
    static = static_mask(W[:, :3], m * G, dt)
    h = standing_height(model)
    rows, est = [], {}
    for variant in VARIANTS:
        c, sig = estimate(W, m, static, dt, variant, c_ref, h)
        est[variant] = c
        cover = (np.abs(c - c_ref) <= 2 * np.maximum(sig, 1e-9)).mean(0)
        rows.append(dict(subject=s, quantity="c", variant=variant, mass_grfm=m,
                         mass_urdf=pin.computeTotalMass(model), static_frac=static.mean(), duration_s=len(q) * dt,
                         h_stand=h, h_ref_static=c_ref[static, 2].mean() if static.any() else np.nan,
                         **metrics(c, c_ref), **{f"cover2sigma_{a}": cover[k] for k, a in enumerate("xyz")}))
    L = angular_momentum(W, est["zupt_stand"], static, dt)
    rows.append(dict(subject=s, quantity="L_G", variant="zupt_stand", **metrics(L, L_ref)))
    seg = segments(W, m, static, dt, c_ref, s)

    t = np.arange(len(q)) * dt
    fig, axs = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    for k, ax in zip((2, 1, 0), axs):
        ax.plot(t, c_ref[:, k], "k", lw=1.5, label="mocap")
        for v, col in zip(est, ("tab:red", "tab:orange", "tab:blue")):
            ax.plot(t, est[v][:, k], color=col, lw=1, label=v)
        ax.set_ylabel(f"c_{'xyz'[k]} (m)")
        lo, hi = c_ref[:, k].min() - (.15 if k == 2 else .05), c_ref[:, k].max() + (.15 if k == 2 else .05)
        ax.set_ylim(lo, hi)
        if k == 2:
            ax.fill_between(t, lo, hi, where=static, color="0.9", label="immobile (detecte)")
    axs[0].legend(ncol=5, fontsize=8)
    axs[-1].set_xlabel("t (s)")
    fig.suptitle(f"{s}: centre de masse, mocap vs GRFM")
    fig.tight_layout()
    fig.savefig(out / f"{s}_com.png", dpi=110)
    plt.close(fig)
    r = rows[2]
    print(f"{s:9s} m_grfm {m:.1f} m_urdf {r['mass_urdf']:.1f} static {r['static_frac']:.0%} "
          f"h {h:.3f} vs {r['h_ref_static']:.3f} | zupt_stand cm: x {100 * r['rmse_x']:.1f} y {100 * r['rmse_y']:.1f} "
          f"z {100 * r['rmse_z']:.1f} (centered {100 * r['rmse_centered_z']:.1f}, cc {r['cc_z']:.3f})", flush=True)
    return rows, seg


def md(df, seg):
    c = df[df.quantity == "c"]
    lines = ["| variant | axis | RMSE (cm) | bias (cm) | RMSE without bias (cm) | CC | slope | mocap std (cm) | "
             "within 2σ |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for v, g in c.groupby("variant", sort=False):
        for a in "xyz":
            lines.append(f"| {v} | {a} | {100 * g[f'rmse_{a}'].mean():.2f} | {100 * g[f'bias_{a}'].mean():+.2f} | "
                         f"{100 * g[f'rmse_centered_{a}'].mean():.2f} | {g[f'cc_{a}'].mean():.3f} | "
                         f"{g[f'slope_{a}'].mean():.2f} | {100 * g[f'ref_std_{a}'].mean():.2f} | "
                         f"{g[f'cover2sigma_{a}'].mean():.0%} |")
    zs = c[c.variant == "zupt_stand"]
    sub = ["| subject | duration (s) | mass GRFM (kg) | mass URDF (kg) | still (%) | h_stand (m) | mocap c_z still (m) | "
           "x (cm) | y (cm) | z (cm) | z without bias (cm) | CC z |", "|---|" + "---:|" * 11]
    for _, r in zs.iterrows():
        sub.append(f"| {r.subject} | {r.duration_s:.0f} | {r.mass_grfm:.1f} | {r.mass_urdf:.1f} | {100 * r.static_frac:.0f} | "
                   f"{r.h_stand:.3f} | {r.h_ref_static:.3f} | {100 * r.rmse_x:.1f} | {100 * r.rmse_y:.1f} | "
                   f"{100 * r.rmse_z:.1f} | {100 * r.rmse_centered_z:.1f} | {r.cc_z:.3f} |")
    sl = ["| subject | movements | mean excursion (cm) | abs err at bottom, median (cm) | max (cm) | "
          "abs err at end, median (cm) | max (cm) |", "|---|---:|---:|---:|---:|---:|---:|"]
    for s, g in list(seg.groupby("subject", sort=False)) + [("**all**", seg)]:
        sl.append(f"| {s} | {len(g)} | {100 * g.excursion.mean():.1f} | {100 * g.err_bottom.abs().median():.1f} | "
                  f"{100 * g.err_bottom.abs().max():.1f} | {100 * g.err_end.abs().median():.1f} | "
                  f"{100 * g.err_end.abs().max():.1f} |")
    L = df[df.quantity == "L_G"]
    ll = ["| axis | RMSE (kg m²/s) | mocap std (kg m²/s) | CC |", "|---|---:|---:|---:|"]
    for a in "xyz":
        ll.append(f"| {a} | {L[f'rmse_{a}'].mean():.3f} | {L[f'ref_std_{a}'].mean():.3f} | {L[f'cc_{a}'].mean():.2f} |")
    return f"""# Centroidal state from the GRFM alone (experiment 2)

Script: `analysis/centroidal_from_grfm.py`. Real trials of the 7 subjects (whole trial). Reference = centre of mass
and centroidal angular momentum computed with Pinocchio from the measured kinematics and the subject's scaled URDF.
Estimate = RTS smoother on the total measured wrench, mass = mean F_z / g. Variants (see the script docstring):

- `integ`: double integration of F / m + g, initial position and velocity from the mocap (oracle);
- `zupt`: zero velocity on detected still phases; initial c_z from the mocap (oracle); x, y from the line of action;
- `zupt_stand`: zero velocity and c_z = h_stand(β) on still phases; **no mocap at all**; x, y from the line of
  action. "Still ⇒ standing" is a task prior, wrong when the subject pauses low.

Means over subjects. "within 2σ" = share of frames where the error is below twice the smoother's standard deviation
(95 % if calibrated).

## Centre of mass

{chr(10).join(lines)}

## Per subject, `zupt_stand`

{chr(10).join(sub)}

## Per movement: what the forces say about the displacements

Each movement between two still phases (≥ {MIN_SEGMENT} s) is integrated on its own, from the mocap position and
velocity at its start. Error of the integrated c_z at the lowest point and at the end of the movement.

{chr(10).join(sl)}

## Centroidal angular momentum (`zupt_stand`)

{chr(10).join(ll)}
"""


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--subjects", nargs="+", default=SUBJECTS, choices=SUBJECTS)
    p.add_argument("--out", type=Path, default=RESULTS / "centroidal")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows, seg = [], []
    for s in args.subjects:
        r, g = run(s, args.out)
        rows += r; seg += g
    df, seg = pd.DataFrame(rows), pd.DataFrame(seg)
    df.to_csv(args.out / "centroidal_from_grfm.csv", index=False, float_format="%.5f")
    seg.to_csv(args.out / "centroidal_segments.csv", index=False, float_format="%.5f")
    text = md(df, seg)
    (args.out / "centroidal_from_grfm.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
