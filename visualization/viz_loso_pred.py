"""Visualise dans meshcat la prediction du FM causal LOSO face a la reference reelle d'un sujet test.

Deux humains semi-transparents (URDF du sujet):
  - reference reelle (q mesure): gris FONCE, avec CoP et forces de chaque pied
    (pied gauche orange, pied droit bleu, total vert, comme viz_synth_bilateral.py);
  - prediction du modele: BLEU, sans forces.

Le modele ne predit que les 29 angles articulaires: par defaut la base flottante (position
et orientation du bassin) de la prediction est celle de la reference, et seule la posture
differe. Comme les erreurs d'angles s'accumulent le long des jambes, les pieds predits
glissent alors et passent sous le sol. Avec --anchor-feet, le bassin predit est deplace
(rotation + translation rigides, a chaque frame) pour que ses pieds collent au mieux a
ceux de la reference: les angles ne changent pas, on compare les postures pieds au sol.

Les predictions viennent de l'evaluation finale du fold LOSO:
    results/fm_causal_bilateral/loso_<sujet>/window_<W>/predictions_<Sujet>_real.npz
(essai reel complet, a partir de la frame 199). Aucune inference n'est relancee.

Exemples (depuis la racine du repo, env lstm_env):
    python visualization/viz_loso_pred.py --subject Christine
    python visualization/viz_loso_pred.py --subject Christine --tag loso_mixed   # run entraine sur le melange
    python visualization/viz_loso_pred.py --subject Christine --tag loso_bilstm --results results/lstm_bilateral --window 40
    python visualization/viz_loso_pred.py --subject Jeremy --shift 0.8      # cote a cote
    python visualization/viz_loso_pred.py --subject Jeremy --anchor-feet    # pieds recales
    python visualization/viz_loso_pred.py --subject Jeremy --ik feet_com    # bassin estime par IK (ik_posthoc.py)
    python visualization/viz_loso_pred.py --subject Maria --start 20 --end 30 --speed 0.5
    python visualization/viz_loso_pred.py --subject Serge --pelvis          # modele loso_pelvis: bassin predit
    python visualization/viz_loso_pred.py --subject Serge --pelvis --ik feet_com   # modele loso_pelvis + IK
    python visualization/viz_loso_pred.py --subject Serge --ik feet_com --grfm-feet # IK, pieds estimes des GRFM

Avec --pelvis, les predictions viennent du fold loso_pelvis_<sujet> (train_fm_causal_bilateral.py
--predict-pelvis): angles ET bassin predits. Le modele predit la hauteur du bassin et sa verticale
(roulis + tangage); la position horizontale (x, y) et le lacet, non observables depuis les GRFM,
restent ceux de la reference.
"""
import argparse
import sys
import time
from pathlib import Path

import meshcat
import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / "analysis")]
from paths import FM_BILATERAL, REAL_REFS  # noqa: E402
from train_linear_christine_npz import NPZ_TO_CANONICAL  # noqa: E402
from viz_synth_bilateral import REAL, URDF_DIR, Scene, load_model, normalize_quat  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RESULTS = FM_BILATERAL
SUBJECTS = ["Christine", "Jovana", "Jeremy", "Maria", "Serge", "Subject1", "Vincent"]
PRED = dict(rgb=(0.15, 0.49, 0.88), left=0xFFAA44, right=0x4D94FF, total=0x66DD66)


def pelvis_from_prediction(q_ref, pelvis_pred):
    """Base flottante predite: hauteur et verticale du modele, x/y et lacet de la reference.

    pelvis_pred = (hauteur, g_x, g_y, g_z) avec g = R^T e_z la verticale dans le repere du bassin. On prend
    R_pred = R_ref @ A, A la rotation minimale qui envoie g_pred sur g_ref: alors R_pred^T e_z = g_pred et le
    lacet reste au plus pres de celui de la reference.
    """
    import pinocchio as pin
    q = q_ref.copy()
    q[:, 2] = pelvis_pred[:, 0]
    for i in range(len(q)):
        quat = pin.Quaternion(q_ref[i, 6], *q_ref[i, 3:6]).normalized()
        r_ref = quat.toRotationMatrix()
        g_ref, g_pred = r_ref.T[:, 2], pelvis_pred[i, 1:] / np.linalg.norm(pelvis_pred[i, 1:])
        a = pin.Quaternion.FromTwoVectors(g_pred, g_ref).toRotationMatrix()
        q[i, 3:7] = pin.Quaternion(r_ref @ a).coeffs()  # (x, y, z, w)
    return q


def load(subject, window, pelvis=False, tag=None, results=None):
    tag = tag or ("loso_pelvis" if pelvis else "loso")
    pred_path = (results or RESULTS) / f"{tag}_{subject.lower()}" / f"window_{window}" / f"predictions_{subject}_real.npz"
    ref_path, = sorted(REAL_REFS.glob(f"{subject}_*_reference.npz"))
    with np.load(pred_path) as p, np.load(ref_path) as r:
        frames = p["frames"]
        q_ref = r["q"][frames].astype(float)
        # angles predits (ordre canonique) -> ordre du npz / URDF; base flottante de la reference
        q_pred = q_ref.copy()
        q_pred[:, 7 + np.asarray(NPZ_TO_CANONICAL)] = p["q_pred"]
        if pelvis:
            q_pred[:, :7] = pelvis_from_prediction(q_ref, p["pelvis_pred"])[:, :7]
        err = np.abs(q_ref[:, 7 + np.asarray(NPZ_TO_CANONICAL)] - p["q_ref"]).max()
        assert err < 1e-4, f"q_ref des predictions et de la reference different ({err:.2e} rad)"
        ref = {k: r[k][frames].astype(float) for k in
               ("grfm_left_origin_world", "grfm_right_origin_world", "p_left_world", "p_right_world")}
        dt = float(r["dt"])
    return pred_path, ref_path, frames, q_ref, q_pred, ref, dt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subject", default="Christine", choices=SUBJECTS, help="sujet test (fold LOSO)")
    ap.add_argument("--window", type=int, default=100)
    ap.add_argument("--shift", type=float, default=0.0,
                    help="decale la prediction de N m selon x monde (0 = superposes)")
    ap.add_argument("--anchor-feet", action="store_true",
                    help="recale le bassin predit pour poser ses pieds sur ceux de la reference "
                         "(transformation rigide, voir eval_loso_fk.anchor_base)")
    ap.add_argument("--ik", choices=["feet", "feet_com", "feet_com_init", "feet_com_prior"], default=None,
                    help="affiche la prediction corrigee par ik_posthoc.py (bassin estime + angles ajustes); "
                         "avec --pelvis, l'IK lancee sur le modele loso_pelvis (ik_posthoc.py --pelvis)")
    ap.add_argument("--pelvis", action="store_true",
                    help="modele loso_pelvis: bassin predit (hauteur + roulis/tangage), x/y et lacet de la reference")
    ap.add_argument("--grfm-feet", action="store_true",
                    help="avec --ik: IK dont les pieds sont estimes depuis les GRFM (ik_posthoc.py --feet-from-grfm), "
                         "sans aucune cinematique de reference du sujet")
    ap.add_argument("--alpha", type=float, default=0.4, help="opacite des humains")
    ap.add_argument("--no-forces", action="store_true", help="n'affiche pas les forces de la reference")
    ap.add_argument("--speed", type=float, default=1.0, help="vitesse de lecture (1 = temps reel)")
    ap.add_argument("--start", type=float, default=0.0, help="debut (s, temps de l'essai)")
    ap.add_argument("--end", type=float, default=None, help="fin (s)")
    ap.add_argument("--step", type=int, default=2, help="affiche une frame sur N")
    ap.add_argument("--force-scale", type=float, default=0.001, help="m par N pour les fleches")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--no-open", action="store_true")
    ap.add_argument("--tag", default=None, help="run lu : <tag>_<sujet> (ex. loso_mixed, loso_bilstm)")
    ap.add_argument("--results", type=Path, default=None,
                    help="dossier des runs (defaut results/fm_causal_bilateral ; ex. results/lstm_bilateral)")
    args = ap.parse_args()

    if args.grfm_feet and not args.ik:
        ap.error("--grfm-feet s'utilise avec --ik")
    if args.pelvis and args.anchor_feet:
        ap.error("--pelvis est incompatible avec --anchor-feet (il remplace le bassin)")
    pred_path, ref_path, frames, q_ref, q_pred, ref, dt = load(args.subject, args.window, args.pelvis, args.tag, args.results)
    model, collision, visual = load_model(URDF_DIR / f"{args.subject}_scaled.urdf")
    assert model.nq == q_ref.shape[1], f"nq modele {model.nq} != q {q_ref.shape[1]}"
    q_ref, q_pred = normalize_quat(q_ref), normalize_quat(q_pred)
    if args.ik:
        ik_path = pred_path.parent / f"ik_{args.ik}{'_grfmfeet' if args.grfm_feet else ''}.npz"
        if not ik_path.exists():
            raise FileNotFoundError(f"{ik_path}: lancer d'abord python analysis/ik_posthoc.py"
                                    + (" --pelvis" if args.pelvis else "")
                                    + (" --feet-from-grfm" if args.grfm_feet else ""))
        with np.load(ik_path) as z:
            assert np.array_equal(z["frames"], frames)
            q_pred = normalize_quat(z["q"].astype(float))
        print(f"prediction apres IK ({args.ik}): bassin estime, sans la cinematique de reference; pieds "
              + ("estimes depuis les GRFM" if args.grfm_feet else "calibres sur la mocap (1re seconde)"))
    elif args.anchor_feet:
        from eval_loso_fk import anchor_base, contact_flags  # import local: eval_loso_fk importe ce module
        q_pred, resid = anchor_base(model, q_pred, q_ref, contact_flags(ref))
        print(f"bassin predit recale sur les pieds de la reference (residu moyen {resid.mean() * 100:.1f} cm)")
    if args.pelvis and not args.ik:
        import pinocchio as pin
        dz = (q_pred[:, 2] - q_ref[:, 2]) * 100
        tilt = [np.degrees(np.linalg.norm(pin.log3(
            pin.Quaternion(a[6], *a[3:6]).toRotationMatrix().T @ pin.Quaternion(b[6], *b[3:6]).toRotationMatrix())))
            for a, b in zip(q_ref, q_pred)]
        print(f"bassin predit: hauteur RMSE {np.sqrt((dz ** 2).mean()):.1f} cm (biais {dz.mean():+.1f} cm), "
              f"inclinaison {np.mean(tilt):.1f} deg en moyenne")
    q_pred[:, 0] += args.shift
    rmse = np.degrees(np.sqrt(((q_pred[:, 7:] - q_ref[:, 7:]) ** 2).mean(0))).mean()  # moyenne des RMSE par DDL
    print(f"reference (gris fonce): {ref_path.relative_to(REPO)}")
    print(f"prediction (bleu):      {pred_path.relative_to(REPO)}  | RMSE 29 DDL {rmse:.1f} deg")
    print(f"frames {frames[0]}-{frames[-1]} ({len(frames) * dt:.1f} s); base flottante = "
          + (f"IK {args.ik}" if args.ik else "predite (hauteur + inclinaison)" if args.pelvis else "recalee sur les pieds" if args.anchor_feet else "reference"))

    viewer = meshcat.Visualizer()
    if not args.no_open:
        viewer.open()
    viewer.delete()
    viewer["/Background"].set_property("top_color", [1, 1, 1])
    viewer["/Background"].set_property("bottom_color", [1, 1, 1])

    common = dict(alpha=args.alpha, force_scale=args.force_scale)
    zeros = np.zeros_like(ref["grfm_left_origin_world"])  # pas de CoP ni de force pour la prediction
    nan = np.full_like(ref["p_left_world"], np.nan)
    scenes = [
        Scene(viewer, "real", model, collision, visual, q_ref,
              ref["grfm_left_origin_world"], ref["grfm_right_origin_world"],
              ref["p_left_world"], ref["p_right_world"], REAL, forces=not args.no_forces, **common),
        Scene(viewer, "pred", model, collision, visual, q_pred,
              zeros, zeros, nan, nan, PRED, forces=False, **common),
    ]

    t = frames * dt
    i0 = int(np.searchsorted(t, args.start))
    i1 = len(t) if args.end is None else int(np.searchsorted(t, args.end))
    period = dt * args.step / args.speed
    print("Ctrl+C pour arreter.")
    try:
        while True:
            for i in range(i0, i1, args.step):
                t0 = time.perf_counter()
                for s in scenes:
                    s.show(i)
                if i % 100 < args.step:
                    print(f"\r t = {t[i]:6.2f} s / {t[-1]:.1f} s", end="", flush=True)
                time.sleep(max(0.0, period - (time.perf_counter() - t0)))
            if not args.loop:
                break
    except KeyboardInterrupt:
        pass
    print()


if __name__ == "__main__":
    main()
