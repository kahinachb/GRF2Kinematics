"""Visualiseur meshcat d'un essai AddBiomechanics (.b3d) : modele, marqueurs et GRF sous chaque pied (#17).

Affiche, anime dans le navigateur (barre de lecture meshcat) :
  * le modele cinematique mis a l'echelle (mannequin 3D volumique semi-transparent par defaut : bassin, tronc, tete,
    cuisses, tibias, pieds, bras, mains orientes selon la FK de chaque corps ; --stick pour le squelette filaire) ;
  * les marqueurs mesures (rouge) et les marqueurs du modele (bleu) ;
  * par corps en contact (calcn_r, calcn_l, parfois pelvis) : le CoP (sphere noire) et la force (fleche, longueur
    --force-scale m par poids du corps). Fleche verte si les GRF de la frame sont fiables (getMissingGRF ==
    notMissingGRF), orange sinon ;
  * le centre de masse (sphere violette) ;
  * avec --converted <npz> : la force recalculee depuis les GRFM converties dans le repere du pied (fleche bleue,
    partant du point de sa ligne d'action dans le plan du pied). Elle doit etre portee par la meme droite que la
    fleche verte ;
  * avec --pred <npz> : superpose le squelette predit en bleu (angles predits, bassin de la reference) ; --pred-offset
    permet de le decaler cote a cote.
Repere : AddBiomechanics a y vertical ; la scene est tournee pour avoir z vertical (sol = grille meshcat).

Environnement : nimblephysics + meshcat, numpy < 2 (nimblephysics plante avec numpy 2), par ex. addb_env.
  python visualization/viz_addb.py DATA/AddBiomechanics/test/With_Arm/Uhlrich2023_Formatted_With_Arm/subject10/subject10.b3d
  python visualization/viz_addb.py <fichier.b3d> --trial squats1 --pass dynamics --stride 2
  python visualization/viz_addb.py <fichier.b3d> --trial 74 --pred results/fm_addb/baseline/pred.npz --no-markers --live
  python visualization/viz_addb.py <fichier.b3d> --trial squats1 --live      # lecture en boucle, sans menu
Sans --trial : liste les essais et affiche le premier.
"""
import argparse
import time
from pathlib import Path

import meshcat
import meshcat.geometry as g
import meshcat.transformations as tf
import nimblephysics as nimble
import numpy as np
from meshcat.animation import Animation

PASSES = {"kinematics": nimble.biomechanics.ProcessingPassType.KINEMATICS,
          "lowpass": nimble.biomechanics.ProcessingPassType.LOW_PASS_FILTER,
          "dynamics": nimble.biomechanics.ProcessingPassType.DYNAMICS}
VALID = nimble.biomechanics.MissingGRFReason.notMissingGRF
Y_UP_TO_Z_UP = tf.rotation_matrix(np.pi / 2, [1, 0, 0])
HIDDEN = tf.translation_matrix([0, 0, -100])  # hors champ


def segment(a, b, radius=1.0):
    """Transformation d'un cylindre meshcat (axe y, hauteur 1, centre a l'origine) vers le segment [a, b]."""
    d = b - a
    n = np.linalg.norm(d)
    if n < 1e-9:
        return HIDDEN
    y = d / n
    x = np.cross(y, [0, 0, 1.0]) if abs(y[2]) < 0.9 else np.cross(y, [1.0, 0, 0])
    x /= np.linalg.norm(x)
    z = np.cross(x, y)
    T = np.eye(4)
    T[:3, :3] = np.c_[x * radius, y * n, z * radius]
    T[:3, 3] = (a + b) / 2
    return T


def mat(color, opacity=1.0):
    return g.MeshLambertMaterial(color=color, opacity=opacity, transparent=opacity < 1)


def build_mannequin_specs(skel, bodies):
    """Construit les primitives 3D (corps, nom_piece, geometrie, T_local) depuis la pose neutre q=0 du squelette."""
    saved = np.array(skel.getPositions(), dtype=float)
    skel.setPositions(np.zeros(skel.getNumDofs()))
    by_name = {b.getName(): (i, b) for i, b in enumerate(bodies)}
    world = {b.getName(): np.array(b.getWorldTransform().matrix(), dtype=float) for b in bodies}

    def local_pos(parent_name, child_name):
        Tp, Tc = world[parent_name], world[child_name]
        return np.linalg.inv(Tp)[:3, :3] @ (Tc[:3, 3] - Tp[:3, 3])

    specs = []  # liste de (body_idx, part_name, geometry, T_local)

    if "pelvis" in by_name:
        idx, _ = by_name["pelvis"]
        hr = local_pos("pelvis", "femur_r") if "femur_r" in by_name else np.array([0.0, -0.07, 0.09])
        hl = local_pos("pelvis", "femur_l") if "femur_l" in by_name else np.array([0.0, -0.07, -0.09])
        tr = local_pos("pelvis", "torso") if "torso" in by_name else np.array([-0.05, 0.08, 0.0])
        width = max(0.22, abs(hr[2] - hl[2]) + 0.09)
        height = max(0.14, abs(tr[1] - 0.5 * (hr[1] + hl[1])) + 0.05)
        center = np.array([0.5 * (tr[0] + 0.5 * (hr[0] + hl[0])), 0.5 * (tr[1] + 0.5 * (hr[1] + hl[1])), 0.0])
        specs.append((idx, "pelvis_box", g.Box([0.16, height, width]), tf.translation_matrix(center)))

    if "torso" in by_name:
        idx, _ = by_name["torso"]
        if "humerus_r" in by_name and "humerus_l" in by_name:
            sr, sl = local_pos("torso", "humerus_r"), local_pos("torso", "humerus_l")
            y_sh = 0.5 * (sr[1] + sl[1])
            w_sh = max(0.24, abs(sr[2] - sl[2]) * 0.85)
            x_sh = 0.5 * (sr[0] + sl[0])
        else:
            y_sh, w_sh, x_sh = 0.42, 0.30, 0.0
        specs.append((idx, "torso_box", g.Box([0.20, max(0.30, y_sh + 0.04), w_sh]),
                      tf.translation_matrix([x_sh, 0.5 * y_sh, 0.0])))
        specs.append((idx, "neck", g.Cylinder(1.0, 0.048),
                      segment(np.array([x_sh, y_sh + 0.01, 0.0]), np.array([x_sh, y_sh + 0.11, 0.0]))))
        specs.append((idx, "head", g.Sphere(0.10), tf.translation_matrix([x_sh + 0.01, y_sh + 0.19, 0.0])))

    for side in ("r", "l"):
        fem, tib = f"femur_{side}", f"tibia_{side}"
        tal, cal, toe = f"talus_{side}", f"calcn_{side}", f"toes_{side}"
        if fem in by_name and tib in by_name:
            idx, _ = by_name[fem]
            p_knee = local_pos(fem, tib)
            specs.append((idx, f"hip_{side}", g.Sphere(0.058), np.eye(4)))
            specs.append((idx, f"thigh_{side}", g.Cylinder(1.0, 0.065), segment(np.zeros(3), p_knee)))
            specs.append((idx, f"knee_{side}", g.Sphere(0.050), tf.translation_matrix(p_knee)))
        if tib in by_name:
            idx, _ = by_name[tib]
            child = tal if tal in by_name else (cal if cal in by_name else None)
            if child is not None:
                p_ank = local_pos(tib, child)
                specs.append((idx, f"shank_{side}", g.Cylinder(1.0, 0.046), segment(np.zeros(3), p_ank)))
                specs.append((idx, f"ankle_{side}", g.Sphere(0.038), tf.translation_matrix(p_ank)))
        if cal in by_name:
            idx, _ = by_name[cal]
            p_toe = local_pos(cal, toe) if toe in by_name else np.array([0.18, 0.0, 0.0])
            foot_len = max(0.20, abs(p_toe[0]) + 0.07)
            specs.append((idx, f"foot_{side}", g.Box([foot_len, 0.065, 0.09]),
                          tf.translation_matrix([0.5 * p_toe[0] + 0.015, 0.032, 0.0])))

        hum, uln, hnd = f"humerus_{side}", f"ulna_{side}", f"hand_{side}"
        if hum in by_name and uln in by_name:
            idx, _ = by_name[hum]
            p_elb = local_pos(hum, uln)
            specs.append((idx, f"shoulder_{side}", g.Sphere(0.048), np.eye(4)))
            specs.append((idx, f"upperarm_{side}", g.Cylinder(1.0, 0.040), segment(np.zeros(3), p_elb)))
            specs.append((idx, f"elbow_{side}", g.Sphere(0.036), tf.translation_matrix(p_elb)))
        if uln in by_name and hnd in by_name:
            idx, _ = by_name[uln]
            p_wri = local_pos(uln, hnd)
            specs.append((idx, f"forearm_{side}", g.Cylinder(1.0, 0.032), segment(np.zeros(3), p_wri)))
        if hnd in by_name:
            idx, _ = by_name[hnd]
            specs.append((idx, f"hand_{side}", g.Box([0.075, 0.14, 0.030]),
                          tf.translation_matrix([0.0, -0.07, 0.0])))

    skel.setPositions(saved)
    return specs


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("b3d")
    p.add_argument("--trial", default=None, help="nom d'origine (ex. squats1) ou indice")
    p.add_argument("--pass", dest="pass_", default="kinematics", choices=PASSES)
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--max-frames", type=int, default=3000)
    p.add_argument("--stride", type=int, default=2, help="une frame affichee toutes les N")
    p.add_argument("--force-scale", type=float, default=1.0, help="longueur de fleche (m) pour 1 poids du corps")
    p.add_argument("--no-markers", action="store_true")
    p.add_argument("--stick", action="store_true",
                   help="afficher le squelette filaire simple au lieu du mannequin cinematique 3D")
    p.add_argument("--converted", type=Path, default=None,
                   help=".npz de convert_addbiomechanics.py pour cet essai : fleche bleue recalculee depuis les GRFM "
                        "dans le repere du pied (doit etre alignee avec la fleche verte)")
    p.add_argument("--pred", type=Path, nargs="+", default=None,
                   help="un ou plusieurs .npz de prediction (q_pred, names, dt, start_frame) : superpose les modeles "
                        "predits en couleur (bassin de la reference)")
    p.add_argument("--pred-offset", type=float, default=0.0,
                   help="decalage lateral en m (axe z OpenSim) du squelette predit pour voir cote a cote (defaut 0)")
    p.add_argument("--pred-pelvis-tilt", action="store_true",
                   help="remplace aussi pelvis_tilt et pelvis_list du squelette predit depuis gravity_in_pelvis_* "
                        "(garde uniquement la translation et le cap pelvis_rotation de la reference)")
    p.add_argument("--live", action="store_true", help="animer depuis Python en boucle au lieu de l'animation meshcat")
    p.add_argument("--loop-pause", type=float, default=1.5, help="pause (s) en fin de boucle avec --live")
    p.add_argument("--speed", type=float, default=1.0, help="vitesse de lecture (0.5 = ralenti x2)")
    args = p.parse_args()

    s = nimble.biomechanics.SubjectOnDisk(args.b3d)
    names = [s.getTrialOriginalName(t) or s.getTrialName(t) for t in range(s.getNumTrials())]
    print(f"{s.getNumTrials()} essais, masse {s.getMassKg():.1f} kg, {s.getNumDofs()} DDL, "
          f"contacts {s.getGroundForceBodies()}")
    for t, n in enumerate(names):
        print(f"  [{t:2d}] {n:28s} {s.getTrialLength(t):5d} frames, dt {s.getTrialTimestep(t):.4f} s")
    if args.trial is None:
        trial = 0
    elif args.trial.isdigit():
        trial = int(args.trial)
    else:
        trial = names.index(args.trial)
    dt = s.getTrialTimestep(trial)
    n = min(s.getTrialLength(trial) - args.start, args.max_frames)
    pass_types = [s.getProcessingPassType(k) for k in range(s.getTrialNumProcessingPasses(trial))]
    k_pass = pass_types.index(PASSES[args.pass_])
    print(f"essai {names[trial]} : frames {args.start}-{args.start + n - 1}, passage {args.pass_}")

    osim = s.readOpenSimFile(k_pass, ignoreGeometry=True)
    skel, markers_map = osim.skeleton, osim.markersMap
    frames = s.readFrames(trial, args.start, n, includeSensorData=True, includeProcessingPasses=True)
    bodies = [skel.getBodyNode(i) for i in range(skel.getNumBodyNodes())]
    parents = [bodies.index(b.getParentBodyNode()) if b.getParentBodyNode() is not None else -1 for b in bodies]
    contacts = s.getGroundForceBodies()
    weight = s.getMassKg() * 9.81

    vis = meshcat.Visualizer()
    print(f"meshcat : {vis.url()}")
    vis.delete()
    root = vis["addb"]
    root.set_transform(Y_UP_TO_Z_UP)
    mannequin = None if args.stick else build_mannequin_specs(skel, bodies)
    if args.stick:
        for i, b in enumerate(bodies):
            root["joints"][b.getName()].set_object(g.Sphere(0.02), mat(0x333333))
            if parents[i] >= 0:
                root["bones"][b.getName()].set_object(g.Cylinder(1.0, 0.012), mat(0x999999, 0.9))
    else:
        for _, part_name, geom, _ in mannequin:
            root["ref_body"][part_name].set_object(geom, mat(0x555555, 0.65))
    mk_names = sorted({m for f in frames for m, _ in f.markerObservations}) if not args.no_markers else []
    for m in mk_names:
        root["markers_measured"][m].set_object(g.Sphere(0.01), mat(0xdd2222))
    for m in ([] if args.no_markers else markers_map.keys()):
        root["markers_model"][m].set_object(g.Sphere(0.008), mat(0x2255dd))
    for c in contacts:
        root["cop"][c].set_object(g.Sphere(0.015), mat(0x000000))
        root["force"][c].set_object(g.Cylinder(1.0, 0.008), mat(0x22aa22))
    root["com"].set_object(g.Sphere(0.03), mat(0x8833cc, 0.8))
    conv = None
    if args.converted is not None:
        conv = np.load(args.converted)
        conv_dt = float(conv["dt"])
        for side in ("left", "right"):
            root["force_converted"][side].set_object(g.Cylinder(1.0, 0.005), mat(0x2266ff))
    preds = []
    pred_colors = [0x2277ff, 0x00bbcc, 0xee7722, 0xaa44dd, 0x22aa55, 0xee3377]
    if args.pred is not None:
        skel_dofs = {skel.getDofByIndex(i).getName(): i for i in range(skel.getNumDofs())}
        opacity = 0.65 if len(args.pred) == 1 else 0.35
        for p_idx, pred_path in enumerate(args.pred):
            pred_npz = np.load(pred_path, allow_pickle=True)
            pred_q = np.asarray(pred_npz["q_pred"], dtype=float)
            pred_names = [str(x) for x in pred_npz["names"]]
            pred_dt = float(pred_npz["dt"]) if "dt" in pred_npz else 0.01
            if "start_frame" in pred_npz:
                pred_start = int(pred_npz["start_frame"])
            elif "window" in pred_npz:
                pred_start = int(pred_npz["window"]) - 1
            else:
                pred_start = 99
            pred_dof_map = [(skel_dofs[name], j) for j, name in enumerate(pred_names) if name in skel_dofs]
            grav_cols = None
            idx_tilt = idx_list = idx_rot = None
            if args.pred_pelvis_tilt:
                g_names = ["gravity_in_pelvis_x", "gravity_in_pelvis_y", "gravity_in_pelvis_z"]
                if all(n in pred_names for n in g_names) and all(n in skel_dofs for n in ("pelvis_tilt", "pelvis_list", "pelvis_rotation")):
                    grav_cols = [pred_names.index(n) for n in g_names]
                    idx_tilt, idx_list, idx_rot = skel_dofs["pelvis_tilt"], skel_dofs["pelvis_list"], skel_dofs["pelvis_rotation"]
                else:
                    print("attention : --pred-pelvis-tilt ignore (gravity_in_pelvis_* ou DDL bassin absents)")
            col = pred_colors[p_idx % len(pred_colors)]
            tag = f"pred_{p_idx}"
            if args.stick:
                for i, b in enumerate(bodies):
                    root[f"{tag}_joints"][b.getName()].set_object(g.Sphere(0.02), mat(col))
                    if parents[i] >= 0:
                        root[f"{tag}_bones"][b.getName()].set_object(g.Cylinder(1.0, 0.012), mat(col, 0.8))
            else:
                for _, part_name, geom, _ in mannequin:
                    root[f"{tag}_body"][part_name].set_object(geom, mat(col, opacity))
            preds.append((tag, pred_q, pred_dt, pred_start, pred_dof_map, grav_cols, idx_tilt, idx_list, idx_rot))
            print(f"prediction [{p_idx}] : {pred_path} ({len(pred_q)} frames, start={pred_start}, dt={pred_dt} s, "
                  f"{len(pred_dof_map)} DDL mappes)")

    poses = []  # par frame affichee : [(chemin, transformation, couleur ou None)]
    for i_f, f in enumerate(frames[::args.stride]):
        pp = f.processingPasses[k_pass]
        skel.setPositions(pp.pos)
        world_mats = [np.array(b.getWorldTransform().matrix(), dtype=float) for b in bodies]
        origins = [T[:3, 3] for T in world_mats]
        force = np.asarray(pp.groundContactForce).reshape(-1, 3)
        cop = np.asarray(pp.groundContactCenterOfPressure).reshape(-1, 3)
        ok = f.missingGRFReason == VALID
        observed = dict(f.markerObservations)
        model = skel.getMarkerMapWorldPositions(markers_map) if not args.no_markers else {}
        pose = []
        if args.stick:
            for i, b in enumerate(bodies):
                pose.append((("joints", b.getName()), tf.translation_matrix(origins[i]), None))
                if parents[i] >= 0:
                    pose.append((("bones", b.getName()), segment(origins[parents[i]], origins[i]), None))
        else:
            for idx, part_name, _, T_loc in mannequin:
                pose.append((("ref_body", part_name), world_mats[idx] @ T_loc, None))
        for m in mk_names:
            pose.append((("markers_measured", m), tf.translation_matrix(observed[m]) if m in observed else HIDDEN, None))
        for m, x in model.items():
            pose.append((("markers_model", m), tf.translation_matrix(x), None))
        for c, F, P in zip(contacts, force, cop):
            on = np.linalg.norm(F) > 5
            pose.append((("cop", c), tf.translation_matrix(P) if on else HIDDEN, None))
            pose.append((("force", c), segment(P, P + F / weight * args.force_scale) if on else HIDDEN,
                         [0.13, 0.67, 0.13, 1] if ok else [1, 0.55, 0, 1]))
        pose.append((("com",), tf.translation_matrix(np.asarray(pp.comPos)), None))
        if conv is not None:  # point de la ligne d'action dans le plan y = 0 du pied, puis fleche dans le monde
            kc = min(round((args.start + i_f * args.stride) * dt / conv_dt), len(conv["q"]) - 1)
            for side in ("left", "right"):
                gf = conv[f"grfm_{side}_foot"][kc].astype(float)
                Fl, Ml = gf[:3], gf[3:]
                R, o = conv[f"foot_{side}_rot"][kc].astype(float), conv[f"foot_{side}_pos"][kc].astype(float)
                on = np.linalg.norm(Fl) > 5 and abs(Fl[1]) > 1e-3
                a_loc = np.array([Ml[2] / Fl[1], 0.0, -Ml[0] / Fl[1]]) if on else np.zeros(3)
                a = R @ a_loc + o
                pose.append((("force_converted", side),
                             segment(a, a + R @ Fl / weight * args.force_scale) if on else HIDDEN, None))
        for tag, pred_q, pred_dt, pred_start, pred_dof_map, grav_cols, idx_tilt, idx_list, idx_rot in preds:
            kp = round((args.start + i_f * args.stride) * dt / pred_dt) - pred_start
            if 0 <= kp < len(pred_q):
                pos_pred = np.array(pp.pos, dtype=float)
                for idx_skel, idx_pred in pred_dof_map:
                    pos_pred[idx_skel] = pred_q[kp, idx_pred]
                if grav_cols is not None:
                    gv = pred_q[kp, grav_cols]
                    gn = np.linalg.norm(gv)
                    if gn > 1e-6:
                        gx, gy, gz = gv / gn
                        cr, sr = np.cos(pos_pred[idx_rot]), np.sin(pos_pred[idx_rot])
                        pos_pred[idx_tilt] = np.arcsin(np.clip(cr * gx + sr * gz, -1.0, 1.0))
                        pos_pred[idx_list] = np.arctan2(sr * gx - cr * gz, gy)
                skel.setPositions(pos_pred)
                offset_mat = tf.translation_matrix([0.0, 0.0, args.pred_offset])
                pred_mats = [offset_mat @ np.array(b.getWorldTransform().matrix(), dtype=float) for b in bodies]
                if args.stick:
                    pred_origins = [T[:3, 3] for T in pred_mats]
                    for i, b in enumerate(bodies):
                        pose.append(((f"{tag}_joints", b.getName()), tf.translation_matrix(pred_origins[i]), None))
                        if parents[i] >= 0:
                            pose.append(((f"{tag}_bones", b.getName()),
                                         segment(pred_origins[parents[i]], pred_origins[i]), None))
                else:
                    for idx, part_name, _, T_loc in mannequin:
                        pose.append(((f"{tag}_body", part_name), pred_mats[idx] @ T_loc, None))
            else:
                if args.stick:
                    for i, b in enumerate(bodies):
                        pose.append(((f"{tag}_joints", b.getName()), HIDDEN, None))
                        if parents[i] >= 0:
                            pose.append(((f"{tag}_bones", b.getName()), HIDDEN, None))
                else:
                    for _, part_name, _, _ in mannequin:
                        pose.append(((f"{tag}_body", part_name), HIDDEN, None))
        poses.append(pose)

    def apply(node, pose, animated=False):
        for path, T, color in pose:
            obj = node
            for name in path:
                obj = obj[name]
            obj.set_transform(T)
            if color is not None:  # animation : (cle, type, valeur) ; visualiseur direct : (cle, valeur)
                if animated:
                    obj.set_property("color", "color", color)
                else:
                    obj.set_property("color", color)

    apply(root, poses[0])  # premiere frame visible des l'ouverture
    n_ok = sum(f.missingGRFReason == VALID for f in frames)
    print(f"{len(poses)} frames affichees ; GRF fiables sur {n_ok}/{len(frames)} frames.")
    fps = args.speed / (dt * args.stride)
    if args.live:
        print(f"Lecture en boucle ({len(poses) * args.stride * dt:.2f} s d'essai, vitesse x{args.speed}) dans {vis.url()} (Ctrl-C pour quitter).")
        try:
            while True:
                for pose in poses:
                    t0 = time.time()
                    apply(root, pose)
                    time.sleep(max(0.0, 1 / fps - (time.time() - t0)))
                time.sleep(args.loop_pause)  # derniere frame figee avant de recommencer
        except KeyboardInterrupt:
            return
    anim = Animation(default_framerate=round(fps))
    for k, pose in enumerate(poses):
        with anim.at_frame(vis, k) as fr:
            apply(fr["addb"], pose, animated=True)
    vis.set_animation(anim, play=False)
    print(f"Ouvrir {vis.url()} : Open Controls > Animations > play (ou --live). Entree ou Ctrl-C pour quitter.")
    try:
        input()
    except (KeyboardInterrupt, EOFError):
        pass

if __name__ == "__main__":
    main()
