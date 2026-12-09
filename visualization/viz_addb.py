"""Visualiseur meshcat d'un essai AddBiomechanics (.b3d) : modele, marqueurs et GRF sous chaque pied (#17).

Affiche, anime dans le navigateur (barre de lecture meshcat) :
  * le squelette du modele mis a l'echelle (segments gris entre les origines des corps, spheres aux articulations ;
    les .b3d ne contiennent pas les maillages osseux) ;
  * les marqueurs mesures (rouge) et les marqueurs du modele (bleu) ;
  * par corps en contact (calcn_r, calcn_l, parfois pelvis) : le CoP (sphere noire) et la force (fleche, longueur
    --force-scale m par poids du corps). Fleche verte si les GRF de la frame sont fiables (getMissingGRF ==
    notMissingGRF), orange sinon ;
  * le centre de masse (sphere violette) ;
  * avec --converted <npz> : la force recalculee depuis les GRFM converties dans le repere du pied (fleche bleue,
    partant du point de sa ligne d'action dans le plan du pied). Elle doit etre portee par la meme droite que la
    fleche verte.
Repere : AddBiomechanics a y vertical ; la scene est tournee pour avoir z vertical (sol = grille meshcat).

Environnement : nimblephysics + meshcat, numpy < 2 (nimblephysics plante avec numpy 2), par ex. addb_env.
  python visualization/viz_addb.py DATA/AddBiomechanics/test/With_Arm/Uhlrich2023_Formatted_With_Arm/subject10/subject10.b3d
  python visualization/viz_addb.py <fichier.b3d> --trial squats1 --pass dynamics --stride 2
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
    p.add_argument("--converted", type=Path, default=None,
                   help=".npz de convert_addbiomechanics.py pour cet essai : fleche bleue recalculee depuis les GRFM "
                        "dans le repere du pied (doit etre alignee avec la fleche verte)")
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
    for i, b in enumerate(bodies):
        root["joints"][b.getName()].set_object(g.Sphere(0.02), mat(0x333333))
        if parents[i] >= 0:
            root["bones"][b.getName()].set_object(g.Cylinder(1.0, 0.012), mat(0x999999, 0.9))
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

    poses = []  # par frame affichee : [(chemin, transformation, couleur ou None)]
    for i_f, f in enumerate(frames[::args.stride]):
        pp = f.processingPasses[k_pass]
        skel.setPositions(pp.pos)
        origins = [b.getWorldTransform().translation() for b in bodies]
        force = np.asarray(pp.groundContactForce).reshape(-1, 3)
        cop = np.asarray(pp.groundContactCenterOfPressure).reshape(-1, 3)
        ok = f.missingGRFReason == VALID
        observed = dict(f.markerObservations)
        model = skel.getMarkerMapWorldPositions(markers_map) if not args.no_markers else {}
        pose = []
        for i, b in enumerate(bodies):
            pose.append((("joints", b.getName()), tf.translation_matrix(origins[i]), None))
            if parents[i] >= 0:
                pose.append((("bones", b.getName()), segment(origins[parents[i]], origins[i]), None))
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
