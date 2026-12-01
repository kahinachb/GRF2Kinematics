"""Visualise une variante synthetique et l'essai reel de reference d'un sujet dans meshcat.

Deux humains semi-transparents (URDF du sujet), superposes:
  - synthetique (variante choisie): teintes CLAIRES (humain gris clair)
  - reel de reference (Reference_GRFM, q + GRFM mesurees): teintes FONCEES
    (humain gris fonce), recale sur la variante par time_warp_phase.

Couleur par pied, identique pour synthetique et reel (clair / fonce):
pied gauche orange, pied droit bleu, total vert. Sous chaque pied: une sphere
au CoP, une fleche pour la force et un petit point noir au point pied p_*_world.
Le CoP global (deux pieds) est une sphere plus petite.

Le CoP est calcule a partir des moments a l'origine monde (sol z = 0):
    CoP = (-My / Fz, Mx / Fz, 0)     (pas de CoP si Fz < 10 N)

Exemples (depuis la racine du repo, env lstm_env):
    python visualization/viz_synth_bilateral.py --subject Christine --variant 0
    python visualization/viz_synth_bilateral.py --subject Vincent --variant 12 --speed 2 --alpha 0.25
    python visualization/viz_synth_bilateral.py --subject Jovana --variant 3 --no-ref
    python visualization/viz_synth_bilateral.py --subject Maria --list
"""
import argparse
import csv
import json
import re
import tempfile
import time
from pathlib import Path

import meshcat
import meshcat.geometry as g
import meshcat.transformations as tf
import numpy as np
import pinocchio as pin
from pinocchio.visualize import MeshcatVisualizer

REPO = Path(__file__).resolve().parents[1]
DATASET = REPO / "DATA/GRF2Kinematics_AllSubjects_3500_complete/GRF2Kinematics_bilateral"
REAL_REFS = REPO / "DATA/GRF2Kinematics_AllSubjects_3500_complete/Reference_GRFM"
URDF_DIR = REPO / "DATA/urdf_scaled/Vinc"
FZ_MIN = 10.0  # N, en dessous le pied est considere sans contact (pas de CoP)

# Couleur par pied (gauche orange, droit bleu, total vert), synthetique clair, reel fonce.
SYNTH = dict(rgb=(0.75, 0.75, 0.75), left=0xFFAA44, right=0x4D94FF, total=0x66DD66)
REAL = dict(rgb=(0.25, 0.25, 0.25), left=0xB35900, right=0x0033A0, total=0x1A7A1A)


def meshes_dir():
    """Dossier des meshes human_description de example-robot-data installe localement."""
    from example_robot_data.robots_loader import getModelPath
    d = Path(getModelPath("human_description/robots/human.urdf")) / "human_description/meshes"
    if not d.is_dir():
        raise FileNotFoundError(f"meshes introuvables: {d}")
    return d


def load_model(urdf_path):
    """Charge l'URDF en remplacant les chemins absolus des meshes par les meshes locaux."""
    text = Path(urdf_path).read_text()
    mdir = meshes_dir()
    text = re.sub(r'filename="[^"]*/([^/"]+\.(?:STL|stl|dae|obj))"', lambda m: f'filename="{mdir / m.group(1)}"', text)
    with tempfile.NamedTemporaryFile("w", suffix=".urdf", delete=False) as f:
        f.write(text)
    model, collision, visual = pin.buildModelsFromUrdf(f.name, root_joint=pin.JointModelFreeFlyer())
    Path(f.name).unlink()
    return model, collision, visual


def cop_from_origin_wrench(w):
    """CoP sur le sol z = 0 a partir d'un effort (Fx Fy Fz Mx My Mz) exprime a l'origine."""
    fz = w[:, 2]
    cop = np.full((len(w), 3), np.nan)
    ok = fz > FZ_MIN
    cop[ok, 0] = -w[ok, 4] / fz[ok]
    cop[ok, 1] = w[ok, 3] / fz[ok]
    cop[ok, 2] = 0.0
    return cop


def normalize_quat(q):
    q = q.copy()
    q[:, 3:7] /= np.linalg.norm(q[:, 3:7], axis=1, keepdims=True)
    return q


def resample(a, phase):
    """Interpole un signal de l'essai source aux phases normalisees d'une variante."""
    src = phase * (len(a) - 1)
    t = np.arange(len(a))
    return np.stack([np.interp(src, t, a[:, i]) for i in range(a.shape[1])], 1)


def list_variants(subject, root):
    rows = [r for r in csv.DictReader(open(root / "variant_splits.csv")) if r["subject"] == subject]
    print(f"{subject}: {len(rows)} variantes")
    for r in rows:
        with np.load(root / r["file"], allow_pickle=False) as z:
            meta = json.loads(str(z["variant_metadata_json"]))
        print(f"  {int(r['variant']):3d} {r['split']:10s} warp={meta['time_warp_mode']:13s} "
              f"dz={meta['depth_shift_z']:+.3f} dx={meta['forward_shift_x']:+.3f} dy={meta['lateral_shift_y']:+.3f}")


# ---------------------------------------------------------------- meshcat
def sphere(viewer, path, radius, color):
    viewer[path].set_object(g.Sphere(radius), g.MeshPhongMaterial(color=color))


def place(viewer, path, pos):
    if pos is None or np.any(np.isnan(pos)):
        viewer[path].set_property("visible", False)
        return
    viewer[path].set_property("visible", True)
    viewer[path].set_transform(tf.translation_matrix(pos + np.array([0, 0, 0.005])))


def arrow(viewer, path, start, force, color, scale):
    if np.any(np.isnan(start)):
        viewer[path].delete()
        return
    pts = np.array([start, start + force * scale], dtype=np.float32).T
    viewer[path].set_object(g.Line(g.PointsGeometry(pts), g.LineBasicMaterial(color=color, linewidth=4)))


class Scene:
    """Un humain semi-transparent + CoP + forces + points pieds."""

    def __init__(self, viewer, name, model, collision, visual, q, wl, wr, pl, pr, style, alpha, force_scale, forces):
        self.v, self.name, self.q, self.scale, self.forces, self.style = viewer, name, q, force_scale, forces, style
        self.viz = MeshcatVisualizer(model, collision, visual)
        self.viz.initViewer(viewer=viewer)
        self.viz.loadViewerModel(rootNodeName=name, visual_color=[*style["rgb"], alpha])
        self.wl, self.wr = wl, wr
        self.cop = {"left": cop_from_origin_wrench(wl), "right": cop_from_origin_wrench(wr),
                    "total": cop_from_origin_wrench(wl + wr)}
        self.p = {"left": pl, "right": pr}
        for side in ("left", "right"):
            sphere(viewer, f"{name}_cop/{side}", 0.02, style[side])
            sphere(viewer, f"{name}_cop/foot_{side}", 0.008, 0x000000)
        sphere(viewer, f"{name}_cop/total", 0.013, style["total"])

    def show(self, i):
        v, n, s, st = self.v, self.name, self.scale, self.style
        self.viz.display(self.q[i])
        for side, w in (("left", self.wl), ("right", self.wr)):
            place(v, f"{n}_cop/{side}", self.cop[side][i])
            place(v, f"{n}_cop/foot_{side}", self.p[side][i])
            if self.forces:
                arrow(v, f"{n}_cop/force_{side}", self.cop[side][i], w[i, :3], st[side], s)
        place(v, f"{n}_cop/total", self.cop["total"][i])
        if self.forces:
            arrow(v, f"{n}_cop/force_total", self.cop["total"][i], self.wl[i, :3] + self.wr[i, :3], st["total"], s)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subject", default="Christine",
                    choices=["Christine", "Jovana", "Jeremy", "Maria", "Serge", "Subject1", "Vincent"])
    ap.add_argument("--variant", type=int, default=0, help="numero de variante (0-499)")
    ap.add_argument("--data-root", type=Path, default=DATASET)
    ap.add_argument("--real-refs", type=Path, default=REAL_REFS)
    ap.add_argument("--urdf-dir", type=Path, default=URDF_DIR)
    ap.add_argument("--no-ref", action="store_true", help="n'affiche que la variante synthetique")
    ap.add_argument("--alpha", type=float, default=0.35, help="opacite des humains (0 = invisible, 1 = opaque)")
    ap.add_argument("--no-forces", action="store_true", help="n'affiche pas les fleches de force")
    ap.add_argument("--speed", type=float, default=1.0, help="vitesse de lecture (1 = temps reel)")
    ap.add_argument("--start", type=float, default=0.0, help="debut (s)")
    ap.add_argument("--end", type=float, default=None, help="fin (s)")
    ap.add_argument("--step", type=int, default=2, help="affiche une frame sur N")
    ap.add_argument("--force-scale", type=float, default=0.001, help="m par N pour les fleches")
    ap.add_argument("--loop", action="store_true", help="rejoue en boucle")
    ap.add_argument("--no-open", action="store_true", help="n'ouvre pas le navigateur")
    ap.add_argument("--list", action="store_true", help="liste les variantes du sujet et quitte")
    args = ap.parse_args()

    if args.list:
        list_variants(args.subject, args.data_root)
        return

    path = args.data_root / args.subject / "variants" / f"variant_{args.variant:03d}.npz"
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    meta = json.loads(str(d["variant_metadata_json"]))
    dt, T = float(d["dt"]), len(d["q"])
    print(f"synthetique (clair): {path.relative_to(REPO)} | {T} frames ({T * dt:.1f} s) | {d['trial']} | "
          f"warp={meta['time_warp_mode']} dz={meta['depth_shift_z']:+.3f} dx={meta['forward_shift_x']:+.3f} "
          f"dy={meta['lateral_shift_y']:+.3f}")

    model, collision, visual = load_model(args.urdf_dir / f"{args.subject}_scaled.urdf")
    assert model.nq == d["q"].shape[1], f"nq modele {model.nq} != q {d['q'].shape[1]}"

    viewer = meshcat.Visualizer()
    if not args.no_open:
        viewer.open()
    viewer.delete()
    viewer["/Background"].set_property("top_color", [1, 1, 1])
    viewer["/Background"].set_property("bottom_color", [1, 1, 1])

    common = dict(alpha=args.alpha, force_scale=args.force_scale, forces=not args.no_forces)
    scenes = [Scene(viewer, "synth", model, collision, visual, normalize_quat(d["q"].astype(float)),
                    d["grfm_left_origin_world"].astype(float), d["grfm_right_origin_world"].astype(float),
                    d["p_left_world"].astype(float), d["p_right_world"].astype(float), SYNTH, **common)]

    if not args.no_ref:
        ref_path = args.real_refs / f"{args.subject}_{d['trial']}_grfm.npz"
        with np.load(ref_path, allow_pickle=False) as r:
            if "q" not in r.files:
                raise KeyError(f"{ref_path} ne contient pas q (utiliser le dataset _complete)")
            ph = d["time_warp_phase"].astype(float)
            scenes.append(Scene(viewer, "real", model, collision, visual, normalize_quat(resample(r["q"], ph)),
                                resample(r["grfm_left_origin_world"], ph), resample(r["grfm_right_origin_world"], ph),
                                resample(r["p_left_world"], ph), resample(r["p_right_world"], ph), REAL, **common))
        print(f"reel (fonce): {ref_path.relative_to(REPO)} (recale sur la variante par time_warp_phase)")

    i0 = int(args.start / dt)
    i1 = T if args.end is None else min(T, int(args.end / dt))
    period = dt * args.step / args.speed
    print("Ctrl+C pour arreter.")
    try:
        while True:
            for i in range(i0, i1, args.step):
                t0 = time.perf_counter()
                for s in scenes:
                    s.show(i)
                if i % 100 < args.step:
                    print(f"\r t = {i * dt:6.2f} s / {T * dt:.1f} s", end="", flush=True)
                time.sleep(max(0.0, period - (time.perf_counter() - t0)))
            if not args.loop:
                break
    except KeyboardInterrupt:
        pass
    print()


if __name__ == "__main__":
    main()
