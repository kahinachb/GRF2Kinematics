"""Telechargement selectif du jeu AddBiomechanics 1.0 (#17), sans recuperer l'archive complete de 417 Go.

L'archive http://archive.simtk.org/addbiomechanics/addbiomechanics.zip est lue a distance (requetes HTTP partielles,
paquet `remotezip`) : seuls les fichiers .b3d choisis sont telecharges et decompresses. Organisation de l'archive :
<split>/<No_Arm|With_Arm>/<Source>_Formatted_<...>/<sujet>.b3d, avec split = train ou test.

Reprise : un fichier deja present avec la bonne taille est saute ; relancer la commande apres une coupure.

  pip install remotezip
  python process_data/download_addbiomechanics.py --list                     # tailles par dossier, rien telecharge
  python process_data/download_addbiomechanics.py --out /pfcalcul/datasets/AddBiomechanics --arms No_Arm
  python process_data/download_addbiomechanics.py --out ... --arms No_Arm --exclude Carter2023 Camargo2021
  python process_data/download_addbiomechanics.py --out ... --arms With_Arm --splits train --only Carter2023 --max-subjects 3
"""
import argparse
import collections
import re
import shutil
import sys
from pathlib import Path

from remotezip import RemoteZip

URL = "http://archive.simtk.org/addbiomechanics/addbiomechanics.zip"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, help="dossier de destination")
    p.add_argument("--arms", nargs="+", default=["No_Arm"], choices=["No_Arm", "With_Arm"])
    p.add_argument("--splits", nargs="+", default=["train", "test"], choices=["train", "test"])
    p.add_argument("--only", nargs="+", default=None, help="sources a garder (ex. Falisse2017 Han2023)")
    p.add_argument("--exclude", nargs="+", default=[], help="sources a sauter (ex. Carter2023)")
    p.add_argument("--max-subjects", type=int, default=None,
                   help="garder au plus N sujets par split et par source (tries par nom, morceaux _splitN regroupes), pour un test")
    p.add_argument("--list", action="store_true", help="afficher les tailles par dossier et quitter")
    args = p.parse_args()

    with RemoteZip(URL) as z:
        files = [i for i in z.infolist() if not i.is_dir()]
        sel = []
        for i in files:
            parts = i.filename.split("/")
            if len(parts) < 4 or parts[0] not in args.splits or parts[1] not in args.arms:
                continue
            source = parts[2].split("_Formatted")[0]
            if (args.only and source not in args.only) or source in args.exclude:
                continue
            sel.append(i)
        if args.max_subjects is not None:  # sujet = 4e niveau du chemin, morceaux <sujet>_splitN regroupes
            subject = lambda i: re.sub(r"_split\d+$", "", i.filename.split("/")[3])
            source_dir = lambda i: "/".join(i.filename.split("/")[:3])
            subj = collections.defaultdict(set)
            for i in sel:
                subj[source_dir(i)].add(subject(i))
            keep = {d: set(sorted(v)[:args.max_subjects]) for d, v in subj.items()}
            sel = [i for i in sel if subject(i) in keep[source_dir(i)]]
        by_dir = collections.defaultdict(lambda: [0, 0])
        for i in sel:
            d = "/".join(i.filename.split("/")[:3]); by_dir[d][0] += 1; by_dir[d][1] += i.file_size
        for d, (n, s) in sorted(by_dir.items()):
            print(f"{s / 1e9:8.1f} Go {n:5d} fichiers  {d}")
        total = sum(i.file_size for i in sel)
        print(f"total : {total / 1e9:.1f} Go, {len(sel)} fichiers")
        if args.list:
            return
        if args.out is None:
            sys.exit("--out est requis pour telecharger")
        free = shutil.disk_usage(args.out if args.out.exists() else args.out.parent).free
        todo = [i for i in sel if not ((args.out / i.filename).exists()
                                       and (args.out / i.filename).stat().st_size == i.file_size)]
        need = sum(i.file_size for i in todo)
        print(f"a telecharger : {need / 1e9:.1f} Go ({len(todo)} fichiers), libre : {free / 1e9:.1f} Go")
        if need > free:
            sys.exit("pas assez de place")
        for k, i in enumerate(todo, 1):
            dest = args.out / i.filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".part")
            with z.open(i) as src, open(tmp, "wb") as dst:
                shutil.copyfileobj(src, dst, 16 << 20)
            tmp.rename(dest)
            print(f"[{k}/{len(todo)}] {i.filename} ({i.file_size / 1e9:.2f} Go)", flush=True)


if __name__ == "__main__":
    main()
