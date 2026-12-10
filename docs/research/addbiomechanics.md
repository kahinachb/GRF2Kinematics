# AddBiomechanics : contenu réel et compatibilité avec notre pipeline

Ticket #17. Exploration du 2 décembre 2026, sur un seul sujet téléchargé en local.

## Accès

- Archive complète : `http://archive.simtk.org/addbiomechanics/addbiomechanics.zip`, **417 Go** (taille donnée par le
  serveur). Trop gros pour la machine locale (36 Go libres) : à mettre sur pfcalcul.
- Téléchargements partiels : jeu « core » sur Google Drive (dossiers `train` / `test`), jeu utilisateur Rajagopal avec ou
  sans bras, CLI `addb download <regex>` (https://github.com/keenon/AddBiomechanics/tree/main/cli). L'équipe demande de
  limiter les téléchargements (coût pour eux).
- Licence : CC BY 4.0 pour le jeu core (https://addbiomechanics.org/download_data.html).
- Lecture : `pip install nimblephysics` (Python 3.7–3.11, Linux/macOS), dans un environnement séparé
  (`~/Documents/THESE/addb_env`, avec `gdown`).
- Sujet d'exemple : `Falisse2017_subject_1.b3d` (128 Mo), lien Google Drive donné dans
  https://nimblephysics.org/docs/working-with-addbiomechanics-data.html. Copie locale : `DATA/AddBiomechanics/`.

## Contenu d'un fichier `.b3d` (un sujet)

Vérifié sur `Falisse2017_subject_1.b3d` :

- **42 essais**, 100 Hz : marche (6), assis-debout (6), **squat (5)**, squat jump (5), descente et montée d'escalier
  (10 + 10, en deux segments chacun).
- Masse 65,5 kg, taille 1,78 m, sexe renseigné.
- **3 passages de traitement** : `KINEMATICS` (marqueurs seulement), `LOW_PASS_FILTER`, `DYNAMICS` (ajusté aux plateformes).
  Les docs nimblephysics recommandent le passage `KINEMATICS` comme entrée d'apprentissage, pour éviter que les forces
  fuient dans la cinématique.
- **Squelette Rajagopal sans bras, 23 DDL** : bassin (6), par jambe hanche 3 + genou + cheville + sous-talaire + MTP (7),
  lombaire 3.
- **Forces au sol** : 2 plateformes (3 pour l'assis-debout). Corps en contact : `calcn_r`, `calcn_l`, `pelvis`. Par corps :
  - force 3D (`groundContactForce`) ;
  - centre de pression 3D (`groundContactCenterOfPressure`) ;
  - moment libre (`groundContactTorque`, non nul seulement autour de l'axe vertical).
  Repère OpenSim : **y vertical**.
- `getMissingGRF(trial)` signale les frames où les forces ne sont pas fiables : de 0 à 100 % selon l'essai, y compris sur
  les squats de ce sujet (23 à 100 %).

## Compatibilité avec notre pipeline

- **Entrées** : force + CoP + moment libre par pied équivaut à nos GRFM 6D. Nos moments au point pied se calculent par
  M = (CoP − p_pied) × F + moment libre, avec p_pied obtenu par cinématique directe du squelette (calcanéus). Il faut
  aussi passer de y vertical à z vertical.
- **Sorties** : 23 DDL OpenSim, pas les 29 de notre URDF. Les 12 DDL des jambes et la flexion lombaire ont un équivalent
  (avec des conventions d'angle à vérifier) ; pas de bras, pas de cou. Cela rejoint notre analyse d'observabilité.
- **Squats** : présents, au moins chez ce sujet. Le nombre de sujets avec des squats exploitables (forces non manquantes)
  reste à compter sur le jeu complet.

## Prochaine étape

Télécharger le jeu core sur pfcalcul, compter les sujets et essais exploitables par tâche, puis estimer l'effort pour
entraîner le FM causal forces → cinématique sur AddBiomechanics et le tester sur nos squats réels.

## Carter2023 : CoP figé (vérifié le 10 décembre 2026)

Test sur 3 sujets `With_Arm` (P002 à P004, 21 fichiers, 585 essais, 12,9 Go ; la source complète fait 198 Go) avec
`check_addbiomechanics_grfm.py` : 24 essais « ok » sur 585, presque tous statiques ou en marche lente. Les autres
échouent sur « CoP hors du pied » et « pieds inversés ».

Cause : **le CoP ne bouge pas pendant l'appui.** Il reste à une position fixe du labo (par ex. x ≈ 87 cm, à ±1 cm près, sur
tout un appui de course), alors que le pied posé sur le tapis recule de 50 à 60 cm. Ce n'est pas un décalage
temporel : décaler les GRF de ±15 frames ne réduit pas la distance CoP-pied. En revanche, les forces sont cohérentes :
pas de force sur un pied en l'air, double appui seulement en marche.

Conséquence : pour Carter2023, la force 3D par pied est utilisable, mais pas le CoP, donc pas le moment au point pied.
On ne télécharge pas le reste de la source. ForceBody (arXiv 2611.22769) tire 67,5 % de ses essais de Carter2023 et ne
fait pas ce contrôle : ses moments de réaction au sol (GRM) sur cette source reposent sur ce CoP figé.
