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

## Carter2023 : CoP figé dans les passages de traitement (vérifié le 10 décembre 2026)

Test sur 3 sujets `With_Arm` (P002 à P004, 21 fichiers, 585 essais, 12,9 Go ; la source complète fait 198 Go) avec
`check_addbiomechanics_grfm.py` : 24 essais « ok » sur 585, presque tous statiques ou en marche lente. Les autres
échouent sur « CoP hors du pied » et « pieds inversés ».

Cause : **le CoP des passages de traitement (KINEMATICS, LOW_PASS_FILTER, DYNAMICS) reste à une position fixe du labo
pendant tout un appui** (par ex. x ≈ 87 cm, à ±1 cm près, sur un appui de course), alors que le pied posé sur le tapis
recule de 50 à 60 cm. Ce n'est pas un décalage temporel : décaler les GRF de ±15 frames ne réduit pas la distance
CoP-pied. Le CoP brut de la plateforme (`Frame.rawForcePlateCenterOfPressures`, lu avec `includeSensorData=True`),
lui, bouge normalement (de 118 à 60 cm sur le même appui). Carter2023 n'a qu'une plateforme, un tapis instrumenté. C'est
donc l'affectation de cette plateforme aux pieds, faite par AddBiomechanics, qui fige le CoP. Les forces des passages
sont égales aux forces brutes et restent cohérentes : pas de force sur un pied en l'air.

ForceBody (arXiv 2611.22769, données `kwonjoon/ForceBody` sur Hugging Face) part des mêmes fichiers `.b3d`. Il publie un
CoP « mesuré » (`cop_foot_method` = `measured_cop_flip_xz_v2`) qui bouge (47 cm de déplacement, 3 cm du pied en médiane
sur P004 en course). Les 270 essais Carter dont le CoP brut lui-même est inutilisable sont marqués `qc_cop_fixed_point`,
et ForceBody les exclut des évaluations sur le CoP et les couples. Cette documentation est dans DETAILS.md, pas dans
l'article.

Conséquence : pour Carter2023, il faut le CoP brut de la plateforme, utilisable seulement en simple appui puisque la
plateforme est unique en course. En marche, P004 a deux plateformes (une par bande) et le CoP brut reste juste en double
appui (1,5 cm du pied en médiane, contre 6,9 cm pour le CoP des passages).

Mise en œuvre : `raw_cop` dans `check_addbiomechanics_grfm.py`, option `--raw-cop-sources` (Carter2023 par défaut) du
check et de la conversion. Le moment libre devient vertical : c'est la composante verticale du moment du passage,
transportée au CoP brut. Elle retombe alors sur le moment vertical brut, alors que les composantes horizontales du
passage sont fausses. Résultat sur les 3 sujets : 355 essais « ok » sur 585 (au lieu de 24), 38,7 min (au lieu de 3,1).
Course en descente, à plat et marche : bons. **Course en montée : 1 essai « ok » sur 90** (CoP hors du pied sur 9 % des
frames), sans doute parce que le CoP est calculé dans le plan d'un tapis incliné ; non corrigé.

## vanderZee2022 et Moore2015 : CoP correct, autres causes (vérifié le 10 décembre 2026)

Un sujet de chaque (`p1`, `subject12`), deux plateformes chacun. Le CoP des passages est identique au CoP brut, à 1-2 cm
du pied en médiane : pas le défaut de Carter2023.

- **vanderZee2022** : plateformes mal mises à zéro. Sur le pied en l'air, la force verticale vaut en médiane jusqu'à
  +29 N (droite) et -23 N (gauche) selon l'essai, avec un bruit de ±40 à 60 N (p10-p90). Avec le seuil de charge de
  20 N du check, un pied en l'air paraît chargé : d'où le « double appui » à 94 % et la « force sur pied en l'air ».
  Données probablement récupérables avec un seuil relatif au poids du corps (environ 8 % PC) et, au besoin, en
  retranchant l'offset de chaque plateforme, estimé pendant la phase aérienne.
- **Moore2015** : plateformes propres (pied en l'air ±10 N). Les essais rejetés sont probablement de vrais pas posés
  sur l'autre bande (marche perturbée sur tapis à deux bandes) ; on garde les essais « ok ».
