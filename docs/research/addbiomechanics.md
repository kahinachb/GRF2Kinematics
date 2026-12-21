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

## Vérification sur tout le jeu With_Arm (pfcalcul, 11 décembre 2026)

`check_addbiomechanics_grfm.py` avec les réglages par défaut (charge > 8 % PC, décalage des plateformes retranché, CoP
brut pour Carter2023, une frame sur 5, tolérance 5 %), sur les 463 `.b3d` With_Arm de `/pfcalcul/datasets/AddBiomechanics`
(les nombres de fichiers par source sont ceux du serveur ; Li2021 et Uhlrich2023 n'existent que dans le test officiel).
Résultat dans `results/addb_inventory/addb_grfm_check.{csv,md}` (non versionné). Minutes « ok » : frames pieds seuls des
essais au verdict « ok » ; la conversion garde aussi un masque par frame, qui récupère des fenêtres des essais refusés.

**Par source** : 21 h utilisables, dont 74 % Carter2023 et 20 % Moore2015.

| Source | Essais ok | Minutes valides | Minutes ok |
|---|---|---|---|
| Carter2023 | 8002 / 9235 | 1074 | 930 |
| Moore2015 | 1018 / 1115 | 270 | 247 |
| vanderZee2022 | 210 / 1267 | 297 | 46 |
| Han2023 | 233 / 264 | 19 | 18 |
| Uhlrich2023 | 139 / 161 | 8,3 | 8,1 |
| Li2021 | 63 / 65 | 6,4 | 6,0 |
| Tiziana2019 | 899 / 911 | 5,3 | 5,2 |
| Fregly2012 | 78 / 78 | 2,2 | 2,2 |
| Hammer2013 | 39 / 40 | 1,4 | 1,4 |
| Falisse2017 | 58 / 78 | 2,0 | 0,5 (autre contact sur 53 % des frames : chaise) |

**Par tâche** (tâche déduite du nom d'essai, règles de `count_addbiomechanics.py`) :

| Tâche | Essais ok | Sujets | Minutes ok | Sources |
|---|---|---|---|---|
| Course | 6561 | 60 | 736 | Carter2023 734 |
| Marche | 3642 | 143 | 480 | Moore2015 247, Carter2023 173, vanderZee2022 46 |
| Debout | 221 | 67 | 26 | Carter2023 23 |
| Équilibre / yoga / danse | 138 | 7 | 10,5 | Han2023 |
| Squat | 25 | 11 | 4,3 | Uhlrich2023 3,6 (8 sujets), Li2021 0,6, Han2023 0,2 |
| Sit-to-stand | 61 | 24 | 4,0 | Uhlrich2023 2,1, Han2023 1,9 ; Falisse2017 0 (chaise) |
| Saut | 77 | 13 | 3,0 | Han2023 2,3, Uhlrich2023 0,7 |
| Sport (tennis) | 12 | 2 | 0,6 | Han2023 |
| Escaliers | 2 | 1 | 0,1 | Han2023 |

Conséquences :

- **Très peu de squats : 4,3 min sur 11 sujets (0,3 % du jeu).** Le jeu apprend surtout la marche et la course ; pour
  nos squats réels, il faudra pondérer les tâches rares ou affiner sur nos données.
- **8 fichiers illisibles** (« Caught an unknown exception! » à l'ouverture) : Han2023 `s003_split0` (test),
  `s004_split0` à `s007_split0` (train) ; Tiziana2019 `Subject21`, `Subject29`, `Subject36`. **Défaut de l'archive,
  pas du téléchargement** (vérifié le 13 décembre 2026) : retéléchargés, ils sont identiques octet pour octet
  (`cmp`) et font moins de 5 Mo dans l'archive (« 0.00 Go »). Rien à récupérer ; la conversion les saute. Perte :
  3 sujets Tiziana2019 sur 50 (marche) et 5 morceaux `split0` de Han2023 (leurs autres morceaux sont lisibles).
- **vanderZee2022 garde 46 min sur 297.** Le CoP n'est pas en cause (3-4 cm du pied en médiane, essais ok ou non) :
  le bruit des plateformes donne en médiane 15 % de frames « CoP hors du pied » et 8 % « force sur pied en l'air »,
  au-dessus de la tolérance de 5 %. Décalage médian retranché : +28 N à droite, -12 N à gauche. Essais ok très
  variables selon le sujet (p5 : 1 / 116, p3 : 45 / 131). Marche sur tapis seulement : pas prioritaire.

## Conversion du jeu With_Arm (pfcalcul, 14 décembre 2026)

`convert_addbiomechanics.py` avec les réglages par défaut et `--check-csv` du check ci-dessus, vers
`/pfcalcul/datasets/AddBiomechanics_npz` (2,7 Go). 11 962 essais convertis, 1252 écartés ; erreur max de l'aller-retour
repère pied -> monde : 1,6e-5 poids du corps. Sujets : 116 train, 17 validation, 26 test ; chaque source a au moins un
sujet de test, sauf Li2021 (un seul sujet, en train).

| Split | Minutes `usable` | Essais propres (`trial_ok`) | Frames `clean` |
|---|---|---|---|
| train | 1199 | 896 | 1113 |
| validation | 159 | 119 | 147 |
| test | 273 | 200 | 241 |
| total | 27,2 h | 20,2 h | 25,0 h |

Squats : 9 sujets et 3,4 min en train, 1 sujet en validation, 1 en test (0,4 min) : le score squat sur le test
AddBiomechanics n'a pas de sens, le test squat reste nos données réelles. Course et marche : 97 % du train.

Écartés : 1165 essais dont le plus long morceau `usable` fait moins de 30 frames, 79 sit-to-stand, 8 fichiers vides.

- **844 essais Carter2023 « ok » au check sont écartés à la conversion**, presque tous des courses en descente
  (`downhillrun_*`, 871 des 921 essais Carter écartés). Ils ont 53 min de frames aux GRF fiables, mais jamais 30
  frames consécutives. Les 930 min « ok » de Carter2023 ci-dessus sont donc surestimées d'environ 50 min.
  Cause (vérifiée sur 4 essais `downhillrun_fast_1` de P004, 250 Hz) : **AddBiomechanics marque les appuis entiers
  comme GRF manquante**. Sur 2000 frames, environ 900 sont marquées, surtout `missingBlip` (550-720) et
  `forceDiscrepancy` (170-240). La force brute de la plateforme vaut 310-480 N en médiane sur les frames marquées
  (des appuis) ; sur les frames fiables elle vaut 0 N en médiane sur 2 essais sur 4 (surtout des phases de vol).
  Morceaux fiables : 35-65 frames à 250 Hz, soit 14-26 frames à 100 Hz, sous le seuil de 30. Le check passe ces essais
  parce qu'il ne teste que les frames fiables. **Décision (14 décembre 2026) : on abandonne ces essais.** Les
  récupérer demanderait d'ignorer le marquage `forceDiscrepancy` (forces incohérentes avec le mouvement), que nos tests
  ne savent pas voir, pour environ 50 min de course alors qu'il en reste 735.
- **Les morceaux `clean` sont courts** : le masque applique les tests du check frame par frame, sans la tolérance de
  5 %. Plus long morceau `clean` en médiane : 148 frames (1,5 s) dans les essais `trial_ok = 1`, 34 dans les autres,
  30 pour vanderZee2022. Essais ayant un morceau `clean` d'au moins W frames : 90 % (W = 30), 57 % (W = 100), 32 %
  (W = 200). Les 25 h `clean` sont donc éparpillées : pour des fenêtres d'environ 1 s ou plus, la sélection par essais
  propres (`trial_ok = 1`, fenêtres dans `usable`) garde plus de données. Minutes réelles par longueur de fenêtre : à
  calculer sur les masques des `.npz`.

## FM causal vs régression MSE et évaluation générative (21 décembre 2026)

Comparaison à architecture identique (`CausalFlowModel`, `dim=128`, `heads=4`, `layers=3`, essais propres `trial_ok = 1`,
sans rééquilibrage des tâches) sur les 26 sujets du split `test` :
- `results/fm_addb/baseline` : FM causal évalué avec 1 tirage aléatoire indépendant par frame (`N = 1`) ;
- `results/fm_addb/baseline_z0` (`analysis/eval_fm_addb_z0.py`) : même checkpoint FM évalué en mode déterministe depuis
  le centre de la gaussienne (`x_0 = 0`, 20 pas Heun) ;
- `results/fm_addb/baseline_mse` (`--loss mse`) : régression directe MSE (1 passe).

### Précision sur tout le split `test` (`all`, incluant les 8 DDL figés à 0 comme `summary.csv`)

| W | Jambes `FM N=1` | Jambes `FM z=0` | Jambes `MSE` | CC jambes `z=0` / `MSE` | Tronc `z=0` / `MSE` | Bras `z=0` / `MSE` | Bassin `z=0` / `MSE` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 8,69° | 6,53° | 6,52° | 0,79 / 0,80 | 7,46° / 7,30° | 9,34° / 9,46° | 5,90° / 5,89° |
| 50 | 5,93° | **4,68°** | 4,82° | **0,92** / 0,91 | 5,73° / 5,65° | 8,84° / 8,77° | 5,67° / 5,54° |
| 100 | 5,80° | **4,75°** | 4,98° | 0,91 / 0,91 | 5,63° / 5,54° | 8,79° / 8,54° | 5,67° / 5,24° |

- **Bruit d'inférence `N = 1` vs `z = 0`** : un tirage aléatoire indépendant à chaque frame pénalise le FM de 1 à 2° et
  introduit une forte rugosité temporelle (sur `Moore2015/subject10` essai `T063`, ×5,2 sur les jambes et ×15,3 sur les
  bras). Passer à `z = 0` (ou à un bruit `fixed-z` constant sur l'essai) ramène la rugosité à ×1,1–×1,4 (équivalent à
  la MSE, ×1,2–×1,5).
- **`FM z=0` vs `MSE`** : à comparaison juste (déterministe vs déterministe), `FM z=0` devance légèrement `MSE` sur les
  jambes (`4,35°` vs `4,47°` en course et `4,49°` vs `4,66°` en marche à W = 50), tandis que `MSE` devance légèrement
  `FM z=0` sur le tronc, les bras et l'inclinaison du bassin (~0,1 à 0,4°). `W = 50` (0,5 s) fait aussi bien voire mieux
  que `W = 100` (1 s) sur les jambes pour les deux modèles.

### Évaluation de l'aspect génératif (`results/fm_addb/baseline_uncertainty`, `N = 20`, `fixed-z` par essai)

Script : `analysis/eval_fm_addb_uncertainty.py`, sur les **23 DDL actifs** uniquement (les 8 DDL figés à 0 — `subtalar`,
`mtp`, `wrist_flex`, `wrist_dev` G/D — sont exclus des moyennes).

- **Calibration** : couverture `[min, max]` de **83,8 %** à W = 50 (**79,2 %** à W = 100) pour une théorie de 90,5 %,
  ratio `std / RMSE` = **0,72** (contre 11 % et 0,06 sur les squats synthétiques). Sur `standing`, couverture de **92,0 %**.
- **Hiérarchie d'observabilité et détection hors-distribution (OOD)** : sans étiquette de tâche en entrée, la `std` du FM
  reflète les DDL peu observables (tronc 3,5° < jambes 4,9° < bras 9,0° à W = 50) et **double sur les tâches rares ou
  ambiguës** (`running` 6,3°, `walking` 6,5°, `standing` 8,9°, `squat` 9,7°, `balance/yoga` 13,0°, `jump` 13,6°). Sur les
  tâches non cycliques, les 20 % de frames les plus incertaines ont 1,8× à 4,6× plus d'erreur (jusqu'à 8,0× sur les bras
  en `balance/yoga`).
- **Limites** : en locomotion cyclique (`running`, `walking`), l'incertitude varie très peu d'une frame à l'autre
  (Spearman ≈ 0,01–0,04 ; en course, la `std` n'augmente que de +3 % en phase de vol, la fenêtre de 0,5–1 s lissant la
  courte phase aérienne). Sur les tâches très rares, la `std` monte dans le bon sens mais reste optimiste (`std / RMSE`
  ≈ 0,34–0,47).
- **Best-of-20 (`fixed-z` par essai)** : améliore nettement `z = 0` sur les tâches ambiguës (`balance/yoga` bras : 48,5° →
  33,9° ; `standing` tronc : 3,9° → 2,5° ; `walking` tronc : 5,4° → 3,9°).

### Décision (21 décembre 2026)

- **On reste sur le FM causal**, en utilisant **`z = 0` par défaut** pour la prédiction ponctuelle (et `fixed-z` / tirages
  multiples pour l'incertitude ou la génération multi-hypothèses).
- **On garde `baseline_mse` comme ablation** (même architecture) pour montrer que le FM ne sacrifie pas la précision sur
  les jambes tout en apportant une incertitude calibrée exploitable (ex. pondération d'IK post-hoc).
- **Note métriques** : dans les tableaux publiés, exclure les 8 DDL figés à 0 des moyennes régionales.
