# État de l'art : estimation de la cinématique à partir des GRFM

Ticket #10. Note de positionnement pour l'article IEEE EMBC (dépôt le 24 janvier 2027). Recherche faite le 2 décembre 2026.

Règles suivies :
- Seules les sources primaires comptent : l'article lui-même (éditeur, arXiv, PubMed/PMC, HAL, actes), la page du projet ou le dépôt de code.
- Un chiffre marqué « non vérifié » n'a pas pu être relu dans la source primaire.
- « n.i. » veut dire que la source ne l'indique pas, du moins dans les parties lues.

---

## 1. Résumé

- **La direction GRF → cinématique avec plateformes de force est très peu explorée.** Quatre travaux seulement ont été trouvés :
  - Mazzà & Cappozzo 2004 : optimisation, modèle plan à 3 DDL ;
  - Sivakumar et al. 2021 : force verticale seule, marche, angles sagittaux ;
  - Ren et al. 2023 : force 3 axes par pied, hanche et genou, marche ;
  - Chalabi et al. 2024 (Humanoids) : GRFM 6D sous les deux pieds, 12 DDL des jambes, squat.

  Aucun ne prédit le corps entier, aucun n'est génératif, et aucun n'est entraîné sur des données synthétiques.
- **Le travail le plus proche du nôtre est Chalabi et al. 2024.** Même capteur (GRFM 6D, deux plateformes), même tâche (squat), mêmes 12 DDL des jambes. Avec un Bi-LSTM-MLP entraîné sur du réel (15 sujets en entraînement, 4 en validation), la RMSE moyenne va de 3,4° à 5,7° selon la condition. Les relecteurs compareront notre 9,7° à ces valeurs : il faut l'anticiper.
- **Côté vision et graphisme, le sujet voisin actif est la reconstruction depuis des semelles de pression**, presque toujours avec une IMU dans la semelle. Les travaux sont SolePoser (UIST 2024), PressInPose (IMWUT 2024), Step2Motion (CGF 2026, diffusion) et GRIP (CVPR 2026, physique). Leurs métriques sont des positions (MPJPE en cm ou mm), et leurs entrées n'incluent ni efforts tangentiels ni moments.
- **Depuis la pression seule, sans IMU**, il existe des tapis (Intelligent Carpet, CVPR 2021 ; MotionPRO, CVPR 2025) et des semelles à haute densité (Smart Insole, atelier NeurIPS 2024). MotionPRO obtient 90,6 mm de MPJPE sur le corps entier et 58,5 mm sur le bas du corps avec un tapis seul.
- **Modèles génératifs conditionnés par le contact ou la force :**
  - Step2Motion (diffusion conditionnée par les semelles) ;
  - StepControl (diffusion autorégressive conditionnée par un calendrier de contact binaire) ;
  - GaitDynamics (diffusion jointe cinématique et forces, Nature BME 2026). Ses démonstrations vont de la cinématique vers les forces.

  Aucun modèle de flow matching conditionné par des GRFM n'a été trouvé.
- **Synthétique vers réel :** Dorschky et al. 2020 entraînent un CNN sur des IMU simulées par contrôle optimal, mais **en complément** de données réelles, et l'entrée est inertielle. Aucun travail trouvé n'entraîne un modèle GRF → cinématique **uniquement** sur du synthétique issu du contrôle optimal.
- **L'observabilité est peu traitée.** Step2Motion note que le haut du corps est « intrinsèquement probabiliste » depuis les semelles. Aucune étude trouvée ne quantifie, DDL par DDL et avec un oracle, ce que les GRFM réelles contiennent.
- **Le sens inverse (cinématique → GRF) est abondant** et fournit les jeux de données et les modèles du domaine. Exemples : UnderPressure, GroundLink, GaitDynamics, Johnson et al. 2019, et Sabbah et al. 2024 (semelles → GRFM).

---

## 2. Tableau comparatif

Abréviations :
- PF : plateforme de force ;
- vGRF : composante verticale de la GRF ;
- CoP : centre de pression ;
- MPJPE : erreur moyenne de position par articulation ;
- PA- : après alignement de Procrustes ;
- CC : coefficient de corrélation.

### 2.1 GRF ou GRFM (plateformes) → cinématique

| Travail | Entrées | Sorties / DDL | Tâche | Protocole | Métriques (valeurs) | Code / données |
|---|---|---|---|---|---|---|
| Mazzà & Cappozzo 2004 [1] | Efforts externes résultants (GRF) et paramètres anthropométriques | Flexion-extension cheville, genou, hanche ; chaîne plane à 3 DDL | Tâches quasi planes ; validé sur un mouvement de référence simulé | Optimisation par B-splines et dynamique inverse, sans apprentissage ; validation en simulation | Écart RMS max ≈ 6 % de l'amplitude crête à crête pour les angles, ≈ 1 % pour les efforts | n.i. |
| Sivakumar et al. 2021 [2] | vGRF de 2 PF Bertec ; 22 caractéristiques extraites à des événements du cycle | Angles sagittaux cheville, genou, hanche | Marche à vitesse libre | 30 sujets, 300 essais ; découpage aléatoire 70/30 par échantillon, non disjoint par sujet d'après le texte lu | RMSE globale : cheville 2,86°, genou 3,98°, hanche 2,07° ; ρ̄ > 0,945 | n.i. |
| Ren et al. 2023 (TFSformer) [3] | Force 3 axes par pied (6 canaux), PF Bertec | Hanche et genou, gauche et droite (4 angles), prédits en avance de 1 à 6 échantillons | Marche | 35 sujets ; 3 sujets tirés au hasard pour le test (inter-sujets) | MAE min ≈ 0,068 (unité non précisée, sans doute normalisée) ; valeurs en degrés non vérifiées | Données non publiques |
| **Chalabi et al. 2024** [4] | GRFM 6D de 2 PF Sensix, plus masse et 4 longueurs segmentaires (17 entrées) ; fenêtre de 0,4 s | 12 angles des jambes : hanche 3, genou 1, cheville 2, par côté | Squat : normal, avec orthèse de cheville, orthèse + charges asymétriques | 19 sujets ; 15 en entraînement, 4 en validation ; vérité terrain par mocap optique (22 caméras) et IK | RMSE moyenne : 3,4° (orthèse), 4,8° (orthèse + charge), 5,7° (normal). CC moyen 0,90 / 0,79 / 0,78. Pire DDL : flexion du genou en squat normal, 11,4° (droit) et 11,1° (gauche) | n.i. |

### 2.2 Semelles (pression, avec ou sans IMU) → cinématique

| Travail | Entrées | Sorties / DDL | Tâche | Protocole | Métriques (valeurs) | Code / données |
|---|---|---|---|---|---|---|
| Sivakumar et al. 2018 / 2019 [5][6] | GRF de semelles Moticon, à des événements du cycle | Angle de cheville | Marche | n.i. (résumé seul) | NRMSE < 9,112 %, ρ > 0,94 [5] ; chiffres de [6] non vérifiés (page éditeur inaccessible) | n.i. |
| Choffin et al. 2022 [7] | 6 capteurs FSR par chaussure | Cheville, genou, hanche, L5S1 ; axes X et Y | Squat (+ montée sur pointes) | 37 sujets ; 33 en entraînement, 4 en test ; référence Xsens (IMU), pas d'optique | RMSE de 0,21° à 4,51° selon l'articulation, mais pour 2 participants seulement | n.i. |
| SolePoser, Wu et al. 2024 [8] | 2 semelles : pression + IMU | Pose 3D du corps entier relative à la racine | Sport, vie quotidienne | Chiffres originaux non vérifiés | D'après la reproduction de GRIP [11], PA-MPJPE de 34,52 mm (UnderPressure) et 82,75 mm (PRISM) | Non disponible d'après [10] |
| PressInPose, Gao et al. 2024 [9] | Semelles (pression + IMU) + 1 IMU au poignet ; augmentation par mouvements virtuels et IMU synthétiques | Pose du corps entier | Activités variées | n.i. | MPJPE 7,75 cm | n.i. |
| **Step2Motion**, Ponton et al. 2026 [10] | 2 semelles Moticon : 16 capteurs de pression, IMU, force totale et CoP par pied (50 dimensions) ; fenêtre de 100 trames à 30 Hz | Positions 3D des articulations relatives à la racine, corps entier, plus déplacement de la racine | Locomotion variée : marche, course, saut, squat, danse | Sujets de test absents de l'entraînement (ex. sujet 4 d'UnderPressure) | MPJPE 7,2 cm et MPJPE_jambes 6,5 cm (UnderPressure) ; 11,4 et 12,3 cm (jeu Step2Motion) ; MPJVE_jambes 26,1 et 50,4 cm/s ; MRPE 0,94 m et 6,41 m | Code, modèle et données publiés (page projet) |
| **GRIP**, Hori et al. 2026 [11] | 4 IMU (poignets, pieds) + par pied : vGRF, CoP 2D, contacts avant et arrière (pas de forces tangentielles) | 24 articulations SMPL et angles, plus simulation physique (humanoïde) | PRISM (quotidien, sport) ; UnderPressure ; Tai-chi | PRISM : découpage 8:2 aléatoire par séquence. UnderPressure et PSU-TMM100 : 8 sujets en entraînement, 2 en test | MPJPE 182,44 mm (PRISM) et 218,09 mm (UnderPressure), en coordonnées globales ; PA-MPJPE 46,47 et 27,16 mm ; MPJRE 13,89° et 7,64° | Page projet ; jeu PRISM annoncé public |
| Smart Insole, Han et al. 2024 [12] | Semelle de plus de 600 capteurs de pression par pied | Pose 3D | Activités quotidiennes | n.i. | Aucune valeur sur la page | n.i. |
| P2P-Insole, Watanabe et al. 2025 [13] | Pression + IMU de semelle | Squelette 3D | n.i. | n.i. | Aucune valeur dans le résumé | n.i. |

### 2.3 Tapis de pression → pose

| Travail | Entrées | Sorties / DDL | Tâche | Protocole | Métriques (valeurs) | Code / données |
|---|---|---|---|---|---|---|
| Intelligent Carpet, Luo et al. 2021 [14] | Tapis tactile (9 216 capteurs) ; fenêtre de trames | 21 points clés 3D, supervisés par une triangulation multi-caméras | Activités variées, exercices | n.i. | Erreur de localisation moyenne inférieure à 10 cm | Code et données publiés |
| MotionPRO, Ren et al. 2025 [15] | Tapis 120×160 (pression seule), ou pression + RGB | SMPL (θ, translation), forme fixe | 400 types de mouvement, 70 volontaires | 5:1 par participant | Pression seule : MPJPE 90,6 mm, bas du corps 58,5 mm, PMPJPE 70,2 mm | Page projet ; diffusion des données non vérifiée |

### 2.4 Génératifs conditionnés par le contact ou la force, et modèles voisins

| Travail | Entrées | Sorties / DDL | Tâche | Protocole | Métriques (valeurs) | Code / données |
|---|---|---|---|---|---|---|
| **StepControl**, Jang et al. 2026 [16] | Calendrier binaire de contact G/D, enrichi en 9D (états et événements) ; préfixe de mouvement | Représentation HumanML3D (263 dimensions, 22 articulations), corps entier | Locomotion ; édition de cadence, arrêts, boiterie, sauts | Pré-entraînement HumanML3D puis LAFAN1 ; test sur le sujet 5 de LAFAN1 | Bas du corps aligné à la racine : MPJPE 144 à 195 mm selon l'horizon (1 à 20 s) ; F1 des transitions 36 à 42 % ; glissement 14,6 à 17,6 mm/trame | Page projet ; code non vérifié |
| GaitDynamics, Tan et al. 2026 [17] | Diffusion jointe sur des fenêtres de 1,5 s : vitesse du bassin, angles, vitesses angulaires, GRF ; reconstruction des parties manquantes (inpainting) | Cinématique OpenSim corps entier + GRF | Marche, course | 15 études d'AddBiomechanics ; test sur 101 participants (sujets écartés et études non vues) | Cinématique → GRF : MAE 3,2 % (verticale), 1,2 % (antéro-postérieure), 0,7 % (médio-latérale) du poids. L'usage GRF → cinématique n'est pas démontré dans les parties lues | Code, modèles et données publics |
| DiffusionPoser, Van Wouwe et al. 2024 [18] | Combinaison arbitraire d'IMU et de semelles de pression | Mouvement du corps entier | Divers | n.i. | Pas de chiffres dans le résumé | Page projet |
| OmniPoser 2026 [19] | Entrées éparses hétérogènes (points clés, IMU, pose 6-DoF de la tête) ; **flow matching** conditionnel | SMPL | Divers | Non vérifié | Non vérifié | Non vérifié |

---

## 3. Fiches par travail

### 3.1 GRF ou GRFM (plateformes) → cinématique

**[1] Mazzà & Cappozzo 2004.** *An optimization algorithm for human joint angle time-history generation using external force data*, Annals of Biomedical Engineering 32(5):764–772.
- Méthode :
  - la cinématique est représentée par des B-splines ;
  - les GRF prédites par dynamique inverse sont confrontées aux GRF mesurées ;
  - les points de contrôle sont ajustés jusqu'à ce que les deux concordent.
- Le modèle est une chaîne plane à 3 DDL (flexion de la cheville, du genou et de la hanche) pour des tâches quasi planes.
- La validation est faite en simulation. L'écart RMS maximal vaut environ 6 % de l'amplitude crête à crête pour les angles.
- Attention : Chalabi et al. 2024 citent « moins de 3 % » ; le résumé PubMed dit 6 %.
- C'est le précédent historique de l'idée « GRFM → angles en squat », dans une approche à base de modèle.
- Sources : https://doi.org/10.1023/b:abme.0000030241.26857.75 ; https://pubmed.ncbi.nlm.nih.gov/15171630/

**[2] Sivakumar, Gopalai, Lim, Gouwanda et al. 2021.** *Joint angle estimation with wavelet neural networks*, Scientific Reports 11:10306.
- Entrée : la vGRF seule (2 plateformes Bertec), réduite à 22 caractéristiques prises à des événements du cycle.
- Sortie : les angles sagittaux de la cheville, du genou et de la hanche pendant la marche.
- Données : 30 sujets, 300 essais.
- Protocole : découpage aléatoire 70/30 sur les échantillons, répété 3 fois. Le texte lu ne décrit pas de séparation par sujet, et la séquence retenue est celle de plus faible RMSE.
- Résultats : RMSE de 2,07° (hanche) à 3,98° (genou) ; un MLP fait environ deux fois pire (5,96°).
- Source : https://www.nature.com/articles/s41598-021-89580-y

**[3] Ren, Wang, Li, Yue, Meng 2023.** *A Transformer-Based Neural Network for Gait Prediction in Lower Limb Exoskeleton Robots Using Plantar Force*, Sensors 23(14):6547.
- Malgré le titre, la « force plantaire » est mesurée par des plateformes Bertec : force 3 axes par pied, soit 6 canaux.
- Sorties : 4 angles (hanche et genou, des deux côtés), prédits 1, 3 ou 6 échantillons à l'avance.
- Données : 35 sujets en marche ; 3 sujets de test (inter-sujets).
- Résultats : MAE minimale d'environ 0,068 ; l'unité n'est pas donnée, probablement des angles normalisés (non vérifié).
- Les données ne sont pas publiques.
- Source : https://doi.org/10.3390/s23146547

**[4] Chalabi, Adjel, Bousquet, Sabbah, Watier, Bonnet 2024.** *Lower Limbs 3D Joint Kinematics Estimation From Force Plates Data and Machine Learning*, IEEE-RAS Humanoids 2024.
- Entrées : GRFM 6D de deux plateformes Sensix, plus la masse et les longueurs segmentaires, standardisées ; fenêtres de 0,4 s à 100 Hz.
- Modèle : Bi-LSTM (3×32) suivi d'un MLP (64, 256). Inférence en 12 µs sur GPU et 240 µs sur CPU.
- Sortie : 12 angles des jambes. Le modèle complet a 18 DDL, dont 6 pour le bassin.
- Données : 19 sujets, 3 essais de squat de 2 minutes : normal, avec orthèse de cheville, orthèse plus charges de 1,5 kg et 0,5 kg sur la jambe opposée.
- Protocole : 15 sujets en entraînement et 4 en validation ; les résultats sont donnés sur ces 4 sujets.
- Résultats : RMSE moyenne de 3,4°, 4,8° et 5,7° selon la condition ; flexion du genou jusqu'à 11,4° en squat normal ; corrélation la plus faible en pronation/supination de cheville.
- C'est **la référence directe** de notre travail, du même groupe : capteur, tâche et 12 DDL des jambes identiques.
- Sources : https://doi.org/10.1109/Humanoids58906.2024.10769846 ; texte intégral https://hal.science/hal-04749046

### 3.2 Semelles → cinématique

**[5][6] Sivakumar et al. 2018/2019.**
- [5] *Estimation of joint angle from ground reaction force in human gait*, IEEE IECBES 2018 : réseau feed-forward à 3 couches ; GRF de semelles Moticon → angle de cheville ; NRMSE < 9,112 %, ρ > 0,94.
- [6] *Artificial neural network based ankle joint angle estimation using instrumented foot insoles*, Biomed. Signal Process. Control 2019 : page éditeur inaccessible, chiffres non vérifiés.
- Sources : https://doi.org/10.1109/IECBES.2018.8626650 ; https://doi.org/10.1016/j.bspc.2019.101614

**[7] Choffin, Jeong, Callihan, Sazonov, Jeong 2022.** *Lower Body Joint Angle Prediction Using Machine Learning and Applied Biomechanical Inverse Dynamics*, Sensors 23(1):228.
- Entrée : 6 capteurs FSR par chaussure ; modèle par régression par processus gaussien (GPR).
- Sorties : angles de la cheville, du genou, de la hanche et de L5S1, axes X et Y, pendant le squat.
- Données : 37 sujets ; 33 en entraînement, 4 en test.
- Résultats : les RMSE ne sont rapportées que pour deux participants (0,21° à 4,51°).
- Limites : la référence est un système Xsens (IMU) et non l'optique ; Chalabi et al. 2024 critiquent ce point et le flou du protocole.
- Source : https://doi.org/10.3390/s23010228

**[8] Wu, Khirodkar, Koike, Kitani 2024.** *SolePoser: Full Body Pose Estimation using a Single Pair of Insole Sensor*, ACM UIST 2024.
- Entrées : semelles avec pression et IMU ; modèle : transformer à deux flux.
- Sortie : pose relative à la racine.
- Les chiffres originaux n'ont pas été vérifiés : texte intégral non consulté.
- GRIP [11] le reproduit comme baseline : PA-MPJPE de 34,52 mm (UnderPressure), 82,75 mm (PRISM), 97,11 mm (PSU-TMM100).
- Step2Motion indique que le code n'est pas disponible.
- Source : https://doi.org/10.1145/3654777.3676418

**[9] Gao et al. 2024.** *PressInPose: Integrating Pressure and Inertial Sensors for Full-Body Pose Estimation in Activities*, Proc. ACM IMWUT.
- Entrées : semelle (pression et IMU) plus une IMU au poignet.
- Particularité : des mouvements virtuels générés avec un LLM servent à synthétiser des IMU pour l'augmentation de données.
- Résultat : MPJPE de 7,75 cm.
- Source : https://doi.org/10.1145/3699773

**[10] Ponton, Alvarado, Foo, Pelechano, Andujar, Habermann 2026.** *Step2Motion: Locomotion Reconstruction from Pressure Sensing Insoles*, Computer Graphics Forum 45(2) ; arXiv 2510.22712 (PDF dans `papers/step2motion.pdf`).
- Entrées : 2 semelles Moticon OpenGo, soit par pied 16 pressions, l'accélération, la vitesse angulaire, la force totale et le CoP (50 dimensions).
- Modèle :
  - diffusion à base de transformer (200 pas, fenêtre W = 100 à 30 Hz) ;
  - corps découpé en 3 parties (jambe gauche, jambe droite, reste du corps) ;
  - attention croisée à 8 têtes, chacune dédiée à un groupe de capteurs (orteils, talon, IMU, force et CoP, par pied) ;
  - le déplacement de la racine est régressé à partir des IMU seules.
- Sortie : positions 3D des articulations relatives à la racine. Ce ne sont pas des angles.
- Données :
  - UnderPressure (environ 5 h, test sur le sujet 4) ;
  - jeu propre de 8 sujets (environ 3,6 h ; captures sans marqueurs).
- Résultats sur UnderPressure : MPJPE 7,2 cm, MPJPE_jambes 6,5 cm, MPJVE_jambes 26,1 cm/s.
- Sur la danse, la pression seule donne 25,7 cm contre 8,2 cm avec toutes les modalités.
- Les limites citées : le haut du corps est « intrinsèquement probabiliste » ; les squats sont difficiles à cause de la faible information sur le haut du corps ; il reste du glissement des pieds ; générer des données de semelles synthétiques est proposé comme perspective.
- Code, modèle et données sont publiés.
- Sources : https://arxiv.org/abs/2510.22712 ; https://doi.org/10.1111/cgf.70405 ; https://vcai.mpi-inf.mpg.de/projects/Step2Motion/

**[11] Hori, Song, Luo, Cao, Shin, Saito, Kitani 2026.** *Ground Reaction Inertial Poser (GRIP)*, CVPR 2026 ; arXiv 2603.16233.
- Entrées : 4 IMU, plus par pied la vGRF, le CoP 2D et les contacts. Les forces 3D et les moments ne sont pas utilisés.
- Modèle :
  - KinematicsNet estime l'état cinématique ;
  - DynamicsNet est un contrôleur PD qui pilote un humanoïde simulé.
- Sorties : 24 articulations SMPL.
- Résultats : meilleure MPJPE globale (182 mm sur PRISM, 218 mm sur UnderPressure) et pénétration du sol réduite. GlobalPose (6 IMU) reste meilleur en PA-MPJPE.
- Le jeu PRISM (6 sujets, environ 3,5 h) est annoncé public.
- Sources : https://arxiv.org/abs/2603.16233 ; https://ryosukehori.github.io/grip-project/

**[12] Han, Lee, Park, Akan, Luo, Kim 2024.** *Smart Insole: Predicting 3D human pose from foot pressure*, atelier NeurIPS 2024 « Touch Processing ».
- Plus de 600 capteurs par pied, pression seule. La page ne donne aucun chiffre.
- Source : https://openreview.net/forum?id=DX8C7rAi7O (page lue via https://neurips.cc/virtual/2024/105204)

**[13] Watanabe, Aisuwarya, Jing 2025.** *P2P-Insole*, IEEE MCSoC 2025 ; arXiv 2505.00755.
- Pression et IMU, transformer. Aucun chiffre dans le résumé.
- Source : https://arxiv.org/abs/2505.00755

### 3.3 Tapis de pression → pose

**[14] Luo et al. 2021.** *Intelligent Carpet: Inferring 3D Human Pose From Tactile Signals*, CVPR 2021.
- Entrée : tapis tactile bon marché de 9 216 capteurs.
- Sortie : 21 points clés 3D, supervisés par OpenPose et une triangulation multi-caméras.
- Résultat : erreur de localisation moyenne inférieure à 10 cm.
- Sources : https://doi.org/10.1109/CVPR46437.2021.01110 ; https://intcarpet.csail.mit.edu/ ; code https://github.com/yiyueluo/IntelligentCarpet

**[15] Ren et al. 2025.** *MotionPRO: Exploring the Role of Pressure in Human MoCap and Beyond*, CVPR 2025 ; arXiv 2504.05046.
- Données : 70 volontaires, 400 types de mouvement, 12,4 M de trames.
- Protocole : séparation 5:1 par participant.
- Résultats avec la pression seule : MPJPE 90,6 mm, bas du corps 58,5 mm ; Intelligent Carpet réentraîné fait 133,0 mm.
- Les auteurs concluent que la pression donne une trajectoire globale précise et une pose du bas du corps plausible.
- Sources : https://doi.org/10.1109/CVPR52734.2025.02585 ; https://arxiv.org/abs/2504.05046

### 3.4 Génératifs conditionnés par le contact ou la force

**[16] Jang, Bae, Lim, Kim, Jeong, Lee, Kim, Kim 2026.** *StepControl: Long-Horizon Human Motion Generation from Foot-Contact Schedules*, arXiv 2610.38153 (PDF dans `papers/stepcontrol.pdf`).
- Entrée : un calendrier binaire de contact gauche/droite, enrichi en 9 dimensions (états, posers, levers, transitions signées, masque).
- Modèle :
  - le calendrier est injecté par attention croisée dans chaque couche ;
  - guidage sans classifieur (classifier-free guidance) ;
  - niveaux de bruit différents par trame, déroulé autorégressif progressif (fenêtre de 30 trames : 10 d'historique, 20 futures).
- Évaluation : LAFAN1 (test sur le sujet 5).
- Résultats :
  - F1 des transitions de 42,27 % à 20 s, contre 14,60 % pour DART et 15,98 % pour ARDY ;
  - MPJPE du bas du corps alignée à la racine de 144 à 195 mm ;
  - glissement des pieds plus fort que les baselines tant qu'une correction post-hoc n'est pas appliquée (de 14,62 à 7,75 mm/trame avec la correction).
- Intérêt pour nous : l'information de contact seule suffit à **générer** une locomotion plausible, mais pas à la **reconstruire** fidèlement. C'est un argument pour l'intérêt de la GRFM 6D, plus riche.
- Sources : https://arxiv.org/abs/2610.38153 ; https://hojunjang17.github.io/StepControl

**[17] Tan, Van Wouwe, Werling, Liu, Delp, Hicks, Chaudhari 2026.** *GaitDynamics: a generative foundation model for analyzing human walking and running*, Nature Biomedical Engineering (prépublication Research Square 2025).
- Modèle : diffusion sur des fenêtres de 1,5 s (150 pas de temps) qui contiennent la vitesse du bassin, les angles, les vitesses angulaires et les GRF. Un modèle de raffinement ajoute la correspondance cinématique → forces.
- Données : 15 études d'AddBiomechanics (plus de 34,8 h).
- Tâches démontrées :
  - forces depuis la cinématique (MAE de 3,2 % du poids pour la composante verticale) ;
  - effet des modifications de marche sur le moment d'adduction du genou ;
  - effet de la vitesse de course.
- Comme le modèle est joint, compléter la cinématique à partir de forces connues est possible en principe, mais **ce n'est pas démontré** dans les parties lues.
- Code, modèles et données sont publics.
- Sources : https://doi.org/10.1038/s41551-025-01565-8 ; https://pmc.ncbi.nlm.nih.gov/articles/PMC12928157/ ; https://github.com/stanfordnmbl/GaitDynamics

**[18] Van Wouwe, Lee, Falisse, Delp, Liu 2024.** *DiffusionPoser*, CVPR 2024 ; arXiv 2308.16682.
- Diffusion autorégressive temps réel à partir de n'importe quelle combinaison de capteurs (IMU, semelles).
- Source : https://arxiv.org/abs/2308.16682

**[19] OmniPoser 2026,** arXiv 2610.19857.
- Flow matching conditionnel, une seule intégration d'ODE à l'inférence, entrées éparses (points clés, IMU, casque). Pas de capteur de force.
- Seul le résumé a été lu via la recherche ; les détails ne sont pas vérifiés.
- Source : https://arxiv.org/abs/2610.19857

### 3.5 Estimation de pose informée par la dynamique ou les contacts (contexte)

- **[20] Rempe et al. 2020.** *Contact and Human Dynamics from Monocular Video*, ECCV 2020. Contacts des pieds estimés, puis optimisation physique d'un modèle réduit pour corriger la pose issue de la vidéo. https://doi.org/10.1007/978-3-030-58558-7_5
- **[21] Yi et al. 2022.** *Physical Inertial Poser (PIP)*, CVPR 2022. 6 IMU ; estime le mouvement, les couples articulaires et les GRF. C'est la baseline de GRIP. https://doi.org/10.1109/CVPR52688.2022.01282
- **[22] Yuan et al. 2023.** *PhysDiff*, ICCV 2023. Projection physique (imitation dans un simulateur) à chaque pas de diffusion pour réduire le glissement des pieds. https://arxiv.org/abs/2212.02500
- **[23] Zatsiorsky & King.** *An algorithm for determining gravity line location from posturographic recordings*, J. Biomech. (Crossref : 1997). C'est la base classique pour retrouver la ligne de gravité (donc le CoM horizontal) depuis la plateforme de force, utile pour justifier notre contrainte « CoM aligné sur le CoP ». https://doi.org/10.1016/s0021-9290(97)00116-4

### 3.6 Apprentissage sur données synthétiques puis transfert au réel

- **[24] Dorschky, Nitschke, Martindale, van den Bogert, Koelewijn, Eskofier 2020.** *CNN-Based Estimation of Sagittal Plane Walking and Running Biomechanics From Measured and Simulated Inertial Sensor Data*, Frontiers Bioeng. Biotechnol. 8:604.
  - Méthode : des simulations 2D par contrôle optimal suivent des trajectoires mesurées et produisent des IMU synthétiques avec les variables biomécaniques correspondantes. Ces données **complètent** un jeu réel.
  - Résultat : la RMSE des angles baisse jusqu'à 17 % (hanche), 27 % (genou) et 23 % (cheville).
  - Les erreurs du modèle biomécanique limitent le gain sur les moments et les GRF ; les auteurs suggèrent l'adaptation de domaine.
  - C'est le précédent le plus proche de notre pipeline : contrôle optimal → données d'apprentissage.
  - Sources : https://doi.org/10.3389/fbioe.2020.00604 ; https://pubmed.ncbi.nlm.nih.gov/32671032/
- **[25] Mundt et al. 2020.** *Estimation of Gait Mechanics Based on Simulated and Measured IMU Data Using an Artificial Neural Network*, Frontiers Bioeng. Biotechnol. 8:41.
  - IMU simulées à partir de mocap optique, plus des données réelles ; 30 participants.
  - Résultats : RMSE des angles inférieure à 4,8°, r moyen de 0,85 ; agrandir le jeu de données améliore les angles.
  - Source : https://doi.org/10.3389/fbioe.2020.00041
- Voir aussi PressInPose [9] (IMU synthétiques) et la perspective de Step2Motion [10] (semelles synthétiques, qui exigeraient un modèle physique du contact pied-sol).

### 3.7 Sens inverse : cinématique → GRF (contexte seulement)

- **[26] Mourot, Hoyet, Le Clerc, Hellier 2022.** *UnderPressure*, Computer Graphics Forum 41(8) (SCA 2022).
  - Estime la vGRF répartie sur 16 capteurs par pied à partir du mouvement, puis en déduit les contacts (environ 95 % d'étiquettes correctes sur des sujets nouveaux) et nettoie le glissement des pieds par IK.
  - Le jeu de données public (10 sujets) sert aussi de benchmark à Step2Motion et GRIP.
  - Sources : https://doi.org/10.1111/cgf.14635 ; https://arxiv.org/abs/2208.04598 ; https://github.com/InterDigitalInc/UnderPressure
- **[27] Han et al. 2023.** *GroundLink*, SIGGRAPH Asia 2023.
  - Jeu de données mouvement + GRF/CoP par plateformes : 368 essais, environ 1,59 M de trames, 19 types de mouvement. GroundLinkNet prédit GRF et CoP depuis le mouvement.
  - Sources : https://doi.org/10.1145/3610548.3618247 ; https://arxiv.org/abs/2310.03930 ; https://csr.bu.edu/groundlink/
- **[28] Johnson, Alderson, Lloyd, Mian 2019.** *Predicting athlete ground reaction forces and moments from spatiotemporal driven CNN models*, IEEE TBME 66:689–694. Référence citée par GaitDynamics ; texte non consulté. https://doi.org/10.1109/TBME.2018.2854632
- **[29] Sabbah, Dumas, Pomarat, Robinet, Adjel, Watier, Bonnet 2024.** *Ground Reaction Forces and Moments Estimation from Embedded Insoles using Machine Learning Regression Models*, IEEE BioRob 2024.
  - Semelles → GRFM 6D, du même groupe. C'est le chaînon qui permettrait d'appliquer notre modèle avec des semelles. Chiffres non vérifiés.
  - Source : https://doi.org/10.1109/BioRob60516.2024.10719958
- GaitDynamics [17] (cinématique → GRF) et un travail de 2025 sur la dynamique de réaction au sol informée par la physique (arXiv 2507.01340, résumé seul, non vérifié).

---

## 4. Positionnement de notre travail

### Ce qui est nouveau (à revendiquer avec prudence)

1. **Premier modèle génératif (flow matching) GRFM → angles.**
   - Les travaux GRF → cinématique sur plateformes sont déterministes : optimisation [1], WNN [2], transformer [3], Bi-LSTM-MLP [4].
   - Les génératifs conditionnés par le pied utilisent des semelles avec IMU (Step2Motion, diffusion [10]) ou un contact binaire (StepControl [16]).
   - Aucun modèle de flow matching conditionné par des forces n'a été trouvé. OmniPoser [19] applique le flow matching à d'autres capteurs.
2. **Sortie corps entier, 29 angles, depuis les seules GRFM 6D.** Les travaux sur plateformes s'arrêtent aux jambes (≤ 12 DDL [4]), voire au plan sagittal [1][2]. Les travaux corps entier utilisent des semelles avec IMU, et souvent des IMU de poignet [9][11].
3. **Entraînement uniquement sur du synthétique issu du contrôle optimal, évalué sur du réel en LOSO.** Dorschky et al. [24] mélangent synthétique et réel, avec une entrée inertielle. Nous n'avons trouvé aucun travail GRF → cinématique entraîné sans donnée réelle.
4. **Analyse d'observabilité DDL par DDL avec un oracle intra-sujet.** La littérature constate seulement que le haut du corps est mal contraint (Step2Motion [10]) ou que les petits DDL corrèlent mal (pronation/supination dans [4]). Nous quantifions ce que contiennent les GRFM réelles : 7 DDL observables, le haut du corps distal non observable.
5. **Cohérence physique en post-traitement.** L'IK reconstruit le bassin et le corps entier ; erreur des pieds d'environ 1 cm ; CoM aligné sur le CoP (cf. Zatsiorsky & King [23]). Les autres travaux corrigent le glissement par IK (UnderPressure [26]), par simulation (GRIP [11]) ou par correction planaire (StepControl [16]), mais aucun n'impose l'équilibre CoM–CoP depuis des GRFM mesurées.
6. **Causalité.** La fenêtre de 1 s est causale et prédit l'instant t, donc le modèle est compatible avec le temps réel. Step2Motion débruite des fenêtres entières ; le Bi-LSTM de [4] est bidirectionnel à l'intérieur d'une fenêtre de 0,4 s.

### Ce qui est comparable

- **Chalabi et al. 2024 [4]** : même capteur, même tâche, mêmes 12 DDL des jambes. Leurs RMSE moyennes de 3,4° à 5,7° sont obtenues **avec un entraînement réel**, sur 15 sujets, et une validation sur 4 sujets.
  - Notre 9,7° sur les 12 DDL des jambes, en LOSO et sans donnée réelle d'entraînement, n'est **pas** directement comparable.
  - Il faut l'expliciter : protocole sim → réel, 7 sujets, un seul essai réel par sujet.
  - Si possible, ajouter le Bi-LSTM-MLP de [4] (ou notre Ridge) entraîné sur le même synthétique comme baseline.
- **Sivakumar et al. 2021 [2]** : 2 à 4° sur les angles sagittaux en marche, mais avec un découpage aléatoire par échantillon. C'est un protocole optimiste, comparable à notre oracle intra-sujet plutôt qu'à notre LOSO.
- **Step2Motion [10] et MotionPRO [15]** donnent des MPJPE de 6 à 9 cm, dont 5,8 à 6,5 cm sur les jambes. Pour se comparer, il faut convertir nos angles en positions et rapporter une MPJPE alignée à la racine (voir section 5).
- **Choffin et al. [7]** (squat, semelles FSR) donne une RMSE d'environ 0,2 à 4,5°, mais sur 2 participants et avec une référence Xsens. Il faut le citer avec réserve.

### Ce que les relecteurs risquent de demander

1. **Pourquoi pas de données réelles en entraînement**, alors que le même groupe a un jeu réel de 19 sujets [4] ? Il faudra :
   - un réglage fin sur du réel, ou un mélange synthétique + réel (comme [24]) ;
   - ou au moins la comparaison avec [4] sur les mêmes DDL.
2. **L'écart synthétique → réel.** Quelle part des 9,7° vient de l'écart de domaine et quelle part de l'inobservabilité ? Il faut l'erreur sur des variantes synthétiques tenues à l'écart, en regard de l'erreur sur l'essai réel, et l'écart avec l'oracle.
3. **La taille de l'échantillon.** 7 sujets, une seule tâche, un seul essai réel par sujet. Il faut la dispersion entre folds (moyenne ± écart-type par sujet) et éventuellement un test statistique contre les baselines.
4. **L'intérêt du génératif.** Si l'on rapporte une seule RMSE, pourquoi un modèle génératif ? Il faut montrer la dispersion des échantillons sur les DDL non observables (incertitude qui croît là où l'oracle échoue), sa calibration, et la moyenne d'échantillons comparée à un tirage unique.
5. **La définition de « DDL observable ».** Seuil, oracle Ridge (linéaire) : un oracle non linéaire changerait-il la liste ? Dépendance à la tâche (squat quasi symétrique et lent).
6. **L'équité des baselines.** Ridge et posture moyenne sont faibles ; il faut ajouter un modèle séquentiel déterministe (Bi-LSTM-MLP de [4], ou un transformer) entraîné sur le même synthétique.
7. **Le temps réel.** Latence d'inférence et nombre de pas d'ODE ; [4] annonce 12 µs.
8. **Le passage aux semelles.** Les semelles du commerce ne donnent ni efforts tangentiels ni moments complets (GRIP n'utilise que vGRF + CoP [11]). Quelle dégradation si l'on retire les efforts tangentiels ou les moments ? Une ablation par canal serait utile, et [29] est à citer.
9. **La généralisation à d'autres mouvements** (marche, assis-debout). Le contrôle optimal permet d'en générer : c'est un argument à mettre en avant en perspective.
10. **La calibration de l'offset.** Si une calibration statique par sujet est utilisée, il faut dire qu'elle suppose une mesure cinématique, et donner les résultats avec et sans.

---

## 5. Métriques à rapporter

### Angles (comparaison avec [2][3][4][7][24])

- **RMSE par DDL en degrés**, gauche et droite séparés, plus :
  - la moyenne sur les 12 DDL des jambes (comparable à [4]) ;
  - la moyenne sur les 7 DDL observables ;
  - la moyenne sur les 29 DDL.
- **Coefficient de corrélation de Pearson par DDL** ([2] donne ρ̄, [4] donne CC). Il aide à séparer l'erreur de biais (offset de posture) de l'erreur de forme.
- **RMSE après retrait du biais moyen par sujet**, pour isoler l'effet de la calibration de l'offset.
- **NRMSE en % de l'amplitude** (utilisée par [1] et [5]), utile quand l'amplitude diffère entre DDL et entre sujets.
- Pour chaque métrique : moyenne ± écart-type entre les 7 folds (sujets), et non entre trames.
- Les mêmes métriques pour les baselines : posture moyenne, Ridge, oracle Ridge intra-sujet, et si possible un modèle séquentiel déterministe.

### Positions (comparaison avec [10][11][14][15][16])

- **MPJPE alignée à la racine (bassin) en cm**, corps entier et **jambes seules** (hanches, genoux, chevilles, pieds), comme MPJPE_Legs dans Step2Motion et Lower-body MPJPE dans MotionPRO et StepControl.
- **PA-MPJPE** (après Procrustes), qui est la métrique de SolePoser et GRIP.
- **MPJVE des jambes en cm/s** (Step2Motion), pour la qualité temporelle ; éventuellement l'accélération ou le jerk (GRIP, StepControl).
- **Erreur de position des pieds** après IK (notre environ 1 cm), et **glissement du pied d'appui** en mm/trame ou m/s (StepControl, GRIP).
- **Distance horizontale CoM–CoP** (ou CoM–ligne de gravité [23]) : métrique de cohérence physique propre à notre approche.
- Pour la trajectoire du bassin : erreur de position de la racine (MRPE) si le bassin reconstruit par l'IK est comparé à la mocap.

### Pour le modèle génératif

- Dispersion des échantillons par DDL, comparée à l'erreur : une couverture empirique, par exemple la fraction des trames où la vérité terrain tombe dans l'intervalle à 90 %.
- Nombre d'échantillons et de pas d'ODE, temps d'inférence.

---

## 6. Sources

Sources primaires consultées (texte intégral ou résumé officiel) :

1. Mazzà C., Cappozzo A. (2004). An optimization algorithm for human joint angle time-history generation using external force data. *Ann. Biomed. Eng.* 32(5):764–772. https://doi.org/10.1023/b:abme.0000030241.26857.75 — PubMed : https://pubmed.ncbi.nlm.nih.gov/15171630/
2. Sivakumar S., Gopalai A.A., Lim K.H., Gouwanda D. et al. (2021). Joint angle estimation with wavelet neural networks. *Sci. Rep.* 11:10306. https://www.nature.com/articles/s41598-021-89580-y
3. Ren B., Wang Y., Li Z., Yue H., Meng Q. (2023). A Transformer-Based Neural Network for Gait Prediction in Lower Limb Exoskeleton Robots Using Plantar Force. *Sensors* 23(14):6547. https://doi.org/10.3390/s23146547
4. Chalabi K., Adjel M., Bousquet T., Sabbah M., Watier B., Bonnet V. (2024). Lower Limbs 3D Joint Kinematics Estimation From Force Plates Data and Machine Learning. *IEEE-RAS Humanoids 2024*. https://doi.org/10.1109/Humanoids58906.2024.10769846 — HAL : https://hal.science/hal-04749046
5. Sivakumar S., Gopalai A.A., Gouwanda D., Lim K.H. (2018). Estimation of joint angle from ground reaction force in human gait. *IEEE IECBES 2018*, pp. 623–628. https://doi.org/10.1109/IECBES.2018.8626650 — notice : https://research.monash.edu/en/publications/estimation-of-joint-angle-from-ground-reaction-force-in-human-gai/
6. Sivakumar S., Gopalai A.A., Lim K.H., Gouwanda D. (2019). Artificial neural network based ankle joint angle estimation using instrumented foot insoles. *Biomed. Signal Process. Control*. https://doi.org/10.1016/j.bspc.2019.101614 (contenu non vérifié)
7. Choffin Z., Jeong N., Callihan M., Sazonov E., Jeong S. (2022). Lower Body Joint Angle Prediction Using Machine Learning and Applied Biomechanical Inverse Dynamics. *Sensors* 23(1):228. https://doi.org/10.3390/s23010228
8. Wu E., Khirodkar R., Koike H., Kitani K. (2024). SolePoser: Full Body Pose Estimation using a Single Pair of Insole Sensor. *ACM UIST 2024*. https://doi.org/10.1145/3654777.3676418
9. Gao et al. (2024). PressInPose: Integrating Pressure and Inertial Sensors for Full-Body Pose Estimation in Activities. *Proc. ACM IMWUT*. https://doi.org/10.1145/3699773
10. Ponton J.L., Alvarado E., Foo L.G., Pelechano N., Andujar C., Habermann M. (2026). Step2Motion: Locomotion Reconstruction from Pressure Sensing Insoles. *Computer Graphics Forum* 45(2). https://arxiv.org/abs/2510.22712 — https://doi.org/10.1111/cgf.70405 — projet : https://vcai.mpi-inf.mpg.de/projects/Step2Motion/
11. Hori R., Song J.-T., Luo Z., Cao J., Shin S., Saito H., Kitani K. (2026). Ground Reaction Inertial Poser: Physics-based Human Motion Capture from Sparse IMUs and Insole Pressure Sensors. *CVPR 2026*. https://arxiv.org/abs/2603.16233 — projet : https://ryosukehori.github.io/grip-project/
12. Han I., Lee S., Park S., Akan E., Luo Y., Kim K. (2024). Smart Insole: Predicting 3D human pose from foot pressure. *NeurIPS 2024 Workshop on Touch Processing*. https://openreview.net/forum?id=DX8C7rAi7O — https://neurips.cc/virtual/2024/105204
13. Watanabe A., Aisuwarya R., Jing L. (2025). P2P-Insole: Human Pose Estimation Using Foot Pressure Distribution and Motion Sensors. *IEEE MCSoC 2025*. https://arxiv.org/abs/2505.00755
14. Luo Y., Li Y., Foshey M., Shou W., Sharma P., Palacios T., Torralba A., Matusik W. (2021). Intelligent Carpet: Inferring 3D Human Pose From Tactile Signals. *CVPR 2021*. https://doi.org/10.1109/CVPR46437.2021.01110 — projet : https://intcarpet.csail.mit.edu/ — code : https://github.com/yiyueluo/IntelligentCarpet
15. Ren S., Lu Y., Huang J., Zhao J., Zhang H., Yu T., Shen Q., Cao X. (2025). MotionPRO: Exploring the Role of Pressure in Human MoCap and Beyond. *CVPR 2025*. https://doi.org/10.1109/CVPR52734.2025.02585 — https://arxiv.org/abs/2504.05046
16. Jang H., Bae J., Lim D., Kim T., Jeong S., Lee Y., Kim Y.S., Kim Y.M. (2026). StepControl: Long-Horizon Human Motion Generation from Foot-Contact Schedules. arXiv 2610.38153. https://arxiv.org/abs/2610.38153 — projet : https://hojunjang17.github.io/StepControl
17. Tan T., Van Wouwe T., Werling K.F., Liu C.K., Delp S.L., Hicks J.L., Chaudhari A.S. (2026). GaitDynamics: a generative foundation model for analyzing human walking and running. *Nature Biomedical Engineering*. https://doi.org/10.1038/s41551-025-01565-8 — PMC : https://pmc.ncbi.nlm.nih.gov/articles/PMC12928157/ — code : https://github.com/stanfordnmbl/GaitDynamics
18. Van Wouwe T., Lee S., Falisse A., Delp S., Liu C.K. (2024). DiffusionPoser: Real-time Human Motion Reconstruction From Arbitrary Sparse Sensors Using Autoregressive Diffusion. *CVPR 2024*. https://arxiv.org/abs/2308.16682
19. OmniPoser: Flexible Human Motion Recovery in the Wild with Masked Flow Matching (2026). arXiv 2610.19857. https://arxiv.org/abs/2610.19857 (non vérifié au-delà du résumé)
20. Rempe D., Guibas L.J., Hertzmann A., Russell B., Villegas R., Yang J. (2020). Contact and Human Dynamics from Monocular Video. *ECCV 2020*. https://doi.org/10.1007/978-3-030-58558-7_5
21. Yi X., Zhou Y., Habermann M., Shimada S., Golyanik V., Theobalt C., Xu F. (2022). Physical Inertial Poser (PIP). *CVPR 2022*. https://doi.org/10.1109/CVPR52688.2022.01282
22. Yuan Y., Song J. et al. (2023). PhysDiff: Physics-Guided Human Motion Diffusion Model. *ICCV 2023*. https://arxiv.org/abs/2212.02500
23. Zatsiorsky V.M., King D.L. An algorithm for determining gravity line location from posturographic recordings. *J. Biomech.* https://doi.org/10.1016/s0021-9290(97)00116-4
24. Dorschky E., Nitschke M., Martindale C.F., van den Bogert A.J., Koelewijn A.D., Eskofier B.M. (2020). CNN-Based Estimation of Sagittal Plane Walking and Running Biomechanics From Measured and Simulated Inertial Sensor Data. *Front. Bioeng. Biotechnol.* 8:604. https://doi.org/10.3389/fbioe.2020.00604
25. Mundt M., Koeppe A., David S., Witter T., Bamer F., Potthast W., Markert B. (2020). Estimation of Gait Mechanics Based on Simulated and Measured IMU Data Using an Artificial Neural Network. *Front. Bioeng. Biotechnol.* 8:41. https://doi.org/10.3389/fbioe.2020.00041
26. Mourot L., Hoyet L., Le Clerc F., Hellier P. (2022). UnderPressure: Deep Learning for Foot Contact Detection, Ground Reaction Force Estimation and Footskate Cleanup. *Computer Graphics Forum* 41(8):195–206. https://doi.org/10.1111/cgf.14635 — https://arxiv.org/abs/2208.04598 — code : https://github.com/InterDigitalInc/UnderPressure
27. Han X., Senderling B., To S., Kumar D., Whiting E., Saito J. (2023). GroundLink: A Dataset Unifying Human Body Movement and Ground Reaction Dynamics. *SIGGRAPH Asia 2023*. https://doi.org/10.1145/3610548.3618247 — https://arxiv.org/abs/2310.03930 — https://csr.bu.edu/groundlink/
28. Johnson W.R., Alderson J., Lloyd D., Mian A. (2019). Predicting athlete ground reaction forces and moments from spatiotemporal driven CNN models. *IEEE TBME* 66:689–694. https://doi.org/10.1109/TBME.2018.2854632 (texte non consulté)
29. Sabbah M., Dumas R., Pomarat Z., Robinet L., Adjel M., Watier B., Bonnet V. (2024). Ground Reaction Forces and Moments Estimation from Embedded Insoles using Machine Learning Regression Models. *IEEE BioRob 2024*. https://doi.org/10.1109/BioRob60516.2024.10719958 (texte non consulté)

### Limites de cette recherche

- Pages inaccessibles : ScienceDirect ([6]), CVF open access (texte relu via le PDF du projet pour [14]), OpenReview ([12]) et l'API arXiv.
- Pour [8], [9] et [28], seuls les résumés ou des reproductions par d'autres articles ont été lus.
- Les unités des MAE de [3] ne sont pas précisées dans la source.
- Le découpage par sujet de [2] et le protocole de [14] ne sont pas confirmés.
- L'usage GRF → cinématique de GaitDynamics [17] n'est pas confirmé.
- La recherche a porté sur les bases ouvertes (Crossref, PubMed, HAL, arXiv, pages éditeur). Des travaux de biomécanique sous accès payant (Gait & Posture, J. Biomech.) qui prédiraient des angles depuis des plateformes ont pu échapper aux requêtes.
