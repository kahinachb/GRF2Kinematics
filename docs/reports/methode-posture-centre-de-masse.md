# Estimer la posture du corps entier à partir des GRFM en passant par le centre de masse

Rapport du 7 décembre 2026 : méthode, résultats sur les 30 essais réels des 7 sujets, et comparaison avec le FM causal.

La justification théorique est dans `docs/research/formulation-grfm-cinematique.md`.

---

## 1. Résumé

- **Principe.** Les GRFM ne contraignent la cinématique qu'à travers les 6 équations de Newton-Euler du corps entier.
  En pratique, elles donnent la trajectoire du **centre de masse (CoM)**, et rien d'autre de fiable. La méthode se
  fait donc en deux étapes, **sans réseau de neurones et sans données synthétiques** :
  1. estimer le CoM à partir des GRFM, par la physique ;
  2. chercher, à chaque frame, la posture la plus probable compatible avec ce CoM et avec des pieds posés sur les
     plateformes.
- **Squats, protocole LOSO du FM** (GRFM corrigées par le pipeline de génération). Sans aucune mocap du sujet testé,
  la méthode donne 8,7° sur les jambes, 11,1° sur les DDL observables et 10,9° sur les 29 DDL. Le FM donne 9,4°,
  11,8° et 11,9°.
- **Squats, mêmes GRFM brutes pour les deux méthodes** : 9,1° contre 10,9° sur les jambes.
- **Avec le vrai CoM** (borne supérieure), la méthode atteint 6,0° sur les jambes. Le levier principal est donc
  l'estimation de la **hauteur** du CoM.
- **Sur les 23 essais des autres tâches** (debout, genoux presque tendus), le FM, entraîné sur des squats,
  s'effondre : 13,9° sur les jambes, contre 7,8° pour la méthode. Mais la méthode ne fait qu'à peine mieux que la
  posture moyenne (8,1°). Dans ces tâches, le mouvement se fait surtout dans l'espace que les GRFM ne voient pas.
- **Le haut du corps** n'est retrouvé par aucune méthode mieux que par la posture moyenne : il est dans l'espace nul.

## 2. L'idée en bref

Les équations du mouvement du corps entier contiennent les couples musculaires, inconnus, sauf leurs 6 lignes de base
flottante :

$$
F = m(\ddot c - g), \qquad M_O - c \times F = \dot L_G
$$

Les GRFM donnent donc au mieux le centre de masse $c(t)$ et le moment cinétique $L_G(t)$. Dans nos essais, $L_G$ est
trop faible pour être retrouvé, et il reste $c(t)$ : 3 signaux.

Avec les pieds fixés, il reste environ 23 DDL libres. Toutes les postures qui ont le même CoM et les mêmes pieds
donnent exactement les mêmes GRFM. Il faut donc un **a priori** sur les postures humaines pour choisir entre elles.

Les jambes sont bien déterminées : pieds fixés et hauteur du CoM fixent presque la flexion. Les bras et la tête ne le
sont pas : ils pèsent peu, donc les bouger ne change presque pas le CoM.

## 3. Méthode

### 3.1 Ce qui est utilisé

| | Origine |
|---|---|
| GRFM du sujet testé (6 composantes par plateforme) | mesure, **seule entrée variable** |
| Modèle mis à l'échelle du sujet (URDF : longueurs, masses des segments) | construit à partir de sa mocap (voir les limites, section 7) |
| A priori sur les 29 angles (moyenne, covariance) | mocap des **6 autres sujets** (LOSO) |
| Correction de la pose des pieds tirée du CoP | GRFM et mocap des **6 autres sujets** (LOSO) |
| Orientation initiale du bassin | moyenne des **6 autres sujets** (LOSO) |

Aucune donnée synthétique n'est utilisée. La mocap du sujet testé ne sert qu'à calculer l'erreur.

### 3.2 Étape A : centre de masse à partir des GRFM

Script : `analysis/centroidal_from_grfm.py`, variante `zupt_stand`. On utilise le torseur total des deux plateformes.

- **Masse :** $m = \overline{F_z}/g$ sur l'essai.
- **Vertical :** double intégration de $\ddot c_z = F_z/m - g$, avec un lisseur de Kalman (RTS). L'état est la
  position, la vitesse et un biais d'accélération.
- **Recalage aux instants immobiles**, détectés sur les forces (écart-type de $|F|$ inférieur à 1 % du poids sur
  0,5 s) :
  - vitesse nulle ;
  - hauteur égale à la hauteur debout du modèle, $h_{\text{debout}}(\beta)$. C'est l'hypothèse « immobile ⇒
    debout ».
- **Horizontal :** le CoM est sur la droite d'action du torseur,
  $c_x = (c_z F_x - M_y)/F_z$ et $c_y = (M_x + c_z F_y)/F_z$, sans intégration.

Précision sur les squats, mesurée contre le CoM calculé sur la mocap :
- **horizontal :** 0,3 cm (x) et 0,7 cm (y) ;
- **vertical :** 5 cm en moyenne. Les déplacements d'un mouvement sont justes à 0,4 cm près ; c'est la hauteur
  absolue qui est approximative, par l'hypothèse « immobile ⇒ debout ».

### 3.3 Pose des pieds à partir du CoP

1. **Pose brute.** Pour chaque pied :
   - le CoP moyen sur l'essai est placé au barycentre des marqueurs de semelle du modèle (talon, orteil,
     5ᵉ métatarse) ;
   - la semelle est à plat ;
   - les deux pieds pointent perpendiculairement à la droite qui joint les deux CoP moyens.
2. **Correction.** On applique le décalage moyen entre pose brute et pose mocap, par pied, appris sur les 6 autres
   sujets. Ce décalage correspond surtout à l'ouverture des pieds (environ 14°) et à la position du CoP moyen le long
   du pied.

L'erreur restante est d'environ 2 à 3 cm et 7° par pied.

### 3.4 Étape B : posture la plus probable

Scripts : `analysis/posture_from_com.py` (squats) et `analysis/posture_all_tasks.py` (tous les essais).

À chaque frame, on cherche la configuration $q$ (bassin 6 DDL et 29 angles) qui minimise :

$$
\sum_{\text{pieds}} \big\|\log_6(T_{\text{pied}}^{-1}\,\mathrm{FK}_{\text{pied}}(q))\big\|^2_{\sigma_f}
+ \frac{\|c(q;\beta) - \hat c\|^2}{\sigma_c^2}
+ (\theta-\mu)^\top \Sigma^{-1} (\theta-\mu)
+ \|q \ominus q_{t-1}\|^2_{\sigma_s}
+ \text{butées}
$$

| Terme | Réglage |
|---|---|
| Pieds | $\sigma_f$ = 0,5 cm et 1° |
| Centre de masse | $\sigma_c$ = 0,5 cm sur les trois axes. Un σ lâche sur z laisse l'a priori ramener la profondeur vers la moyenne (Christine : 9,4° au lieu de 4,7°). |
| A priori gaussien | moyenne $\mu$, covariance $\Sigma$ (+ 1° de régularisation) |
| Continuité avec la frame précédente | faible : 5° et 2 cm par frame |
| Butées articulaires de l'URDF | pénalité douce, 1° au-delà de la butée |

**Résolution.** Gauss-Newton amorti, avec les jacobiennes de Pinocchio. Chaque frame est résolue à partir de deux
points :
- la solution de la frame précédente ;
- la posture a priori, sans le terme de continuité.

On garde la solution de coût le plus bas, hors continuité. Il faut ces deux départs : avec la seule solution
précédente, le solveur peut glisser vers une autre posture **de même CoM** et y rester (Subject1 : 14,4° au lieu
de 5,6°).

Il faut aussi les butées : sans elles, des pieds décalés de 5 cm poussent les genoux en hyperextension (squat de
Subject1 : 42° au lieu de 11°).

Le calcul prend environ 5 à 20 s par essai de 45 s sur un CPU.

### 3.5 Évaluation

- **LOSO sur les 7 sujets.**
- **Métrique :** RMSE en degrés à partir de la frame 199, comme le rapport LOSO du FM. On moyenne sur les DDL d'un
  ensemble, puis sur les essais d'un sujet, puis sur les sujets.
- **Ensembles :**
  - jambes (12), haut du corps (17), 29 DDL ;
  - DDL observables du squat (7), définis par l'oracle : flexions hanche, genou, cheville et inclinaison latérale
    lombaire.
- **Le FM est toujours évalué avec ses checkpoints LOSO existants, un tirage par frame.**

## 4. Données

Chaque sujet a 4 ou 5 essais réels de 45 s (`DATA/Vinc/<Sujet>/Trial*`), soit 30 en tout :
- **le squat** (7 essais) : c'est l'essai de référence dont sont générées les variantes synthétiques ;
- **23 essais d'autres tâches debout**, que je n'ai pas encore identifiées. Les deux pieds restent sur les
  plateformes, les genoux bougent peu (amplitude de 0,5 à 28°), et l'on voit des déplacements du bassin de 15 à 35 cm
  ainsi que des mouvements de hanche, de tronc et de bras.

Les GRFM viennent de `kinetics_glob_filtered_.csv` (repère monde, moments à l'origine), filtrées à 2 Hz.

Pour les squats, il existe aussi la version corrigée par le pipeline de génération (`REAL_REFS`), sur laquelle le FM
a été évalué jusqu'ici. Les deux versions ne diffèrent vraiment que sur **Mz**. Le FM y est sensible : sur le squat
de Christine, il donne 8,7° sur les jambes avec les GRFM brutes et 6,8° avec les corrigées, et c'est Mz seul qui fait
la différence. La méthode par le CoM n'utilise pas Mz.

La correction du pipeline varie dans le temps et n'est pas documentée : on ne peut pas la reproduire sur les autres
essais. Les résultats sont donc donnés sous les deux formes.

## 5. Squats : comparaison avec le FM

### 5.1 Protocole LOSO du FM (GRFM corrigées par le pipeline)

Résultats de `results/posture_from_com/posture_from_com.md`. RMSE en degrés, moyenne sur les 7 sujets.

| Estimation | Jambes (12) | Haut du corps (17) | 29 DDL | DDL observables (7) | Genoux | CC jambes |
|---|---:|---:|---:|---:|---:|---:|
| Posture moyenne des autres sujets | 14,92 | **11,87** | 13,13 | 20,90 | 33,3 | – |
| Pieds mocap + vrai CoM (borne supérieure) | **5,71** | 14,14 | 10,65 | **6,51** | **6,3** | **0,78** |
| Pieds CoP + vrai CoM | 6,04 | 12,54 | **9,85** | 6,56 | 7,5 | 0,76 |
| Pieds mocap + CoM estimé | 8,50 | 13,93 | 11,69 | 11,23 | 16,9 | 0,70 |
| **Pieds CoP + CoM estimé (aucune mocap du sujet)** | **8,70** | 12,42 | **10,88** | **11,05** | **17,1** | 0,69 |
| FM causal LOSO | 9,44 | 13,58 | 11,87 | 11,76 | 18,1 | 0,69 |

Jambes, par sujet :

| Sujet | Posture moyenne | Pieds CoP + vrai CoM | **Pieds CoP + CoM estimé** | FM |
|---|---:|---:|---:|---:|
| Christine | 14,47 | 6,05 | **4,93** | 6,81 |
| Jeremy | 16,25 | 4,49 | **7,28** | 10,09 |
| Jovana | 14,97 | 6,86 | 11,83 | **8,94** |
| Maria | 14,03 | 5,80 | **8,88** | 10,78 |
| Serge | 12,36 | 7,11 | 9,83 | **7,67** |
| Subject1 | 16,34 | 5,92 | **9,17** | 10,69 |
| Vincent | 16,00 | 6,06 | **8,97** | 11,10 |

La méthode fait mieux que le FM pour 5 sujets sur 7. Elle perd sur Jovana et Serge, où l'écart entre vrai CoM et CoM
estimé est le plus grand (environ 5° et 3°). Pour Jovana, la cause est vue : elle marque des pauses en bas du squat,
que l'hypothèse « immobile ⇒ debout » prend pour la position debout. Pour Serge, la cause reste à vérifier.

### 5.2 Mêmes GRFM brutes pour les deux méthodes

Résultats de `results/all_tasks/all_tasks.md`. L'a priori est appris sur **toutes les tâches** des autres sujets,
sauf mention contraire.

| Estimation | Jambes (12) | Haut du corps (17) | 29 DDL | Flexions des jambes (6) | DDL observables (7) |
|---|---:|---:|---:|---:|---:|
| Posture moyenne (a priori toutes tâches) | 16,70 | **11,86** | 13,86 | 27,21 | 23,59 |
| Pieds CoP + vrai CoM | **6,54** | 12,39 | **9,97** | **7,96** | **7,18** |
| **Pieds CoP + CoM estimé** | **9,13** | 12,41 | **11,05** | **12,96** | **11,40** |
| Pieds CoP + CoM estimé, a priori squats seuls | 9,85 | 12,62 | 11,47 | 14,52 | 12,67 |
| FM causal LOSO | 10,91 | 13,50 | 12,43 | 15,84 | 13,91 |

### 5.3 Lecture

1. **À GRFM égales, la méthode fait mieux que le FM sur les squats :**
   - jambes : −1,8° (9,1° contre 10,9°) ;
   - DDL observables : −2,5° ;
   - 29 DDL : −1,4°.

   Avec le protocole du FM, qui l'avantage par la correction de Mz, l'écart reste en faveur de la méthode, mais
   réduit : −0,7° sur les jambes.
2. **La borne supérieure (vrai CoM) est à 6,0–6,5° sur les jambes.** Presque tout l'écart avec la méthode vient de la
   hauteur du CoM : 7,5° contre 17,1° sur les genoux. C'est donc l'ancrage de la hauteur qu'il faut améliorer, pas la
   modélisation.
3. **Un a priori appris sur toutes les tâches fait mieux, sur les squats, qu'un a priori appris sur les squats
   seuls** : 9,1° contre 9,9° sur les jambes. Il est appris sur 4 à 5 fois plus de données, et la physique (le CoM)
   fait le travail spécifique à la tâche.
4. **Haut du corps :** la posture moyenne reste la meilleure (11,9°). La méthode (12,4°) est plus proche de cette
   référence que le FM (13,5°).

## 6. Autres tâches : test de généralité

Les 23 essais non-squat. Les deux méthodes reçoivent les mêmes GRFM brutes. Le FM n'a vu que des squats
(synthétiques) à l'entraînement. L'a priori de la méthode est appris sur toutes les tâches des 6 autres sujets.

| Estimation | Jambes (12) | Haut du corps (17) | 29 DDL | Flexions des jambes (6) | Tronc et cou (5) | CC jambes | CC haut du corps |
|---|---:|---:|---:|---:|---:|---:|---:|
| Posture moyenne (a priori toutes tâches) | 8,12 | 13,07 | 11,02 | 8,80 | **8,00** | – | – |
| Pieds CoP + vrai CoM | 8,09 | 13,33 | 11,16 | 9,34 | 8,36 | 0,29 | 0,12 |
| **Pieds CoP + CoM estimé** | **7,82** | **12,84** | **10,76** | 8,90 | 8,14 | 0,28 | 0,10 |
| Pieds CoP + CoM estimé, a priori squats seuls | 7,94 | 13,53 | 11,22 | 8,94 | 8,43 | 0,23 | 0,00 |
| FM causal LOSO | 13,85 | 15,05 | 14,55 | 19,87 | 9,64 | 0,17 | 0,02 |

RMSE par DDL notables, en degrés (moyenne sur les 23 essais) :

| DDL | Posture moyenne | Vrai CoM | CoM estimé | FM |
|---|---:|---:|---:|---:|
| Abduction de hanche D / G | 7,9 / 8,1 | **4,4 / 3,9** | 5,6 / 5,6 | 7,1 / 6,9 |
| Flexion de hanche D / G | 11,9 / 10,4 | 11,7 / 11,1 | 10,8 / 10,3 | 22,4 / 20,7 |
| Flexion de genou D / G | **8,8 / 9,8** | 11,1 / 11,2 | 9,2 / 11,0 | 27,3 / 25,2 |

**Lecture :**
1. **Le FM ne se généralise pas** : 13,9° sur les jambes, contre 8,1° pour la posture moyenne. Il voit des squats
   partout, avec 25 à 27° d'erreur sur les genoux, alors que les genoux bougent à peine. L'absence de correction de
   Mz le pénalise un peu (environ 1,5° sur les squats), mais n'explique pas un tel écart.
2. **La méthode ne fait qu'à peine mieux que la posture moyenne** : −0,3° sur les jambes, −0,2° sur le haut du
   corps, avec des corrélations faibles (0,28). **Même le vrai CoM n'apporte presque rien** (8,1°).

   C'est attendu : dans ces tâches, les genoux restent tendus et le mouvement est surtout du tronc et des bras, ou une
   flexion de hanche compensée. Ces mouvements déplacent peu le CoM, ou le déplacent de façons que plusieurs postures
   expliquent. Ils sont dans l'espace nul des GRFM. Aucun estimateur ne peut alors faire beaucoup mieux qu'un bon a
   priori.
3. **La seule information nette est le transfert de poids latéral.** Le CoM fait passer l'erreur sur l'abduction de
   hanche de 8° à 4°, ou à 5,6° avec le CoM estimé.
4. **Pas de perte non plus** : contrairement au FM, la méthode ne fait jamais nettement pire que la posture moyenne.
   L'a priori toutes tâches compte ici : avec l'a priori squats seuls, le haut du corps se dégrade (13,5° contre
   12,8°).

### Sur les 30 essais

| Estimation | Jambes (12) | Haut du corps (17) | 29 DDL |
|---|---:|---:|---:|
| Posture moyenne (a priori toutes tâches) | 10,16 | 12,81 | 11,71 |
| **Pieds CoP + CoM estimé** | **8,12** | **12,76** | **10,84** |
| FM causal LOSO | 13,15 | 14,68 | 14,04 |

## 7. Limites et points d'équité

- **Modèle mis à l'échelle.** Il est construit à partir de la mocap du sujet testé : longueurs et masses des
  segments, et hauteur debout utilisée pour recaler le CoM. C'est la seule information spécifique au sujet qui ne
  vient pas des GRFM. En usage réel, il viendrait de mesures anthropométriques. La sensibilité à ce point n'est pas
  encore mesurée.
- **Le FM utilise aussi de la mocap en entrée.** Ses moments sont exprimés au « point pied », qui est la projection
  de la mocap à chaque frame. Il ne reçoit en revanche aucune anthropométrie.
- **« Immobile ⇒ debout »** est un a priori de tâche. Il est faux quand le sujet s'arrête en position basse, ce qui
  explique le résultat moins bon pour Jovana sur le squat.
- **Données de l'a priori.** La méthode apprend sur les essais réels des 6 autres sujets, dans le même laboratoire et
  avec le même protocole. Le FM apprend sur des variantes synthétiques des mêmes sujets.
- **Pieds fixes sur tout l'essai.** C'est vrai ici, pas pour la marche.
- **FM :** un seul seed, un seul tirage par frame. Sur les autres essais, il est privé de la correction de Mz qui
  l'avantage sur les squats.
- **Tâches des 23 autres essais** : pas encore identifiées. La lecture de la section 6 repose sur leurs amplitudes
  articulaires.

## 8. Suites proposées

1. **Ancrer la hauteur du CoM par l'a priori de posture**, à la place de « immobile ⇒ debout ». Il faut estimer le CoM
   et la posture ensemble, avec une vraisemblance sur l'accélération du CoM. C'est le plus gros gain possible sur le
   squat : de 17° à environ 7,5° sur les genoux.
2. **Sensibilité à l'anthropométrie** : construire un modèle à partir de la taille et de la masse seules, et mesurer
   la perte.
3. **Haut du corps** : un a priori qui le maintient près de la moyenne.
4. **Identifier les tâches des 23 essais** et lire les résultats par tâche.
5. **Marche ou autres changements de contact** (AddBiomechanics, ticket #17), pour tester la formulation hors double
   appui.

## Fichiers

| Fichier | Rôle |
|---|---|
| `analysis/centroidal_from_grfm.py` | étape A, CoM à partir des GRFM (et expérience 2) |
| `analysis/posture_from_com.py` | étape B sur les squats, protocole LOSO du FM |
| `analysis/real_trials.py` | chargement des 30 essais réels |
| `analysis/posture_all_tasks.py` | étape B sur les 30 essais |
| `analysis/fm_all_trials.py` | FM causal sur les 30 essais |
| `analysis/all_tasks_report.py` | tableaux de `results/all_tasks/all_tasks.md` |
| `docs/research/formulation-grfm-cinematique.md` | formulation et observabilité |
