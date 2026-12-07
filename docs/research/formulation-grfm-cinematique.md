# Estimer la cinématique du corps entier à partir des GRFM : formulation du problème

Note du 7 décembre 2026. On repart des bases, sans supposer de modèle ni de tâche : le squat n'est qu'un cas
particulier. La section 6 donne le résultat de la première vérification sur les essais réels (expérience 2).

---

## 1. Résumé

- Les GRFM ne contraignent le mouvement qu'à travers **les 6 équations de la base flottante** (Newton-Euler du
  corps entier). Les 29 autres équations du mouvement contiennent les couples musculaires, inconnus : elles
  n'apportent rien sur la cinématique.
- Ces 6 équations donnent au mieux **le centre de masse c(t) et le moment cinétique centroïdal L_G(t)**, 6 signaux
  pour environ 23 DDL libres (35 moins les contraintes de contact). Le problème est donc **fondamentalement mal
  posé** : à chaque instant, un espace d'environ 17 dimensions de postures donne exactement les mêmes GRFM.
- La formulation correcte est **bayésienne** : la physique fixe les directions observables, un a priori sur le
  mouvement humain fixe le reste. Sur les directions non observables, le meilleur estimateur au sens du RMSE est la
  moyenne de l'a priori, et aucun modèle ne peut faire mieux.
- **Vérification sur les 7 essais réels (section 6) :**
  - la position horizontale du CoM est retrouvée à **0,3 cm (x) et 0,7 cm (y)** à partir des GRFM seules ;
  - les **déplacements** verticaux du CoM sont retrouvés à **0,4 cm** au point bas (médiane), pour des amplitudes
    de 19 cm ;
  - en revanche, la **hauteur absolue** du CoM n'est pas observable : elle dérive d'un mouvement à l'autre et doit
    venir d'un a priori de posture ;
  - L_G n'est pas retrouvé (corrélation nulle) : son signal est trop faible dans ces essais.
- **Posture à partir du CoM (section 8)** : une posture MAP sous trois contraintes (pieds posés, CoM, a priori
  gaussien appris en LOSO sur la cinématique), sans aucun apprentissage sur des forces, donne :
  - avec le **vrai** CoM : **5,7°** sur les jambes et 6,5° sur les DDL observables, contre 9,4° et 11,8° pour le FM ;
  - avec le CoM **estimé à partir des GRFM** : 8,5° et 11,2°, déjà au niveau du FM. Le reste de l'écart vient de
    l'ancrage de la hauteur du CoM ;
  - en tirant aussi la pose des pieds du CoP, donc sans aucune mocap du sujet (seul son modèle mis à l'échelle
    reste) : 8,7° et 11,1°, et 10,9° sur les 29 DDL contre 11,9° pour le FM.
- **Sur les autres tâches debout (section 8), la méthode ne fait guère mieux que la posture moyenne, mais le FM,
  entraîné sur du squat, s'effondre.** Rapport complet : `docs/reports/methode-posture-centre-de-masse.md`.
- **Proposition :** séparer ce que la physique donne (état centroïdal, sans apprentissage) de ce que seul un a
  priori peut donner (la posture compatible), avec l'anthropométrie en entrée explicite.

## 2. Notations

| Symbole | Sens |
|---|---|
| $q = (p, R, \theta)$ | configuration : position $p$ et orientation $R$ du bassin (base flottante, 6 DDL), angles $\theta \in \mathbb{R}^{n}$ ($n = 29$ ici) |
| $\beta$ | anthropométrie : longueurs, masses et inerties des segments (modèle mis à l'échelle) ; $m$ = masse totale |
| $\mathcal{C}(t)$ | ensemble des contacts actifs à l'instant $t$ (pied sur une plateforme, main, siège…) |
| $f_i, \tau_i$ | force et moment mesurés par la plateforme $i$, réduits à l'origine du repère monde |
| $F = \sum_i f_i$, $M_O = \sum_i \tau_i$ | torseur total mesuré |
| $c(q;\beta)$ | centre de masse |
| $L_G = A_G(q;\beta)\,\dot q$ | moment cinétique centroïdal ($A_G$ : matrice de moment centroïdal) |

## 3. Ce que la physique relie

### 3.1 Équations du mouvement

$$
H(q)\,\ddot q + b(q, \dot q) = S^\top \tau_{\text{musc}} + \sum_{i \in \mathcal{C}} J_i(q)^\top w_i
$$

$S$ sélectionne les DDL actionnés : les 6 lignes de la base flottante n'ont **aucun** couple musculaire. Ce sont les
seules lignes exploitables, puisque $\tau_{\text{musc}}$ est inconnu et peut produire n'importe quelle accélération
articulaire. Exprimées au centre de masse, elles s'écrivent :

$$
\begin{aligned}
F &= m\,(\ddot c - g) && \text{(1) Newton}\\
M_O - c \times F &= \dot L_G && \text{(2) Euler}
\end{aligned}
$$

Elles sont valables **quelle que soit la tâche**, à trois conditions :
1. tous les contacts avec l'environnement sont mesurés : un appui non instrumenté (main sur une table, siège) ajoute
   un torseur inconnu ;
2. la masse est constante (pas de charge portée non modélisée) ;
3. en phase de vol ($\mathcal{C} = \emptyset$), on a $F = 0$ et $M_O = 0$, d'où $\ddot c = g$ et $\dot L_G = 0$.
   La physique est alors parfaitement connue, mais les constantes d'intégration restent inconnues.

### 3.2 Contraintes de contact

Si le pied $i$ est en appui sans glisser, sa pose est fixe pendant l'appui :
$\mathrm{FK}_i(q(t)) = T_i$ pour $t$ dans la phase d'appui. Cela donne jusqu'à 6 contraintes holonomes par pied posé
à plat.

La pose $T_i$ n'est pas forcément connue. Elle est connue si le pied est posé à un endroit fixé, comme dans le
protocole actuel. Sinon, le CoP de la plateforme $i$, qui est toujours à l'intérieur de la surface d'appui, la
localise à quelques centimètres près. Les contacts eux-mêmes se détectent sur les forces ($f_{i,z} > \varepsilon$).

### 3.3 Ce qui ne contraint presque rien

Avec plusieurs appuis, la répartition du torseur entre les plateformes est **hyperstatique** : à cinématique égale,
la personne peut la changer avec ses muscles. Elle ne porte donc qu'une information indirecte sur la posture, via
l'a priori : une personne qui charge son pied gauche a en général son CoM à gauche, mais (1) et (2) le disent déjà.

## 4. Observabilité

### 4.1 Compte des DDL

- **Inconnues :** $6 + n$ par instant, soit 35 ici.
- **Contraintes de contact :** 12 pour deux pieds à plat, il reste donc environ 23 DDL libres.
- **Information dynamique :** $c(t)$ (3) et $L_G(t)$ (3), connus à des constantes d'intégration près.

Il reste donc à chaque instant un **espace nul d'environ 17 dimensions** : tous les mouvements qui gardent $c$ et
$L_G$ inchangés sont invisibles. Par exemple, lever un bras en abaissant légèrement le bassin.

Le compte dépend des contacts :
- **en appui unipodal**, on n'a plus que 6 contraintes, donc plus de DDL libres ;
- **en phase de vol**, il n'y a plus de contrainte de contact, et seule la parabole de $c$ reste connue.

### 4.2 Observabilité par DDL

Un DDL $\theta_j$ n'est visible qu'à travers son effet sur $c$ et $L_G$. Au premier ordre :

$$
\frac{\partial c}{\partial \theta_j} = \frac{1}{m} \sum_{k \,\in\, \text{aval}(j)} m_k \,\big(a_j \times (c_k - o_j)\big)
$$

C'est la masse en aval de l'articulation multipliée par son bras de levier. L'ordre de grandeur classe les DDL
**a priori, sans données** :

$$
\text{flexions hanche, genou, cheville} \;\gg\; \text{tronc} \;>\; \text{épaule} \;>\; \text{coude} \;>\; \text{pronosupination} \approx 0
$$

Un bras représente environ 5 % de la masse du corps : le bouger déplace $c$ de quelques centimètres au plus, ce qui
est du même ordre que l'erreur d'estimation de $c$. Les DDL des bras sont donc dans l'espace nul en pratique.

Il faut aussi tenir compte des contraintes de contact. Avec les pieds fixés, la chaîne pied-jambe-bassin est fermée :
les angles des jambes sont fonction de la pose du bassin, donc de $c$ une fois le haut du corps fixé. C'est pourquoi
les flexions des jambes sont bien observables, même si $c$ n'est que 3 signaux.

### 4.3 Hauteur du centre de masse : déplacements oui, hauteur absolue non

L'équation (1) verticale donne $\ddot c_z = F_z/m - g$. On en tire deux conséquences :
- **Les déplacements** de $c_z$ s'obtiennent par double intégration. L'erreur grandit en $\delta a \cdot t^2/2$, où
  $\delta a$ est l'erreur sur l'accélération (masse, zéro de la plateforme). Pour 1 % d'erreur, cela donne 5 cm
  après 1 s et 20 cm après 2 s. Une remise à zéro de la vitesse aux instants immobiles (« ZUPT », comme pour les
  centrales inertielles) borne cette erreur à la durée d'un mouvement.
- **La hauteur absolue** est une constante d'intégration : aucune équation ne la fixe. Les erreurs de chaque
  mouvement s'additionnent d'un mouvement à l'autre. Seule une information **cinématique** peut l'ancrer, par
  exemple « à tel instant, la personne est debout », c'est-à-dire un a priori de posture.

### 4.4 Position horizontale du centre de masse : presque algébrique

L'équation (2) donne $c \times F = M_O - \dot L_G$. Si $\dot L_G$ est petit, $c$ est sur la **droite d'action** du
torseur total :

$$
c_x = \frac{c_z F_x - M_y}{F_z}, \qquad c_y = \frac{M_x + c_z F_y}{F_z}
$$

Il n'y a aucune intégration, donc aucune dérive. Une erreur de hauteur $\delta c_z$ ne se propage qu'en
$\delta c_z \cdot F_{x,y}/F_z$, ce qui est faible.

### 4.5 Rôle de l'anthropométrie

Pour une même trajectoire $c(t)$, deux sujets aux segments différents ont des angles différents, puisque
$c = c(q; \beta)$. Si $\beta$ n'est pas une entrée du modèle, on doit s'attendre à **un biais par sujet**.

## 5. Formulation bayésienne

$$
p(q_{1:T} \mid y_{1:T}, \beta) \;\propto\;
\underbrace{p(y_{1:T} \mid q_{1:T}, \beta)}_{\text{(1), (2), contacts}}
\;\cdot\;
\underbrace{p(q_{1:T} \mid \beta)}_{\text{a priori sur le mouvement humain}}
$$

- **Directions observables** ($c$, et $L_G$ quand il est assez grand) : la vraisemblance les fixe.
- **Espace nul :** seul l'a priori les fixe. Plus l'a priori est spécifique (tâche connue, sujet connu), plus
  l'estimation de l'espace nul est bonne. Un a priori général du mouvement humain donne la réponse « moyenne ».
- **Choix de l'estimateur :**
  - pour le RMSE, c'est la moyenne a posteriori. Sur l'espace nul, elle se réduit à la moyenne de l'a priori
    conditionnée par les directions observables ;
  - échantillonner la loi a posteriori n'a d'intérêt que pour produire des mouvements plausibles (animation,
    données), et s'évalue alors sur des métriques de distribution, pas sur le RMSE d'un tirage.
- **Les deux incertitudes à représenter sont :**
  - le bruit de mesure propagé par la physique ;
  - l'étendue de l'espace nul sous l'a priori.

  L'écart entre les données d'entraînement et un nouveau sujet (incertitude épistémique) n'est capturé par
  aucune des deux s'il n'est pas modélisé explicitement, par exemple via $\beta$.

## 6. Proposition de méthode

### Étape A — état centroïdal, sans apprentissage

Un lisseur de Kalman (RTS) estime $(c, \dot c, L_G)$ à partir de (1) et (2) :
- **masse :** $m = \overline{F_z}/g$ sur l'essai ;
- **mesures de $c_x, c_y$ :** la droite d'action ;
- **pseudo-mesures :** vitesse nulle aux instants immobiles détectés sur les forces, et parabole connue en phase de
  vol ;
- **sortie :** $\hat c(t)$ avec sa covariance.

La hauteur absolue n'est pas fixée à cette étape (section 4.3).

### Étape B — posture compatible

C'est une optimisation sur une fenêtre, ou l'apprentissage du même problème :

$$
\min_{q_{1:T}} \;
\sum_t \big\| m\,\ddot c(q_t;\beta) - (F_t + m g) \big\|^2_{\Sigma_a}
+ \big\| c_{xy}(q_t;\beta) - \hat c_{xy,t} \big\|^2
+ \lambda_L \big\| \dot L_G(q, \dot q) - (M_O - c \times F) \big\|^2
- \log p(q_{1:T} \mid \beta)
\quad \text{s.c. contacts, butées}
$$

- La vraisemblance porte sur les **accélérations** de $c$ et sur $c_{xy}$, pas sur $c_z$ absolu : l'a priori de
  posture ancre la hauteur, ce qui est son rôle (section 4.3).
- L'a priori $p(q \mid \beta)$ peut être une ACP ou un VAE de postures, ou un a priori de mouvement appris (diffusion,
  flow matching) dont on utilise le score comme terme de coût. Il s'apprend **sur de la cinématique seule** :
  - le passage cinématique → $c, L_G$ se calcule exactement par cinématique directe sur un modèle mis à l'échelle ;
  - on n'a donc pas besoin de GRFM synthétiques, et l'écart synthétique / réel sur les forces disparaît ;
  - on peut utiliser n'importe quelle base de mocap (AddBiomechanics, AMASS…), pour n'importe quelle tâche.
- **Variante apprise directe :** un régresseur $(\hat c, \text{contacts}, \text{CoP}, \beta) \to q$, entraîné sur
  de la cinématique, avec le bruit de l'étape A injecté à l'entraînement.

### Pourquoi cette approche

1. La physique connue n'est pas réapprise à partir de quelques sujets.
2. L'anthropométrie est une entrée explicite, ce qui traite le biais par sujet.
3. Elle est générale :
   - la tâche n'intervient que dans l'a priori ;
   - les phases de vol, l'appui unipodal et les changements de contact entrent dans la même formulation.
4. L'observabilité de chaque DDL est démontrée, pas seulement constatée.
5. L'incertitude a un sens :
   - celle de l'étape A vient de la physique ;
   - celle de l'espace nul vient de l'a priori.

### Prérequis et limites

- Modèle mis à l'échelle par sujet (taille, masse, longueurs des segments).
- Tous les contacts doivent être instrumentés ; sinon, il faut un modèle du torseur manquant.
- Zéro et calibration des plateformes : une erreur de 1 % sur $F_z$ donne une dérive de 5 cm après 1 s
  (section 4.3).

## 7. Vérification : état centroïdal à partir des GRFM réelles (expérience 2)

**Script :** `analysis/centroidal_from_grfm.py`. Tableaux complets : `results/centroidal/centroidal_from_grfm.md`.
Une figure par sujet : `results/centroidal/<Sujet>_com.png`.

**Protocole :**
- **Données :** les 7 essais réels (squats, 20 à 43 s).
- **Référence :** $c$ et $L_G$ calculés avec Pinocchio sur la cinématique mesurée et l'URDF mis à l'échelle du sujet.
- **Estimation :** torseur total mesuré seul, masse $= \overline{F_z}/g$.
- **Prétraitement :** les GRFM de ces essais ont été filtrées à 2 Hz et leurs zéros corrigés par le pipeline de
  génération.

**Cohérence des données.** L'accélération verticale du CoM issue de la mocap et $F_z/m - g$ ont une corrélation de
1,00 sur chaque quart d'essai, pour les 7 sujets. L'amplitude des forces est 3 à 9 % plus grande que celle de la
mocap, ce qui vient sans doute de la répartition des masses du modèle. La masse estimée par $\overline{F_z}/g$ est à
moins de 0,4 kg de celle de l'URDF, sauf pour Maria (57,8 contre 56,3 kg).

| Variante | Hypothèses | RMSE x (cm) | RMSE y (cm) | RMSE z (cm) | CC z |
|---|---|---:|---:|---:|---:|
| `integ` | double intégration, état initial de la mocap | 60 | 494 | 123 | 0,38 |
| `zupt` | vitesse nulle aux instants immobiles, $c_z(0)$ de la mocap | 0,3 | 0,7 | 34 | 0,56 |
| `zupt_stand` | idem, et « immobile ⇒ debout » : $c_z = h_{\text{debout}}(\beta)$, **sans mocap** | 0,3 | 0,7 | 5,0 | 0,87 |

L'amplitude des déplacements du CoM dans la mocap (écart-type) est de 0,6 cm en x, 1,6 cm en y et 8,2 cm en z.

**Déplacements mouvement par mouvement.** Chaque mouvement entre deux instants immobiles est intégré seul, à partir de
l'état de la mocap à son début. On compte 99 mouvements, d'amplitude moyenne 19 cm :
- erreur au point bas : **0,4 cm** en médiane, 3,5 cm au pire ;
- erreur en fin de mouvement : 0,6 cm en médiane, 7 cm au pire.

**Lecture :**
1. **Le CoM horizontal est observable sans dérive**, au demi-centimètre, par la droite d'action, sans aucune
   connaissance de la tâche.
2. **Les forces contiennent la profondeur du mouvement avec précision.** Un modèle qui sous-estime la profondeur du
   squat n'est donc pas limité par l'information disponible : c'est le modèle qui la perd.
3. **La hauteur absolue n'est pas observable.** Avec la seule remise à zéro de la vitesse (`zupt`), les erreurs de
   chaque mouvement s'accumulent : 34 cm en moyenne, jusqu'à 1 m sur 43 s. L'a priori de tâche « immobile ⇒
   debout » ramène l'erreur à 5 cm, mais il échoue dès que le sujet marque une pause en position basse (Jovana,
   Maria). Il faut donc un a priori de **posture**, ce qui confirme l'étape B.
4. **$L_G$ n'est pas retrouvé** : corrélation de −0,07 à 0,00 selon l'axe. Dans ces essais, son signal (écart-type
   de 0,05 à 0,7 kg m²/s) est trop faible face au bruit : l'erreur sur $c$ et le CoP font une erreur de moment
   comparable. On ne peut pas non plus exclure que la mocap elle-même donne un $L_G$ bruité (bras, différences
   finies). En pratique, l'information dynamique utile se réduit ici à $c(t)$.
5. L'incertitude donnée par le lisseur est trop optimiste : 13 à 50 % des frames sont dans l'intervalle à 2σ, au
   lieu de 95 %. Les bruits du filtre restent à régler.

## 8. Vérification : posture à partir du centre de masse (expérience 1)

**Script :** `analysis/posture_from_com.py`. Tableaux complets : `results/posture_from_com/posture_from_com.md`.

**Méthode : l'étape B dans sa forme la plus simple, sans aucun apprentissage sur des GRFM.** À chaque frame, on
calcule la posture MAP (bassin et 29 angles) sous quatre termes :
- **pieds :** posés sur les plateformes, fixes sur l'essai (σ = 0,5 cm et 1°). Leur pose vient soit de la mocap
  (pose moyenne sur l'essai), soit des GRFM (voir plus bas) ;
- **a priori :** gaussien sur les 29 angles, appris sur la cinématique réelle des 6 autres sujets (LOSO) ;
- **continuité :** faible, avec la frame précédente ;
- **butées articulaires** de l'URDF (pénalité douce, σ = 1° au-delà de la butée) ;
- **centre de masse :** à σ = 0,5 cm, selon la variante.

Les butées sont nécessaires quand les pieds sont mal placés. Sans elles, pour garder le CoM au-dessus de pieds
décalés de 5 cm (squat de Subject1, pieds tirés du CoP), le solveur met les genoux en hyperextension : 42° d'erreur
au lieu de 11°.

La résolution se fait par Gauss-Newton avec Pinocchio. Chaque frame part de deux points : la solution précédente et
la posture a priori. On garde la solution de coût le plus bas.

Ce double départ est nécessaire. En partant seulement de la solution précédente, le solveur de Subject1 glisse vers
une autre posture **de même centre de masse** et y reste : 14,4° d'erreur sur les jambes au lieu de 5,6°. C'est
l'espace nul de la section 4 en action.

**Résultats.** RMSE en degrés sur l'essai réel à partir de la frame 199, comme pour le rapport LOSO du FM. Moyennes
sur les 7 sujets.

| Estimation | Jambes (12) | Haut du corps (17) | 29 DDL | DDL observables (7) | Genoux | CC jambes |
|---|---:|---:|---:|---:|---:|---:|
| Posture moyenne des autres sujets | 14,92 | **11,87** | 13,13 | 20,90 | 33,3 | – |
| Pieds + a priori, sans CoM | 15,93 | 14,22 | 14,93 | 23,31 | 36,7 | 0,00 |
| Pieds + a priori + **vrai** CoM (mocap) | **5,71** | 14,14 | 10,65 | **6,51** | **6,3** | **0,78** |
| Pieds + a priori + CoM **estimé à partir des GRFM** (`zupt_stand`) | 8,50 | 13,93 | 11,69 | 11,23 | 16,9 | 0,70 |
| Pieds **tirés du CoP** + a priori + vrai CoM | 6,04 | 12,54 | **9,85** | 6,56 | 7,5 | 0,76 |
| Pieds **tirés du CoP** + a priori + CoM estimé : **rien ne vient de la mocap du sujet** | 8,70 | 12,42 | 10,88 | 11,05 | 17,1 | 0,69 |
| FM causal LOSO (rappel) | 9,44 | 13,58 | 11,87 | 11,76 | 18,1 | 0,69 |

**Pieds tirés du CoP.** La pose de chaque pied est d'abord estimée de façon brute :
- **position horizontale :** le CoP moyen du pied sur l'essai est placé au barycentre de ses marqueurs de semelle
  (talon, orteil, 5ᵉ métatarse) ;
- **hauteur et inclinaison :** semelle à plat ;
- **orientation :** les deux pieds pointent perpendiculairement à la droite qui joint les deux CoP moyens.

L'erreur de cette pose brute est de 4,6 cm et 14° en moyenne. Elle est systématique : environ 14° d'ouverture des
pieds, en miroir entre gauche et droite, et un CoP moyen décalé le long du pied. Avec cette pose brute, on obtient
12,3° sur les jambes avec le vrai CoM et 16,7° avec le CoM estimé.

On corrige donc la pose brute par le décalage moyen entre pose brute et pose mocap, par pied, appris sur les 6 autres
sujets (LOSO, comme l'a priori). L'erreur restante est de 1,0 / 2,9 / 0,3 cm (x / y / z) et 6,9° en moyenne.

Il ne reste alors de spécifique au sujet que son **modèle mis à l'échelle** (géométrie et masses des segments, hauteur
debout). Il a été construit à partir de sa mocap ; en usage réel, il viendrait de mesures anthropométriques.

**Lecture :**
1. **Le centre de masse suffit à retrouver les jambes.** Avec le vrai CoM, l'erreur sur les jambes passe de 14,9° à
   5,7° et celle sur les DDL observables de 20,9° à 6,5°. C'est environ 40 % de mieux que le FM. Le résultat vaut
   pour les 7 sujets (4,5° à 6,7°), avec un simple a priori gaussien et sans aucune donnée synthétique.
2. **Avec le CoM estimé à partir des GRFM seules, la méthode égale déjà le FM** : jambes 8,5° contre 9,4°, DDL
   observables 11,2° contre 11,8°. Elle n'apprend pourtant rien sur des forces.
3. **L'écart entre CoM vrai et CoM estimé vient presque entièrement de la hauteur absolue** : 6,3° contre 17° sur
   les genoux. Il est faible quand l'ancrage « immobile ⇒ debout » est juste (Christine : 4,8° avec le CoM estimé)
   et grand quand il échoue (Jovana : 11,8°). Le levier principal est donc l'ancrage de la hauteur (section 4.3).
4. **Le haut du corps reste mieux estimé par la posture moyenne (11,9°) que par toutes les méthodes (12,4 à
   14,2°).** C'est l'espace nul attendu. Ajuster le CoM fait bouger les bras pour compenser de petites erreurs, ce
   qui dégrade leur estimation. L'a priori devrait les tenir plus près de la moyenne.
5. Les pieds seuls, sans CoM, n'apportent rien : 15,9° sur les jambes, pire que la posture moyenne.
6. **Tirer les pieds du CoP coûte peu une fois l'ouverture des pieds corrigée** : 0,2 à 0,3° sur les jambes. Le haut
   du corps s'améliore même (12,4° au lieu de 14,1°), sans explication pour l'instant. Sans aucune mocap du sujet, la
   chaîne complète donne **8,7° sur les jambes, 11,1° sur les DDL observables et 10,9° sur les 29 DDL**, contre 9,4°,
   11,8° et 11,9° pour le FM.
7. **Sur les 23 essais des autres tâches** (debout, genoux presque tendus), voir le rapport
   `docs/reports/methode-posture-centre-de-masse.md` : la méthode fait à peine mieux que la posture moyenne, et le
   FM fait nettement moins bien qu'elle. Elle n'a jamais vu de GRFM pendant l'entraînement.

## 9. Suites

- **Ancrer la hauteur absolue sans l'hypothèse « immobile ⇒ debout ».** Deux pistes :
  - estimer $c_z$ et la posture **conjointement**, avec une vraisemblance sur $\ddot c$ (section 6) : l'a priori de
    posture fixe alors la hauteur à chaque instant immobile ;
  - utiliser un a priori de mouvement plus riche (temporel, appris sur de la mocap).
- **Haut du corps :** un a priori qui garde l'espace nul près de la moyenne (covariance du haut du corps réduite, ou
  CoM ajusté par les jambes et le tronc seulement).
- **A priori appris sur plus de données** : synthétiques ou mocap externe, en cinématique seule.
- **Généralité :** tester sur des données avec changements de contact (marche, AddBiomechanics, ticket #17) : appui
  unipodal, détection des contacts et localisation des pieds par le CoP pendant chaque appui.
- **Anthropométrie** : remplacer le modèle mis à l'échelle par la mocap par un modèle construit à partir de mesures
  simples (taille, masse), pour mesurer la sensibilité de la méthode à β.
