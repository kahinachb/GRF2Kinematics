# GRF2Kinematics

Estimer les angles articulaires du corps entier à partir des seules forces et moments de réaction au sol mesurés sous
les deux pieds.

## Données

**GRFM**:
Forces et moments de réaction au sol sous chaque pied (6 composantes par pied, 12 en tout), dans le repère monde.
_Avoid_: GRF (seulement les forces), wrench (réservé au torseur total des deux pieds)

**Essai réel**:
L'enregistrement mesuré d'un sujet (GRFM et cinématique de mocap) dont sont générées ses variantes.
_Avoid_: référence, real ref, trial source

**Variante**:
Un enregistrement synthétique produit par le générateur à partir de l'essai réel d'un sujet.
_Avoid_: sample synthétique, augmentation

**Dataset bilatéral**:
L'ensemble des variantes des 7 sujets (Christine, Jovana, Jeremy, Maria, Serge, Subject1, Vincent), une seule tâche
(squat) et un seul essai réel par sujet. C'est la base des résultats actuels ; d'autres datasets pourront être générés.

## Évaluation

**Fold**:
Une des 7 partitions du LOSO, nommée d'après le sujet tenu à l'écart.

**Sujet tenu à l'écart**:
Le sujet dont ni les variantes ni l'essai réel ne servent à l'entraînement ou à la sélection du modèle dans un fold.
_Avoid_: sujet test, unseen subject

**Sujet vu**:
Un sujet dont les variantes ont servi à l'entraînement. Son essai réel n'est jamais vu, mais l'évaluation dessus
n'est pas indépendante.
_Avoid_: training subject

**Posture moyenne**:
Baseline qui prédit à chaque frame les angles moyens des sujets vus, sans regarder les GRFM.

**Oracle**:
Ridge entraîné sur la 1re moitié de l'essai réel d'un sujet et testé sur sa 2e moitié ; borne optimiste de ce que les
GRFM réelles contiennent.

**DDL observable**:
Un DDL que l'oracle prédit nettement mieux que la posture constante du sujet : les GRFM réelles contiennent
l'information pour le retrouver. Défini par les données, indépendamment du modèle.
_Avoid_: DDL prédictible, DDL facile

**Calibration de l'offset**:
Correction d'un biais de posture propre au sujet, mesuré sur une courte phase statique au début de son essai réel.
Suppose une mesure cinématique par sujet.
