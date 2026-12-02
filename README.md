# GRF2Kinematics

Estimer les angles articulaires du corps entier (29 DDL) à partir des seules forces et moments de réaction au sol
(GRFM, 6D sous chaque pied), avec des modèles génératifs conditionnés par les GRFM.

Approche actuelle : **Flow Matching causal** (Transformer sur les W dernières frames de GRFM → angles à l'instant t),
entraîné sur un dataset synthétique de squats à 7 sujets, évalué en leave-one-subject-out (LOSO) sur l'essai réel
du sujet tenu à l'écart. Une **IK post-hoc** reconstruit ensuite le corps complet dans l'espace (bassin compris), sans
cinématique de référence du sujet testé.

Tous les scripts se lancent **depuis la racine du repo**.

## Organisation

```
train_*.py, loso_ridge.py   entraînements (FM causal, baselines Ridge)
paths.py                    chemins des données et des résultats (à modifier ici seulement)
results/                    résultats, non suivis par git : fm_causal_bilateral/, ridge_bilateral/, archive/
process_data/               préparation et contrôle des données (c3d, npy, références réelles, checks)
analysis/                   évaluation et post-traitement des modèles entraînés (cinématique directe, IK, tableaux)
visualization/              visualisation meshcat et figures
slurm/                      lancement des trainings (pfcalcul, Jean Zay)
utils/                      modules partagés (modèle Pinocchio, algèbre, diffusion)
Train_lower/                historique : modèles membres inférieurs (LSTM, diffusion, FM)
toy_example/                historique : robot 2 DDL
archive/                    scripts obsolètes (diffusion / FM sur fenêtres "step2motion", FM tokenisé)
```

Entraînements à la racine :

| Script | Rôle |
|---|---|
| `train_fm_causal_bilateral.py` | **FM causal actuel**, dataset bilatéral 7 sujets, modes `--subjects` et `--test-subject` (LOSO), option `--predict-pelvis` |
| `train_fm_causal_windows_christine_npz.py` | FM causal d'origine (Christine) ; définit le modèle `CausalFlowModel` réutilisé par les autres |
| `train_fm_causal_windows_jovana.py` | même FM causal sur le dataset Jovana |
| `train_linear_christine_npz.py` | baseline Ridge ; définit `JOINT_NAMES`, `NPZ_TO_CANONICAL`, chargement des NPZ (importé partout) |
| `train_linear_windows_christine_npz.py` | Ridge avec plusieurs fenêtres causales |
| `train_linear_real_grfm2joints.py` | Ridge sur les squats réels (Vinc), LOSO |
| `loso_ridge.py` | baseline Ridge LOSO sur le dataset 7 sujets |

## Données

Dans `DATA/` (non suivi par git) :

- `DATA/GRF2Kinematics_AllSubjects_3500_complete/GRF2Kinematics_bilateral/` : dataset synthétique 7 sujets
  (Christine, Jovana, Jeremy, Maria, Serge, Subject1, Vincent), variantes `train` / `validation` / `test`.
- `DATA/GRF2Kine_real_refs_all/` : essais réels de référence (q et GRFM mesurées), produits par
  `process_data/prepare_real_references_all.py`.

Ces chemins sont définis dans `paths.py` et servent de valeurs par défaut aux options des scripts
(`--data-root`, `--real-root`, …) : pour un autre dataset, passer l'option ou modifier `paths.py`.

Sur pfcalcul, les mêmes dossiers sont dans `/pfcalcul/datasets/GRF2Kine` (vus comme `/datasets/GRF2Kine` dans les jobs).

## Pipeline actuel

### 1. Données

```bash
python process_data/prepare_real_references_all.py        # essais réels -> DATA/GRF2Kine_real_refs_all
python process_data/check_bilateral_synth.py --help       # intégrité du synthétique, comparaison synth / réel
python visualization/viz_synth_bilateral.py --subject Christine --variant 0   # une variante vs l'essai réel
```

### 2. Entraînement (pfcalcul)

```bash
sh slurm/submit_fm_causal_loso.sh --gpu 1                  # LOSO : un job par sujet test, W=100
PELVIS=1 sh slurm/submit_fm_causal_loso.sh --gpu 1         # idem + hauteur et inclinaison du bassin
TEST_SUBJECTS="Maria Vincent" sh slurm/submit_fm_causal_loso.sh --gpu 1
```

Résultats dans `results/fm_causal_bilateral/loso_<sujet>/` (ou `loso_pelvis_<sujet>/`) : `summary.csv`, métriques par
DDL et prédictions sur l'essai réel (`window_100/predictions_<Sujet>_real.npz`).

Baselines :

- Ridge : `python loso_ridge.py` ;
- Bi-LSTM-MLP de Chalabi et al. 2024, même protocole LOSO que le FM : `sh slurm/submit_lstm_loso.sh --gpu 1`
  (`ARCH=lstm`, `ANTHRO=0`, `WINDOWS="40 100"` en option). Résultats dans `results/lstm_bilateral/loso_bilstm_<sujet>/`.
  Il faut aussi l'anthropométrie sur pfcalcul :
  `rsync -a --include='*/' --include='*/*.yaml' --exclude='*' DATA/Vinc/ <pfcalcul>:/pfcalcul/datasets/GRF2Kine/Vinc/`.

### 3. Analyse

**Après chaque entraînement**, lancer l'analyse standard du run : tables RMSE / CC par région (bas du corps, haut du
corps, 29 DDL ; synth et réel), pires et meilleurs DDL par région, tables par sujet et par DDL, et figures par DDL
(bas et haut du corps) sur l'essai réel des 7 sujets.

```bash
python analysis/run_report.py --tag loso_mixed --label "trained on the 50/50 mix"     # -> loso_mixed_tables/run_summary.md
python analysis/run_report.py --results results/lstm_bilateral --tag loso_bilstm --window 40 --label "Bi-LSTM-MLP"
python visualization/viz_loso_pred.py --subject Christine --tag loso_mixed            # meshcat : prédiction vs référence
```

Autres analyses :

```bash
python analysis/make_loso_tables.py        # tableaux RMSE / CC par DDL et par fold -> loso_tables/
python analysis/make_loso_tables.py --results results/lstm_bilateral --window 40 --tag loso_bilstm   # idem, Bi-LSTM
python analysis/compare_loso_runs.py --runs loso loso_mixed     # deux runs côte à côte : RMSE jambes et genou D
python analysis/compare_loso_runs_detailed.py --runs loso loso_mixed --labels original mix   # toutes les analyses du rapport LOSO, deux runs
python analysis/compare_loso_runs.py --runs loso loso_bilstm --results-b results/lstm_bilateral --window 100 40
python analysis/observability.py         # DDL observables : oracle Ridge reel vs posture constante vs FM
python analysis/fm_multisample.py       # FM LOSO : moyenne de N tirages par frame (RMSE, rugosite), sans reentrainer
python analysis/error_decomposition.py   # FM LOSO : erreur = biais constant + partie variable (diagnostic, 7 sujets)
python analysis/offset_calibration.py    # ordre de grandeur seulement : suppose la cinematique du sujet teste
python analysis/eval_loso_fk.py            # erreurs cartésiennes (pieds, mains), pénétration du sol, butées
python analysis/ik_posthoc.py --feet-from-grfm   # IK post-hoc sans cinématique de référence (voir plus bas)
```

**IK post-hoc** (`analysis/ik_posthoc.py`). Le FM ne prédit que les angles ; l'IK estime à chaque frame, de façon
causale, la configuration complète (bassin 6 DDL + 29 angles) en minimisant :

- l'écart des deux pieds à leur pose au sol (pieds supposés fixes pendant le squat) ;
- l'écart entre la projection du centre de masse et le CoP mesuré (équilibre quasi-statique) ;
- l'écart des angles à la prédiction du FM.

Avec `--feet-from-grfm`, la pose des pieds est estimée à partir des GRFM de la première seconde : CoP de chaque
pied, direction avant perpendiculaire à la ligne entre les deux CoP, et paramètres moyens (ouverture du pied,
décalage CoP → pied, hauteur et inclinaison du pied) mesurés sur les 6 autres sujets. Sans cette option, la pose
des pieds vient de la mocap de la première seconde. `--pelvis` lance l'IK sur les modèles `loso_pelvis`.
Sorties : `loso_tables/ik_posthoc*.csv` et `loso_<sujet>/window_100/ik_<variante>*.npz`.

### 4. Visualisation

```bash
python visualization/viz_loso_pred.py --subject Jeremy                           # angles prédits, bassin de la référence
python visualization/viz_loso_pred.py --subject Serge --pelvis                   # bassin prédit par le modèle
python visualization/viz_loso_pred.py --subject Maria --ik feet_com --grfm-feet  # après IK, pieds estimés des GRFM
python visualization/plot_loso_real_dof.py --subject Jeremy                      # courbes par DDL
```

Référence en gris foncé (avec CoP et forces), prédiction en bleu.

## Archive

Les scripts de `archive/` ne sont plus maintenus. Ils importent `utils` et les modules de la racine : les lancer avec
`PYTHONPATH=. python archive/<script>.py`.
