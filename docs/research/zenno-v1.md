# `zenno_v1` : premier entraînement FM causal et évaluation zéro-shot sur données réelles

Point du 22 décembre 2026.

## 1. Corpus et protocole (`train_fm_zenno.py`, `slurm/submit_fm_zenno.sh`)

- **Source sur pfcalcul** : `/pfcalcul/datasets/zenno/zenno_v1` (MuJoCo 960 Hz → **60 Hz**, 1 975 h, 3 551 shards,
  40 morphologies d'entraînement, 0 fuite avec AddBiomechanics test / `semelle-dataset` / `scherpereel2023`).
- **Premier run (`results/fm_zenno/baseline`)** :
  - **200 shards** espacés uniformément sur les 3 551 (~5,6 % du corpus, ~110 h), filtre `max_body_err_L <= 0.50` ;
  - **split par morphologie (`identity_name`)** : 32 train / 4 validation / 4 test (aucune fuite d'identité) ;
  - **entrées (12)** : `grf6_foot_bw` (6D par pied, repère anatomique du pied, moments au centre de cheville, normalisés
    par `BW_nom` hors sac à dos) ;
  - **sorties (41)** : **38 DDL `cosmik`** (tous actifs, aucun DDL figé à 0) + `gravity_in_pelvis` (3 composantes de `+Z`
    dans le repère bassin depuis `root_quat` `wxyz`) ;
  - **modèle** : `CausalFlowModel` (`dim=128`, `heads=4`, `layers=3`, 0,76M params), 30 époques, fenêtres `W = 30` (0,5 s)
    et `W = 60` (1,0 s), évalué en mode déterministe **`z = 0`**.

---

## 2. Résultats sur le split `test` synthétique (4 morphologies non vues, `z = 0`)

Source : `results/fm_zenno/baseline/summary.csv`.

### Global (`all`)

| Fenêtre W | Jambes (14) | CC jambes | Tronc (8) | Bras (16) | Tous (38) | Inclinaison bassin |
|---:|---:|---:|---:|---:|---:|---:|
| **30** (0,5 s) | 5,02° | 0,90 | 4,76° | 10,45° | 7,25° | 3,55° |
| **60** (1,0 s) | **4,75°** | **0,91** | **4,47°** | **9,63°** | **6,75°** | **3,29°** |

### Par activité (`W = 60`, test)

| Activité | Jambes RMSE | CC jambes | Tronc RMSE | Bras RMSE | Bassin |
|---|---:|---:|---:|---:|---:|
| `turn` | **4,15°** | 0,91 | 4,47° | 8,03° | 2,83° |
| `walk` | **4,21°** | **0,92** | 4,25° | 8,49° | 2,98° |
| `squat` | **4,55°** | **0,95** | 5,15° | 12,04° | 3,24° |
| `run_brisk` | **4,64°** | 0,90 | 4,37° | 8,07° | 3,19° |
| `trunk_sway` | **4,92°** | 0,91 | 4,38° | 11,41° | 3,49° |
| `jump` | **5,11°** | 0,89 | 4,49° | 11,45° | 3,58° |
| `lateral_shift` | **5,12°** | 0,91 | 4,72° | 9,15° | 3,43° |
| `balance` | **5,19°** | 0,87 | 4,15° | 8,90° | 3,90° |
| `lunge` | 7,42° | 0,91 | 6,09° | 11,66° | 5,08° |
| `kick` | 7,70° | 0,81 | 6,19° | 15,48° | 5,47° |
| `flip` | 8,06° | 0,71 | 5,65° | 11,71° | 5,68° |

- **Convergence** : aucun overfitting (`best_epoch = 29` sur 30, `train_loss = 0,741`, `val_loss = 0,732`, `val_rmse_legs_z0`
  en baisse continue jusqu'à 4,69°). Il reste donc une forte marge en augmentant le nombre d'époques, de shards et/ou
  la taille du modèle.
- **DDL clés (`all`, W = 60)** : `knee_Z` 7,1–7,3° (CC 0,93), `hip_Z` 5,9–6,0° (CC 0,92), `ankle_Z` 4,3–4,4° (CC 0,90),
  `lumbar` et `thoracic` 1,6–2,7° (CC 0,74–0,82).

---

## 3. Évaluation zéro-shot sur données **réelles** (0 donnée réelle en entraînement)

### A. Marche réelle AddBiomechanics (`Moore2015/subject10`, essai `T063`, 100 Hz → 60 Hz)

Conversion repère OpenSim (`+X` avant, `+Y` haut, `+Z` droite) → `zenno_v1` (`+X` avant, `+Y` gauche, `+Z` haut),
modèle `W = 60`, `z = 0`. Malgré des squelettes différents (`cosmik` vs `Rajagopal`) et un point de moment différent
(cheville vs calcanéus), le transfert sim-to-real fonctionne bien :

| DDL (`Rajagopal` vs `cosmik`) | RMSE brute (°) | RMSE centrée (°) | CC |
|---|---:|---:|---:|
| `hip_flexion_r` / `l` | 14,42 / 19,67 | **7,06 / 7,65** | **0,930 / 0,932** |
| `hip_adduction_r` / `l` | **4,58 / 3,94** | **3,52 / 3,19** | **0,929 / 0,884** |
| `knee_angle_r` / `l` | 14,29 / 13,10 | 14,18 / 13,06 | **0,749 / 0,790** |
| `ankle_angle_r` / `l` | **6,99 / 6,61** | **6,28 / 6,48** | **0,571 / 0,674** |

L'écart entre RMSE brute et centrée sur `hip_flexion` provient de l'offset d'angle zéro différent entre `cosmik` et
`Rajagopal`. Sur `hip_adduction`, la corrélation zéro-shot (0,93) dépasse même celle du modèle entraîné sur
AddBiomechanics (0,77).

### B. 7 squats réels (`DATA/GRF2Kine_real_refs_all/`, 100 Hz → 60 Hz)

En zéro-shot pur, le modèle échoue encore sur les squats réels :
- **Moyenne 7 sujets (`W = 30` / `W = 60`, `z = 0`)** : jambes **22,2° / 22,3°**, genou droit **39,3° / 39,1°**
  (CC médiane 0,16 / 0,01). À `W = 30`, Christine et Maria atteignent toutefois déjà **CC = 0,85** au genou droit.
- **Causes identifiées** :
  1. Le squat ne représente que **0,8 % de `zenno_v1`** (15,5 h sur 1 975 h).
  2. La dynamique de `Fz` en squat lent est très faible (écart-type **0,04–0,06 BW** contre **0,39 BW** dans `zenno_v1`).
  3. **Décalage de convention sur `Mx` (±1,65 σ)** : dans `GRF2Kine_real_refs_all`, les moments sont au point pied
     (et non au centre de cheville) et les pieds sont ouverts (~14° en canard) par rapport au cap moyen estimé entre
     les deux pieds.

---

## 4. Suites envisagées

1. **Monter en échelle sur `zenno_v1`** (plus de shards / plus d'époques, éventuellement sur-échantillonnage des tâches
   rares comme `squat`, `lunge`, `balance`).
2. **Pré-entraînement `zenno_v1` → fine-tuning sur données réelles** (AddBiomechanics et/ou squats réels LOSO) pour
   combiner la richesse multi-tâches de `zenno_v1` et le recalage exact sur capteurs réels.
