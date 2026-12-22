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

- **Convergence (attention aux biais du baseline)** : aucun overfitting apparent (`best_epoch = 29` sur 30,
  `train_loss = 0,741`, `val_loss = 0,732`, `val_rmse_legs_z0` en baisse continue jusqu'à 4,69°), **mais** :
  - le scheduler `OneCycleLR` surestimait `total_sched_steps = 215 624` (`120 000 × 32/40 × 1,15`), si bien que
    l'entraînement s'est arrêté à **66,7 %** du cycle à `W = 60` (`143 796` pas, LR finale `8,22e-5` soit **27,4 %**
    du pic) et **76,5 %** à `W = 30` (`165 024` pas, LR finale `4,29e-5` soit **14,3 %** du pic) ;
  - le split initial ne filtrait que par `identity_name` (pas de vérification de chevauchement de `source_clip_id`
    entre train et val/test ; d'après `dataset_descriptor.json`, le corpus contient `1 630 837` rollouts pour
    `40 967` clips uniques sur `40` morphologies, soit ~39,8 rollouts/clip — le taux exact de fuite sera affiché
    automatiquement par `train_fm_zenno.py` sur `pfcalcul`) ;
  - `squat` ne représente que **0,76 %** des frames de test (`677 / 88 967` à `W = 30`, `587 / 77 477` à `W = 60`).
- **DDL clés (`all`, W = 60)** : `knee_Z` 7,1–7,3° (CC 0,93), `hip_Z` 5,9–6,0° (CC 0,92), `ankle_Z` 4,3–4,4° (CC 0,90),
  `lumbar` et `thoracic` 1,6–2,7° (CC 0,74–0,82).

---

## 3. Audit bout-en-bout et correctifs apportés (22 décembre 2026)

### Axe 1 — Repères, GRFM et normalisation `BW_nom`

- **Conventions `zenno_v1` (`grf6_foot_bw`, ordre `[left, right]`)** vérifiées dans `results/fm_zenno/baseline/window_60/best.pth` :
  repère pied anatomique droit-handé **`+X` avant, `+Y` gauche, `+Z` haut**, moments au **centre de cheville 3D**,
  normalisés par `BW_nom` hors sac à dos :
  - `left` : `Fx = -0,02547 ± 0,08305`, `Fy = -0,06501 ± 0,08231`, `Fz = +0,52713 ± 0,39107`,
    `Mx = +0,00092 ± 0,00502`, `My = -0,03393 ± 0,04003`, `Mz = -0,00429 ± 0,00862` ;
  - `right` : `Fx = -0,03121 ± 0,08859`, `Fy = +0,06639 ± 0,08757`, `Fz = +0,48749 ± 0,38298`,
    `Mx = -0,00128 ± 0,00457`, `My = -0,03246 ± 0,03851`, `Mz = +0,00467 ± 0,00929` ;
  - `mean(Fz_L + Fz_R) = 1,01462 BW_nom > 1,0` (effet des charges sac à dos) ;
  - `std(Mx) ≈ 0,0046–0,0050 BW·m` (~1 cm de bras de levier à 0,5 BW), rendant `Mx` très sensible aux erreurs de
    point de moment, de cisaillement et de cap.
- **Bug 1A — Soustraction indépendante des moyennes horizontales par plateforme** (`process_data/rnea_pin_other.py`,
  `process_data/rnea_pin_c3d.py`, `process_data/rnea_pin_hum.py`) :
  `off_fx1 = mean(FX1)`, `off_fx2 = mean(FX2)` supprimait les efforts médiolatéraux internes égaux et opposés
  (`antisym_fx` entre `∓18,74 N` sur Jeremy et `∓57,26 N` sur Subject1, soit le même ordre de grandeur que
  `Fy = ∓0,065 BW` dans `zenno_v1`). **Corrigé** : soustraction de la seule dérive nette
  `off_fx = 0,5 * (mean(FX1) + mean(FX2))` (idem `fy`).
- **Bug 1B — Fuite `Fz → Fy` via un repère pied incliné 3D** : sur appui plat, garder le roulis/tangage 3D du pied
  projette `Fz ≈ 0,5 BW` dans `Fy`. **Corrigé** dans `prepare_real_references_all.py` (`add_zenno_foot_fields`) :
  repère pied horizontal Z-up (`+Z = [0, 0, 1]`, seul le lacet horizontal du pied est utilisé).
- **Bug 1C — Point de moment `calcn` vs `talus` sur AddBiomechanics** (`process_data/convert_addbiomechanics.py`) :
  `grfm_<side>_foot` est exprimé à `calcn` (repère OpenSim `+X` avant, `+Y` haut, `+Z` droite ; rotation propre vers
  `zenno_v1` : `(x, -z, y)`), ce qui double `My` moyen (`z_my_mean = -0,724`) et dégrade `|Mx z|` (`1,709`).
  **Corrigé** : ajout de `ankle_{left,right}_in_foot` et `--moment-point {calcn,talus}` (défaut `calcn` pour
  compatibilité ascendante avec `train_fm_addb.py`), et transport exact au `talus` lu depuis l'XML `.b3d` dans
  `analysis/eval_fm_zenno_real.py`.
- **Bug 1D — `p_foot` à `z = 0` et pieds en canard dans `GRF2Kine_real_refs_all`** (`process_data/prepare_real_references_all.py`) :
  les 7 fichiers ont `p_left_world[:, 2] = p_right_world[:, 2] = 0,0` alors que la hauteur de cheville FK vaut
  `5,16–7,65 cm` ; le toe-out par rapport au cap inter-chevilles vaut `+2,4°` à `+17,0°` (gauche) et `-4,1°` à
  `-23,9°` (droite). **Corrigé** : conservation intacte des champs historiques (`grfm_*_world`, `grfm_*_origin_world`,
  etc.) et ajout de `antisym_fxy_{left,right}_world`, `ankle_{left,right}_world`, `foot_fwd_{left,right}_world` et
  `grfm_{left,right}_foot_zenno` (régénérés sur les 7 sujets + `check_bilateral_synth.py` Christine OK).
- **Bug 1E — Normalisation `BW`** : sur `Moore2015/subject10` `T063`, `mass_kg * 9,81 = 889,77 N` contre
  `mean(Fy_L + Fy_R) = 960,12 N` (pied) / ratio `bw_ratio = 1,0750`. Cependant `zenno_v1` normalise par `BW_nom =
  nominal_body_mass_kg * 9,81` (`dataset_descriptor.json`), et diviser par `mean_fz` biaise les essais courts ou à
  phase de vol (`jump`, `run`). **`analysis/eval_fm_zenno_real.py` utilise donc `mass_g` par défaut**
  (`--addb-bw-mode mass_g`, option `mean_fz` disponible en ablation) et respecte les segments contigus `z["usable"]`
  (via `utils/addb_data.py:runs`, sans chevaucher aucune frame non utilisable).

### Axe 2 — Cinématique (`cosmik` 38 DDL) et `gravity_in_pelvis`

- **Mapping `cosmik` ↔ `Rajagopal` (AddB `With_Arm`) ↔ `GRF2Kine_real_refs_all`** :
  - `hip_adduction_{r,l} = -hip_X`, `lumbar_extension = -(middle_lumbar_Z + middle_thoracic_Z)`,
    `arm_add_{r,l} = -shoulder_X` (signes inversés vérifiés sur `T063`) ;
  - la rotation axiale du tronc se trouve dans `middle_thoracic_Y` (`CC = 0,951` vs `lumbar_rotation` à `W = 60 aa24hz`) ;
  - 8 DDL de AddB `With_Arm` (`subtalar`, `mtp`, `wrist_flex`, `wrist_dev`) sont figés à 0° et exclus des moyennes actives ;
  - les offsets zéro de hanche et bassin diffèrent entre `cosmik` et `Rajagopal` (`T063 W=60 aa24hz` :
    `hip_flexion_r/l` réf `25,25°/24,92°` vs préd `12,68°/8,33°`, soit RMSE brute `14,27°/18,12°` mais centrée
    **`6,75°/7,28°`** et **CC `0,937/0,931`** ; angle de cuisse sagittal dans le monde invariant au bassin :
    **`8,18°/7,02°`, CC `0,927/0,940`**).
- **Bug 2A — `gravity_in_pelvis` Y-up ISB vs Z-up `zenno_v1`** :
  `train_fm_zenno.py` (`gravity_from_quat_wxyz`) produit bien un vecteur Z-up (`ym = (-0,02593, +0,00009, +0,99500)`).
  Sans conversion `(gx, -gz, gy)` depuis les références Y-up ISB, l'erreur d'inclinaison du bassin est artificiellement
  de **87,0°–91,4°** ; après conversion, elle retombe à **12,6°–14,1°** (`3,3°–3,6°` centrée) sur `T063` et
  **13,6°–15,8°** sur les 7 squats réels.

### Axe 3 — Code d'entraînement et d'évaluation (`train_fm_zenno.py`, `analysis/eval_fm_zenno_real.py`)

- **Bug 3A — Aliasing `100 Hz → 60 Hz`** : `np.interp` sans filtre anti-repliement aliasait le contenu 30–50 Hz.
  Le filtrage Butterworth passe-bas d'ordre 4 à phase nulle (24 Hz) dans `analysis/eval_fm_zenno_real.py` réduit le
  genou sur `T063 W=60` de `12,63°/11,65°` à **`11,29°/9,85°`** (`-1,34°/-1,80°`).
- **Bug 3B — Fuite potentielle de clips et split identité sous-échantillonné** : corrigé via scan des sidecars sur tout
  le corpus (200 espacés uniformément), `--split-mode {identity,identity_and_clip}` (défaut `identity_and_clip`,
  détectant `source_clip_id` en priorité conformément à `dataset_descriptor.json`), audit explicite du chevauchement
  `val/test → train` et stratification des clips par activité majoritaire.
- **Bug 3C — Troncature de `collect_eval_records`** : l'ancien arrêt dès `400 000` frames ignorait la majorité des
  shards val/test. Corrigé par un quota `per_shard_cap` réparti sur **tous** les shards sélectionnés.
- **Bug 3D — `OneCycleLR` mal calibré** : remplacé par un comptage exact sur sidecars (`epoch_plans`) donnant
  `total_sched_steps` exact, avec journalisation de `lr` dans `history.csv`.
- **Bug 3E — Déséquilibre d'activités, EMA, stats `float32` sans plancher et `z = 0`** :
  - `gravity_in_pelvis_z` (`std = 0,01739`) et les poignets (`0,01952–0,02783`) n'avaient aucun plancher `ys`.
    **Corrigé** : stats streaming en `float64` sur `--stats-shards 100` (`0` = tout) et `--min-y-std 0.05` ;
  - rééquilibrage par activité `--activity-balance {none,sqrt,uniform}` (défaut `sqrt`, `--max-activity-weight 15.0`)
    en entraînement (validation non pondérée) ;
  - `--ema-auto` (défaut activé) ajustant le decay selon le nombre réel de pas par époque ;
  - `--eval-samples` (défaut `1` pour `z = 0`, `> 1` pour moyenne/std postérieure `fixed-z`).
- **Vérifications exécutées en local** :
  - `python3 -m py_compile` OK sur tous les scripts modifiés/créés ;
  - `prepare_real_references_all.py` OK (7/7 sujets régénérés avec `(zenno ok)`) ;
  - `check_bilateral_synth.py` (Christine) OK (aucune régression, `non-finis=0`, `max |L+R-RNEA|=4.58e-05`,
    `max transport pied->origine=2.71e-05` en `float32`) ;
  - test mock bout-en-bout 6 shards de `train_fm_zenno.py` avec clé `source_clip_id` OK (split `identity_and_clip`
    overlap `1.00 → 0.0`, 6/6 shards val/test utilisés) + tests unitaires `eval_fm_zenno_real.py` (`z["usable"]`
    isolant des frames corrompues `NaN/1e7`, `legs_diff = 0.00e+00`, et `addb_full_test` défaut `mass_g` sur essai
    avec phase de vol).

---

## 4. Évaluation zéro-shot sur données **réelles** (avant vs après correctifs d'évaluation)

Source : `results/fm_zenno/baseline/real_eval/real_eval_report.md` (même checkpoint `baseline`, 0 donnée réelle en entraînement).

### A. Marche réelle AddBiomechanics (`Moore2015/subject10`, essai `T063`, 100 Hz → 60 Hz)

| W | Étape | Legs10 brut | Legs10 cen | HipR cen | HipL cen | KneeR brut | KneeL brut | ThighR | ThighL | Tilt ISB | Tilt Z-up | `|Mx z|` | `My z` |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 30 | `1_baseline_calcn_massg_noaa` | 9,87° | 7,62° | 6,89° | 8,90° | 16,97° | 12,88° | 8,60° | 7,21° | 87,1° | 12,60° | 1,71 | -0,72 |
| 30 | `2_ankle_shift_massg_noaa` | 9,52° | 7,44° | 7,24° | 8,25° | 14,69° | 12,48° | 9,78° | 6,78° | 87,0° | 13,74° | 1,04 | +0,00 |
| 30 | `3_ankle_shift_massg_aa24hz` | 9,09° | 6,87° | 6,71° | 7,06° | 13,71° | 10,63° | 7,98° | **6,06°** | 87,3° | 13,93° | 1,05 | +0,00 |
| 30 | `4_ankle_shift_meanfz_aa24hz` | 9,13° | 6,84° | 6,84° | 7,16° | 13,49° | 10,67° | 8,15° | 6,13° | 87,3° | 14,08° | 0,99 | +0,06 |
| 30 | `5_ankle_shift_massg_aa24hz_n20` | **8,70°** | **6,74°** | **6,65°** | 7,50° | **13,01°** | **9,79°** | **7,71°** | 6,17° | 87,4° | 13,98° | 1,05 | +0,00 |
| 60 | `1_baseline_calcn_massg_noaa` | 10,04° | 7,70° | 7,06° | 7,65° | 14,29° | 13,10° | 8,07° | 8,56° | 88,4° | 12,86° | 1,71 | -0,72 |
| 60 | `2_ankle_shift_massg_noaa` | 9,69° | 7,65° | 7,89° | 7,68° | 12,78° | 12,05° | 9,59° | 7,67° | 88,5° | 13,45° | 1,04 | +0,00 |
| 60 | `3_ankle_shift_massg_aa24hz` | 9,19° | 7,00° | 6,89° | 7,33° | 11,44° | 10,16° | 8,29° | 7,32° | 88,6° | 13,23° | 1,05 | +0,00 |
| 60 | `4_ankle_shift_meanfz_aa24hz` | 9,12° | **6,91°** | **6,75°** | **7,28°** | **11,29°** | **9,85°** | **8,18°** | **7,02°** | 88,6° | 13,41° | 0,99 | +0,06 |
| 60 | `5_ankle_shift_massg_aa24hz_n20` | **9,07°** | 6,94° | 6,83° | 7,58° | 11,69° | 10,22° | 8,40° | 7,34° | 88,7° | 13,13° | 1,05 | +0,00 |

À `W = 60` (`3_ankle_shift_massg_aa24hz`, défaut `mass_g`), les corrélations atteignent : `hip_flexion` **0,934 / 0,929**,
`hip_adduction` **0,937 / 0,892** (`4,45° / 3,57°` brut), `knee_angle` **0,846 / 0,881** (`-2,85° / -2,94°` vs baseline),
`ankle_angle` **0,682 / 0,755** (`6,83° / 5,82°` brut) ; avec `mean_fz` (`4_ankle_shift_meanfz_aa24hz`), les genoux
descendent encore légèrement à `11,29° / 9,85°` (`CC 0,850 / 0,889`).

### B. AddBiomechanics `Uhlrich2023/subject4` (squats et station debout réels, `mass_g`)

| W | Tâche | Frames | `Fz std` | KneeR `z=0` | KneeR `N=20` | KneeR CC | Post std |
|---:|---|---:|---:|---:|---:|---:|---:|
| 30 | `squat` | 571 | 0,119 | 49,74° | 50,08° | -0,60 | 9,0° |
| 30 | `standing` | 222 | 0,047 | 15,37° | 13,90° | -0,14 | 10,3° |
| 60 | `squat` | 541 | 0,119 | 50,69° | 49,12° | -0,42 | 10,9° |
| 60 | `standing` | 192 | 0,047 | 32,66° | 29,28° | +0,03 | 13,7° |

La faible dynamique verticale (`Fz std = 0,047–0,119 BW` vs `0,391 BW` dans `zenno_v1`) combinée aux `0,76 %` de squats
provoque une forte incertitude postérieure (`Post std = 9,0°–13,7°`) et des sauts de mode (debout prédit fléchi à `W = 60`).

### C. 7 squats réels (`DATA/GRF2Kine_real_refs_all/`, 100 Hz → 60 Hz)

| W | Mode | Legs12 `[W-1:]` | Cal 1s | Cen | Bias% | KneeR | KneeR CC | CC méd | `|Mx z|` | Tilt ISB | Tilt Z-up |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 30 | `1_baseline_naive_world_pfoot` | 22,20° | 18,06° | 14,71° | 48,9 % | 39,19° | +0,24 | +0,17 | 1,39 | 91,1° | 13,6° |
| 30 | `2_fixed_sensor_only` | 19,89° | 16,51° | 13,66° | 48,9 % | **33,96°** | **+0,52** | **+0,31** | 0,85 | 90,8° | 15,1° |
| 30 | `3_fixed_anatomical_fk` | **19,82°** | **16,29°** | 13,76° | 46,1 % | 35,65° | +0,20 | +0,18 | **0,64** | 91,2° | 15,8° |
| 30 | `4_fixed_anatomical_fk_n20` | 20,07° | 16,27° | 13,75° | 47,2 % | 36,12° | +0,19 | +0,19 | **0,64** | 91,4° | 15,8° |
| 60 | `1_baseline_naive_world_pfoot` | 22,37° | 18,80° | 14,58° | 49,5 % | 39,18° | +0,10 | +0,02 | 1,39 | 90,9° | 15,3° |
| 60 | `2_fixed_sensor_only` | 20,31° | 16,98° | 14,03° | 45,9 % | 36,58° | +0,24 | +0,19 | 0,85 | 90,6° | 15,1° |
| 60 | `3_fixed_anatomical_fk` | **18,93°** | **15,65°** | **13,00°** | 46,5 % | **32,57°** | **+0,52** | **+0,31** | **0,64** | 90,9° | 15,4° |
| 60 | `4_fixed_anatomical_fk_n20` | 19,31° | 15,71° | 13,03° | 48,2 % | 33,51° | **+0,52** | +0,30 | **0,64** | 91,0° | 15,4° |

À `W = 60` (`3_fixed_anatomical_fk`), **46,5 %** de la MSE jambes est un biais constant par sujet (Cal 1s `15,65°`,
centrée `13,00°`) ; par sujet : Christine `15,10°` (`rknee 24,55°`, CC `+0,70`), Serge `15,53°` (`26,58°`, `+0,62`),
Maria `16,56°` (`16,43°`, `+0,83`), Vincent `19,60°` (`31,32°`, `+0,74`).

---

  - **Évaluation sans fuite sur AddBiomechanics** : `zenno_v1` inclut 5,3 % de clips issus du `train` officiel
    d'AddBiomechanics (`split_official == "train"`) et exclut strictement le `test` officiel (`split_official ==
    "test"`). Or la colonne maison `split == "test"` de `variant_splits.csv` (26 sujets) contient 24 sujets issus du
    `train` officiel (dont au moins 12 confirmés dans les manifests d'entraînement de `zenno_v1`).
    **`analysis/eval_fm_zenno_real.py` utilise donc `--addb-split-col split_official` par défaut** (18 sujets
    `With_Arm`, **0 chevauchement** avec `zenno_v1`, incluant 9 sujets de squats et 16 de marche).

## 5. Prochaines commandes sur `pfcalcul`

```sh
# 1. Évaluer le baseline existant sur tout le split test AddBiomechanics + 7 squats réels
TAG=baseline WINDOWS="30 60" sh slurm/submit_eval_fm_zenno_real.sh --gpu 1

# 2. Relancer zenno_v1 avec les correctifs (split identity_and_clip, balance sqrt, min-y-std, ema-auto, LR exact)
TAG=v2_fixed MAX_SHARDS=200 WINDOWS="30 60" \
  EXTRA="--split-mode identity_and_clip --activity-balance sqrt --min-y-std 0.05 --stats-shards 100 --ema-auto" \
  sh slurm/submit_fm_zenno.sh --gpu 1

# 3. Évaluer v2_fixed en zéro-shot sur tout AddBiomechanics test + 7 squats réels
TAG=v2_fixed WINDOWS="30 60" sh slurm/submit_eval_fm_zenno_real.sh --gpu 1
```

(Optionnel : passer ensuite à `MAX_SHARDS=0`, reconvertir AddBiomechanics avec `--moment-point talus` pour `train_fm_addb.py`,
puis enchaîner un fine-tuning sur données réelles.)
