# Bilan des jeux synthétiques envoyés par l'équipe données

Point du 6 décembre 2026. Il couvre les trois versions envoyées après le jeu original et l'expérience « pilot » (#20).

**Conclusion : aucune nouvelle version ne fait mieux que le jeu original. Pour l'article EMBC, on garde le jeu
original** (décision du 6 décembre 2026, voir #13).

Protocole commun à tous les runs :
- FM causal, fenêtre W = 100, LOSO sur les 7 sujets ;
- évaluation sur l'essai réel du sujet tenu à l'écart, à partir de la frame 199, un tirage par frame, seed 42 ;
- un seul seed d'entraînement par run.

Tous les chiffres sont des RMSE en degrés, en moyenne sur les 7 folds. « Debout » et « squat » désignent la moyenne
des 6 flexions (hanche, genou, cheville, des deux côtés) ; une frame est « debout » quand le genou droit mesuré est
sous 15°.

## Tableau récapitulatif

| Run | Données d'entraînement (par sujet) | Jambes | Genou D | Debout | Squat | Observables | Haut du corps |
|---|---|---:|---:|---:|---:|---:|---:|
| **`loso` (référence)** | 350 originales | **9,44** | **17,76** | **8,16** | 16,44 | 11,76 | **13,58** |
| `loso_mixed` | 175 originales + 175 DepthSpeed v2 | 9,61 | 17,70 | 8,12 | 16,67 | **11,69** | 14,34 |
| `loso_contdepth` | 560 ContinuousDepth | 14,66 | 27,98 | 26,51 | 18,09 | 19,70 | 16,88 |
| `loso_combined` | 350 originales + 560 ContinuousDepth | 9,71 | 17,85 | 11,50 | **14,67** | 11,89 | 14,71 |
| `loso_pilot` | 350 originales + 35 pilot, perte pondérée | 10,86 | 20,92 | 13,33 | 16,95 | 13,85 | 13,78 |

Selon le critère de l'équipe (jambes **et** genou droit meilleurs, phase debout qui tient), aucun run ne justifie de
changer de jeu.

## 1. Jeu original : `GRF2Kinematics_AllSubjects_3500_complete`

- **Contenu** : 500 variantes par sujet (350 train / 75 validation / 75 test). Chaque variante augmente le mouvement de
  l'essai réel du sujet, et ses GRFM sont recalculées avec la calibration propre au sujet.
- **Ce qu'ils demandaient** : rien de spécifique, c'est le jeu de base.
- **Ce qu'on a fait** : le run de référence `loso`, plus les baselines Ridge et Bi-LSTM, l'IK, etc.
- **Ses défauts**, d'après nos comparaisons :
  - la force horizontale Fx varie trop (écart-type 4,1 N, contre 2,9 N dans le réel) ;
  - la profondeur de squat est limitée à celle de chaque essai réel.

Rapport : [`LOSO_causal_FM_report.md`](../../results/fm_causal_bilateral/LOSO_causal_FM_report.md).

## 2. DepthSpeed v2 : `GRF2Kinematics_AllSubjects_3500_DepthSpeed_v2` (2 décembre)

- **Ce qui change** : chaque sujet réalise les 18 combinaisons de profondeur (70, 90 ou 110°), de période (2,5, 3,5 ou
  5 s) et de posture (droite ou hanche dominante).
- **Ce qu'ils demandaient** (README) : deux runs, un sur les nouvelles variantes seules, et un sur un mélange 50/50 au
  même volume (2 100 trajectoires par fold, validation sur les nouvelles).
- **Ce qu'on a fait** : **seulement le mélange 50/50** (`loso_mixed`). Le run sur les nouvelles variantes seules n'a
  jamais été lancé.
- **Résultats** :
  - effet neutre en moyenne (jambes +0,17°, genou −0,06°), haut du corps un peu moins bon (+0,8°) ;
  - Christine, Maria et Subject1 s'améliorent ; Jovana et Vincent se dégradent (genou +4,4 et +4,8°) ;
  - les GRFM se rapprochent du réel : Fx et répartition gauche/droite de Fz réalistes ;
  - côté cinématique, les défauts restent : posture debout jamais tendue (genou toujours au-dessus de 6°), faible
    amplitude de l'abduction de cheville et de la rotation de hanche.

Rapport : [`LOSO_mixed_DepthSpeed_v2_report.md`](../../results/fm_causal_bilateral/LOSO_mixed_DepthSpeed_v2_report.md).

## 3. ContinuousDepth 90–110 : `GRF2Kinematics_AllSubjects_5600_ContinuousDepth_90_110` (4 décembre)

- **Ce qui change** : 800 trajectoires par sujet, de profondeur continue entre 90 et 110°. La moitié sont des squats
  « lents à faible force ».
- **Ce qu'ils demandaient** : un entraînement sur les nouvelles trajectoires seules.
- **Ce qu'on a fait** :
  - ce run (`loso_contdepth`) ;
  - de notre propre initiative, un run original + toutes les nouvelles trajectoires (`loso_combined`, split construit
    par `process_data/make_combined_split.py`).
- **Résultats** :
  - **seul, c'est nettement moins bon** : jambes 14,7°, presque au niveau de la posture constante (14,9°). Debout,
    l'erreur passe de 8 à 27°. La cause est cinématique :
    - seulement 22 % du temps passé debout, contre 49 % dans le réel ;
    - genou jamais tendu ;
    - bras qui balancent de 17 à 51° ;
    - aucune profondeur sous 90°, alors que Maria et Serge descendent à 77 et 73° ;
  - **combiné avec l'original, c'est neutre** : jambes +0,27°. Le squat s'améliore (−1,8°) mais la phase debout se
    dégrade (+3,3°), avec Jeremy prédit accroupi alors qu'il est debout ;
  - **anomalie Jovana** : plus il y a de ses trajectoires ContinuousDepth dans l'entraînement, moins son propre essai
    réel est bien reproduit (3,3° → 9,9° sur les jambes quand elle est sujet d'entraînement). Aucun autre sujet ne
    montre ça.

Rapports : [`LOSO_contdepth_report.md`](../../results/fm_causal_bilateral/LOSO_contdepth_report.md) pour le run seul,
[`comparison_loso_vs_loso_combined.md`](../../results/fm_causal_bilateral/loso_combined_tables/comparison_loso_vs_loso_combined.md)
pour le run combiné.

## 4. Pilot : 35 squats sélectionnés dans ContinuousDepth (5–6 décembre, #20)

- **Ce qui change** : un sous-ensemble de ContinuousDepth (squats lents à faible force, profondeur 95–105°), ajouté
  aux 350 originales, avec une perte pondérée selon la phase (debout ou squat).
- **Ce qu'ils demandaient** : le protocole précis de `DATA/Kahina_flow_matching_handoff/`, avec un CSV par sujet en
  retour.
- **Ce qu'on a fait** : le protocole à l'identique (`process_data/make_pilot_split.py`, options `--frame-weights` et
  `--match-updates-source` de `train_fm_causal_bilateral.py`), sauf les 2 seeds supplémentaires. Leur note ne les
  prévoit que si le résultat est marginal, ce qui n'est pas le cas en moyenne.
- **Résultats** :
  - moins bon en moyenne (jambes +1,4°, genou +3,2°, debout +5,2°) ;
  - l'essentiel vient de Jeremy, prédit à 74° de flexion du genou alors qu'il est debout (mesuré : 12°). Sans lui,
    l'effet est neutre (moins de 0,3° sur chaque métrique) ;
  - explication probable : ses GRFM debout ressemblent au bas des squats lents. Sur tout l'essai, c'est le seul sujet
    aussi proche des trajectoires pilot que des originales, et cette proximité suit la dégradation debout d'un sujet à
    l'autre (ρ = −0,86, p = 0,01).

Rapport : [`LOSO_pilot_report.md`](../../results/fm_causal_bilateral/LOSO_pilot_report.md). CSV envoyé à l'équipe :
[`pilot_comparison.csv`](../../results/fm_causal_bilateral/loso_pilot_tables/pilot_comparison.csv).

## Ce qui ressort des quatre expériences

1. **Aucune nouvelle version n'améliore la moyenne.** Mélangées à l'original, elles sont neutres (±0,3° sur les
   jambes) ; seules ou mal ciblées, elles dégradent les résultats.
2. **L'effet dépend du sujet, et toujours dans le même sens.** Écart sur le genou droit (run − `loso`) :

   | Sujet | `loso_mixed` | `loso_combined` | `loso_pilot` |
   |---|---:|---:|---:|
   | Christine | −2,1 | −3,1 | −2,2 |
   | Jovana | +4,4 | −0,9 | +3,4 |
   | Jeremy | −0,3 | +5,3 | +21,5 |
   | Maria | −4,2 | −7,6 | −6,1 |
   | Serge | −0,1 | +2,2 | +4,7 |
   | Subject1 | −2,9 | −0,5 | −0,1 |
   | Vincent | +4,8 | +5,3 | +0,8 |

   Maria et Christine s'améliorent dans les 3 runs. Jovana se dégrade sur les jambes dans les 3 runs (+1,0 à +1,3°).
   Vincent, Jeremy et Serge se dégradent selon le jeu. Le gain des uns compense la perte des autres.
3. **Le GRFM des nouvelles versions s'améliore, mais leur cinématique s'éloigne du réel** : posture debout, temps passé
   debout, bras, amplitudes. Ce sont ces écarts qui coûtent, plus que les forces.
4. **La compression de profondeur n'est pas résolue par les données.** Le modèle prédit des profondeurs proches du
   milieu de la plage d'entraînement, quelle que soit la plage couverte. C'est un problème à traiter côté modèle.
5. **Limite importante** : chaque run n'a qu'un seul seed. On n'a jamais mesuré la variabilité d'un run à l'autre,
   donc des écarts par sujet de ±2° peuvent n'être que du bruit. Les écarts moyens nets (`loso_contdepth`,
   `loso_pilot`) et les tendances qui se répètent sur 3 runs (Maria, Jovana) sont en revanche solides.

## Décision et suites

- **Article EMBC : on garde le jeu original.** La décision était prévue au 22 décembre (#13) ; elle est prise le
  6 décembre, puisque les trois versions donnent la même conclusion. Le Ridge, le Bi-LSTM et l'IK post-hoc tournent
  déjà sur ce jeu : rien n'est à relancer.
- **Pour l'équipe, si elle refait une version** :
  - garder la posture debout tendue, le temps passé debout et les bras immobiles de l'essai réel ;
  - couvrir les squats peu profonds (Maria, Serge) ;
  - vérifier les trajectoires de Jovana (calibration, modèle mis à l'échelle, appariement GRFM / cinématique) ;
  - tester avant tout entraînement la distance des GRFM réelles aux nouvelles trajectoires
    (`analysis/compare_loso_runs_detailed.py --mixed-splits`, §7 du rapport pilot). Le test prend quelques minutes et
    aurait signalé Jeremy.
- **Ce qui reste ouvert** :
  - le run sur DepthSpeed v2 seul, demandé par l'équipe, n'a pas été lancé ;
  - la variabilité entre seeds n'a jamais été mesurée. C'est le point le plus utile à combler, pour le papier comme
    pour juger les effets par sujet. Il faut d'abord séparer le seed d'entraînement du seed d'inférence dans
    `train_fm_causal_bilateral.py` (une seule option `--seed` sert aux deux aujourd'hui).
