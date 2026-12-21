"""Chemins des donnees et des resultats, definis a un seul endroit.

Absolus : valables quel que soit le dossier courant. Les scripts les utilisent comme valeurs par defaut
de leurs options (--data-root, --real-root, ...) ; pour un autre dataset, passer l'option ou modifier ici.
"""
from pathlib import Path

REPO = Path(__file__).resolve().parent

# --- Donnees (DATA/, non suivi par git) ---
DATA = REPO / "DATA"

# Dataset bilateral actuel : 7 sujets, 500 variantes par sujet
BILATERAL_ROOT = DATA / "GRF2Kinematics_AllSubjects_3500_complete"
BILATERAL = BILATERAL_ROOT / "GRF2Kinematics_bilateral"    # variantes + variant_splits.csv
REFERENCE_GRFM = BILATERAL_ROOT / "Reference_GRFM"         # essais reels tels que fournis par le generateur
REAL_REFS = DATA / "GRF2Kine_real_refs_all"                # essais reels assembles (prepare_real_references_all.py)
PROCESSED = DATA / "data" / "processed"                    # cinematique mesuree traitee, par sujet
SUBJECTS_META = DATA / "Vinc"                              # <Sujet>/<Sujet>.yaml (masse, ...)
URDF_DIR = DATA / "urdf_scaled" / "Vinc"                   # <Sujet>_scaled.urdf

# Dataset bilateral DepthSpeed v2 : memes 7 sujets et splits, profondeur (70/90/110 deg), periode (2.5/3.5/5 s) et
# posture (upright / hip_dominant) variees ; memes essais reels de reference que BILATERAL
DEPTHSPEED_ROOT = DATA / "GRF2Kinematics_AllSubjects_3500_DepthSpeed_v2"
DEPTHSPEED = DEPTHSPEED_ROOT / "GRF2Kinematics_bilateral"       # nouvelles variantes seules
DEPTHSPEED_MIXED = DEPTHSPEED_ROOT / "GRF2Kinematics_mixed"     # 175 anciennes + 175 nouvelles variantes train par sujet

# Dataset ContinuousDepth 90-110 : memes 7 sujets et essais reels, 800 variantes par sujet (560/120/120), profondeur
# continue 90-110 deg, periode 2.6-5.2 s, tempo (varied / slow_low_force) et posture (upright / hip_dominant)
CONTDEPTH_ROOT = DATA / "GRF2Kinematics_AllSubjects_5600_ContinuousDepth_90_110"
CONTDEPTH = CONTDEPTH_ROOT / "GRF2Kinematics_bilateral"         # nouvelles variantes seules
# Original + ContinuousDepth sans rien retirer (process_data/make_combined_split.py) : 350 + 560 variantes train par sujet
COMBINED_ORIG_CONTDEPTH = DATA / "GRF2Kinematics_combined_original_ContinuousDepth"
# #20 : 350 originales + 35 « pilot » ContinuousDepth par sujet en train, poids de perte debout / squat ; validation et
# test originaux (process_data/make_pilot_split.py, index DATA/Kahina_flow_matching_handoff/)
PILOT_WEIGHTED = DATA / "GRF2Kinematics_pilot_weighted"

# AddBiomechanics converti (process_data/convert_addbiomechanics.py, #17) ; sur pfcalcul :
# /pfcalcul/datasets/AddBiomechanics_npz (passer --data-root)
ADDB_NPZ = DATA / "AddBiomechanics_npz"

# Zenno v1 (MuJoCo 960 Hz -> 60 Hz, rig cosmik 38 DDL, 1975 h) sur pfcalcul
ZENNO_V1 = Path("/pfcalcul/datasets/zenno/zenno_v1")

# Anciens datasets (experiences precedentes)
BILATERAL_CJ1000 = DATA / "GRF2Kinematics_Christine_Jovana_1000" / "GRF2Kinematics_bilateral"
REAL_REFS_CJ = DATA / "GRF2Kine_real_refs"                 # essais reels Christine/Jovana (prepare_real_references.py)
CHRISTINE_SYNTH = DATA / "Christine_synthetic"
JOVANA_SYNTH = DATA / "Jovana_root_so3_lumbar10"
REAL_FEET_VINC = REPO / "processed_data_feet_Vinc"         # squats reels Vinc, GRFM par pied

# --- Resultats (results/, non suivi par git) ---
RESULTS = REPO / "results"
FM_BILATERAL = RESULTS / "fm_causal_bilateral"  # FM causal bilateral (train_fm_causal_bilateral.py, LOSO, IK)
RIDGE_BILATERAL = RESULTS / "ridge_bilateral"   # baselines Ridge sur le dataset bilateral
LSTM_BILATERAL = RESULTS / "lstm_bilateral"     # baselines (Bi-)LSTM-MLP (train_lstm_bilateral.py)
FM_ADDB = RESULTS / "fm_addb"                   # FM causal sur AddBiomechanics (train_fm_addb.py)
FM_ZENNO = RESULTS / "fm_zenno"                 # FM causal sur zenno_v1 (train_fm_zenno.py)
ARCHIVE = RESULTS / "archive"                   # resultats des anciennes experiences
