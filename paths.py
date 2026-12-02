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
ARCHIVE = RESULTS / "archive"                   # resultats des anciennes experiences
