"""Chemins des resultats, definis a un seul endroit (absolus: valables quel que soit le dossier courant)."""
from pathlib import Path

REPO = Path(__file__).resolve().parent
RESULTS = REPO / "results"
FM_BILATERAL = RESULTS / "fm_causal_bilateral"  # FM causal bilateral (train_fm_causal_bilateral.py, LOSO, IK)
RIDGE_BILATERAL = RESULTS / "ridge_bilateral"   # baselines Ridge sur le dataset bilateral
ARCHIVE = RESULTS / "archive"                   # resultats des anciennes experiences
