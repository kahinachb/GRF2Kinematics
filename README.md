# GRF2Kinematics
The goal of this projet is to estimate joint angles using 6D reaction forces and moment and diffusion models. First, using a toy example (2dofs) and then using lower limb human model.
## Dataset synthetique bilateral (GRF2Kinematics_Christine_Jovana_1000)

1. `python prepare_real_references.py` : extrait les essais reels (Christine Trial110,
   Jovana Trial111) des anciens datasets vers `DATA/GRF2Kine_real_refs/`.
2. `python check_bilateral_synth.py` : integrite du dataset, comparaison synth/reel, Ridge.
3. `bash slurm/run_fm_causal_bilateral.sh [christine|jovana|both|all]` : FM causal
   (`train_fm_causal_bilateral.py`), entraine sur le synthetique, selectionne sur la
   validation synthetique, evalue sur le test synthetique et sur l'essai reel
   (complet, 2e moitie, dernier tiers). Resultats dans `results_fm_causal_bilateral/<nom>/summary.csv`.
