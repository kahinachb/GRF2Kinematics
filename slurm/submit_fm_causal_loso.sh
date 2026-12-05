#!/bin/sh -e
# Soumet le FM causal bilateral en leave-one-subject-out sur pfcalcul: un job GPU par sujet test.
#
#   sh slurm/submit_fm_causal_loso.sh --gpu 1                                  # les 7 sujets test, W=100
#   TEST_SUBJECTS="Maria Vincent" sh slurm/submit_fm_causal_loso.sh --gpu 1    # seulement ces sujets
#   WINDOWS="1 50 100" sh slurm/submit_fm_causal_loso.sh --gpu 1               # plusieurs fenetres par job
#   PELVIS=1 sh slurm/submit_fm_causal_loso.sh --gpu 1                         # predit aussi hauteur + inclinaison du bassin
#   SYNTH=/datasets/GRF2Kine/GRF2Kinematics_AllSubjects_3500_DepthSpeed_v2/GRF2Kinematics_mixed \
#     RUN_TAG=loso_mixed sh slurm/submit_fm_causal_loso.sh --gpu 1             # autre dataset, resultats dans loso_mixed_<sujet>/
#   LOSS=mse sh slurm/submit_fm_causal_loso.sh --gpu 1                         # ablation : meme reseau en regression MSE, loso_mse_<sujet>/
#   SYNTH=/datasets/GRF2Kine/GRF2Kinematics_AllSubjects_5600_ContinuousDepth_90_110/GRF2Kinematics_bilateral \
#     RUN_TAG=loso_contdepth sh slurm/submit_fm_causal_loso.sh --gpu 1         # ContinuousDepth 90-110 seul
#   SYNTH=/datasets/GRF2Kine/GRF2Kinematics_combined_original_ContinuousDepth \
#     RUN_TAG=loso_combined sh slurm/submit_fm_causal_loso.sh --gpu 1          # original + ContinuousDepth (make_combined_split.py)
#   SYNTH=/datasets/GRF2Kine/GRF2Kinematics_pilot_weighted RUN_TAG=loso_pilot \
#     FM_OPTS="--frame-weights --match-updates-source original" \
#     sh slurm/submit_fm_causal_loso.sh --gpu 1                                # #20 : 350 originales + 35 pilot, perte ponderee
#   FM_OPTS="--seed 1" RUN_TAG=loso_seed1 sh slurm/submit_fm_causal_loso.sh --gpu 1   # autre seed (options libres)
#
# Donnees attendues (rsync vers /pfcalcul/datasets/GRF2Kine, vues comme /datasets/GRF2Kine dans le job):
#   /datasets/GRF2Kine/GRF2Kinematics_AllSubjects_3500_complete/GRF2Kinematics_bilateral
#   /datasets/GRF2Kine/GRF2Kine_real_refs_all
# Resultats: <repo>/results/fm_causal_bilateral/loso_<sujet>/ ; logs: <repo>/out_fm_loso_<sujet>.txt
# (avec PELVIS=1: loso_pelvis_<sujet>/ et out_fm_loso_pelvis_<sujet>.txt)

echo "example: $0 --gpu 1"

# Chemin absolu du repo, calcule AVANT sbatchHelpers5.sh (le helper fait un cd vers un dossier temporaire).
REPO=$(cd "$(dirname "$0")/.." && pwd)

EXEC="python train_fm_causal_bilateral.py"
GPU_REQUIRED=true

. /pfcalcul/tools/sbatchHelpers5.sh

DATA=/datasets/GRF2Kine
SYNTH=${SYNTH:-$DATA/GRF2Kinematics_AllSubjects_3500_complete/GRF2Kinematics_bilateral}
REAL=$DATA/GRF2Kine_real_refs_all
echo "repo: $REPO"
TEST_SUBJECTS=${TEST_SUBJECTS:-"Christine Jovana Jeremy Maria Serge Subject1 Vincent"}
WINDOWS=${WINDOWS:-"100"}
PELVIS=${PELVIS:-0}
if [ "$PELVIS" = "1" ]; then TAG="loso_pelvis"; EXTRA="--predict-pelvis"; else TAG="loso"; EXTRA=""; fi
LOSS=${LOSS:-fm}
if [ "$LOSS" != "fm" ]; then TAG="${TAG}_$LOSS"; EXTRA="$EXTRA --loss $LOSS"; fi
TAG=${RUN_TAG:-$TAG}
EXTRA="$EXTRA ${FM_OPTS:-}"
echo "donnees synthetiques: $SYNTH -> results/fm_causal_bilateral/${TAG}_<sujet>/"

for subject in $TEST_SUBJECTS; do
    name=$(echo "$subject" | tr '[:upper:]' '[:lower:]')
    EXEC="python -u train_fm_causal_bilateral.py --data-root $SYNTH --real-root $REAL --test-subject $subject --bw-normalize --windows $WINDOWS $EXTRA --output-dir results/fm_causal_bilateral/${TAG}_$name $useropt"

    jobMessage=$(
sbatch ${sbatchopt} << eof
#!/bin/bash
#SBATCH --job-name="${TAG}_$name"
#SBATCH --mail-type=ALL
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --output=$REPO/out_fm_${TAG}_$name.txt
#SBATCH --error=$REPO/error_fm_${TAG}_$name.txt
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem-per-gpu=50000
#SBATCH --time=4-00:00:00

. /pfcalcul/tools/sbatchHelpers5.sh

/pfcalcul/work/kchalabi/envs/lstm/datasynch_perso /datasets/GRF2Kine

cd $REPO
for d in $SYNTH $REAL; do
    [ -d \$d ] || { echo "ERREUR: dossier de donnees introuvable: \$d"; exit 3; }
done

time $EXEC

eof
)

    showSubmitted
done
