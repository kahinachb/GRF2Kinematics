#!/bin/sh -e
# Soumet la baseline (Bi-)LSTM-MLP (Chalabi et al. 2024) en leave-one-subject-out sur pfcalcul : un job GPU par
# sujet test, protocole identique au FM causal (slurm/submit_fm_causal_loso.sh).
#
#   sh slurm/submit_lstm_loso.sh --gpu 1                          # Bi-LSTM, W=40 (0.4 s), anthropometrie, 7 sujets
#   ARCH=lstm sh slurm/submit_lstm_loso.sh --gpu 1                # LSTM unidirectionnel
#   ANTHRO=0 sh slurm/submit_lstm_loso.sh --gpu 1                 # sans anthropometrie (ablation)
#   WINDOWS="40 100" sh slurm/submit_lstm_loso.sh --gpu 1         # plusieurs fenetres par job (100 = fenetre du FM)
#   TEST_SUBJECTS="Maria Vincent" sh slurm/submit_lstm_loso.sh --gpu 1
#
# Donnees attendues (rsync vers /pfcalcul/datasets/GRF2Kine, vues comme /datasets/GRF2Kine dans le job) : celles du FM,
# plus l'anthropometrie /datasets/GRF2Kine/Vinc/<Sujet>/<Sujet>.yaml (seulement les .yaml, voir le README).
# Resultats : <repo>/results/lstm_bilateral/<tag>_<sujet>/ avec tag = loso_<arch>[_noanthro] (ou RUN_TAG)

echo "example: $0 --gpu 1"

REPO=$(cd "$(dirname "$0")/.." && pwd)

EXEC="python train_lstm_bilateral.py"
GPU_REQUIRED=true

. /pfcalcul/tools/sbatchHelpers5.sh

DATA=/datasets/GRF2Kine
SYNTH=${SYNTH:-$DATA/GRF2Kinematics_AllSubjects_3500_complete/GRF2Kinematics_bilateral}
REAL=$DATA/GRF2Kine_real_refs_all
META=$DATA/Vinc
TEST_SUBJECTS=${TEST_SUBJECTS:-"Christine Jovana Jeremy Maria Serge Subject1 Vincent"}
WINDOWS=${WINDOWS:-"40"}
ARCH=${ARCH:-bilstm}
ANTHRO=${ANTHRO:-1}
if [ "$ANTHRO" = "1" ]; then TAG="loso_$ARCH"; EXTRA="--anthro"; else TAG="loso_${ARCH}_noanthro"; EXTRA="--no-anthro"; fi
TAG=${RUN_TAG:-$TAG}
echo "repo: $REPO ; donnees synthetiques: $SYNTH -> results/lstm_bilateral/${TAG}_<sujet>/"

for subject in $TEST_SUBJECTS; do
    name=$(echo "$subject" | tr '[:upper:]' '[:lower:]')
    EXEC="python -u train_lstm_bilateral.py --data-root $SYNTH --real-root $REAL --meta-root $META --test-subject $subject --bw-normalize --arch $ARCH --windows $WINDOWS $EXTRA --output-dir results/lstm_bilateral/${TAG}_$name $useropt"

    jobMessage=$(
sbatch ${sbatchopt} << eof
#!/bin/bash
#SBATCH --job-name="${TAG}_$name"
#SBATCH --mail-type=ALL
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --output=$REPO/out_${TAG}_$name.txt
#SBATCH --error=$REPO/error_${TAG}_$name.txt
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem-per-gpu=50000
#SBATCH --time=2-00:00:00

. /pfcalcul/tools/sbatchHelpers5.sh

/pfcalcul/work/kchalabi/envs/lstm/datasynch_perso /datasets/GRF2Kine

cd $REPO
for d in $SYNTH $REAL $META; do
    [ -d \$d ] || { echo "ERREUR: dossier de donnees introuvable: \$d"; exit 3; }
done

time $EXEC

eof
)

    showSubmitted
done
