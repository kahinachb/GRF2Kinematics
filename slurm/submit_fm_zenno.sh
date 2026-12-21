#!/bin/sh -e
# Soumet le FM causal sur zenno_v1 (train_fm_zenno.py) sur pfcalcul : un job GPU.
#
#   sh slurm/submit_fm_zenno.sh --gpu 1                                              # baseline, 200 shards (~110h), W=30 60
#   TAG=full MAX_SHARDS=0 WINDOWS="30" sh slurm/submit_fm_zenno.sh --gpu 1           # tout le corpus (1975h)
#   TAG=baseline_mse EXTRA="--loss mse" sh slurm/submit_fm_zenno.sh --gpu 1          # ablation MSE
#
# Donnees lues directement depuis /pfcalcul/datasets/zenno/zenno_v1 (pas de datasynch_perso sur 337 Go).
# Resultats : <repo>/results/fm_zenno/<TAG>/ ; logs : <repo>/out_fm_zenno_<TAG>.txt

echo "example: $0 --gpu 1"

REPO=$(cd "$(dirname "$0")/.." && pwd)

EXEC="python train_fm_zenno.py"
GPU_REQUIRED=true

. /pfcalcul/tools/sbatchHelpers5.sh

DATA=${DATA:-/pfcalcul/datasets/zenno/zenno_v1}
TAG=${TAG:-baseline}
WINDOWS=${WINDOWS:-"30 60"}
MAX_SHARDS=${MAX_SHARDS:-200}
EXTRA=${EXTRA:-}
echo "repo: $REPO ; tag: $TAG ; fenetres: $WINDOWS ; max_shards: $MAX_SHARDS ; options: $EXTRA"

EXEC="python -u train_fm_zenno.py --data-root $DATA --windows $WINDOWS --max-shards $MAX_SHARDS $EXTRA --output-dir results/fm_zenno/$TAG $useropt"

jobMessage=$(
sbatch ${sbatchopt} << eof
#!/bin/bash
#SBATCH --job-name="fmzen_$TAG"
#SBATCH --mail-type=ALL
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --output=$REPO/out_fm_zenno_$TAG.txt
#SBATCH --error=$REPO/error_fm_zenno_$TAG.txt
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem-per-gpu=50000
#SBATCH --time=4-00:00:00

. /pfcalcul/tools/sbatchHelpers5.sh

cd $REPO
[ -d $DATA/kept/cosmik ] || { echo "ERREUR: donnees introuvables: $DATA/kept/cosmik"; exit 3; }

time $EXEC

eof
)

showSubmitted
