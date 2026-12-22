#!/bin/sh -e
# Evalue un modele zenno_v1 (train_fm_zenno.py) en zero-shot sur tout le split test d'AddBiomechanics
# et sur les 7 squats reels de DATA/GRF2Kine_real_refs_all/.
#
#   sh slurm/submit_eval_fm_zenno_real.sh --gpu 1
#   TAG=baseline WINDOWS="30 60" sh slurm/submit_eval_fm_zenno_real.sh --gpu 1
#
# Resultats : <repo>/results/fm_zenno/<TAG>/real_eval/

echo "example: $0 --gpu 1"

REPO=$(cd "$(dirname "$0")/.." && pwd)

EXEC="python analysis/eval_fm_zenno_real.py"
GPU_REQUIRED=true

. /pfcalcul/tools/sbatchHelpers5.sh

ADDB=${ADDB:-/datasets/AddBiomechanics_npz}
TAG=${TAG:-baseline}
WINDOWS=${WINDOWS:-"30 60"}
EXTRA=${EXTRA:-}
echo "repo: $REPO ; tag: $TAG ; fenetres: $WINDOWS ; addb: $ADDB ; options: $EXTRA"

EXEC="python -u analysis/eval_fm_zenno_real.py --run results/fm_zenno/$TAG --addb-root $ADDB --windows $WINDOWS $EXTRA $useropt"

jobMessage=$(
sbatch ${sbatchopt} << eof
#!/bin/bash
#SBATCH --job-name="evzen_$TAG"
#SBATCH --mail-type=ALL
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --output=$REPO/out_eval_fm_zenno_${TAG}_real.txt
#SBATCH --error=$REPO/error_eval_fm_zenno_${TAG}_real.txt
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem-per-gpu=50000
#SBATCH --time=02:00:00

. /pfcalcul/tools/sbatchHelpers5.sh

/pfcalcul/work/kchalabi/envs/lstm/datasynch_perso $ADDB

cd $REPO
[ -f $ADDB/variant_splits.csv ] || { echo "ERREUR: donnees introuvables: $ADDB/variant_splits.csv"; exit 3; }

time $EXEC

eof
)

showSubmitted
