#!/bin/sh -e
# Soumet l'evaluation deterministe z=0 d'un run FM AddBiomechanics (analysis/eval_fm_addb_z0.py, #17) sur pfcalcul.
#
#   sh slurm/submit_eval_fm_addb_z0.sh --gpu 1                                      # baseline, W = 1 50 100
#   TAG=baseline WINDOWS="100" sh slurm/submit_eval_fm_addb_z0.sh --gpu 1           # une seule fenetre
#
# Donnees attendues : /pfcalcul/datasets/AddBiomechanics_npz, vues comme /datasets/AddBiomechanics_npz dans le job.
# Resultats : <repo>/results/fm_addb/<TAG>_z0/ ; logs : <repo>/out_eval_fm_addb_<TAG>_z0.txt

echo "example: $0 --gpu 1"

REPO=$(cd "$(dirname "$0")/.." && pwd)

EXEC="python analysis/eval_fm_addb_z0.py"
GPU_REQUIRED=true

. /pfcalcul/tools/sbatchHelpers5.sh

DATA=/datasets/AddBiomechanics_npz
TAG=${TAG:-baseline}
WINDOWS=${WINDOWS:-"1 50 100"}
EXTRA=${EXTRA:-}
echo "repo: $REPO ; tag: $TAG ; fenetres: $WINDOWS ; options: $EXTRA"

EXEC="python -u analysis/eval_fm_addb_z0.py --run results/fm_addb/$TAG --data-root $DATA --windows $WINDOWS $EXTRA $useropt"

jobMessage=$(
sbatch ${sbatchopt} << eof
#!/bin/bash
#SBATCH --job-name="z0_$TAG"
#SBATCH --mail-type=ALL
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --output=$REPO/out_eval_fm_addb_${TAG}_z0.txt
#SBATCH --error=$REPO/error_eval_fm_addb_${TAG}_z0.txt
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem-per-gpu=50000
#SBATCH --time=02:00:00

. /pfcalcul/tools/sbatchHelpers5.sh

/pfcalcul/work/kchalabi/envs/lstm/datasynch_perso $DATA

cd $REPO
[ -f $DATA/variant_splits.csv ] || { echo "ERREUR: donnees introuvables: $DATA/variant_splits.csv"; exit 3; }

time $EXEC

eof
)

showSubmitted
