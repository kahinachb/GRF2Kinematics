#!/bin/sh -e
# Soumet le FM causal AddBiomechanics (train_fm_addb.py, #17) sur pfcalcul : un job GPU.
#
#   sh slurm/submit_fm_addb.sh --gpu 1                                              # baseline, W = 1 50 100
#   TAG=no_arms EXTRA="--no-arms" sh slurm/submit_fm_addb.sh --gpu 1                # autre experience
#   TAG=w100 WINDOWS="100" sh slurm/submit_fm_addb.sh --gpu 1                       # une seule fenetre
#
# Donnees attendues : /pfcalcul/datasets/AddBiomechanics_npz (convert_addbiomechanics.py), vues comme
# /datasets/AddBiomechanics_npz dans le job.
# A lancer depuis n'importe quel dossier. Resultats : <repo>/results/fm_addb/<TAG>/ ; logs : <repo>/out_fm_addb_<TAG>.txt

echo "example: $0 --gpu 1"

# Chemin absolu du repo, calcule AVANT sbatchHelpers5.sh (le helper fait un cd vers un dossier temporaire).
REPO=$(cd "$(dirname "$0")/.." && pwd)

EXEC="python train_fm_addb.py"
GPU_REQUIRED=true

. /pfcalcul/tools/sbatchHelpers5.sh

DATA=/datasets/AddBiomechanics_npz
TAG=${TAG:-baseline}
WINDOWS=${WINDOWS:-"1 50 100"}
EXTRA=${EXTRA:-}
echo "repo: $REPO ; tag: $TAG ; fenetres: $WINDOWS ; options: $EXTRA"

EXEC="python -u train_fm_addb.py --data-root $DATA --windows $WINDOWS $EXTRA --output-dir results/fm_addb/$TAG $useropt"

jobMessage=$(
sbatch ${sbatchopt} << eof
#!/bin/bash
#SBATCH --job-name="fmaddb_$TAG"
#SBATCH --mail-type=ALL
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --output=$REPO/out_fm_addb_$TAG.txt
#SBATCH --error=$REPO/error_fm_addb_$TAG.txt
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem-per-gpu=50000
#SBATCH --time=4-00:00:00

. /pfcalcul/tools/sbatchHelpers5.sh

/pfcalcul/work/kchalabi/envs/lstm/datasynch_perso $DATA

cd $REPO
[ -f $DATA/variant_splits.csv ] || { echo "ERREUR: donnees introuvables: $DATA/variant_splits.csv"; exit 3; }

time $EXEC

eof
)

showSubmitted
