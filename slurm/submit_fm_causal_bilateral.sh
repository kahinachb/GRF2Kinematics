#!/bin/sh -e
# Soumet le FM causal bilateral sur pfcalcul: un job GPU par experience.
#
#   sh slurm/submit_fm_causal_bilateral.sh --gpu 1                     # christine, jovana et both
#   EXPS="both" sh slurm/submit_fm_causal_bilateral.sh --gpu 1         # une seule experience
#
# Donnees attendues (rsync vers /pfcalcul/datasets/GRF2Kine):
#   /datasets/GRF2Kine/GRF2Kinematics_bilateral
#   /datasets/GRF2Kine/GRF2Kine_real_refs
# A lancer depuis n'importe quel dossier (ex: depuis GRF2Kinematics).
# Resultats: <repo>/results/fm_causal_bilateral/<exp>/ ; logs: <repo>/out_fm_bilateral_<exp>.txt

echo "example: $0 --gpu 1"

# Chemin absolu du repo, calcule AVANT sbatchHelpers5.sh: le helper fait un cd vers un
# dossier temporaire (/pfcalcul/work/.../results/slurm-*/) qui ne contient que des liens
# vers le dossier du script (slurm/), pas vers le repo.
REPO=$(cd "$(dirname "$0")/.." && pwd)

EXEC="python train_fm_causal_bilateral.py"
GPU_REQUIRED=true

. /pfcalcul/tools/sbatchHelpers5.sh

DATA=/datasets/GRF2Kine
echo "repo: $REPO"
EXPS=${EXPS:-"christine jovana both"}

for exp in $EXPS; do
    case "$exp" in
        christine) subjects="Christine" ;;
        jovana)    subjects="Jovana" ;;
        both)      subjects="Christine Jovana" ;;
        *) echo "experience inconnue: $exp (christine | jovana | both)"; exit 1 ;;
    esac

    EXEC="python -u train_fm_causal_bilateral.py --data-root $DATA/GRF2Kinematics_bilateral --real-root $DATA/GRF2Kine_real_refs --subjects $subjects --output-dir results/fm_causal_bilateral/$exp $useropt"

    jobMessage=$(
sbatch ${sbatchopt} << eof
#!/bin/bash
#SBATCH --job-name="fmbi_$exp"
#SBATCH --mail-type=ALL
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --output=$REPO/out_fm_bilateral_$exp.txt
#SBATCH --error=$REPO/error_fm_bilateral_$exp.txt
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem-per-gpu=50000
#SBATCH --time=4-00:00:00

. /pfcalcul/tools/sbatchHelpers5.sh

/pfcalcul/work/kchalabi/envs/lstm/datasynch_perso /datasets/GRF2Kine

cd $REPO
for d in $DATA/GRF2Kinematics_bilateral $DATA/GRF2Kine_real_refs; do
    [ -d \$d ] || { echo "ERREUR: dossier de donnees introuvable: \$d"; exit 3; }
done

time $EXEC

eof
)

    showSubmitted
done
