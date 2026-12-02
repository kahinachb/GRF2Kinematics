#!/bin/bash
# FM causal sur GRF2Kinematics_bilateral: Christine seule, Jovana seule, puis les deux.
#
# Usage (depuis la racine du repo, sur une machine avec GPU):
#   bash slurm/run_fm_causal_bilateral.sh                 # les 3 experiences a la suite
#   bash slurm/run_fm_causal_bilateral.sh christine       # une seule: christine | jovana | both
#   DATA_DIR=/datasets/GRF2Kine bash slurm/run_fm_causal_bilateral.sh both
#
# Arguments supplementaires passes au script python apres "--", ex:
#   bash slurm/run_fm_causal_bilateral.sh both -- --windows 100 --epochs 150
set -euo pipefail

DATA_DIR=${DATA_DIR:-/pfcalcul/datasets/GRF2Kine}
OUT_DIR=${OUT_DIR:-results/fm_causal_bilateral}
WHICH=${1:-all}; shift || true
[[ "${1:-}" == "--" ]] && shift
EXTRA=("$@")

run() {  # $1 = nom, puis sujets
    local name=$1; shift
    mkdir -p "$OUT_DIR/$name"
    python train_fm_causal_bilateral.py \
        --data-root "$DATA_DIR/GRF2Kinematics_bilateral" \
        --real-root "$DATA_DIR/GRF2Kine_real_refs" \
        --subjects "$@" \
        --output-dir "$OUT_DIR/$name" \
        "${EXTRA[@]}" 2>&1 | tee "$OUT_DIR/$name/train.log"
}

case "$WHICH" in
    christine) run christine Christine ;;
    jovana)    run jovana Jovana ;;
    both)      run both Christine Jovana ;;
    all)       run christine Christine; run jovana Jovana; run both Christine Jovana ;;
    *) echo "Choix inconnu: $WHICH (christine | jovana | both | all)"; exit 1 ;;
esac
