#!/bin/bash
# Usage:
# bash run_dannC_condition.sh FRACTION LAMBDA PARALLELFLAG

set -e

FRACTION=$1
LAMBDA=$2
parallelflag="${3:-1}"   # 1 for parallel trials, 0 for sequential

if [ -z "$FRACTION" ] || [ -z "$LAMBDA" ]; then
    echo "Usage: bash run_dannC_condition.sh FRACTION LAMBDA PARALLELFLAG"
    exit 1
fi

DENDS=(2 4 8 16 32 64)
SOMATA=(32 64 128 256 512)
TRIALS=(1 2 3 4 5)
DATA_DIR="../DATA_C"

FRAC_TAG=$(python -c "print(int(round(float('${FRACTION}') * 100)))")
LAM_TAG=$(python -c "print(str(float('${LAMBDA}')).replace('.', 'p'))")
MODEL_DIR="${DATA_DIR}/results_fmnist_1_layer/dend_ann_local_rfs_C_frac${FRAC_TAG}_lam${LAM_TAG}"

run_trial() {
    python main.py 0 0 0 "$3" 13 0 fmnist "$1" "$2" 1 16 0 0 0.001 \
        "${DATA_DIR}" "${FRACTION}" "${LAMBDA}"
}

for D in "${DENDS[@]}"; do
    for S in "${SOMATA[@]}"; do
        for TRIAL in "${TRIALS[@]}"; do

            RESULT_FILE="${MODEL_DIR}/results_sigma_0.0_trial_${TRIAL}_dends_${D}_soma_${S}.pkl"

            if [ -f "${RESULT_FILE}" ]; then
                echo "SKIP: trial=${TRIAL} D=${D} S=${S}"
                continue
            fi

            echo "TRAINING: fraction=${FRACTION} lambda=${LAMBDA} trial=${TRIAL} D=${D} S=${S}"

            if [ "$parallelflag" -eq 1 ]; then
                run_trial "$D" "$S" "$TRIAL" &
            else
                run_trial "$D" "$S" "$TRIAL"
            fi
        done

        wait   # finish these trials before the next (D, S)
    done
done

echo "CONDITION COMPLETE: fraction=${FRACTION} lambda=${LAMBDA}"