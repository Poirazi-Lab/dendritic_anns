#!/bin/bash

# ============================================================
# Run ONE complete dANN-CDL parameter condition in parallel. 

# Usage
#   Locally, from codes_/:
#     bash run_dannCDL_condition_parallel.sh 0.20 0.05
#   Show the commands without training anything:
#     DRY_RUN=1 bash run_dannCDL_condition_parallel.sh 0.20 0.05
#
#   Optional environment variables:
#     THREADS_PER_RUN  CPU threads given to each run (default 2)
#     NJOBS            runs at the same time (default: cores / THREADS_PER_RUN)
#     MODEL_TYPE       main.py model id (default 14, dANN-C-DL)
#     DEVICE           CUDA_VISIBLE_DEVICES for main.py (default -1, CPU only)
#     MODULES          modules to load first, e.g. "Stages/2025 GCC Python"
#     VENV             Python virtual environment to activate
#
#  Existing runs are automatically skipped
# ============================================================

set -uo pipefail #If set, the return value of a pipeline is the value of the last (rightmost) command to exit with a non-zero status, or zero if all commands in the pipeline exit successfully. This option is disabled by default

FRACTION=${1:-}
LAMBDA=${2:-}

if [ -z "$FRACTION" ] || [ -z "$LAMBDA" ]; then
    echo "Usage:"
    echo "bash run_dannCDL_condition_parallel.sh FRACTION LAMBDA"
    exit 1
fi

# Under sbatch the script runs from a spool copy, so use the submit directory.
cd "${SLURM_SUBMIT_DIR:-$(dirname "$(readlink -f "$0")")}" || exit 1

# ------------------------------------------------------------
# ENVIRONMENT
# ------------------------------------------------------------

if [ -n "${MODULES:-}" ]; then
    module --force purge
    module load ${MODULES}
fi

if [ -n "${VENV:-}" ]; then
    source "${VENV}/bin/activate"
fi

# ------------------------------------------------------------
# FULL FIGURE-2 GRID
# ------------------------------------------------------------

DENDS=(2 4 8 16 32 64)
SOMATA=(32 64 128 256 512)
TRIALS=(1 2 3 4 5)

DATA_DIR="../DATA_C"
MODEL_TYPE=${MODEL_TYPE:-14}
DEVICE=${DEVICE:--1}

THREADS_PER_RUN=${THREADS_PER_RUN:-2}
NCPU=$(nproc)
NJOBS=${NJOBS:-$((NCPU / THREADS_PER_RUN))}
if [ "$NJOBS" -lt 1 ]; then
    NJOBS=1
fi

# ------------------------------------------------------------
# SAME FOLDER NAME AS main.py
# ------------------------------------------------------------

FRAC_TAG=$(python -c "print(int(round(float('${FRACTION}') * 100)))")
LAM_TAG=$(python -c "print(str(float('${LAMBDA}')).replace('.', 'p'))")



MODEL_NAME="dend_ann_local_rfs_C_frac${FRAC_TAG}_lam${LAM_TAG}_sign_constrained"
MODEL_DIR="${DATA_DIR}/results_fmnist_1_layer/${MODEL_NAME}"
LOG_DIR="${DATA_DIR}/logs_dannCDL_frac${FRAC_TAG}_lam${LAM_TAG}"
FAILED_LIST="${LOG_DIR}/failed_runs.txt"

# main.py creates these folders with a check-then-mkdir, which races
# when many runs start together. Creating them here first avoids that.
mkdir -p "${MODEL_DIR}" "${LOG_DIR}"
rm -f "${FAILED_LIST}"

echo ""
echo "============================================================"
echo "dANN-C-DL FULL GRID, PARALLEL"
echo "============================================================"
echo "Coupled fraction = ${FRACTION}"
echo "Coupling lambda  = ${LAMBDA}"
echo "main.py model    = ${MODEL_TYPE}"
echo "Cores on node    = ${NCPU}"
echo "Runs at a time   = ${NJOBS} x ${THREADS_PER_RUN} threads"
echo "Output folder    = ${MODEL_DIR}"
echo "Logs             = ${LOG_DIR}"
echo "============================================================"
echo ""

# ------------------------------------------------------------
# DATASET MUST BE CACHED BEFORE THE PARALLEL RUNS START
# ------------------------------------------------------------
# Compute nodes usually have no internet, and 75 simultaneous
# downloads would collide, so load it once here.

if [ -z "${DRY_RUN:-}" ]; then
    if ! python -c "import keras; keras.datasets.fashion_mnist.load_data()" >/dev/null 2>&1; then
        echo "Fashion-MNIST is not in the Keras cache and cannot be downloaded here."
        echo "Run this once on a machine with internet, e.g. a login node:"
        echo "  python -c \"import keras; keras.datasets.fashion_mnist.load_data()\""
        exit 1
    fi
fi

# ------------------------------------------------------------
# ONE RUN
# ------------------------------------------------------------

run_one() {
    local D=$1 S=$2 TRIAL=$3
    local TAG="trial_${TRIAL}_dends_${D}_soma_${S}"
    local RESULT_FILE="${MODEL_DIR}/results_sigma_0.0_${TAG}.pkl"
    local LOG="${LOG_DIR}/${TAG}.log"

    if [ -f "${RESULT_FILE}" ]; then
        echo "SKIP:  ${TAG}"
        return 0
    fi

    local CMD=(python main.py
        "${DEVICE}" 0 0 "${TRIAL}" "${MODEL_TYPE}" 0 fmnist
        "${D}" "${S}" 1 16 0 0 0.001
        "${DATA_DIR}" "${FRACTION}" "${LAMBDA}")

    if [ -n "${DRY_RUN:-}" ]; then
        echo "DRY:   ${CMD[*]}"
        return 0
    fi

    echo "START: ${TAG}"
    local T0=$SECONDS
    if OMP_NUM_THREADS=${THREADS_PER_RUN} \
        TF_NUM_INTRAOP_THREADS=${THREADS_PER_RUN} \
        TF_NUM_INTEROP_THREADS=1 \
        TF_CPP_MIN_LOG_LEVEL=2 \
        "${CMD[@]}" >"${LOG}" 2>&1; then
        echo "DONE:  ${TAG} ($((SECONDS - T0)) s)"
    else
        echo "FAIL:  ${TAG}, see ${LOG}"
        echo "${TAG}" >>"${FAILED_LIST}"
    fi
}

export -f run_one
export FRACTION LAMBDA DATA_DIR MODEL_TYPE DEVICE THREADS_PER_RUN
export MODEL_DIR LOG_DIR FAILED_LIST DRY_RUN

# ------------------------------------------------------------
# RUN GRID
# ------------------------------------------------------------
# Largest networks first, so the long runs do not end up alone
# at the end of the job.

for D in "${DENDS[@]}"; do
    for S in "${SOMATA[@]}"; do
        for TRIAL in "${TRIALS[@]}"; do
            echo "$((D * S)) ${D} ${S} ${TRIAL}"
        done
    done
done |
    sort -k1,1nr |
    cut -d' ' -f2- |
    xargs -P "${NJOBS}" -n 3 bash -c 'run_one "$@"' _

N_FAILED=0
if [ -f "${FAILED_LIST}" ]; then
    N_FAILED=$(wc -l <"${FAILED_LIST}")
fi

echo ""
echo "============================================================"
echo "CONDITION COMPLETE"
echo "fraction = ${FRACTION}"
echo "lambda   = ${LAMBDA}"
echo "failed   = ${N_FAILED}"
if [ "${N_FAILED}" -gt 0 ]; then
    echo "Failed runs listed in ${FAILED_LIST}"
    echo "Resubmit the same command to retry them."
fi
echo "============================================================"

[ "${N_FAILED}" -eq 0 ]
