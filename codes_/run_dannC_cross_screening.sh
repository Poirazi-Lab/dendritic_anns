#!/bin/bash

# Usage:
#
# bash run_dannC_cross_screening.sh PARALLELFLAG

parallelflag=$1 # set to 1 for parallel execution, 0 for sequential execution; parallel execution is faster but may only work on supercomputer

FRACTIONS=(0.1 0.2 0.3 0.4 0.5)     # set coupling fractions c
LAMBDAS=(0.05 0.1 0.15 0.2 0.25)    # set coupling strengths lambda


if [ $parallelflag -eq 1 ]; then
    echo "Running in parallel mode! with ${#FRACTIONS[@]} fractions and ${#LAMBDAS[@]} lambdas"

    for FRACTION in "${FRACTIONS[@]}"; do
        for LAMBDA in "${LAMBDAS[@]}"; do
            bash run_dannC_condition.sh "${FRACTION}" "${LAMBDA}" > "cross_screening_logs/log_f${FRACTION}_l${LAMBDA}.txt" 2>&1 &
        done
    done

    wait

else
    echo "Running in sequential mode! with ${#FRACTIONS[@]} fractions and ${#LAMBDAS[@]} lambdas"
            
    for FRACTION in "${FRACTIONS[@]}"; do
        for LAMBDA in "${LAMBDAS[@]}"; do
            bash run_dannC_condition.sh "${FRACTION}" "${LAMBDA}"
        done
    done