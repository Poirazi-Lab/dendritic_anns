#!/bin/bash

# Use this script to run dannC with various noise levels (SIGMA). 
# If you do not want to vary the coupling fraction (FRACTION) and coupling strength (LAMBDA), 
# you can set them to fixed values in the script. 
# The script will run dannC for each combination of FRACTION, LAMBDA, and SIGMA.

# Usage:
# bash run_dannC_noise_screening.sh PARALLELFLAG

parallelflag="${1:-0}"   # 1 for parallel execution, 0 for sequential execution; parallel execution is faster but may only work on supercomputer, default to sequential if no argument given

FRACTIONS=(0.1 0.2 0.3 0.4 0.5)     # set coupling fractions c
LAMBDAS=(0.05 0.1 0.15 0.2 0.25)    # set coupling strengths lambda
SIGMAS=(0.0 0.2 0.4 0.6 0.8 1)      # set noise levels sigma


if [ $parallelflag -eq 1 ]; then
    echo "Running in parallel mode! with ${#FRACTIONS[@]} fractions and ${#LAMBDAS[@]} lambdas and ${#SIGMAS[@]} sigmas"
    mkdir -p noise_screening_logs
    for FRACTION in "${FRACTIONS[@]}"; do
        for LAMBDA in "${LAMBDAS[@]}"; do
            for SIGMA in "${SIGMAS[@]}"; do
                bash run_dannC_noise_condition.sh "${FRACTION}" "${LAMBDA}" "${SIGMA}" > "noise_screening_logs/log_f${FRACTION}_l${LAMBDA}_s${SIGMA}.txt" 2>&1 &
            done
        done
    done

    wait
    echo "All parallel runs finished."

else
    echo "Running in sequential mode! with ${#FRACTIONS[@]} fractions and ${#LAMBDAS[@]} lambdas and ${#SIGMAS[@]} sigmas"
            
    for FRACTION in "${FRACTIONS[@]}"; do
        for LAMBDA in "${LAMBDAS[@]}"; do
            for SIGMA in "${SIGMAS[@]}"; do
                bash run_dannC_noise_condition.sh "${FRACTION}" "${LAMBDA}" "${SIGMA}"
            done
        done
    done
fi