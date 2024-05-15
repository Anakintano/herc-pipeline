#!/bin/bash

export SBATCH_PARTITION=${SBATCH_PARTITION:-"CAC48M192_L"}

mkdir -p logs/

while read path; do
  sbatch --cpus-per-task=32 --time=1:00:00 submit_spectral_pipeline.sh ${PSCRATCH}/seales_uksr/herculaneum/${path}
done < $1
