#!/bin/bash

export SBATCH_PARTITION=${SBATCH_PARTITION:-"CAC48M192_L"}

mkdir -p logs/

while read path; do
  sbatch --output=logs/pgs-recon_%A_out.txt --cpus-per-task=32 --mem=0 --time=1-00:00:00 submit_recon_pipeline.sh ${PSCRATCH}/herculaneum/${path}
done < $1
