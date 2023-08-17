#!/bin/bash

# Usage: ./submit_uber_pipeline.sh PGS_SRC_DIR SPEC_SRC_DIR [JOB_NAME]

get_slurm_id() {
  echo "$1" | sed 's/Submitted batch job //'
}

export SBATCH_PARTITION=${SBATCH_PARTITION:-"CAC48M192_L"}

export UBER_JOB_ID=uber-$(echo $(date "+%Y%m%d%H%M%S")"$1$2" | md5sum | cut -f 1 -d " " | cut -c 1-8)

log_dir="${PSCRATCH}/seales_uksr/herculaneum-processing/logs"
shared_dir="${PSCRATCH}/seales_uksr/herculaneum-processing/shared"
mkdir -p "${log_dir}" "${shared_dir}"

if [[ ! -z $3 ]]; then
   job_name="$3"
else
  # TODO: This is hardcoded to PHerc data
  pgs_job="$(echo $(basename "$1") | sed 's/.*\(PHerc[0-9]*Cr[0-9]*\).*/\1/')"
  spec_job="$(echo $(basename "$2") | sed 's/.*\(PHerc[0-9]*Cr[0-9]*\).*/\1/')"
  if [[ "${pgs_job}" != "${spec_job}" ]]; then
    echo "Warning: PGS and Spectral IDs do not match:"
    echo " - PGS:      ${pgs_job}"
    echo " - Spectral: ${spec_job}"
  fi
  # Take the longest job name
  if [[ ${#pgs_job} -gt ${#spec_job} ]]; then
    job_name="${pgs_job}"
  else
    job_name="${spec_job}"
  fi
fi
echo "Starting job: ${job_name} (${UBER_JOB_ID})"
echo "NAME=${job_name}" >> "${PSCRATCH}/seales_uksr/herculaneum-processing/shared/${UBER_JOB_ID}"

# Queue 3D recon job
pgs_id=$(sbatch --export=ALL,UBER_JOB_ID --job-name=${UBER_JOB_ID}-recon --output="${log_dir}/%x.%j.out.txt" --cpus-per-task=32 --mem=0 --time=12:00:00 submit_recon_pipeline.sh "$1")
pgs_id=$(get_slurm_id "${pgs_id}")
echo "Submitted ${UBER_JOB_ID}-recon job: ${pgs_id}"

# Queue spectral enhancement job
spec_id=$(sbatch --export=ALL,UBER_JOB_ID --job-name=${UBER_JOB_ID}-spec --output="${log_dir}/%x.%j.out.txt" --cpus-per-task=32 --time=00:10:00 submit_spectral_pipeline.sh "$2")
spec_id=$(get_slurm_id "${spec_id}")
echo "Submitted ${UBER_JOB_ID}-spec job: ${spec_id}"

# Queue registration job
reg_id=$(sbatch --export=ALL,UBER_JOB_ID --job-name=${UBER_JOB_ID}-reg --output="${log_dir}/%x.%j.out.txt" --dependency=afterok:${pgs_id}:${spec_id} --cpus-per-task=32 --time=00:20:00 submit_registration_pipeline.sh)
reg_id=$(get_slurm_id "${reg_id}")
echo "Submitted ${UBER_JOB_ID}-reg job: ${reg_id}"

# TODO: Queue voyager prep job
# prep_id=$(sbatch --dependency=afterok:${reg_id} ...)
