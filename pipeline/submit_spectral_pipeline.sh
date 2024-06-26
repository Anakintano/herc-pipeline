#!/bin/bash

#SBATCH -A col_seales_uksr
#SBATCH --mail-type=END
#SBATCH --job-name=pipeline-spectral
#SBATCH --output=logs/pipeline-spectral_%A_%a_out.txt
#SBATCH --time=1:00:00

# Make rclone available on the container and tell system where to look
#SBATCH --export=SINGULARITY_BIND='/share/singularity/bin',SINGULARITYENV_PREPEND_PATH='/share/singularity/bin'

# Exit if any command fails
set -e

# Set up log dir
if [[ ! -z "${SBATCH_OUTPUT}" ]]; then
  log_dir=$(dirname "${SBATCH_OUTPUT}")
  [[ "${log_dir}" != "." ]] && mkdir -p "${log_dir}"
fi

# Important paths
containers_dir="${PROJECT}/seales_uksr/containers"
spectral_container="${containers_dir}/spectral-analysis.sif"
root_processing_dir="${PSCRATCH}/seales_uksr/herculaneum-processing"
processed_dir="${PSCRATCH}/seales_uksr/herculaneum/Processed/Spectral/"

container=${SPEC_AN_CONTAINER:-"${spectral_container}"}
overlay=${SPEC_AN_OVERLAY:-"spectral-analysis.overlay"}

# Make sure overlay files exist
if ! test -f "${overlay}" ; then
  echo "Creating ${overlay}"
  dd if=/dev/zero of="${overlay}" bs=1M count=500 && mkfs.ext3 -F "${overlay}"
fi

module load ccs/singularity

# Generated options
in_path="$1"
daily_prefix=$(basename $(dirname "${in_path}") | sed 's/MVDaily_//')

if [[ ! -z "$UBER_JOB_ID" ]]; then
  uber_shared="${PSCRATCH}/seales_uksr/herculaneum-processing/shared/${UBER_JOB_ID}"
  job_name="${daily_prefix}_$(sed -n -E 's/NAME=(.*)/\1/p' "${uber_shared}")"
else
  job_name="${daily_prefix}_$(basename "${in_path}")"
fi

processed_job_name="${job_name}_spectral_$(date +'%Y%m%d_%H%M%S')"
processed_job_dir="${root_processing_dir}/${processed_job_name}"

# Copy data to LCC
echo "Copying dataset to lcc"
time rsync -a "${in_path%/}/" "${root_processing_dir}/${job_name}/"
echo

# Normalization
echo "Generating normalized images (N)"
time singularity run --overlay ${overlay} "${container}" \
  spec-enhance \
    -i "${root_processing_dir}/${job_name}/Flattened/" \
    -o "${processed_job_dir}/Processed/" \
    --progress --suffix N \
    -- -normalize
echo

# Contrast enhancement
echo "Generating enhanced images (E1)"
time singularity run --overlay ${overlay} "${container}" \
  spec-enhance \
    -i "${root_processing_dir}/${job_name}/Flattened/*MB940IR_015_F.tif" \
       "${root_processing_dir}/${job_name}/Flattened/*M1050IR_016_F.tif" \
    -o "${processed_job_dir}/Processed/" \
    --progress --suffix E1 \
    -- -gamma=.45 -clahe -gamma=.4545 -pstretch=0,95 -gamma=1.25 -sharpen
echo

echo "Generating enhanced images (E2)"
time singularity run --overlay ${overlay} "${container}" \
  spec-enhance \
    -i "${root_processing_dir}/${job_name}/Flattened/*MB940IR_015_F.tif" \
       "${root_processing_dir}/${job_name}/Flattened/*M1050IR_016_F.tif" \
    -o "${processed_job_dir}/Processed/" \
    --progress --suffix E2 \
    -- -gamma=.45 -clahe -gamma=.4545 -pstretch=0,95 -gamma=1.25 -stretch=0,0.866 -gamma=1.25 -curves -sharpen=1.25,1.25
echo

echo "Generating enhanced images (E3)"
time singularity run --overlay ${overlay} "${container}" \
  spec-enhance \
    -i "${root_processing_dir}/${job_name}/Flattened/*MB940IR_015_F.tif" \
       "${root_processing_dir}/${job_name}/Flattened/*M1050IR_016_F.tif" \
    -o "${processed_job_dir}/Processed/" \
    --progress --suffix E3 \
    -- -gamma=.45 -clahe -gamma=.4545 -pstretch=0,95 -gamma=1.25 -stretch=.25,1 -sharpen
echo

echo "Generating enhanced images (E4)"
time singularity run --overlay ${overlay} "${container}" \
  spec-enhance \
    -i "${root_processing_dir}/${job_name}/Flattened/*MB940IR_015_F.tif" \
       "${root_processing_dir}/${job_name}/Flattened/*M1050IR_016_F.tif" \
    -o "${processed_job_dir}/Processed/" \
    --progress --suffix E4 \
    -- -gamma=.45 -exposure=2 -stretch=.2,.6 -gamma=0.7 -pstretch=0,99.75 -stretch=0.18,1 -sharpen
echo

# Copy RGB image to output
echo "Copying RGB image"
time cp "${root_processing_dir}/${job_name}/Processed/"*_PSC.tif \
        "${processed_job_dir}/Processed/"
echo

# Copy back to Processed/Spectral folder
echo "Copying results to processed directory"
time rsync -a --remove-source-files "${processed_job_dir%/}" "${processed_dir}/"
echo

# Remove empty processing directory and copied raw files
echo "Removing working directory"
time rm -rf "${processed_job_dir}" "${root_processing_dir}/${job_name}"
echo

# Write dataset name to uber config
if [[ ! -z "${UBER_JOB_ID}" ]]; then
  echo "SPEC=${processed_job_name}" >> "${PSCRATCH}/seales_uksr/herculaneum-processing/shared/${UBER_JOB_ID}"
fi

echo "Done."
