#!/bin/bash

#SBATCH -A col_seales_uksr
#SBATCH --mail-type=END
#SBATCH --job-name=pipeline-recon
#SBATCH --output=logs/pipeline-recon_%A_out.txt
#SBATCH --time=1-00:00:00

# Make rclone available on the container and tell system where to look
#SBATCH --export=SINGULARITY_BIND='/share/singularity/bin',SINGULARITYENV_PREPEND_PATH='/share/singularity/bin'

# Exit if any command fails
set -e

# Set up log dir
if [[ ! -z "${SBATCH_OUTPUT}" ]]; then
  log_dir=$(dirname "${SBATCH_OUTPUT}")
  [[ "${dir_name}" != "." ]] && mkdir -p "${dir_name}"
fi

if [[ $# -lt 1 ]]; then
    echo "Usage: submit_recon_pipeline.sh <dataset_path_to_input_folder> <pgs-recon args>"
    echo "  Path should be a path accessible from dtn."
    echo "  Example: submit_recon_pipeline.sh /mnt/gemini1-4/seales_uksr/herculaneum/Dailies/Preinterval/20211207_103351_7Dec2021_PHercPHerc1186Cr01_90d8c473"
    echo "Usage example with sbatch:"
    echo "  sbatch -p CAC48M192_L --cpus-per-task=32 submit_recon_pipeline.sh /mnt/gemini1-4/seales_uksr/herculaneum/Dailies/Preinterval/20211207_103351_7Dec2021_PHercPHerc1186Cr01_90d8c473"
    exit 2
fi

# Check if "dtn" configured as ssh host
if ! ssh dtn exit ; then
  echo "ssh Host 'dtn' not found or connection unsuccessful. Please add Host 'dtn' to your ssh config"
  exit 2
fi

# Make sure overlay files exist
for overlay in "pgs-recon.overlay" "registration-toolkit.overlay"
do
  if ! test -f "${overlay}" ; then
    echo "Creating ${overlay}"
    dd if=/dev/zero of="${overlay}" bs=1M count=500 && mkfs.ext3 -F "${overlay}"
  fi
done

# Setup
module load ccs/singularity

# Important paths
containers_dir="${PROJECT}/seales_uksr/containers"
pgs_recon_container="${containers_dir}/pgs-recon.sif"
registration_toolkit_container="${containers_dir}/registration-toolkit.sif"
root_processing_dir="${PSCRATCH}/seales_uksr/herculaneum-processing"
recon_config_file="${PGS_CONFIG:-"${PROJECT}/seales_uksr/mellon-configs/pgs-recon-import-global.txt"}"
processed_dir="${PSCRATCH}/seales_uksr/herculaneum/Processed/PGS/"

# Generated options
dataset_path="$1"
if [[ ! -z "$UBER_JOB_ID" ]]; then
  uber_shared="${PSCRATCH}/seales_uksr/herculaneum-processing/shared/${UBER_JOB_ID}"
  job_name="$(sed -n -E 's/NAME=(.*)/\1/p' "${uber_shared}")"
else
  job_name="$(basename "${dataset_path}")"
fi
processed_job_name="${job_name}_recon_$(date +'%Y%m%d_%H%M%S')"
processed_job_dir="${root_processing_dir}/${processed_job_name}"

# Convert raw images to JPG
echo "Converting raw images to jpg"
time singularity run --overlay pgs-recon.overlay "${pgs_recon_container}" \
  pgs-convert -i "${dataset_path}" \
  --filter-cap 0 \
  -o "${processed_job_dir}/jpg" \
  -- -gamma=0.4545 -stretch=0.25,0.75 -shadows=60 -brightness-contrast=0.1,0.35 -sharpen
echo

# Run reconstruction
echo "Starting reconstruction"
time singularity run --overlay pgs-recon.overlay "${pgs_recon_container}" \
  pgs-recon -c "${recon_config_file}" \
  -i "${processed_job_dir}/jpg" \
  -o "${processed_job_dir}" \
  -n "${job_name}" \
  "${@:2}"
echo

# Remove ground plane
echo "Removing ground plane"
time singularity run --overlay pgs-recon.overlay "${pgs_recon_container}" \
  pgs-remove-ground-plane \
  -i "${processed_job_dir}/mvs/${job_name}.obj" \
  -o "${processed_job_dir}/mvs/${job_name}_0_gp.obj" \
  --scale 15
echo

# Reorder texture
echo "Reordering mesh"
time singularity run --overlay registration-toolkit.overlay "${registration_toolkit_container}" \
  rt_reorder_texture \
  -i "${processed_job_dir}/mvs/${job_name}_0_gp.obj" \
  -o "${processed_job_dir}/mvs/${job_name}_1_re.obj"
echo

# Center mesh
echo "Centering and scaling reordered mesh"
time singularity run --overlay pgs-recon.overlay "${pgs_recon_container}" \
  pgs-center \
  -i "${processed_job_dir}/mvs/${job_name}_1_re.obj" \
  --use-marker-dirs \
  --save-transform "${processed_job_dir}/mvs/${job_name}_center.tfm.npy" \
  -o "${processed_job_dir}/${job_name}_final.obj"
echo

# Apply centering to original mesh (sans ground plane)
echo "Centering and scaling original mesh"
time singularity run --overlay pgs-recon.overlay "${pgs_recon_container}" \
  pgs-center \
  -i "${processed_job_dir}/mvs/${job_name}_0_gp.obj" \
  --load-transform "${processed_job_dir}/mvs/${job_name}_center.tfm.npy" \
  -o "${processed_job_dir}/${job_name}.obj"
echo

# Pre-remove ply's that we don't need to backup
time rm "${processed_job_dir}/"mvs/scene*.ply

# Package the intermediate files (remove them as we go)
time tar -cvzf \
  "${processed_job_dir}/intermediate.tar.gz" \
  -C "${processed_job_dir}" \
  "jpg" \
  "mvg" \
  "mvs" \
  "metadata.json" \
  $(find "${processed_job_dir}" -maxdepth 1 -type f -name '*.txt' -printf "%f\n") \
  --remove-files
echo

# Copy back to Gemini in Processed/ folder
echo "Copying results to gemini"
time rsync -a --remove-source-files "${processed_job_dir}" "${processed_dir}/"
echo

# Remove empty processing directory and copied raw files
echo "Removing working directory"
rm -rf "${processed_job_dir}"
echo

# Write dataset name to uber config
if [[ ! -z "${UBER_JOB_ID}" ]]; then
  echo "PGS=${processed_job_name}" >> "${PSCRATCH}/seales_uksr/herculaneum-processing/shared/${UBER_JOB_ID}"
fi

echo "Done."
