#!/bin/bash

#SBATCH -A col_seales_uksr
#SBATCH --mail-type=END
#SBATCH --job-name=pipeline-register
#SBATCH --output=logs/pipeline-register_%A_out.txt
#SBATCH --time=1:00:00

# Make rclone available on the container and tell system where to look
#SBATCH --export=SINGULARITY_BIND='/share/singularity/bin',SINGULARITYENV_PREPEND_PATH='/share/singularity/bin'

# Exit if any command fails
set -e

# Set up log dir
if [[ ! -z "${SBATCH_OUTPUT}" ]]; then
  log_dir=$(dirname "${SBATCH_OUTPUT}")
  [[ "${dir_name}" != "." ]] && mkdir -p "${dir_name}"
fi

# Check inputs
if [[ $# -lt 2 ]]; then
  if [[ ! -z "$UBER_JOB_ID" ]]; then
    uber_shared="${PSCRATCH}/seales_uksr/herculaneum-processing/shared/${UBER_JOB_ID}"
    pgs_data="${PSCRATCH}/seales_uksr/herculaneum/Processed/PGS/"$(sed -n -E 's/PGS=(.*)/\1/p' "${uber_shared}")
    spectral_data="${PSCRATCH}/seales_uksr/herculaneum/Processed/Spectral/"$(sed -n -E 's/SPEC=(.*)/\1/p' "${uber_shared}")
    job_name="$(sed -n -E 's/NAME=(.*)/\1/p' "${uber_shared}")"
  else
    echo "Usage: submit_registration_pipeline.sh <recon-dir> <spectral-dir>"
    echo "  Path should be a path accessible from dtn."
    echo "  Example: submit_registration_pipeline.sh ${PSCRATCH}/seales_uksr/herculaneum/Processed/PGS/Foo/ ${PSCRATCH}/seales_uksr/herculaneum/Processed/Spectral/Foo/"
    echo "Usage example with sbatch:"
    echo "  sbatch -p CAC48M192_L --cpus-per-task=32 submit_registration_pipeline.sh ${PSCRATCH}/seales_uksr/herculaneum/Processed/PGS/Foo/ ${PSCRATCH}/seales_uksr/herculaneum/Processed/Spectral/Foo/"
    exit 2
  fi
else
  pgs_data="$1"
  spectral_data="$2"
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

# Verify that datasets exist
[ ! -d "${pgs_data}" ] && ("Error: PGS dataset does not exist: ${pgs_data}"; return 1;)
[ ! -d "${spectral_data}" ] && ("Error: Spectral dataset does not exist: ${spectral_data}"; return 1;)

# Setup
module load ccs/singularity

# Important paths
containers_dir="${PROJECT}/seales_uksr/containers"
pgs_recon_container="${containers_dir}/pgs-recon.sif"
registration_toolkit_container="${containers_dir}/registration-toolkit.sif"
root_processing_dir="${PSCRATCH}/seales_uksr/herculaneum-processing"
processed_dir="${PSCRATCH}/seales_uksr/herculaneum/Processed/Registration/"

# Generate a good job name
if [[ -z "${job_name}" ]]; then
  # TODO: This is hardcoded to PHerc data
  pgs_job=$(echo $(basename "${pgs_data}") | sed 's/.*\(PHerc[0-9]*Cr[0-9]*\).*/\1/')
  spec_job=$(echo $(basename "${spectral_data}") | sed 's/.*\(PHerc[0-9]*Cr[0-9]*\).*/\1/')
  if [[ "${pgs_job}" != "${spec_job}" ]]; then
    echo "Warning: PGS and Spectral IDs do not match:"
    echo " - PGS:      ${pgs_job}"
    echo " - Spectral: ${spec_job}"
  fi
  job_name="${pgs_job}"
fi

# Set up processing directories
processed_job_name="${job_name}_registration_$(date +'%Y%m%d_%H%M%S')"
processed_job_dir="${root_processing_dir}/${processed_job_name}"
mkdir -p "${processed_job_dir}"

# Get the associated input files
OLDIFS=$IFS
IFS=$'\n'
mesh_file=$(find "${pgs_data}" -type f -name '*final.obj')
rgb_file=$(find "${spectral_data}" -type f -name '*_PSC.tif')
ir_files=($(find "${spectral_data}" -type f -name '*1050IR*_FE*.tif'))
IFS=$OLDIFS

# Sort the IR files
IFS=$'\n' ir_files=($(sort <<<"${ir_files[*]}"))
unset IFS

# Verify we have all expected files
[ -z "${mesh_file}" ] && ("Error: Cannot find reconstructed mesh"; return 1;)
[ -z "${rgb_file}" ] && ("Error: Cannot find RGB image"; return 1;)
[ "${#ir_files[@]}" -ne 4 ] && ("Error: Found ${#ir_files[@]} IR images, expected 4"; return 1;)

# Report the input files
echo "3D mesh: ${mesh_file}"
echo "RGB image: ${rgb_file}"
echo "IR image(s): "
for f in "${ir_files[@]}"; do
  echo " - ${f}"
done
echo

# Outputs
mesh_img=${mesh_file:0:-4}".tif"
moving_mask="${processed_job_dir}/"$(basename "${rgb_file}" .tif)_mask.png
output_mesh="${processed_job_dir}/${job_name}_RGB.obj"
output_graph="${processed_job_dir}/${job_name}_graph.json"
output_dot="${processed_job_dir}/${job_name}_graph.dot"
output_tfm="${processed_job_dir}/${job_name}_RGB.tfm"
output_reg_img="${processed_job_dir}/${job_name}_RegTest.jpg"
output_reg_diff="${processed_job_dir}/${job_name}_RegTestDiff.jpg"

# Copy PGS mesh to output directory
# TODO: Copy the unordered PGS mesh (for output, not registration) instead?
echo "Copying mesh to processing directory"
time singularity run --overlay registration-toolkit.overlay "${registration_toolkit_container}" \
  rt_retexture_mesh \
    -i "${mesh_file}" \
    -t "${mesh_img}" \
    -o "${processed_job_dir}/${job_name}_PGS.obj"
mesh_file="${processed_job_dir}/${job_name}_PGS.obj"
mesh_img="${processed_job_dir}/${job_name}_PGS.tif"
echo

# Generate masks
export REG_MASK_OPEN_ITERS=${REG_MASK_OPEN_ITERS:-4}
echo "Generating moving mask (o=${REG_MASK_OPEN_ITERS})"
time singularity run --overlay pgs-recon.overlay "${pgs_recon_container}" \
  pgs-generate-mask \
  -i "${rgb_file}" \
  --open-iterations "${REG_MASK_OPEN_ITERS}" \
  -o "${moving_mask}"
echo

# Register RGB to 3D
echo "Registering RGB->3D"
time singularity run --overlay registration-toolkit.overlay "${registration_toolkit_container}" \
  rt_register \
    -f "${mesh_file}" \
    -m "${rgb_file}" \
    --moving-mask "${moving_mask}" \
    -g "${output_graph}" \
    --output-dot "${output_dot}" \
    -t "${output_tfm}" \
    -o "${output_mesh}"
echo

# Generate registration evaluation images
echo "Generating evaluation images"
singularity run --overlay registration-toolkit.overlay "${registration_toolkit_container}" \
  rt_apply_transform \
    -f "${mesh_img}" \
    -m "${rgb_file}" \
    -t "${output_tfm}" \
    -o "${output_reg_img}"

singularity run --overlay registration-toolkit.overlay "${registration_toolkit_container}" \
  convert \
    "${mesh_img}" \
    "${output_reg_img}" \
    -compose difference \
    -composite \
    -auto-level \
    "${output_reg_diff}"
echo

# Register IR images to mesh
echo "Registering IR->3D"
for f in "${ir_files[@]}"; do
  fe_num=$(echo "$f" | sed 's/.*\(FE.\)\..*/\1/')
  ir_mesh="${processed_job_dir}/${job_name}_IR1050_${fe_num}.obj"
  echo "- ${ir_mesh}"
  time singularity run --overlay registration-toolkit.overlay "${registration_toolkit_container}" \
    rt_retexture_mesh \
      -i "${output_mesh}" \
      -t "${f}" \
      -o "${ir_mesh}"
  echo
done

# Package the intermediate files (remove them as we go)
time tar -cvzf \
  "${processed_job_dir}/intermediate.tar.gz" \
  "${moving_mask}" \
  "${output_tfm}" \
  "${output_graph}" \
  "${output_dot}" \
  "${output_graph:0:-5}_cache" \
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
  echo "REG=${processed_job_name}" >> "${PSCRATCH}/seales_uksr/herculaneum-processing/shared/${UBER_JOB_ID}"
fi

echo "Done."
