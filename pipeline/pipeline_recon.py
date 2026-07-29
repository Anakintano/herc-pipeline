#!/usr/bin/env python3
#SBATCH --mail-type=END
#SBATCH --job-name=pipeline-recon
#SBATCH --output=logs/pipeline-recon_%A_out.txt
#SBATCH --time=1-00:00:00

from __future__ import print_function

import argparse
import logging
import shutil
import sys
from datetime import datetime as dt, timezone as tz
from pathlib import Path

from educelab.hpc.lmod import module
from educelab.hpc.perf import timedelta_str
from educelab.hpc import slurm, local, apptainer

# add cwd to path to import common.py
slurm.add_cwd_to_path()
from cluster import APPTAINER_MODULES
from common import (CONFIGS_DIR, WORKING_DIR, PROCESSED_DIR_PGS, CONTAINERS_DIR,
                    OVERLAY_DIR, SLURM_JOB_ID, SLURM_NODE_NAME, UBER_JOB_ID,
                    setup_logging, resolve_container)
import metadata as pipeline_meta

# ArUco marker edge on the EduceLab sample square, in cm. Derived from the
# sample square placement guide: the ChArUco square length is 0.6667 cm (2/3)
# and the board uses a 7/10 marker-to-square ratio (CharucoBoard({3,3}, 10, 7)),
# so the marker edge is 2/3 * 7/10 = 7/15 cm. This is the real-world size that
# pgs-recon's --mvg-autoscale measures against (see pgs-global-scaler).
SAMPLE_SQUARE_MARKER_CM = 2 / 3 * 7 / 10

GROUND_PLANE_THRESHOLD = 0.1 / 15.

# Extra stretch applied to the IR940 band on top of the primary convert
# enhancements before retexturing. Recorded in the dataset metadata.
IR940_STRETCH = '-stretch=0.16,0.74'

# Colormapped 8bpc derivative of the depth map, rendered by pgs-depth-preview.
# The depth TIFF ships at full bit depth as the measurement artifact; this PNG
# exists so relief can be eyeballed without opening the TIFF in an analysis
# tool. Both values are passed explicitly rather than left to the tool's
# defaults, so the recorded metadata always describes the run.
#
# The clip is a percentile range taken over the valid pixels, which keeps a
# handful of outlier texels from flattening the useful range. It makes the
# preview's colors per-dataset: the same color does NOT mean the same depth in
# two different datasets, which is why the full-depth TIFF remains the artifact
# to measure against.
DEPTH_PREVIEW_COLORMAP = 'viridis'
DEPTH_PREVIEW_CLIP = (2.0, 98.0)

# get environment info
PGS_CONFIG_FILE = CONFIGS_DIR / 'pgs-recon-import-global.txt'

def main():
    # parse command line options
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-dir', '-i', required=True, type=str,
                        help='Path to input dataset')
    parser.add_argument('--name', '-n', type=str, help='Job name')
    parser.add_argument('--config-file', type=Path, default=PGS_CONFIG_FILE)
    parser.add_argument('--convert-args', metavar='ARG', type=str, nargs='*',
                        help='Enhancements commands to pass to pgs-convert. '
                             'DO NOT provide the preceding \'-\' that would be '
                             'passed when directly running pgs-convert: e.g. '
                             '\'--convert-args gamma=0.4545 clahe\'. Providing '
                             'this flag with no arguments will disable '
                             'enhancements. If not provided, the default '
                             'pipeline enhancements will be used.')
    parser.add_argument('--mvg-autoscale', default=True,
                        action=argparse.BooleanOptionalAction,
                        help='Automatically scale the reconstructed scene to '
                             'real-world units by detecting the EduceLab sample '
                             'square. If the sample square cannot be detected, '
                             'reconstruction fails. See pgs-recon --mvg-autoscale.')
    parser.add_argument('--mvg-marker-size', metavar='FLOAT', type=float,
                        default=SAMPLE_SQUARE_MARKER_CM,
                        help='Sample square ArUco marker size (in cm) used for '
                             'autoscaling. See pgs-global-scaler --marker-size.')
    parser.add_argument('--ground-plane-removal', default=True,
                        action=argparse.BooleanOptionalAction,
                        help='Perform ground plane removal for the '
                             'reconstructed mesh.')
    parser.add_argument('--gp-scale', metavar='FLOAT', type=float, default=None,
                        help='Ground plane removal scale. Disabled by default '
                             'since --mvg-autoscale already scales the mesh to '
                             'real-world units. See pgs-remove-ground-plane for '
                             'more details.')
    parser.add_argument('--gp-threshold', metavar='FLOAT', type=float,
                        default=GROUND_PLANE_THRESHOLD,
                        help='Ground plane removal threshold. See '
                             'pgs-remove-ground-plane for more details.')
    parser.add_argument('--log-level',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR',
                                 'CRITICAL'], type=str.upper, default='INFO')
    parser.add_argument('args', metavar='ARG', type=str, nargs='*',
                        help='Additional arguments to pass to pgs-recon')

    env_args = parser.add_argument_group('workflow')
    env_args.add_argument('--working-root', type=Path, default=WORKING_DIR)
    env_args.add_argument('--processed-root', type=Path,
                          default=PROCESSED_DIR_PGS)

    cnt_args = parser.add_argument_group('containers')
    cnt_args.add_argument('--pgs-container', type=Path, default=None,
                          help='pgs-recon container (default: newest '
                               'pgs-recon*.sif in the containers dir)')
    cnt_args.add_argument('--rt-container', type=Path, default=None,
                          help='registration-toolkit container (default: newest '
                               'registration-toolkit*.sif in the containers dir)')
    cnt_args.add_argument('--overlay-root', type=Path, default=OVERLAY_DIR)
    args = parser.parse_args()

    # set up logging
    setup_logging(args.log_level)
    logger = logging.getLogger('pipeline-recon')

    # setup job
    dataset_dir = Path(args.input_dir)
    job_start = dt.now(tz.utc)
    if args.name is not None:
        job_name = args.name
    else:
        dir_name = dataset_dir.name
        job_name = f'{dir_name}_recon_{job_start.strftime("%Y%m%d_%H%M%S")}'
    working_dir = args.working_root / job_name
    processed_dir = args.processed_root / job_name

    # containers and overlays
    pgs_container = args.pgs_container or resolve_container(
        'pgs-recon', CONTAINERS_DIR)
    rt_container = args.rt_container or resolve_container(
        'registration-toolkit', CONTAINERS_DIR)

    pgs_overlay = args.overlay_root / Path(pgs_container).with_suffix(
        '.overlay').name
    if not pgs_overlay.exists():
        pgs_overlay = None

    rt_overlay = args.overlay_root / Path(rt_container).with_suffix(
        '.overlay').name
    if not rt_overlay.exists():
        rt_overlay = None

    # report job info
    logger.info(f'job name: {job_name}'
                f'{f" ({UBER_JOB_ID})" if UBER_JOB_ID is not None else ""}')
    logger.info(f'dataset directory: {str(dataset_dir)}')
    logger.info(f'working directory: {str(working_dir)}')
    logger.info(f'processed directory: {str(processed_dir)}')
    logger.info(f'node: {SLURM_NODE_NAME}, slurm job id: {SLURM_JOB_ID}')
    logger.debug(
        f'pgs-recon: {str(pgs_container)}'
        f'{f" ({str(pgs_overlay)})" if pgs_overlay is not None else ""}')
    logger.debug(
        f'registration-toolkit: {str(rt_container)}'
        f'{f" ({str(rt_overlay)})" if rt_overlay is not None else ""}')

    # Resolve convert_args ahead of time so the metadata reflects what is
    # actually passed to pgs-convert.
    if args.convert_args is not None:
        convert_args = args.convert_args
        # if not empty, prepend - to all the args and -- to the arg list
        if len(convert_args) > 0:
            convert_args = [f'-{a}' for a in convert_args]
            convert_args.insert(0, '--')
    else:
        convert_args = ['--', '-gamma=0.4545', '-brightness-contrast=-.1,.35',
                        '-shadows-highlights=.5,0', '-brightness-contrast=.05']

    # The IR940 band reuses the primary enhancement args plus a fixed stretch.
    if convert_args:
        ir940_convert_args = list(convert_args) + [IR940_STRETCH]
    else:
        ir940_convert_args = ['--', IR940_STRETCH]

    # Initialize dataset metadata in the working directory.
    working_dir.mkdir(parents=True, exist_ok=True)
    logger.info('initializing dataset metadata')
    parent_entry = pipeline_meta.build_parent_entry(
        'pgs', dataset_dir, pipeline_meta.DATASET_TYPE_PGS_RAW)
    parent_sample = pipeline_meta.get_parent_sample(dataset_dir)
    containers_meta = [
        pipeline_meta.container_entry('pgs-recon', pgs_container, pgs_overlay),
        pipeline_meta.container_entry(
            'registration-toolkit', rt_container, rt_overlay),
    ]
    processing_params = {
        'config_file': str(args.config_file),
        'convert_args': list(convert_args),
        'ground_plane_removal': args.ground_plane_removal,
        'gp_scale': args.gp_scale,
        'gp_threshold': args.gp_threshold,
        'mvg_autoscale': args.mvg_autoscale,
        'mvg_marker_size': args.mvg_marker_size if args.mvg_autoscale else None,
        'autoscale_method': 'sample-square' if args.mvg_autoscale else None,
        'ir940_stretch': IR940_STRETCH,
        'ir940_convert_args': list(ir940_convert_args),
        'depth_preview_colormap': DEPTH_PREVIEW_COLORMAP,
        'depth_preview_clip_percentiles': list(DEPTH_PREVIEW_CLIP),
    }
    job_metadata = pipeline_meta.initial_metadata(
        dataset_type=pipeline_meta.DATASET_TYPE_PGS_PROCESSED,
        pipeline_name='pipeline_recon',
        parents=[parent_entry],
        sample=parent_sample,
        containers=containers_meta,
        processing_params=processing_params,
        invocation_argv=sys.argv,
        invocation_explicit=pipeline_meta.explicit_arg_dests(
            parser, sys.argv[1:]),
        overrides=[],
        slurm_job_id=SLURM_JOB_ID,
        slurm_node=SLURM_NODE_NAME,
        uber_job_id=UBER_JOB_ID,
    )
    pipeline_meta.write_intermediate(working_dir, job_metadata)

    # load apptainer
    logger.info('loading apptainer')
    module('load', *APPTAINER_MODULES)

    # convert raw images to JPG
    logger.info('converting raw images to jpg')
    step_start = dt.now(tz.utc)
    apptainer.run([
        'pgs-convert', '-i', str(dataset_dir),
        '--filter-cap=0',
        '-o', str(working_dir / 'jpg'),
        *convert_args
    ], container=pgs_container, overlay=pgs_overlay)
    step_duration = timedelta_str(dt.now(tz.utc) - step_start)
    logger.info(f'complete ({step_duration})')

    # Run reconstruction
    logger.info('starting reconstruction')
    step_start = dt.now(tz.utc)
    recon_flags = []
    if args.mvg_autoscale:
        recon_flags.extend(('--mvg-autoscale', str(args.mvg_marker_size),
                            '--autoscale-method', 'sample-square'))
    apptainer.run([
        'pgs-recon', '-c', str(args.config_file),
        '-i', str(working_dir / 'jpg'),
        '-o', str(working_dir),
        '-n', job_name,
        *recon_flags,
        *args.args
    ], container=pgs_container, overlay=pgs_overlay, enable_nv=True)
    step_duration = timedelta_str(dt.now(tz.utc) - step_start)
    logger.info(f'complete ({step_duration})')
    orig_mesh = working_dir / 'mvs' / f'{job_name}.obj'

    # Remove ground plane
    step_start = dt.now(tz.utc)
    if args.ground_plane_removal:
        logger.info('removing ground plane')
        gp_flags = []
        if args.gp_scale is not None:
            gp_flags.extend(('--scale', str(args.gp_scale)))
        gp_flags.extend(('--distance-threshold', str(args.gp_threshold)))
        # TODO: Add --filter-cc flag for Fackelmann trays
        out_mesh = working_dir / 'mvs' / f'{job_name}_0_gp.obj'
        apptainer.run([
            'pgs-remove-ground-plane',
            '-i', str(orig_mesh),
            '-o', str(out_mesh),
            *gp_flags
        ], container=pgs_container, overlay=pgs_overlay)
    else:
        logger.info('keeping largest component')
        out_mesh = working_dir / 'mvs' / f'{job_name}_0_lc.obj'
        # TODO: Add --filter-cc flag for Fackelmann trays
        apptainer.run([
            'pgs-filter-small-components',
            '-i', str(orig_mesh),
            '-o', str(out_mesh),
        ], container=pgs_container, overlay=pgs_overlay)
    step_duration = timedelta_str(dt.now(tz.utc) - step_start)
    logger.info(f'complete ({step_duration})')
    orig_mesh = out_mesh

    # The remaining reconstruction steps orient/center the mesh against the
    # SfM scene, reorder its texture, and retexture from the IR940 band. Heavy
    # intermediates stay in mvs/; the human-facing meshes are written straight
    # to the dataset root (with their .mtl + texture) so we never rename an OBJ
    # and orphan its material references. pgs-retexture writes its scratch into
    # mvg/ and mvs/ prefixed by the output stem, so it can't clobber the recon
    # SfM data.

    # Locate the structured SfM scene produced by pgs-recon (read from its
    # metadata.json, which is live in working_dir at this point).
    sfm_scene = pipeline_meta.recon_sfm_scene(working_dir)
    if sfm_scene is None:
        logger.error("could not locate SfM scene from pgs-recon metadata.json "
                     f'in {working_dir}')
        sys.exit(1)

    centered_mesh = working_dir / f'{job_name}_centered.obj'
    center_tfm = working_dir / 'mvs' / f'{job_name}_center.tfm.npy'
    reordered_mesh = working_dir / f'{job_name}_final.obj'
    depth_map = working_dir / f'{job_name}_depth.tif'
    depth_preview = working_dir / f'{job_name}_depth_preview.png'
    position_map = working_dir / 'mvs' / f'{job_name}_2_position_map.tif'
    ir940_dir = working_dir / 'jpg_ir940'
    ir940_mesh = working_dir / f'{job_name}_IR940.obj'

    # Orient and center the mesh against the SfM scene (replaces pgs-center).
    # --no-scale because --mvg-autoscale already put the scene in real units.
    logger.info('orienting and centering mesh')
    step_start = dt.now(tz.utc)
    apptainer.run([
        'pgs-sfm-orient',
        '-i', str(sfm_scene),
        '--input-mesh', str(orig_mesh),
        '-o', str(centered_mesh),
        '--save-transform', str(center_tfm),
        '--sfm-root', str(working_dir / 'jpg'),
        '--no-scale',
        '-m', 'sample-square',
    ], container=pgs_container, overlay=pgs_overlay)
    step_duration = timedelta_str(dt.now(tz.utc) - step_start)
    logger.info(f'complete ({step_duration})')

    # Reorder the centered mesh texture. The depth map ships as a deliverable;
    # the position map is kept as an archived intermediate.
    logger.info('reordering mesh texture')
    step_start = dt.now(tz.utc)
    apptainer.run([
        'rt_reorder_texture',
        '-i', str(centered_mesh),
        '-o', str(reordered_mesh),
        '--depth-map', str(depth_map),
        '--position-map', str(position_map),
    ], container=rt_container, overlay=rt_overlay)
    step_duration = timedelta_str(dt.now(tz.utc) - step_start)
    logger.info(f'complete ({step_duration})')

    # Convert just the IR940 band (filter cap 1) with the primary enhancements
    # plus the IR940 stretch.
    logger.info('converting IR940 images to jpg')
    step_start = dt.now(tz.utc)
    apptainer.run([
        'pgs-convert', '-i', str(dataset_dir),
        '--filter-cap=1',
        '-f', 'jpg',
        '-o', str(ir940_dir),
        *ir940_convert_args,
    ], container=pgs_container, overlay=pgs_overlay)
    step_duration = timedelta_str(dt.now(tz.utc) - step_start)
    logger.info(f'complete ({step_duration})')

    # Retexture the centered mesh from the IR940 band. --sfm-transform
    # re-expresses the rig poses into the centered mesh frame.
    logger.info('retexturing mesh from IR940')
    step_start = dt.now(tz.utc)
    apptainer.run([
        'pgs-retexture',
        '-i', str(ir940_dir),
        '-r', str(working_dir),
        '--mesh', str(centered_mesh),
        '--sfm-transform', str(center_tfm),
        '-o', str(ir940_mesh),
        '--empty-color', '0',
    ], container=pgs_container, overlay=pgs_overlay)
    step_duration = timedelta_str(dt.now(tz.utc) - step_start)
    logger.info(f'complete ({step_duration})')

    # Package intermediate files (this archives pgs-recon's own
    # working_dir/metadata.json into the tarball; our pipeline metadata
    # lives at working_dir/metadata.json.tmp at this point).
    logger.info('packaging intermediate files')
    step_start = dt.now(tz.utc)
    local.run(['tar',
         '-czvf', str(working_dir / 'intermediate.tar.gz'),
         '-C', str(working_dir),
         'jpg', 'jpg_ir940', 'mvg', 'mvs', 'metadata.json',
         *[i.name for i in working_dir.glob('*.txt')],
         '--remove-files'
         ])
    step_duration = timedelta_str(dt.now(tz.utc) - step_start)
    logger.info(f'complete ({step_duration})')

    # Render the colormapped depth preview. Texels with no surface are NaN in
    # the depth map and come through transparent here rather than colormapped,
    # so they don't read as the shallowest measured depth.
    logger.info('generating colormapped depth preview')
    step_start = dt.now(tz.utc)
    apptainer.run([
        'pgs-depth-preview',
        '-i', str(depth_map),
        '-o', str(depth_preview),
        '--colormap', DEPTH_PREVIEW_COLORMAP,
        '--clip', *[str(p) for p in DEPTH_PREVIEW_CLIP],
    ], container=pgs_container, overlay=pgs_overlay)
    step_duration = timedelta_str(dt.now(tz.utc) - step_start)
    logger.info(f'complete ({step_duration})')

    # Finalize dataset metadata: hash outputs, set complete=true, replace
    # metadata.json.tmp with metadata.json.
    logger.info('finalizing dataset metadata')
    outputs = {
        'final_mesh': pipeline_meta.file_entry(
            reordered_mesh, working_dir),
        'centered_original_mesh': pipeline_meta.file_entry(
            centered_mesh, working_dir),
        'ir940_mesh': pipeline_meta.file_entry(
            ir940_mesh, working_dir),
        'depth_map': pipeline_meta.file_entry(
            depth_map, working_dir),
        'depth_map_preview': pipeline_meta.file_entry(
            depth_preview, working_dir),
        'intermediate_archive': pipeline_meta.file_entry(
            working_dir / 'intermediate.tar.gz', working_dir),
    }
    pipeline_meta.finalize(working_dir, job_metadata, outputs)

    # Copy to processed directory
    logger.info('copying results to processed directory')
    step_start = dt.now(tz.utc)
    processed_dir.mkdir(exist_ok=True, parents=True)
    local.run(['rsync',
         '-a', '--remove-source-files',
         str(working_dir) + '/', str(processed_dir) + '/'
         ])
    step_duration = timedelta_str(dt.now(tz.utc) - step_start)
    logger.info(f'complete ({step_duration})')

    # Remove working directory
    logger.info('removing working directory')
    step_start = dt.now(tz.utc)
    shutil.rmtree(working_dir)
    step_duration = timedelta_str(dt.now(tz.utc) - step_start)
    logger.info(f'complete ({step_duration})')

    # Report total processing time
    job_duration = timedelta_str(dt.now(tz.utc) - job_start)
    logger.info(f'job complete ({job_duration})')


if __name__ == '__main__':
    from hercdb_status import report_stage
    with report_stage('PGS'):
        main()
