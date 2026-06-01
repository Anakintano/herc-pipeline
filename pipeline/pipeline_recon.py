#!/usr/bin/env python3
#SBATCH -A col_seales_uksr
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
from common import (PROJECT, WORKING_DIR, PROCESSED_DIR_PGS, CONTAINERS_DIR,
                    OVERLAY_DIR, SLURM_JOB_ID, SLURM_NODE_NAME, UBER_JOB_ID,
                    setup_logging)
import metadata as pipeline_meta

# get environment info
PGS_CONFIG_FILE = PROJECT / 'mellon-configs' / 'pgs-recon-import-global.txt'
DEFAULT_PGS_CONTAINER = apptainer.find_container(CONTAINERS_DIR, 'pgs-recon')[-1]
DEFAULT_RT_CONTAINER = apptainer.find_container(CONTAINERS_DIR, 'registration-toolkit')[-1]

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
    parser.add_argument('--ground-plane-removal', default=True,
                        action=argparse.BooleanOptionalAction,
                        help='Perform ground plane removal for the '
                             'reconstructed mesh.')
    parser.add_argument('--gp-scale', metavar='FLOAT', type=float, default=15,
                        help='Ground plane removal scale. See '
                             'pgs-remove-ground-plane for more details.')
    parser.add_argument('--gp-threshold', metavar='FLOAT', type=float,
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
    cnt_args.add_argument('--pgs-container', type=Path,
                          default=DEFAULT_PGS_CONTAINER)
    cnt_args.add_argument('--rt-container', type=Path,
                          default=DEFAULT_RT_CONTAINER)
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
    pgs_container = args.pgs_container
    rt_container = args.rt_container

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

    # load singularity
    logger.info('loading singularity')
    module('load', 'ccs/singularity')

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
    apptainer.run([
        'pgs-recon', '-c', str(args.config_file),
        '-i', str(working_dir / 'jpg'),
        '-o', str(working_dir),
        '-n', job_name,
        *args.args
    ], container=pgs_container, overlay=pgs_overlay, enable_nv=True)
    step_duration = timedelta_str(dt.now(tz.utc) - step_start)
    logger.info(f'complete ({step_duration})')
    orig_mesh = working_dir / 'mvs' / f'{job_name}.obj'

    # Remove ground plane
    step_start = dt.now(tz.utc)
    if args.ground_plane_removal:
        logger.info('removing ground plane')
        gp_flags = ['--scale', str(args.gp_scale)]
        if args.gp_threshold is not None:
            gp_flags.extend(('--threshold', str(args.gp_threshold)))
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
        apptainer.run([
            'pgs-filter-small-components',
            '-i', str(orig_mesh),
            '-o', str(out_mesh),
        ], container=pgs_container, overlay=pgs_overlay)
    step_duration = timedelta_str(dt.now(tz.utc) - step_start)
    logger.info(f'complete ({step_duration})')
    orig_mesh = out_mesh

    # Reorder mesh
    logger.info('reordering mesh texture')
    step_start = dt.now(tz.utc)
    apptainer.run([
        'rt_reorder_texture',
        '-i', str(orig_mesh),
        '-o', str(working_dir / 'mvs' / f'{job_name}_1_re.obj'),
    ], container=rt_container, overlay=rt_overlay)
    step_duration = timedelta_str(dt.now(tz.utc) - step_start)
    logger.info(f'complete ({step_duration})')

    # Center mesh
    logger.info('centering and scaling reordered mesh')
    step_start = dt.now(tz.utc)
    apptainer.run([
        'pgs-center',
        '-i', str(working_dir / 'mvs' / f'{job_name}_1_re.obj'),
        '--use-marker-dirs',
        '--save-transform',
        str(working_dir / 'mvs' / f'{job_name}_center.tfm.npy'),
        '-o', str(working_dir / f'{job_name}_final.obj'),
    ], container=pgs_container, overlay=pgs_overlay)
    step_duration = timedelta_str(dt.now(tz.utc) - step_start)
    logger.info(f'complete ({step_duration})')

    # Apply centering to original mesh (sans ground plane)
    logger.info('centering and scaling original mesh')
    step_start = dt.now(tz.utc)
    apptainer.run([
        'pgs-center',
        '-i', str(orig_mesh),
        '--load-transform',
        str(working_dir / 'mvs' / f'{job_name}_center.tfm.npy'),
        '-o', str(working_dir / f'{job_name}.obj'),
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
         'jpg', 'mvg', 'mvs', 'metadata.json',
         *[i.name for i in working_dir.glob('*.txt')],
         '--remove-files'
         ])
    step_duration = timedelta_str(dt.now(tz.utc) - step_start)
    logger.info(f'complete ({step_duration})')

    # Finalize dataset metadata: hash outputs, set complete=true, replace
    # metadata.json.tmp with metadata.json.
    logger.info('finalizing dataset metadata')
    outputs = {
        'final_mesh': pipeline_meta.file_entry(
            working_dir / f'{job_name}_final.obj', working_dir),
        'centered_original_mesh': pipeline_meta.file_entry(
            working_dir / f'{job_name}.obj', working_dir),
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
    main()
