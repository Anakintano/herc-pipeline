#!/usr/bin/env python3
#SBATCH --mail-type=END
#SBATCH --job-name=pipeline-spectral
#SBATCH --output=logs/pipeline-spectral_%A_out.txt
#SBATCH --time=1:00:00

from __future__ import print_function

import argparse
import logging
import shutil
import sys
from datetime import datetime as dt, timezone as tz
from pathlib import Path

from educelab.hpc.apptainer import run as singularity_run
from educelab.hpc.lmod import module
from educelab.hpc.local import run
from educelab.hpc.perf import timedelta_str
from educelab.hpc.slurm import add_cwd_to_path

# add cwd to path so the local cluster/common modules import under slurm
add_cwd_to_path()
from cluster import APPTAINER_MODULES
from common import (WORKING_DIR, PROCESSED_DIR_SPEC, CONTAINERS_DIR,
                    OVERLAY_DIR, SLURM_JOB_ID, SLURM_NODE_NAME, UBER_JOB_ID,
                    setup_logging, resolve_container)
import metadata as pipeline_meta

NORMALIZE_ARGS = ['-normalize']

# IR wavelengths used as inputs to every enhancement pass.
IR_INPUT_GLOBS = ['*MB940IR_015_F.tif', '*M1050IR_016_F.tif']

ENHANCEMENT_PASSES = [
    {
        'suffix': 'E1',
        'input_globs': IR_INPUT_GLOBS,
        'args': ['-gamma=.45', '-clahe', '-gamma=.4545', '-pstretch=0,95',
                 '-gamma=1.25', '-sharpen'],
    },
    {
        'suffix': 'E2',
        'input_globs': IR_INPUT_GLOBS,
        'args': ['-gamma=.45', '-clahe', '-gamma=.4545', '-pstretch=0,95',
                 '-gamma=1.25', '-stretch=0,0.866', '-gamma=1.25', '-curves',
                 '-sharpen=1.25,1.25'],
    },
    {
        'suffix': 'E3',
        'input_globs': IR_INPUT_GLOBS,
        'args': ['-gamma=.45', '-clahe', '-gamma=.4545', '-pstretch=0,95',
                 '-gamma=1.25', '-stretch=.25,1', '-sharpen'],
    },
    {
        'suffix': 'E4',
        'input_globs': IR_INPUT_GLOBS,
        'args': ['-gamma=.45', '-exposure=2', '-stretch=.2,.6', '-gamma=0.7',
                 '-pstretch=0,99.75', '-stretch=0.18,1', '-sharpen'],
    },
]


def main():
    # parse command line options
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-dir', '-i', required=True, type=str,
                        help='Path to input dataset')
    parser.add_argument('--name', '-n', type=str, help='Job name')
    parser.add_argument('--log-level',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR',
                                 'CRITICAL'], type=str.upper, default='INFO')

    env_args = parser.add_argument_group('workflow')
    env_args.add_argument('--working-root', type=Path, default=WORKING_DIR)
    env_args.add_argument('--processed-root', type=Path,
                          default=PROCESSED_DIR_SPEC)
    env_args.add_argument('--backend', default='singularity', choices=['local', 'singularity'])

    cnt_args = parser.add_argument_group('containers')
    cnt_args.add_argument('--spec-an-container', type=Path, default=None,
                          help='spectral-analysis container (default: newest '
                               'spectral-analysis*.sif in the containers dir)')
    cnt_args.add_argument('--overlay-root', type=Path, default=OVERLAY_DIR)
    args = parser.parse_args()

    # set up logging
    setup_logging(args.log_level)
    logger = logging.getLogger('pipeline-spectral')

    # setup job
    dataset_dir = Path(args.input_dir)
    job_start = dt.now(tz.utc)
    if args.name is not None:
        job_name = args.name
    else:
        dir_name = dataset_dir.name
        job_name = f'{dir_name}_spec_{job_start.strftime("%Y%m%d_%H%M%S")}'
    working_dir = args.working_root / job_name
    processed_dir = args.processed_root / job_name

    # containers and overlays
    spec_container = args.spec_an_container
    spec_overlay = None

    # Set up local running
    use_singularity = args.backend == 'singularity'
    if args.backend == 'singularity':
        run_cmd = singularity_run
        if spec_container is None:
            spec_container = resolve_container('spectral-analysis',
                                               CONTAINERS_DIR)
        spec_overlay = args.overlay_root / Path(spec_container).with_suffix(
            '.overlay').name
        if not spec_overlay.exists():
            spec_overlay = None
    elif args.backend == 'local':
        run_cmd = run
        spec_container = 'local'
        spec_overlay = None
    else:
        logger.error(f'Unknown backend: {args.backend}')
        sys.exit(1)

    # report job info
    logger.info(f'job name: {job_name}'
                f'{f" ({UBER_JOB_ID})" if UBER_JOB_ID is not None else ""}')
    logger.info(f'dataset directory: {str(dataset_dir)}')
    logger.info(f'working directory: {str(working_dir)}')
    logger.info(f'processed directory: {str(processed_dir)}')
    logger.info(f'node: {SLURM_NODE_NAME}, slurm job id: {SLURM_JOB_ID}')
    logger.debug(
        f'spectral-analysis: {str(spec_container)}'
        f'{f" ({str(spec_overlay)})" if spec_overlay is not None else ""}')

    # Initialize dataset metadata in the working directory.
    working_dir.mkdir(parents=True, exist_ok=True)
    logger.info('initializing dataset metadata')
    parent_entry = pipeline_meta.build_parent_entry(
        'spectral', dataset_dir, pipeline_meta.DATASET_TYPE_SPECTRAL_RAW)
    parent_sample = pipeline_meta.get_parent_sample(dataset_dir)
    containers_meta = [
        pipeline_meta.container_entry(
            'spectral-analysis', spec_container, spec_overlay),
    ]
    enhancement_passes_meta = [
        {
            'suffix': p['suffix'],
            'input_globs': list(p['input_globs']),
            'args': list(p['args']),
        }
        for p in ENHANCEMENT_PASSES
    ]
    processing_params = {
        'backend': args.backend,
        'normalize_args': list(NORMALIZE_ARGS),
        'enhancement_passes': enhancement_passes_meta,
    }
    job_metadata = pipeline_meta.initial_metadata(
        dataset_type=pipeline_meta.DATASET_TYPE_SPECTRAL_PROCESSED,
        pipeline_name='pipeline_spectral',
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
    if use_singularity:
        logger.info('loading apptainer')
        module('load', *APPTAINER_MODULES)

    # generate normalized images (N)
    logger.info('generating normalized images (N)')
    step_start = dt.now(tz.utc)
    run_cmd([
        'spec-enhance',
        '-i', str(dataset_dir / 'Flattened'),
        '-o', str(working_dir / 'Processed'),
        '--progress',
        '--suffix', 'N',
        '--', *NORMALIZE_ARGS,
    ], container=spec_container, overlay=spec_overlay)
    step_duration = timedelta_str(dt.now(tz.utc) - step_start)
    logger.info(f'complete ({step_duration})')

    # contrast enhancement passes (E1..E4)
    flattened_dir = dataset_dir / 'Flattened'
    for pass_def in ENHANCEMENT_PASSES:
        ir_files = []
        for g in pass_def['input_globs']:
            ir_files.extend(str(f) for f in flattened_dir.glob(g))
        logger.info(f"generating enhance images ({pass_def['suffix']})")
        step_start = dt.now(tz.utc)
        run_cmd([
            'spec-enhance',
            '-i', *ir_files,
            '-o', str(working_dir / 'Processed'),
            '--progress',
            '--suffix', pass_def['suffix'],
            '--', *pass_def['args'],
        ], container=spec_container, overlay=spec_overlay)
        step_duration = timedelta_str(dt.now(tz.utc) - step_start)
        logger.info(f'complete ({step_duration})')

    # copying RGB image
    logger.info('copying RGB image')
    step_start = dt.now(tz.utc)
    rgb_image = list((dataset_dir / 'Processed/').glob('*_PSC.tif'))
    if len(rgb_image) == 0:
        logger.error('could not find RGB image in dataset directory')
        sys.exit(1)
    if len(rgb_image) > 1:
        logger.error(f'found more than one RGB image in dataset directory: '
                     f'{", ".join([r.name for r in rgb_image])}')
    rgb_image = rgb_image[0]
    shutil.copy2(rgb_image, working_dir / 'Processed')
    step_duration = timedelta_str(dt.now(tz.utc) - step_start)
    logger.info(f'complete ({step_duration})')

    # Finalize dataset metadata: hash outputs, set complete=true, replace
    # metadata.json.tmp with metadata.json.
    logger.info('finalizing dataset metadata')
    processed_subdir = working_dir / 'Processed'
    color_image_files = sorted(processed_subdir.glob('*_PSC.tif'))
    normalized_files = sorted(processed_subdir.glob('*_N.tif'))
    enhanced_files = sorted(
        f for f in processed_subdir.glob('*.tif')
        if any(f.name.endswith(f'_{s}.tif')
               for s in ('E1', 'E2', 'E3', 'E4'))
    )
    outputs = {
        'color_image': pipeline_meta.file_entry(
            color_image_files[0], working_dir) if color_image_files else None,
        'normalized_images': pipeline_meta.file_entries(
            normalized_files, working_dir),
        'enhanced_images': pipeline_meta.file_entries(
            enhanced_files, working_dir),
    }
    pipeline_meta.finalize(working_dir, job_metadata, outputs)

    # Copy to processed directory
    logger.info('copying results to processed directory')
    step_start = dt.now(tz.utc)
    processed_dir.mkdir(exist_ok=True, parents=True)
    run(['rsync',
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
    with report_stage('SPEC'):
        main()
