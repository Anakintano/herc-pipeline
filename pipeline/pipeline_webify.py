#!/usr/bin/env python3
#SBATCH -A col_seales_uksr
#SBATCH --mail-type=END
#SBATCH --job-name=pipeline-webify
#SBATCH --output=logs/pipeline-webify_%A_out.txt
#SBATCH --time=1:00:00

from __future__ import print_function

import argparse
import logging
import os
import shutil
import sys
from datetime import datetime as dt, timezone as tz
from pathlib import Path
import json

# Need to add PWD to PATH for slurm: https://stackoverflow.com/a/39574373
sys.path.append(os.getcwd())
from common import (WORKING_DIR, PROCESSED_DIR_WEB, CONTAINERS_DIR, OVERLAY_DIR,
                    SLURM_JOB_ID, SLURM_NODE_NAME, UBER_JOB_ID, setup_logging,
                    module, timedelta_str, run, singularity_run, find_n)
import metadata as pipeline_meta

# Hardcoded image-derivative parameters. Recorded in the dataset metadata as
# part of parameters.processing for forensic transparency.
IMAGE_RESOLUTIONS = ['full', 4092, 2048, 1024, 800, 640]
IMAGE_QUALITY = 95
VOYAGER_PREPPY_ARGS = ['--keep-tmp']


def _build_format_args(jpg_dir: Path, webp_dir: Path):
    """Build the ImageMagick `convert` operator list for the multi-resolution
    derivative pyramid. Driven by IMAGE_RESOLUTIONS / IMAGE_QUALITY so the
    metadata constants are the single source of truth."""
    parts = []
    for res in IMAGE_RESOLUTIONS:
        parts.append('(')
        parts.extend(['-clone', '0'])
        if res == 'full':
            pass  # no resize for the full-size derivative
        elif res == 640:
            parts.extend(['-thumbnail', f'{res}x{res}'])
        else:
            parts.extend(['-resize', f'{res}x{res}'])
        parts.extend([
            '-quality', str(IMAGE_QUALITY),
            '-set', 'filename:f', '%t_%wx%h',
            '-write', f'{str(jpg_dir)}/%[filename:f].jpg',
            '-write', f'{str(webp_dir)}/%[filename:f].webp',
        ])
        parts.append(')')
    parts.append('null:')
    return parts


def main():
    # parse command line options
    parser = argparse.ArgumentParser()
    parser.add_argument('--spec-dir', required=True, type=str,
                        help='Path to processed spectral dataset')
    parser.add_argument('--reg-dir', '-i', required=True, type=str,
                        help='Path to registration result dataset')
    parser.add_argument('--name', '-n', type=str, help='Job name')
    parser.add_argument('--group-title', type=str, required=True,
                        help='Group title, e.g. "P.Herc. 1044"')
    parser.add_argument('--item-title', type=str, required=True,
                        help='Item title, e.g. "Cr. 5"')
    parser.add_argument('--skip-uuid-mismatch', action='store_true',
                        help='Continue even when the spectral and registration '
                             'parents disagree on EduceLab UUID. Use only when '
                             'correcting a known data-entry error.')
    parser.add_argument('--log-level',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR',
                                 'CRITICAL'], type=str.upper, default='INFO')

    env_args = parser.add_argument_group('workflow')
    env_args.add_argument('--working-root', type=Path, default=WORKING_DIR)
    env_args.add_argument('--processed-root', type=Path,
                          default=PROCESSED_DIR_WEB)

    cnt_args = parser.add_argument_group('containers')
    cnt_args.add_argument('--prep-container', type=Path,
                          default=CONTAINERS_DIR / 'dri-voyager-preppy.sif')
    cnt_args.add_argument('--overlay-root', type=Path, default=OVERLAY_DIR)
    args = parser.parse_args()

    # set up logging
    setup_logging(args.log_level)
    logger = logging.getLogger('pipeline-webify')

    # setup job
    spec_dir = Path(args.spec_dir) / 'Processed'
    reg_dir = Path(args.reg_dir)
    job_start = dt.now(tz.utc)
    if args.name is not None:
        job_name = args.name
    else:
        dir_name = reg_dir.name.partition('_')[0]
        job_name = f'{dir_name}_webify_{job_start.strftime("%Y%m%d_%H%M%S")}'
    working_dir = args.working_root / job_name
    processed_dir = args.processed_root / job_name
    voyager_dir = working_dir / 'voyager'
    jpg_dir = working_dir / 'jpg'
    webp_dir = working_dir / 'webp'

    # containers and overlays
    prep_container = args.prep_container

    prep_overlay = args.overlay_root / Path(prep_container).with_suffix(
        '.overlay').name
    if not prep_overlay.exists():
        prep_overlay = None

    # report job info
    logger.info(f'job name: {job_name}'
                f'{f" ({UBER_JOB_ID})" if UBER_JOB_ID is not None else ""}')
    logger.info(f'spectral dataset directory: {str(spec_dir)}')
    logger.info(f'registration dataset directory: {str(reg_dir)}')
    logger.info(f'working directory: {str(working_dir)}')
    logger.info(f'processed directory: {str(processed_dir)}')
    logger.info(f'node: {SLURM_NODE_NAME}, slurm job id: {SLURM_JOB_ID}')
    logger.debug(
        f'dri-voyager-preppy: {str(prep_container)}'
        f'{f" ({str(prep_overlay)})" if prep_overlay is not None else ""}')

    # load singularity
    logger.info('loading singularity')
    module('load', 'ccs/singularity')

    # set up working directories
    for d in working_dir, voyager_dir, jpg_dir, webp_dir:
        d.mkdir(exist_ok=True, parents=True)

    # Initialize dataset metadata: read both parents, verify sample
    # consistency, write metadata.json.tmp.
    logger.info('initializing dataset metadata')
    spec_parent_dir = Path(args.spec_dir)
    spec_parent = pipeline_meta.build_parent_entry(
        'spectral', spec_parent_dir,
        pipeline_meta.DATASET_TYPE_SPECTRAL_PROCESSED)
    reg_parent = pipeline_meta.build_parent_entry(
        'registration', reg_dir, pipeline_meta.DATASET_TYPE_REGISTRATION)
    parent_samples = {
        'registration': pipeline_meta.get_parent_sample(reg_dir),
        'spectral': pipeline_meta.get_parent_sample(spec_parent_dir),
    }
    canonical_sample = pipeline_meta.verify_sample_consistency(
        parent_samples, override=args.skip_uuid_mismatch)
    overrides = ['skip_uuid_mismatch'] if args.skip_uuid_mismatch else []
    containers_meta = [
        pipeline_meta.container_entry(
            'dri-voyager-preppy', prep_container, prep_overlay),
    ]
    processing_params = {
        'group_title': args.group_title,
        'item_title': args.item_title,
        'skip_uuid_mismatch': args.skip_uuid_mismatch,
        'image_resolutions': list(IMAGE_RESOLUTIONS),
        'image_quality': IMAGE_QUALITY,
        'voyager_preppy_args': list(VOYAGER_PREPPY_ARGS),
    }
    job_metadata = pipeline_meta.initial_metadata(
        dataset_type=pipeline_meta.DATASET_TYPE_WEB,
        pipeline_name='pipeline_webify',
        parents=[spec_parent, reg_parent],
        sample=canonical_sample,
        containers=containers_meta,
        processing_params=processing_params,
        invocation_argv=sys.argv,
        invocation_explicit=pipeline_meta.explicit_arg_dests(
            parser, sys.argv[1:]),
        overrides=overrides,
        slurm_job_id=SLURM_JOB_ID,
        slurm_node=SLURM_NODE_NAME,
        uber_job_id=UBER_JOB_ID,
    )
    pipeline_meta.write_intermediate(working_dir, job_metadata)

    # get list of mesh files from processed directory
    rgb_mesh, msg = find_n(reg_dir, '*RGB.obj')
    if rgb_mesh is None:
        logger.error(msg)
        sys.exit(1)
    ir_mesh, msg = find_n(reg_dir, '*IR1050_FE2.obj')
    if ir_mesh is None:
        logger.error(msg)
        sys.exit(1)
    rgb_img, msg = find_n(spec_dir, '*_PSC.tif')
    if rgb_img is None:
        logger.error(msg)
        sys.exit(1)
    ir_imgs, msg = find_n(spec_dir, '*_FE*.tif', cnt=8)
    if ir_imgs is None:
        logger.error(msg)
        sys.exit(1)

    # generate multiscale images
    logger.info(f'generating web versions of image files')
    step_start = dt.now(tz.utc)
    formats = _build_format_args(jpg_dir, webp_dir)
    logger.info(f' - {rgb_img.name}')
    singularity_run([
        'convert', str(rgb_img), '-quiet', '-colorspace', 'sRGB', *formats
    ], container=prep_container, overlay=prep_overlay)
    for ir_img in ir_imgs:
        logger.info(f' - {ir_img.name}')
        singularity_run([
            'convert', str(ir_img), '-quiet', *formats
        ], container=prep_container, overlay=prep_overlay)
    step_duration = timedelta_str(dt.now(tz.utc) - step_start)
    logger.info(f'complete ({step_duration})')

    # write preppy batch file
    logger.info('writing prep batch file')
    step_start = dt.now(tz.utc)
    prep_meta = [
        {
            'title': args.group_title,
            'documents': [
                {
                    'obj': str(rgb_mesh),
                    'stem': rgb_mesh.stem,
                    'title': f'{args.group_title}, {args.item_title}',
                    'navTitle': args.item_title
                },
                {
                    'obj': str(ir_mesh),
                    'stem': ir_mesh.stem,
                    'title': f'{args.group_title}, {args.item_title} (IR1050)',
                    'navTitle': f'{args.item_title} (IR)'
                }
            ]
        }
    ]
    prep_meta_file = voyager_dir / 'preppy.json'
    with prep_meta_file.open('w') as f:
        json.dump(prep_meta, f)
    step_duration = timedelta_str(dt.now(tz.utc) - step_start)
    logger.info(f'complete ({step_duration})')

    # generate web versions
    logger.info(f'generating web versions of mesh files')
    step_start = dt.now(tz.utc)
    singularity_run([
        'voyager-preppy',
        '-i', str(prep_meta_file),
        '-o', str(voyager_dir),
        *VOYAGER_PREPPY_ARGS,
    ], container=prep_container, overlay=prep_overlay)
    step_duration = timedelta_str(dt.now(tz.utc) - step_start)
    logger.info(f'complete ({step_duration})')

    # package intermediate files
    logger.info('packaging intermediate files')
    step_start = dt.now(tz.utc)
    run(['tar',
         '-czvf', str(working_dir / 'intermediate.tar.gz'),
         '-C', str(working_dir),
         'voyager/tmp',
         'voyager/preppy.json',
         '--remove-files',
         ])
    step_duration = timedelta_str(dt.now(tz.utc) - step_start)
    logger.info(f'complete ({step_duration})')

    # Finalize dataset metadata: hash outputs, set complete=true, replace
    # metadata.json.tmp with metadata.json.
    logger.info('finalizing dataset metadata')
    jpg_files = sorted(jpg_dir.glob('*.jpg'))
    webp_files = sorted(webp_dir.glob('*.webp'))
    outputs = {
        'voyager_package': pipeline_meta.directory_entries(
            voyager_dir, working_dir),
        'web_jpgs': pipeline_meta.file_entries(jpg_files, working_dir),
        'web_webps': pipeline_meta.file_entries(webp_files, working_dir),
        'intermediate_archive': pipeline_meta.file_entry(
            working_dir / 'intermediate.tar.gz', working_dir),
    }
    pipeline_meta.finalize(working_dir, job_metadata, outputs)

    # copy to processed directory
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
    main()
