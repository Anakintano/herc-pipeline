#!/usr/bin/env python3
#SBATCH -A col_seales_uksr
#SBATCH --mail-type=END
#SBATCH --job-name=pipeline-register
#SBATCH --output=logs/pipeline-register_%A_out.txt
#SBATCH --time=1:00:00

from __future__ import print_function

import argparse
import logging
import os
import shutil
import sys
from datetime import datetime as dt, timezone as tz
from pathlib import Path

# Need to add PWD to PATH for slurm: https://stackoverflow.com/a/39574373
sys.path.append(os.getcwd())
from common import (WORKING_DIR, PROCESSED_DIR_REG, CONTAINERS_DIR, OVERLAY_DIR,
                    SLURM_JOB_ID, SLURM_NODE_NAME, UBER_JOB_ID, setup_logging,
                    module, timedelta_str, run, singularity_run, find_n)
import metadata as pipeline_meta


def main():
    # parse command line options
    parser = argparse.ArgumentParser()
    parser.add_argument('--pgs-dir', required=True, type=str,
                        help='Path to processed PGS dataset')
    parser.add_argument('--spec-dir', required=True, type=str,
                        help='Path to processed spectral dataset')
    parser.add_argument('--name', '-n', type=str, help='Job name')
    parser.add_argument('--output-stem', type=str,
                        help='Filename stem for result images')
    parser.add_argument('--log-level',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR',
                                 'CRITICAL'], type=str.upper, default='INFO')

    proc_args = parser.add_argument_group('processing')
    proc_args.add_argument('--mask-open-iterations', type=int, default=4)
    proc_args.add_argument('--skip-uuid-mismatch', action='store_true',
                           help='Continue even when the PGS and spectral '
                                'parents disagree on EduceLab UUID. Use only '
                                'when correcting a known data-entry error.')

    env_args = parser.add_argument_group('workflow')
    env_args.add_argument('--working-root', type=Path, default=WORKING_DIR)
    env_args.add_argument('--processed-root', type=Path,
                          default=PROCESSED_DIR_REG)

    cnt_args = parser.add_argument_group('containers')
    cnt_args.add_argument('--pgs-container', type=Path,
                          default=CONTAINERS_DIR / 'pgs-recon.sif')
    cnt_args.add_argument('--rt-container', type=Path,
                          default=CONTAINERS_DIR / 'registration-toolkit.sif')
    cnt_args.add_argument('--overlay-root', type=Path, default=OVERLAY_DIR)
    args = parser.parse_args()

    # set up logging
    setup_logging(args.log_level)
    logger = logging.getLogger('pipeline-register')

    # setup job
    # TODO: Check that these exist?
    pgs_dir = Path(args.pgs_dir)
    spec_dir = Path(args.spec_dir) / 'Processed'
    job_start = dt.now(tz.utc)
    if args.name is not None:
        job_name = args.name
    else:
        dir_name = pgs_dir.name.partition('_')[0]
        job_name = f'{dir_name}_reg_{job_start.strftime("%Y%m%d_%H%M%S")}'
    if args.output_stem is not None:
        out_stem = args.output_stem
    else:
        out_stem = pgs_dir.name.partition('_')[0]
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
    logger.info(f'pgs dataset directory: {str(pgs_dir)}')
    logger.info(f'spectral dataset directory: {str(spec_dir)}')
    logger.info(f'working directory: {str(working_dir)}')
    logger.info(f'processed directory: {str(processed_dir)}')
    logger.info(f'node: {SLURM_NODE_NAME}, slurm job id: {SLURM_JOB_ID}')
    logger.debug(
        f'pgs-recon: {str(pgs_container)}'
        f'{f" ({str(pgs_overlay)})" if pgs_overlay is not None else ""}')
    logger.debug(
        f'registration-toolkit: {str(rt_container)}'
        f'{f" ({str(rt_overlay)})" if rt_overlay is not None else ""}')

    # load singularity
    logger.info('loading singularity')
    module('load', 'ccs/singularity')

    # get paths to common files
    mesh_file, msg = find_n(pgs_dir, '*final.obj')
    if mesh_file is None:
        logger.error(msg)
        sys.exit(1)
    rgb_file, msg = find_n(spec_dir, '*_PSC.tif')
    if rgb_file is None:
        logger.error(msg)
        sys.exit(1)
    ir_files, msg = find_n(spec_dir, '*1050IR*_FE*.tif', 4)
    if ir_files is None:
        logger.error(msg)
        sys.exit(1)

    logger.info(f'3D mesh: {str(mesh_file)}')
    logger.info(f'RGB image: {str(rgb_file)}')
    msg = f'IR images:\n - ' + '\n - '.join([str(i) for i in ir_files])
    logger.info(msg)

    mesh_img = mesh_file.with_suffix('.tif')
    moving_mask = working_dir / f'{out_stem}_RGB_mask.png'
    output_mesh = working_dir / f'{out_stem}_RGB.obj'
    output_graph = working_dir / f'{out_stem}_graph.json'
    output_dot = working_dir / f'{out_stem}_graph.dot'
    output_tfm = working_dir / f'{out_stem}_RGB.tfm'
    output_reg_img = working_dir / f'{out_stem}_RegTest.jpg'
    output_reg_diff = working_dir / f'{out_stem}_RegTestDiff.jpg'

    # make the working directory
    working_dir.mkdir(exist_ok=True, parents=True)

    # Initialize dataset metadata: read both parents, verify sample
    # consistency, write metadata.json.tmp.
    logger.info('initializing dataset metadata')
    spec_parent_dir = Path(args.spec_dir)
    pgs_parent = pipeline_meta.build_parent_entry(
        'pgs', pgs_dir, pipeline_meta.DATASET_TYPE_PGS_PROCESSED)
    spec_parent = pipeline_meta.build_parent_entry(
        'spectral', spec_parent_dir,
        pipeline_meta.DATASET_TYPE_SPECTRAL_PROCESSED)
    parent_samples = {
        'pgs': pipeline_meta.get_parent_sample(pgs_dir),
        'spectral': pipeline_meta.get_parent_sample(spec_parent_dir),
    }
    canonical_sample = pipeline_meta.verify_sample_consistency(
        parent_samples, override=args.skip_uuid_mismatch)
    overrides = ['skip_uuid_mismatch'] if args.skip_uuid_mismatch else []
    containers_meta = [
        pipeline_meta.container_entry('pgs-recon', pgs_container, pgs_overlay),
        pipeline_meta.container_entry(
            'registration-toolkit', rt_container, rt_overlay),
    ]
    processing_params = {
        'mask_open_iterations': args.mask_open_iterations,
        'output_stem': out_stem,
        'skip_uuid_mismatch': args.skip_uuid_mismatch,
    }
    job_metadata = pipeline_meta.initial_metadata(
        dataset_type=pipeline_meta.DATASET_TYPE_REGISTRATION,
        pipeline_name='pipeline_registration',
        parents=[pgs_parent, spec_parent],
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

    # Copy PGS mesh to output directory
    # TODO: Copy the unordered PGS mesh (for output, not registration) instead?
    logger.info('copying mesh to working directory')
    step_start = dt.now(tz.utc)
    singularity_run([
        'rt_retexture_mesh',
        '-i', str(mesh_file),
        '-t', str(mesh_img),
        '-o', str(working_dir / f'{out_stem}_PGS.obj')
    ], container=rt_container, overlay=rt_overlay)
    mesh_file = working_dir / f'{out_stem}_PGS.obj'
    mesh_img = working_dir / f'{out_stem}_PGS.tif'
    step_duration = timedelta_str(dt.now(tz.utc) - step_start)
    logger.info(f'complete ({step_duration})')

    # generate masks
    logger.info(f'generating moving mask (o={args.mask_open_iterations})')
    step_start = dt.now(tz.utc)
    singularity_run([
        'pgs-generate-mask',
        '-i', str(rgb_file),
        '--open-iterations', str(args.mask_open_iterations),
        '-o', str(moving_mask),
    ], container=pgs_container, overlay=pgs_overlay)
    step_duration = timedelta_str(dt.now(tz.utc) - step_start)
    logger.info(f'complete ({step_duration})')

    # register RGB to 3D
    # TODO: Convert from LAB to sRGB for registration
    logger.info('registering RGB->3D')
    step_start = dt.now(tz.utc)
    singularity_run([
        'rt_register',
        '-f', str(mesh_file),
        '-m', str(rgb_file),
        '--moving-mask', str(moving_mask),
        '-g', str(output_graph),
        '--output-dot', str(output_dot),
        '-t', str(output_tfm),
        '-o', str(output_mesh),
    ], container=rt_container, overlay=rt_overlay)
    step_duration = timedelta_str(dt.now(tz.utc) - step_start)
    logger.info(f'complete ({step_duration})')

    # generate registration evaluation images
    logger.info('generating evaluation images')
    step_start = dt.now(tz.utc)
    # apply transform to image
    singularity_run([
        'rt_apply_transform',
        '-f', str(mesh_img),
        '-m', str(rgb_file),
        '-t', str(output_tfm),
        '-o', str(output_reg_img),
    ], container=rt_container, overlay=rt_overlay)
    # diff test images
    singularity_run([
        'convert',
        str(mesh_img), str(output_reg_img),
        '-compose', 'difference',
        '-composite',
        '-auto-level',
        str(output_reg_diff),
    ], container=rt_container, overlay=rt_overlay)
    step_duration = timedelta_str(dt.now(tz.utc) - step_start)
    logger.info(f'complete ({step_duration})')

    # register IR images to mesh
    logger.info('registering IR->3D')
    step_start = dt.now(tz.utc)
    for f in ir_files:
        fe_num = f.stem[f.stem.rfind('FE'):]
        ir_mesh = working_dir / f'{out_stem}_IR1050_{fe_num}.obj'
        logger.info(f'{str(ir_mesh.name)}')
        singularity_run([
            'rt_retexture_mesh',
            '-i', str(output_mesh),
            '-t', str(f),
            '-o', str(ir_mesh),
        ], container=rt_container, overlay=rt_overlay)
    step_duration = timedelta_str(dt.now(tz.utc) - step_start)
    logger.info(f'complete ({step_duration})')

    # Package intermediate files
    logger.info('packaging intermediate files')
    step_start = dt.now(tz.utc)
    run(['tar',
         '-czvf', str(working_dir / 'intermediate.tar.gz'),
         '-C', str(working_dir),
         moving_mask.name,
         output_tfm.name,
         output_graph.name,
         output_dot.name,
         f'{out_stem}_graph_cache',
         '--remove-files',
         ])
    step_duration = timedelta_str(dt.now(tz.utc) - step_start)
    logger.info(f'complete ({step_duration})')

    # Finalize dataset metadata: hash outputs, set complete=true, replace
    # metadata.json.tmp with metadata.json.
    logger.info('finalizing dataset metadata')
    spectral_mesh_files = sorted(working_dir.glob(f'{out_stem}_IR1050_FE*.obj'))
    outputs = {
        'pgs_mesh': pipeline_meta.file_entry(
            working_dir / f'{out_stem}_PGS.obj', working_dir),
        'rgb_mesh': pipeline_meta.file_entry(
            working_dir / f'{out_stem}_RGB.obj', working_dir),
        'spectral_meshes': pipeline_meta.file_entries(
            spectral_mesh_files, working_dir),
        'eval_image': pipeline_meta.file_entry(
            output_reg_img, working_dir),
        'eval_diff': pipeline_meta.file_entry(
            output_reg_diff, working_dir),
        'intermediate_archive': pipeline_meta.file_entry(
            working_dir / 'intermediate.tar.gz', working_dir),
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
    main()
