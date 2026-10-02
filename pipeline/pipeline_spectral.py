#!/usr/bin/env python3
#SBATCH --mail-type=END
#SBATCH --job-name=pipeline-spectral
#SBATCH --output=logs/pipeline-spectral_%A_out.txt
#SBATCH --time=1:00:00

import argparse
import logging
import shutil
import sys
from datetime import datetime as dt, timezone as tz
from pathlib import Path
from typing import Sequence

from educelab.hpc.lmod import module
from educelab.hpc.perf import timedelta_str
from educelab.hpc.slurm import add_cwd_to_path

# add cwd to path so the local cluster/common modules import under slurm
add_cwd_to_path()
from cluster import load_profile
from common import (Layout, PROCESSED_TYPE_SPEC,
                    REL_SPEC_FLATTENED_DIR, REL_SPEC_RGB_DIR, SPEC_RGB_GLOB,
                    SLURM_JOB_ID, SLURM_NODE_NAME, UBER_JOB_ID,
                    setup_logging, log_container, resolve_container,
                    resolve_overlay, run_container, spectral_input_problem,
                    step,
                    publish as publish_dataset)
import metadata as pipeline_meta

# The cluster this job is running on, resolved from $EL_CLUSTER -- which the
# submitter pinned with cluster.export_cluster() and `sbatch --export=ALL`
# forwarded. Stage jobs deliberately take no --cluster: the environment is
# authoritative about the cluster, the submitter is authoritative about paths
# (it passes --processed-root), so the two cannot disagree. Resolved here as a
# value rather than read from module constants, which used to snapshot whichever
# profile was active when `common` was imported.
_PROFILE = load_profile()
_LAYOUT = Layout(_PROFILE)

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

# The suffixes the passes above produce. Derived rather than restated so adding a
# pass cannot produce a file that finalize() then leaves out of the record --
# pipeline_webify.py already sizes its expectations off len(ENHANCEMENT_PASSES).
ENHANCEMENT_SUFFIXES = tuple(p['suffix'] for p in ENHANCEMENT_PASSES)

# Whether the finished dataset is moved out of the working directory into the
# processed tree. On for every real run; --no-publish is for checking a test
# enhancement -- comparing passes, retuning an operator list -- without adding a
# throwaway dataset to the processed tree that nothing will ever read.
PUBLISH_DEFAULT = True

_PUBLISH_FLAG_TOKENS = {'--publish': True, '--no-publish': False}


def publishes(flags: Sequence[str] = ()) -> bool:
    """Whether a run with these flags publishes its dataset, per --no-publish.

    Lets the submitter learn from an operator's stage flags that there will be
    nothing at the published path for an archive transfer to send, without
    running the job first. The last token wins, as argparse would have it.

    The twin of `pipeline_registration.publishes()`; this script takes no `--`
    of its own either, so every flag it is handed is its own.
    """
    publish = PUBLISH_DEFAULT
    for token in flags:
        if token in _PUBLISH_FLAG_TOKENS:
            publish = _PUBLISH_FLAG_TOKENS[token]
    return publish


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
    env_args.add_argument('--working-root', type=Path, default=_LAYOUT.working_dir)
    # Passed explicitly by both submitters (see pipeline_recon.py's note): the
    # flat default is the standalone-run fallback, not where the pipeline
    # publishes.
    env_args.add_argument('--processed-root', type=Path,
                          default=_LAYOUT.processed_dir(PROCESSED_TYPE_SPEC))
    pipeline_meta.add_dataset_uuid_arg(env_args)
    # Nothing downstream can read the result with this off: the published path is
    # what the submitter told hercdb and what an archive transfer would send.
    env_args.add_argument('--publish', default=PUBLISH_DEFAULT,
                          action=argparse.BooleanOptionalAction,
                          help='Move the finished dataset into the processed '
                               'tree and remove the working directory. '
                               '--no-publish leaves the whole working directory '
                               'in place, for inspecting a test run.')

    cnt_args = parser.add_argument_group('containers')
    cnt_args.add_argument('--spec-an-container', type=Path, default=None,
                          help='spectral-analysis container (default: newest '
                               'spectral-analysis*.sif in the containers dir)')
    cnt_args.add_argument('--overlay-root', type=Path, default=_PROFILE.overlay_dir)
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
    spec_container = args.spec_an_container or resolve_container(
        'spectral-analysis', _PROFILE.containers_dir)

    spec_overlay = resolve_overlay(spec_container, args.overlay_root)

    # report job info
    logger.info(f'job name: {job_name}'
                f'{f" ({UBER_JOB_ID})" if UBER_JOB_ID is not None else ""}')
    logger.info(f'dataset directory: {str(dataset_dir)}')
    logger.info(f'working directory: {str(working_dir)}')
    logger.info(f'processed directory: {str(processed_dir)}')
    logger.info(f'node: {SLURM_NODE_NAME}, slurm job id: {SLURM_JOB_ID}')
    log_container(logger, 'spectral-analysis', spec_container, spec_overlay)

    # Pre-flight the staged dataset's internal layout before anything is created
    # or any container runs. The RGB lookup below is this job's *last* step, so
    # without this a dataset missing the composite -- or with an empty or
    # unexpected Flattened/ -- pays for the normalize pass and all four
    # enhancement passes before exiting 1. Placed after the logging above so the
    # failure has its job context, and before the first mkdir so a rejected
    # dataset leaves nothing behind to clean up.
    problem = spectral_input_problem(dataset_dir, IR_INPUT_GLOBS)
    if problem is not None:
        # Exiting with the message rather than a bare 1 puts the reason in the
        # hercdb note as well as the log: report_stage records a string exit
        # code verbatim, so the DB says *why* this dataset was rejected without
        # anyone opening the log.
        logger.error(f'unusable input dataset: {problem}')
        sys.exit(f'unusable input dataset: {problem}')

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
        'backend': 'singularity',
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
        dataset_uuid=args.dataset_uuid,
    )
    pipeline_meta.write_metadata(working_dir, job_metadata)

    # load apptainer
    logger.info('loading apptainer')
    module('load', *_PROFILE.apptainer_modules)

    # generate normalized images (N)
    with step(logger, 'generating normalized images (N)'):
        run_container([
            'spec-enhance',
            '-i', str(dataset_dir / REL_SPEC_FLATTENED_DIR),
            # NB: the *output* Processed/, which this job builds -- not the raw
            # dataset's Processed/ that holds the RGB composite. See below.
            '-o', str(working_dir / 'Processed'),
            '--progress',
            '--suffix', 'N',
            '--', *NORMALIZE_ARGS,
        ], container=spec_container, overlay=spec_overlay)

    # contrast enhancement passes (E1..E4). Input lists are cached on the glob
    # tuple: every pass shares IR_INPUT_GLOBS today, so Flattened/ is scanned
    # once instead of once per pass, and a pass that ever takes different inputs
    # still gets its own scan.
    flattened_dir = dataset_dir / REL_SPEC_FLATTENED_DIR
    input_cache = {}

    def pass_inputs(globs):
        key = tuple(globs)
        if key not in input_cache:
            input_cache[key] = [str(f) for g in key
                                for f in flattened_dir.glob(g)]
        return input_cache[key]

    for pass_def in ENHANCEMENT_PASSES:
        with step(logger,
                  f"generating enhance images ({pass_def['suffix']})"):
            run_container([
                'spec-enhance',
                '-i', *pass_inputs(pass_def['input_globs']),
                '-o', str(working_dir / 'Processed'),
                '--progress',
                '--suffix', pass_def['suffix'],
                '--', *pass_def['args'],
            ], container=spec_container, overlay=spec_overlay)

    # copying RGB image
    with step(logger, 'copying RGB image'):
        rgb_image = list((dataset_dir / REL_SPEC_RGB_DIR).glob(SPEC_RGB_GLOB))
        if len(rgb_image) == 0:
            logger.error('could not find RGB image in dataset directory')
            sys.exit(1)
        if len(rgb_image) > 1:
            logger.error(f'found more than one RGB image in dataset directory: '
                         f'{", ".join([r.name for r in rgb_image])}')
        shutil.copy2(rgb_image[0], working_dir / 'Processed')

    # Finalize dataset metadata: hash outputs, set complete=true.
    logger.info('finalizing dataset metadata')
    # One scan of Processed/, partitioned by suffix: the '*.tif' glob already
    # returns a superset of the colour and normalized matches.
    processed_subdir = working_dir / 'Processed'
    processed_tifs = sorted(processed_subdir.glob('*.tif'))
    color_image_files = [f for f in processed_tifs
                         if f.name.endswith('_PSC.tif')]
    normalized_files = [f for f in processed_tifs
                        if f.name.endswith('_N.tif')]
    enhanced_files = [f for f in processed_tifs
                      if any(f.name.endswith(f'_{s}.tif')
                             for s in ENHANCEMENT_SUFFIXES)]
    outputs = {
        'color_image': pipeline_meta.file_entry(
            color_image_files[0], working_dir) if color_image_files else None,
        'normalized_images': pipeline_meta.file_entries(
            normalized_files, working_dir),
        'enhanced_images': pipeline_meta.file_entries(
            enhanced_files, working_dir),
    }
    pipeline_meta.finalize(working_dir, job_metadata, outputs)

    # Copy to the processed directory, then drop the working directory.
    # --no-publish stops here instead: the dataset is finished either way -- the
    # metadata record was closed above -- it just isn't anywhere anything else
    # can read, which is the point when you want to look at the passes first.
    if args.publish:
        publish_dataset(working_dir, processed_dir, logger)
    else:
        logger.info(f'--no-publish: leaving the finished dataset in '
                    f'{working_dir}; nothing written to {processed_dir}')

    # Report total processing time
    job_duration = timedelta_str(dt.now(tz.utc) - job_start)
    logger.info(f'job complete ({job_duration})')


if __name__ == '__main__':
    from hercdb_status import report_stage
    # final=True: this is the job that produces the dataset, so it is the only
    # one of the three allowed to report SPEC completed. `label` names it in the
    # note when it fails, alongside the transfers' `staging` / `archive`.
    with report_stage('SPEC', label='spec'):
        main()
