#!/usr/bin/env python3
#SBATCH --mail-type=END
#SBATCH --job-name=pipeline-register
#SBATCH --output=logs/pipeline-register_%A_out.txt
#SBATCH --time=2:00:00

import argparse
import logging
import sys
from datetime import datetime as dt, timezone as tz
from pathlib import Path

from educelab.hpc.lmod import module
from educelab.hpc.local import run
from educelab.hpc.perf import timedelta_str
from educelab.hpc.slurm import add_cwd_to_path

# add cwd to path so the local cluster/common modules import under slurm
add_cwd_to_path()
from cluster import load_profile
from common import (Layout, PROCESSED_TYPE_REG,
                    SLURM_JOB_ID, SLURM_NODE_NAME, UBER_JOB_ID, setup_logging,
                    require_n, resolve_container, resolve_overlay,
                    run_container, step, publish as publish_dataset)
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

# Known focal length (in pixels) for the long-focal overhead spectral camera.
# Supplying it sends pgs-calibrate down the P3P resection path with a fixed
# focal instead of letting DLT estimate a degenerate intrinsic. Surfaced as a
# CLI arg and recorded in the metadata. (--camera-model is intentionally not
# set: pgs-calibrate ignores it whenever a known intrinsic/focal is supplied.)
DEFAULT_FOCAL_LENGTH = 21000

# Enhancement pass used as the target of the IR940-vs-IR1050 alignment diff.
IR_DIFF_ENHANCEMENT = 'FE1'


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
    proc_args.add_argument('--focal-length', metavar='PIXELS', type=float,
                           default=DEFAULT_FOCAL_LENGTH,
                           help='Known focal length in pixels for the spectral '
                                'camera. See pgs-calibrate --focal-length.')
    proc_args.add_argument('--skip-uuid-mismatch', action='store_true',
                           help='Continue even when the PGS and spectral '
                                'parents disagree on EduceLab UUID. Use only '
                                'when correcting a known data-entry error.')

    env_args = parser.add_argument_group('workflow')
    env_args.add_argument('--working-root', type=Path, default=_LAYOUT.working_dir)
    # Passed explicitly by the submitter (see pipeline_recon.py's note): the flat
    # default is the standalone-run fallback, not where the pipeline publishes.
    env_args.add_argument('--processed-root', type=Path,
                          default=_LAYOUT.processed_dir(PROCESSED_TYPE_REG))

    cnt_args = parser.add_argument_group('containers')
    cnt_args.add_argument('--pgs-container', type=Path, default=None,
                          help='pgs-recon container (default: newest '
                               'pgs-recon*.sif in the containers dir)')
    cnt_args.add_argument('--rt-container', type=Path, default=None,
                          help='registration-toolkit container (default: newest '
                               'registration-toolkit*.sif in the containers dir)')
    cnt_args.add_argument('--overlay-root', type=Path, default=_PROFILE.overlay_dir)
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
    pgs_container = args.pgs_container or resolve_container(
        'pgs-recon', _PROFILE.containers_dir)
    rt_container = args.rt_container or resolve_container(
        'registration-toolkit', _PROFILE.containers_dir)

    pgs_overlay = resolve_overlay(pgs_container, args.overlay_root)
    rt_overlay = resolve_overlay(rt_container, args.overlay_root)

    # report job info
    logger.info(f'job name: {job_name}'
                f'{f" ({UBER_JOB_ID})" if UBER_JOB_ID is not None else ""}')
    logger.info(f'pgs dataset directory: {str(pgs_dir)}')
    logger.info(f'spectral dataset directory: {str(spec_dir)}')
    logger.info(f'working directory: {str(working_dir)}')
    logger.info(f'processed directory: {str(processed_dir)}')
    logger.info(f'node: {SLURM_NODE_NAME}, slurm job id: {SLURM_JOB_ID}')
    # INFO, not DEBUG: the image decides which binaries ran, and reasoning
    # about a batch of runs means proving the image was constant across them.
    # The .sif name carries the version, so this line is the difference
    # between a comparison and a guess. Reading OpenMVS's own `Build date:`
    # out of the tool output is the workaround, and it only exists for the
    # stages whose tools print a banner.
    logger.info(
        f'pgs-recon: {str(pgs_container)}'
        f'{f" ({str(pgs_overlay)})" if pgs_overlay is not None else ""}')
    logger.info(
        f'registration-toolkit: {str(rt_container)}'
        f'{f" ({str(rt_overlay)})" if rt_overlay is not None else ""}')

    # load apptainer
    logger.info('loading apptainer')
    module('load', *_PROFILE.apptainer_modules)

    # get paths to common files. The recon deliverables: the centered mesh is
    # the retexture target; the reordered + IR940 meshes drive the alignment
    # diffs. The SfM scene + center transform come out of the recon archive.
    centered_mesh = require_n(pgs_dir, '*_centered.obj', logger=logger)
    reordered_mesh = require_n(pgs_dir, '*_final.obj', logger=logger)
    recon_ir940_mesh = require_n(pgs_dir, '*_IR940.obj', logger=logger)
    recon_archive = pgs_dir / 'intermediate.tar.gz'
    if not recon_archive.exists():
        logger.error(f'recon intermediate archive not found: {recon_archive}')
        sys.exit(1)
    rgb_file = require_n(spec_dir, '*_PSC.tif', logger=logger)
    ir_files = sorted(require_n(spec_dir, '*1050IR*_FE*.tif', 4, logger=logger))

    logger.info(f'centered mesh: {str(centered_mesh)}')
    logger.info(f'reordered mesh: {str(reordered_mesh)}')
    logger.info(f'recon IR940 mesh: {str(recon_ir940_mesh)}')
    logger.info(f'RGB image: {str(rgb_file)}')
    logger.info('IR images:\n - ' + '\n - '.join(str(i) for i in ir_files))

    # working paths
    recon_dir = working_dir / 'recon'
    calib_dir = working_dir / 'calibrate'
    camera_file = working_dir / f'{out_stem}_spectral_camera_calib.txt'
    rgb_mesh = working_dir / f'{out_stem}_RGB.obj'
    pgs_rgb_render = working_dir / f'{out_stem}_pgs_from_spectral_cam.tif'
    pgs_ir_render = working_dir / f'{out_stem}_ir940_from_spectral_cam.tif'
    rgb_diff = working_dir / f'{out_stem}_pgs_rgb_diff.jpg'
    ir_diff = working_dir / f'{out_stem}_pgs_ir_diff.jpg'

    # make the working directory
    working_dir.mkdir(exist_ok=True, parents=True)

    # Initialize dataset metadata: read both parents, verify sample
    # consistency, write the dataset record.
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
        'output_stem': out_stem,
        'focal_length': args.focal_length,
        'ir_diff_enhancement': IR_DIFF_ENHANCEMENT,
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
    pipeline_meta.write_metadata(working_dir, job_metadata)

    # Pull the SfM scene + center transform out of the recon archive (the textured
    # meshes come from the loose recon deliverables). Naming a directory member
    # extracts it recursively; the transform is matched by wildcard since its
    # job-name stem isn't known here.
    #
    # The manifest is matched by wildcard too rather than named: pgs-recon 2.0
    # renamed it `pgs-recon.json` and an older archive carries `metadata.json`, so a
    # root-anchored `*.json` takes whichever is there where naming both would make
    # tar fail on the absent one. tar's wildcard flags are positional, which is why
    # `mvg` stays a literal member name.
    #
    # The recon's own textured mesh comes out too: pgs-retexture requires its
    # --recon-dir to be a complete pgs-recon run and demands that mesh first. Only
    # the mesh file, not its .mtl and texture -- every retexture call here passes
    # --mesh, so it must exist but is never loaded.
    with step(logger, 'extracting SfM scene from recon archive'):
        recon_dir.mkdir(parents=True, exist_ok=True)
        run(['tar', '-xzf', str(recon_archive), '-C', str(recon_dir),
             '--wildcards', '--no-wildcards-match-slash', '*.json',
             '--no-wildcards', 'mvg'])
        if pipeline_meta.find_recon_manifest(recon_dir) is None:
            logger.error(f'no pgs-recon manifest in {recon_archive}; expected '
                         f'one of '
                         f'{", ".join(pipeline_meta.RECON_MANIFEST_NAMES)} at '
                         f'its root.')
            sys.exit(1)
        recon_mesh_rel = pipeline_meta.recon_textured_mesh_rel(recon_dir)
        if recon_mesh_rel is None:
            logger.error(f'recon manifest in {recon_archive} records no '
                         f'textured mesh; the reconstruction did not finish '
                         f'its texture stage and cannot be registered against.')
            sys.exit(1)
        run(['tar', '-xzf', str(recon_archive), '-C', str(recon_dir),
             '--wildcards', 'mvs/*center*.tfm.npy', recon_mesh_rel])

    sfm_scene = pipeline_meta.recon_sfm_scene(recon_dir)
    if sfm_scene is None:
        logger.error('SfM scene not found from the extracted recon manifest')
        sys.exit(1)
    center_tfm = require_n(recon_dir / 'mvs', '*center*.tfm.npy', logger=logger)

    # Localize the spectral camera against the recon scene. --sfm-data pins the
    # extracted scene (the archived manifest may carry stale absolute paths);
    # --sfm-transform re-expresses the pose into the centered frame.
    with step(logger, 'calibrating spectral camera'):
        calib_dir.mkdir(parents=True, exist_ok=True)
        run_container([
            'pgs-calibrate',
            '--image', str(rgb_file),
            '--recon-dir', str(recon_dir),
            '--sfm-data', str(sfm_scene),
            '--sfm-transform', str(center_tfm),
            '--save-camera-file', str(camera_file),
            '--output', str(calib_dir),
            '--name', f'{out_stem}_RGB',
            '--focal-length', str(args.focal_length),
        ], container=pgs_container, overlay=pgs_overlay)
        # pgs-calibrate writes <output>/<name>_calibration.json.
        calib_json = calib_dir / f'{out_stem}_RGB_calibration.json'
        if not calib_json.exists():
            logger.error(f'pgs-calibrate produced no calibration json at '
                         f'{calib_json}')
            sys.exit(1)

    # Retexture the centered mesh from each spectral modality, reusing the one
    # RGB calibration for every band.
    with step(logger, 'retexturing spectral RGB'):
        run_container([
            'pgs-retexture',
            '--calibration', str(calib_json),
            '-i', str(rgb_file),
            '-r', str(recon_dir),
            '--mesh', str(centered_mesh),
            '-o', str(rgb_mesh),
            '--empty-color', '0',
        ], container=pgs_container, overlay=pgs_overlay)

    with step(logger, 'retexturing spectral IR1050 enhancements'):
        spectral_ir_meshes = []
        canonical_ir_mesh = None
        for f in ir_files:
            fe_num = f.stem[f.stem.rfind('FE'):]
            ir_mesh = working_dir / f'{out_stem}_IR1050_{fe_num}.obj'
            logger.info(str(ir_mesh.name))
            run_container([
                'pgs-retexture',
                '--calibration', str(calib_json),
                '-i', str(f),
                '-r', str(recon_dir),
                '--mesh', str(centered_mesh),
                '-o', str(ir_mesh),
                '--empty-color', '0',
            ], container=pgs_container, overlay=pgs_overlay)
            spectral_ir_meshes.append(ir_mesh)
            if fe_num.startswith(IR_DIFF_ENHANCEMENT):
                canonical_ir_mesh = ir_mesh
        if canonical_ir_mesh is None:
            canonical_ir_mesh = spectral_ir_meshes[0]

    # Alignment diffs: render the recon mesh from the localized spectral camera
    # and difference it against the matching spectral retexture.
    with step(logger, 'generating alignment diffs'):
        # RGB: reordered recon mesh vs spectral RGB retexture.
        run_container([
            'rt_reorder_texture',
            '-i', str(reordered_mesh),
            '-o', str(pgs_rgb_render),
            '--projection', 'camera',
            '--camera-file', str(camera_file),
        ], container=rt_container, overlay=rt_overlay)
        run_container([
            'convert',
            str(pgs_rgb_render), str(rgb_mesh.with_suffix('.tif')),
            '-compose', 'difference', '-composite', '-auto-level',
            str(rgb_diff),
        ], container=rt_container, overlay=rt_overlay)
        # IR: recon IR940 mesh vs the canonical IR1050 retexture.
        run_container([
            'rt_reorder_texture',
            '-i', str(recon_ir940_mesh),
            '-o', str(pgs_ir_render),
            '--projection', 'camera',
            '--camera-file', str(camera_file),
        ], container=rt_container, overlay=rt_overlay)
        run_container([
            'convert',
            str(pgs_ir_render), str(canonical_ir_mesh.with_suffix('.tif')),
            '-compose', 'difference', '-composite', '-auto-level',
            str(ir_diff),
        ], container=rt_container, overlay=rt_overlay)

    # Package intermediate files: the extracted scene, the calibration, the
    # camera file, and the from-camera renders. The textured meshes + diffs
    # ship loose.
    with step(logger, 'packaging intermediate files'):
        run(['tar',
             '-czf', str(working_dir / 'intermediate.tar.gz'),
             '-C', str(working_dir),
             'recon', 'calibrate',
             camera_file.name,
             pgs_rgb_render.name,
             pgs_ir_render.name,
             '--remove-files',
             ])

    # Finalize dataset metadata: hash outputs, set complete=true.
    logger.info('finalizing dataset metadata')
    outputs = {
        'spectral_rgb_mesh': pipeline_meta.file_entry(
            rgb_mesh, working_dir),
        'spectral_ir_meshes': pipeline_meta.file_entries(
            spectral_ir_meshes, working_dir),
        'rgb_alignment_diff': pipeline_meta.file_entry(
            rgb_diff, working_dir),
        'ir_alignment_diff': pipeline_meta.file_entry(
            ir_diff, working_dir),
        'intermediate_archive': pipeline_meta.file_entry(
            working_dir / 'intermediate.tar.gz', working_dir),
    }
    pipeline_meta.finalize(working_dir, job_metadata, outputs)

    # Copy to the processed directory, then drop the working directory
    publish_dataset(working_dir, processed_dir, logger)

    # Report total processing time
    job_duration = timedelta_str(dt.now(tz.utc) - job_start)
    logger.info(f'job complete ({job_duration})')


if __name__ == '__main__':
    from hercdb_status import report_stage
    with report_stage('REG'):
        main()
