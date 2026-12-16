#!/usr/bin/env python3
#SBATCH --mail-type=END
#SBATCH --job-name=pipeline-register
#SBATCH --output=logs/pipeline-register_%A_out.txt
#SBATCH --time=2:00:00

import argparse
import json
import logging
import sys
from datetime import datetime as dt, timezone as tz
from pathlib import Path
from typing import Optional, Sequence

from educelab.hpc.lmod import module
from educelab.hpc.local import run
from educelab.hpc.perf import timedelta_str
from educelab.hpc.slurm import add_cwd_to_path

# add cwd to path so the local cluster/common modules import under slurm
add_cwd_to_path()
from cluster import load_profile
from common import (Layout, PROCESSED_TYPE_REG,
                    SLURM_JOB_ID, SLURM_NODE_NAME, UBER_JOB_ID, setup_logging,
                    log_container, require_n, resolve_container, resolve_overlay,
                    run_container, step, publish as publish_dataset)
import metadata as pipeline_meta

# The cluster this job runs on, from the $EL_CLUSTER the submitter pinned. Stage
# jobs take no --cluster, so they can't disagree with it.
_PROFILE = load_profile()
_LAYOUT = Layout(_PROFILE)

# The measured spectral camera (intrinsics plus a prior pose), read from the
# cluster's configs dir. Not relative to `__file__`: SLURM runs a spooled copy
# of this script with no `configs/` beside it. --camera overrides it.
SPECTRAL_CAMERA_NAME = 'spectral_camera.txt'
SPECTRAL_CAMERA_FILE = _PROFILE.configs_dir / SPECTRAL_CAMERA_NAME

# The master copy to deploy to `configs_dir`, also read by the tests. No run
# falls back to it, since that would hide a stale deployment.
BUNDLED_SPECTRAL_CAMERA_FILE = (Path(__file__).resolve().parent / 'configs'
                                / SPECTRAL_CAMERA_NAME)

# Expected camera distance in cm, and the tolerance: review beyond it, fail
# beyond twice it. The only gate that catches a frame error or bad focal length.
# Re-measure together with the camera file's prior pose.
DEFAULT_EXPECTED_STANDOFF = 154.2
DEFAULT_STANDOFF_TOLERANCE = 1.5

# pgs-localize matches this against a render of the IR940 mesh, so it must be
# the 940 band, not RGB. `_FN` rather than `_FE*`, which are tone-mapped.
REG_BAND_PATTERN = '*MB940IR_*_FN.tif'

# Whether the dataset is moved into the processed tree. --no-publish is for
# inspecting a test registration where it was built.
PUBLISH_DEFAULT = True

_PUBLISH_FLAG_TOKENS = {'--publish': True, '--no-publish': False}


def publishes(flags: Sequence[str] = ()) -> bool:
    """Whether a run with these flags publishes its dataset, per --no-publish.

    Lets the submitter learn from an operator's stage flags that there will be
    nothing at the published path for an archive transfer to send, without
    running the job first. The last token wins, as argparse would have it.

    The twin of `pipeline_recon.publishes()`, minus its passthrough split: this
    script takes no `--`, so every flag it is handed is its own.
    """
    publish = PUBLISH_DEFAULT
    for token in flags:
        if token in _PUBLISH_FLAG_TOKENS:
            publish = _PUBLISH_FLAG_TOKENS[token]
    return publish


def camera_file_problem(profile) -> Optional[str]:
    """Why this cluster's deployed camera file cannot be read, or None.

    Lives here, beside the name and the deployment rule, so every submitter that
    queues a REG stage checks the same file. Composed from the profile the caller
    resolved rather than read off SPECTRAL_CAMERA_FILE: that constant is built
    from the profile snapshotted at import, which predates `--cluster`.
    """
    camera = profile.configs_dir / SPECTRAL_CAMERA_NAME
    if camera.exists():
        return None
    return (f'spectral camera file not found: {camera}. It is deployed to the '
            f'cluster\'s configs dir beside pgs-recon-import-global.txt; copy '
            f'it from this repo\'s pipeline/configs/ (see NEW_CLUSTER_SETUP.md).')

# Enhancement pass used as the target of the IR940-vs-IR1050 alignment diff.
IR_DIFF_ENHANCEMENT = 'FE1'

# Mesh Z extent (cm) over the twelve datasets the expected standoff was
# validated on. Outside it, a failed standoff is downgraded to review.
VALIDATED_MESH_Z_EXTENT_CM = (1.55, 3.85)

GATE_PASS = 'pass'
GATE_REVIEW = 'review'
GATE_FAIL = 'fail'
GATE_UNSET = 'unset'


def read_localize_report(path: Path, logger) -> dict:
    """Load pgs-localize's JSON report, or exit if it is missing or unreadable.

    The report is the gate surface, not the exit status: a failing gate warns and
    still exits 0 (matching pgs-decimate's `budget_exceeded`), so a run that
    produced a wrong camera looks exactly like one that did not until this file
    is read. Its absence therefore means the tool did not get far enough to judge
    its own answer, which is a failure whatever the exit status said.
    """
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as e:
        logger.error(f'could not read the pgs-localize report at {path} ({e}); '
                     f'the report is what says whether the solve is usable, so '
                     f'there is nothing to check the camera against')
        sys.exit(1)


def mesh_z_extent(path: Path, logger) -> Optional[float]:
    """Z range of an OBJ's vertices, or None if it cannot be read."""
    lo = hi = None
    try:
        with path.open(errors='ignore') as f:
            for line in f:
                if not line.startswith('v '):
                    continue
                parts = line.split()
                if len(parts) < 4:
                    continue
                z = float(parts[3])
                lo = z if lo is None or z < lo else lo
                hi = z if hi is None or z > hi else hi
    except (OSError, ValueError) as e:
        logger.warning(f'could not measure the Z extent of {path} ({e})')
        return None
    if lo is None:
        logger.warning(f'no vertices in {path}; cannot measure its Z extent')
        return None
    return hi - lo


def check_localize_gates(report: dict, logger, allow_failure: bool,
                         z_extent: Optional[float] = None) -> None:
    """Log every gate row and stop the job on a failed one.

    Stopping here rather than at the end is deliberate: the five retexture calls
    and two renders below all consume this camera, so a failed gate means an hour
    spent projecting bands through a pose that is known to be wrong, published as
    a complete dataset and then fed to `pipeline_webify`. The measured failures
    this gate exists to catch are not subtle -- production's worst posted a 23 px
    rms and a 17 px systematic bias, which is a handwritten annotation resolving
    as two visibly offset copies.

    `review` is logged and continues: the thresholds are set at roughly 1.5x the
    worst of twelve measured datasets, so a review row is a dataset worth looking
    at rather than one known to be broken.
    """
    gates = report.get('gates') or {}
    if not gates:
        logger.error('pgs-localize report carries no `gates` block; refusing to '
                     'treat an unjudged solve as a passing one')
        sys.exit(1)

    # Standoff first and by name: `unset` or missing means the pipeline never
    # supplied an expected value, not a problem with the sample. It must not
    # read as a pass.
    if gates.get('standoff', GATE_UNSET) == GATE_UNSET:
        logger.error('pgs-localize reported no usable standoff gate (missing or '
                     '`unset`), which means it was given no expected standoff or '
                     'never judged it. That is the only gate independent of the '
                     'correspondence set -- the one that catches a frame error '
                     'or a degenerate focal, both of which leave every other '
                     'gate clean. This is a pipeline configuration error, not a '
                     'result.')
        sys.exit(1)

    lo, hi = VALIDATED_MESH_Z_EXTENT_CM
    if (z_extent is not None and not lo <= z_extent <= hi
            and gates.get('standoff') == GATE_FAIL):
        gates = dict(gates)
        gates['standoff'] = GATE_REVIEW
        logger.warning(
            f'mesh Z extent {z_extent:.3f} cm is outside the {lo}-{hi} cm the '
            f'standoff expectation was validated on, so its failure is '
            f'untested geometry rather than a known-bad solve: downgraded to '
            f'review. Check the QA render before trusting this camera.')

    failed = sorted(k for k, v in gates.items()
                    if k != 'worst' and v == GATE_FAIL)
    review = sorted(k for k, v in gates.items()
                    if k != 'worst' and v == GATE_REVIEW)
    unset = sorted(k for k, v in gates.items()
                   if k != 'worst' and v == GATE_UNSET)

    summary = ', '.join(f'{k} {v}' for k, v in sorted(gates.items())
                        if k != 'worst')
    logger.info(f'localization gates: {summary}')
    for row in unset:
        logger.warning(f'gate `{row}` is unset -- it had nothing to judge, which '
                       f'is not a pass')
    for row in review:
        logger.warning(f'gate `{row}` wants review')

    if not failed:
        return
    message = (f'pgs-localize failed {len(failed)} gate(s): '
               f'{", ".join(failed)}. The solved camera is not usable and every '
               f'retexture below would project through it.')
    if allow_failure:
        logger.warning(f'{message} Continuing anyway (--allow-gate-failure).')
        return
    logger.error(message)
    sys.exit(1)


def measure_localization(report: dict,
                         z_extent: Optional[float] = None) -> dict:
    """Lift the fit statistics out of the report into `measurements`.

    Measured rather than requested, so these sit with the other measurements and
    not beside the flags that asked for them. They are also the only form in
    which a batch question -- did a campaign drift, is one tray material worse --
    is answerable without untarring every dataset, since the report itself ships
    beside the diffs but the numbers are what get aggregated.

    `object_standoff_cm` is the one to watch. It is rigid to ~0.3 mm across the
    corpus while lateral camera position floats by 1.7 cm through the planar
    translation/tilt degeneracy, so it detects a real table move where a lateral
    pose delta only detects the degeneracy.
    """
    heldout = report.get('heldout') or {}
    solve = report.get('solve') or {}
    matches = report.get('matches') or {}
    pose = report.get('pose') or {}
    gates = report.get('gates') or {}
    return {
        'localize_backend': report.get('backend'),
        'localize_k_source': report.get('k_source'),
        'localize_prior_source': report.get('prior_source'),
        'localize_heldout_rms_px': heldout.get('rms_px'),
        'localize_heldout_p99_px': heldout.get('p99_px'),
        'localize_heldout_bias_px': heldout.get('bias_px'),
        'localize_n_inliers': solve.get('n_inliers'),
        'localize_inlier_spread_px_x': solve.get('inlier_spread_px_x'),
        'localize_inlier_spread_px_y': solve.get('inlier_spread_px_y'),
        'localize_similarity_inliers': matches.get('similarity_inliers'),
        'localize_similarity_scale': matches.get('similarity_scale'),
        'localize_passes': solve.get('passes'),
        'object_standoff_cm': pose.get('standoff_cm'),
        'mesh_z_extent_cm': z_extent,
        'localize_gate_worst': gates.get('worst'),
    }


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
    proc_args.add_argument('--camera', type=Path,
                           default=SPECTRAL_CAMERA_FILE,
                           help='Camera file supplying the spectral camera\'s '
                                'measured K and the prior pose. See '
                                'pgs-localize --camera. Default: '
                                'spectral_camera.txt in the cluster\'s configs '
                                'dir.')
    proc_args.add_argument('--expected-standoff', metavar='CM', type=float,
                           default=DEFAULT_EXPECTED_STANDOFF,
                           help='Expected camera-to-scene standoff in cm. This '
                                'is the only gate independent of the '
                                'correspondence set; it is always passed.')
    proc_args.add_argument('--standoff-tolerance', metavar='CM', type=float,
                           default=DEFAULT_STANDOFF_TOLERANCE,
                           help='How far the solved standoff may sit from '
                                '--expected-standoff before the gate fails.')
    proc_args.add_argument('--allow-gate-failure', action='store_true',
                           help='Retexture and publish even when pgs-localize '
                                'fails a quality gate. Use only to inspect a '
                                'known-bad solve; the bands will be projected '
                                'through a camera known to be wrong.')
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
    log_container(logger, 'pgs-recon', pgs_container, pgs_overlay)
    log_container(logger, 'registration-toolkit', rt_container, rt_overlay)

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
    # Solved from the 940 band; every band is then textured through that one
    # camera, since the capture doesn't move between bands.
    ir940_query = require_n(spec_dir, REG_BAND_PATTERN, logger=logger)

    if not args.camera.exists():
        logger.error(f'spectral camera file not found: {args.camera}')
        sys.exit(1)

    logger.info(f'centered mesh: {str(centered_mesh)}')
    logger.info(f'reordered mesh: {str(reordered_mesh)}')
    logger.info(f'recon IR940 mesh: {str(recon_ir940_mesh)}')
    logger.info(f'localization query: {str(ir940_query)}')
    logger.info(f'spectral camera: {str(args.camera)}')
    logger.info(f'color image (CIELab master): {str(rgb_file)}')
    logger.info('IR images:\n - ' + '\n - '.join(str(i) for i in ir_files))

    # The report and QA render ship loose, not in intermediate.tar.gz: the
    # render is the only thing that shows a frame error.
    recon_dir = working_dir / 'recon'
    calib_dir = working_dir / 'calibrate'
    camera_file = working_dir / f'{out_stem}_spectral_camera_calib.txt'
    localize_report = working_dir / f'{out_stem}_localize_report.json'
    localize_qa = working_dir / f'{out_stem}_localize_qa.png'
    # _CIELAB, not _RGB: the texture is the untouched 16-bit CIELab master.
    # _sRGB beside it differs in exactly that.
    cielab_mesh = working_dir / f'{out_stem}_CIELAB.obj'
    srgb_mesh = working_dir / f'{out_stem}_sRGB.obj'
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
    # The camera file's contents, not just its path: the file may be re-measured
    # later, and this registration rests on it.
    processing_params = {
        'output_stem': out_stem,
        'camera_file': str(args.camera),
        'camera_file_contents': args.camera.read_text(),
        'reg_band_pattern': REG_BAND_PATTERN,
        'reg_band': ir940_query.name,
        'expected_standoff_cm': args.expected_standoff,
        'standoff_tolerance_cm': args.standoff_tolerance,
        'ir_diff_enhancement': IR_DIFF_ENHANCEMENT,
        'allow_gate_failure': args.allow_gate_failure,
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
        dataset_uuid=args.dataset_uuid,
    )
    pipeline_meta.write_metadata(working_dir, job_metadata)

    # Only the recon manifest is needed from the archive. Matched by wildcard
    # because pgs-recon 2.0 renamed it, and tar fails on a name that isn't
    # there.
    with step(logger, 'extracting recon manifest from recon archive'):
        recon_dir.mkdir(parents=True, exist_ok=True)
        run(['tar', '-xzf', str(recon_archive), '-C', str(recon_dir),
             '--wildcards', '--no-wildcards-match-slash', '*.json'])
        if pipeline_meta.find_recon_manifest(recon_dir) is None:
            logger.error(f'no pgs-recon manifest in {recon_archive}; expected '
                         f'one of '
                         f'{", ".join(pipeline_meta.RECON_MANIFEST_NAMES)} at '
                         f'its root.')
            sys.exit(1)

    # Match a render of the IR940 mesh against the 940 band. The mesh is already
    # in the frame the pose is wanted in, so no SfM scene is needed.
    # --expected-standoff is required; see DEFAULT_EXPECTED_STANDOFF.
    with step(logger, 'localizing spectral camera'):
        calib_dir.mkdir(parents=True, exist_ok=True)
        calib_json = calib_dir / f'{out_stem}_spectral_calibration.json'
        run_container([
            'pgs-localize',
            '--image', str(ir940_query),
            '--mesh', str(recon_ir940_mesh),
            '--camera', str(args.camera),
            '--expected-standoff', str(args.expected_standoff),
            '--standoff-tolerance', str(args.standoff_tolerance),
            '--output-calibration', str(calib_json),
            '--output-camera', str(camera_file),
            '--report', str(localize_report),
            '--qa-render', str(localize_qa),
        ], container=pgs_container, overlay=pgs_overlay)
        if not calib_json.exists():
            logger.error(f'pgs-localize produced no calibration json at '
                         f'{calib_json}')
            sys.exit(1)
        # Gate on the report, not on the exit status: a failed gate warns and
        # still exits 0. Checked here, before the retextures, because every one
        # of them projects a band through this camera.
        localize = read_localize_report(localize_report, logger)
        z_extent = mesh_z_extent(centered_mesh, logger)
        measured = measure_localization(localize, z_extent)
        # Read defensively: a solve that stopped early still writes a report, and
        # this line must not be what turns a diagnosable failure into a traceback
        # before check_localize_gates gets to say what went wrong.
        logger.info(
            f'held-out rms {measured.get("localize_heldout_rms_px")} px, '
            f'{measured.get("localize_n_inliers")} inliers, '
            f'standoff {measured.get("object_standoff_cm")} cm')
        check_localize_gates(localize, logger, args.allow_gate_failure,
                             z_extent)
        pipeline_meta.record_measurements(job_metadata, measured)

    # Colour is textured twice. _CIELAB is the untouched 16-bit master and must
    # stay a .tif; measure from that. _sRGB is an 8-bit copy for viewers that
    # can't open it, and nothing downstream uses it.
    with step(logger, 'retexturing spectral color (CIELab master)'):
        run_container([
            'pgs-retexture',
            '--calibration', str(calib_json),
            '-i', str(rgb_file),
            '-r', str(recon_dir),
            '--mesh', str(centered_mesh),
            '-o', str(cielab_mesh),
            '--empty-color', '0',
        ], container=pgs_container, overlay=pgs_overlay)

    with step(logger, 'retexturing spectral color (8-bit sRGB)'):
        run_container([
            'pgs-retexture',
            '--calibration', str(calib_json),
            '-i', str(rgb_file),
            '-r', str(recon_dir),
            '--mesh', str(centered_mesh),
            '-o', str(srgb_mesh),
            '--empty-color', '0',
            '--convert-texture',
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
        # Color: reordered recon mesh vs the spectral CIELab retexture.
        run_container([
            'rt_reorder_texture',
            '-i', str(reordered_mesh),
            '-o', str(pgs_rgb_render),
            '--projection', 'camera',
            '--camera-file', str(camera_file),
        ], container=rt_container, overlay=rt_overlay)
        run_container([
            'convert',
            str(pgs_rgb_render), str(cielab_mesh.with_suffix('.tif')),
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
    # The QA render and the `_diff` image pgs-localize writes beside it. Nothing
    # downstream uses the second, so a missing one is only a warning.
    qa_renders = []
    for path in (localize_qa,
                 localize_qa.with_name(
                     f'{localize_qa.stem}_diff{localize_qa.suffix}')):
        if path.exists():
            qa_renders.append(path)
        else:
            logger.warning(f'pgs-localize QA render not found at {path}; '
                           f'not recorded')
    # Each mesh's `.mtl` and texture are listed, so readers don't have to guess
    # names. The CIELab `.tif` is the one to measure from.
    def _sidecars(mesh):
        return pipeline_meta.file_entries(
            pipeline_meta.mesh_sidecars(mesh), working_dir)

    outputs = {
        'spectral_cielab_mesh': pipeline_meta.file_entry(
            cielab_mesh, working_dir),
        'spectral_cielab_mesh_sidecars': _sidecars(cielab_mesh),
        'spectral_srgb_mesh': pipeline_meta.file_entry(
            srgb_mesh, working_dir),
        'spectral_srgb_mesh_sidecars': _sidecars(srgb_mesh),
        'spectral_ir_meshes': pipeline_meta.file_entries(
            spectral_ir_meshes, working_dir),
        'spectral_ir_mesh_sidecars': [e for m in spectral_ir_meshes
                                      for e in _sidecars(m)],
        'rgb_alignment_diff': pipeline_meta.file_entry(
            rgb_diff, working_dir),
        'ir_alignment_diff': pipeline_meta.file_entry(
            ir_diff, working_dir),
        'localize_report': pipeline_meta.file_entry(
            localize_report, working_dir),
        'localize_qa_render': pipeline_meta.file_entries(
            qa_renders, working_dir),
        'intermediate_archive': pipeline_meta.file_entry(
            working_dir / 'intermediate.tar.gz', working_dir),
    }
    pipeline_meta.finalize(working_dir, job_metadata, outputs)

    # Copy to the processed directory, then drop the working one. With
    # --no-publish the finished dataset stays where it was built.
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
    with report_stage('REG'):
        main()
