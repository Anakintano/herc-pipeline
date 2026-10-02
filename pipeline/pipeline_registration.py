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

# The cluster this job is running on, resolved from $EL_CLUSTER -- which the
# submitter pinned with cluster.export_cluster() and `sbatch --export=ALL`
# forwarded. Stage jobs deliberately take no --cluster: the environment is
# authoritative about the cluster, the submitter is authoritative about paths
# (it passes --processed-root), so the two cannot disagree. Resolved here as a
# value rather than read from module constants, which used to snapshot whichever
# profile was active when `common` was imported.
_PROFILE = load_profile()
_LAYOUT = Layout(_PROFILE)

# The measured spectral camera: MegaVision E7 intrinsics (fx = fy = 21700.2,
# stable to 0.004% over three years of captures) plus the generic prior pose
# that pgs-localize converged from on all twelve measured datasets. Supplying a
# whole camera is what sends resection down P3P rather than letting DLT estimate
# a degenerate intrinsic -- and a degenerate focal is silent here, because at
# this rig's near-fronto-parallel geometry it is absorbed into standoff to four
# significant figures and leaves a clean residual.
#
# Read from the cluster's configs dir, beside pgs-recon's own default config
# (`pipeline_recon.PGS_CONFIG_FILE`), so the two files the pipeline reads from
# there are deployed and updated the same way -- see NEW_CLUSTER_SETUP.md's
# "Move required files into place". A cluster it was never copied to fails at
# submission rather than in the job; see
# `submit_registration_pipeline._camera_file_problem()`.
#
# It is emphatically NOT resolved relative to this script. `sbatch` is handed
# the script, so SLURM copies it into the spool directory and runs the copy:
# `__file__` in a queued job names something like
# /var/spool/slurmd/job12345/slurm_script, with no `configs/` beside it. That is
# the same reason `add_cwd_to_path()` is called above -- the sibling modules are
# unreachable by `__file__` too, and the submit directory is what actually
# points at the checkout. A bundled default here could never have worked in a
# queued job; nothing caught it because no REG stage has run in production yet.
#
# --camera overrides it, which is how a re-measurement is tried before being
# deployed. The cost of deploying rather than bundling is that re-measuring the
# rig becomes a deployment as well as a commit, and a cluster left behind keeps
# registering against a stale camera. Each run records `camera_file_contents` in
# full, so which camera solved a given dataset stays answerable regardless.
SPECTRAL_CAMERA_NAME = 'spectral_camera.txt'
SPECTRAL_CAMERA_FILE = _PROFILE.configs_dir / SPECTRAL_CAMERA_NAME

# The master copy, versioned with the code: what gets deployed to `configs_dir`,
# and what the tests read to check the measured constants are well-formed and
# agree with DEFAULT_EXPECTED_STANDOFF below.
#
# `__file__` is sound here and not above because nothing in a queued job reads
# this -- only the test suite and anything that *imports* this module, both of
# which run from the checkout, where `__file__` is the real path. (That is also
# why `cluster.BUNDLED_CONFIG` and `metadata.git_info()` are fine: an imported
# module is never the file SLURM copied.) A job falling back here would hide a
# missing or stale deployment, so no run reads it.
BUNDLED_SPECTRAL_CAMERA_FILE = (Path(__file__).resolve().parent / 'configs'
                                / SPECTRAL_CAMERA_NAME)

# Expected camera-to-scene standoff in centimetres, and how far the solved value
# may sit from it before the gate trips. The tolerance is the REVIEW threshold;
# pgs-localize FAILS the row at twice it, so 1.5 here means review beyond 1.5 cm
# and fail beyond 3.0 cm -- wider than the 1/2 cm that section 12 of the workplan
# calibrated against the corpus, which measured Z rigid to sd 0.395 cm.
#
# This is the only gate independent of the correspondence set, which is what
# makes it the one that catches a frame error or a degenerate focal -- both of
# which produce a bit-identical clean residual and sail through every other row.
# The pipeline therefore always passes it: pgs-localize leaves the gate `unset`
# when no expected value is given, and an unset gate is not a pass.
#
# It restates the standoff already implicit in SPECTRAL_CAMERA_FILE's prior pose
# (whose world-to-camera t_z is 154.16), because pgs-localize takes the two
# separately. Re-measure both together.
DEFAULT_EXPECTED_STANDOFF = 154.2
DEFAULT_STANDOFF_TOLERANCE = 1.5

# Query band for the localization. Render-and-match needs the query and the mesh
# to be the same modality: pgs-localize renders <stem>_IR940.obj and matches that
# render against this image, so the RGB PSC composite -- what the old sparse path
# used -- is the wrong input however well it images the sample.
#
# `_FN` and not one of the `_FE*` enhancements: those are tone-mapped variants,
# and the measured 1.81-2.53 px held-out band was established on `_FN`.
REG_BAND_PATTERN = '*MB940IR_*_FN.tif'

# Whether the finished dataset is moved out of the working directory into the
# processed tree. On for every real run; --no-publish is for inspecting a test
# registration where it was built -- the pgs-localize report, the QA renders and
# the alignment diffs, loose beside the meshes. It does not hold back the
# intermediates: those are packed into intermediate.tar.gz either way.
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

# Gate rows in pgs-localize's report, and what the pipeline does with each.
# `unset` is not a pass -- it means the gate had nothing to judge, which for the
# standoff row means the pipeline failed to supply an expected value and is a
# configuration error here rather than a result about the data.
# Mesh Z extent, min/max, over the twelve datasets the standoff expectation was
# validated on. Outside it the expectation is untested rather than wrong -- a
# taller sample sits its scene origin higher, and no data bounds that -- so a
# failed standoff row is downgraded to review.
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

    # The standoff row first and by name. It is the one gate that can be `unset`
    # through a pipeline mistake rather than a data problem, and reporting that
    # as a generic gate failure would send someone looking at the sample. A row
    # that is missing entirely is the same thing wearing another hat -- a tool
    # that never judged the distance -- and must not read as a pass either.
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
    # The localization query. Solved from the native 940 band against the 940
    # mesh; every band is then retextured through that one camera, which they
    # share because the spectral capture does not move between them -- measured
    # at a 0.17-0.23 px median offset between the 940 and 1050 frames.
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

    # working paths. The report and the QA render ship loose beside the alignment
    # diffs rather than into intermediate.tar.gz: they are the same category of
    # thing, and a frame error moves no residual, so the render is the only
    # artifact that can catch one -- burying it in a tarball defeats it.
    recon_dir = working_dir / 'recon'
    calib_dir = working_dir / 'calibrate'
    camera_file = working_dir / f'{out_stem}_spectral_camera_calib.txt'
    localize_report = working_dir / f'{out_stem}_localize_report.json'
    localize_qa = working_dir / f'{out_stem}_localize_qa.png'
    # _CIELAB, not _RGB: the texture is the untouched spectral master, which is a
    # CIELab TIFF (untagged, so D50). The name used to say RGB and was simply
    # wrong about the colorspace -- and now has to be right, because _sRGB sits
    # beside it and the two differ in exactly that.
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
    # The camera file's *contents*, not just its path. It is the whole intrinsic
    # this registration rests on, it is bundled with the code rather than derived
    # per dataset, and a path alone points at a file that may have been
    # re-measured since -- so the record has to carry what this run was actually
    # handed.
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

    # Pull the recon manifest out of the archive. That is now the whole of it.
    #
    # The manifest is matched by wildcard rather than named: pgs-recon 2.0 renamed
    # it `pgs-recon.json` and an older archive carries `metadata.json`, so a
    # root-anchored `*.json` takes whichever is there where naming both would make
    # tar fail on the absent one.
    #
    # What used to come out and no longer does: `mvg` (~2.2 GB of .feat/.desc
    # regions), the centering transform, and the recon's own textured mesh. The
    # mesh backend reads none of them -- it renders <stem>_IR940.obj, which ships
    # loose -- and pgs-retexture in --calibration mode needs nothing from
    # --recon-dir but this manifest. Dropping the regions extraction is the main
    # operational win of the change, and it also makes the pipeline independent of
    # whether regions survive archiving at all, which is an open question.
    #
    # The manifest's textured-mesh entry is no longer checked either: it was a
    # proxy for "the reconstruction finished texturing", and requiring
    # *_IR940.obj and *_centered.obj above already answers that directly.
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

    # Localize the spectral camera by rendering the IR940 mesh and matching that
    # render against the native 940 band.
    #
    # Mesh-only, so no --input-scene/--matches-dir and no --sfm-transform: the
    # mesh is already in the centered frame the pose is wanted in, and there is no
    # scene to move into it. Chaining a sparse resection on top would move the
    # solved pose by about 0.15 mm, against a measured accuracy floor of ~150 um
    # that is set by the reconstruction rather than the camera -- it is not worth
    # the regions extraction it costs.
    #
    # --expected-standoff is not optional. See DEFAULT_EXPECTED_STANDOFF.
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

    # Retexture the centered mesh from each spectral modality, reusing the one
    # calibration for every band. The calibration records the 940 band as its
    # view, but that is provenance only: in --calibration mode pgs-retexture
    # textures from the single image given by -i, whatever it is named.
    #
    # The color band is retextured twice, from the same image through the same
    # calibration, differing only in what the atlas is written as.
    #
    # _CIELAB is the master deliverable and takes no --convert-texture: its atlas
    # is the spectral master untouched, 16bpc CIELab, which is what anyone
    # measuring off this mesh needs and the only version from which the others
    # can still be derived. The alignment diffs below resolve its texture by
    # suffix, so it is also the one that must stay a .tif.
    #
    # _sRGB is the same geometry with an 8-bit sRGB atlas, and exists because a
    # 16bpc CIELab TIFF does not open in MeshLab or Blender -- the master is
    # correct and unreadable to most of the people we hand it to. It is a
    # convenience, never the reference: nothing downstream measures off it, and
    # `pipeline_webify` deliberately still builds its web derivatives from the
    # CIELab master so the Lab->sRGB conversion happens once, from full depth,
    # rather than being inherited from this already-quantized atlas.
    #
    # --convert-texture takes no parameters and there is nothing to tune here:
    # pgs_recon.utils.images.prepare_8bit_image writes `{stem}.jpg` at a
    # hardcoded quality=100, and project_texture_mesh then copies it beside the
    # mesh as `{mesh stem}.jpg`. Note that quality=100 is *not* artifact-free:
    # imageio's writer still defaults to 4:2:0 chroma subsampling, so the atlas
    # carries full luma and half-resolution chroma. That is invisible on these
    # largely achromatic surfaces and is not controllable from the CLI -- fixing
    # it means `subsampling=0` (or a lossless format) upstream in pgs-recon.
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
    # Both halves of --qa-render: the render at the solved pose, and the
    # difference against the query that pgs-localize writes as a `_diff`-suffixed
    # sibling of the path it was given. That second name is derived rather than
    # stated, and it is the one artifact here nothing downstream consumes -- so a
    # missing one is a warning, not a `stat` traceback that fails an otherwise
    # finished job at its last step.
    qa_renders = []
    for path in (localize_qa,
                 localize_qa.with_name(
                     f'{localize_qa.stem}_diff{localize_qa.suffix}')):
        if path.exists():
            qa_renders.append(path)
        else:
            logger.warning(f'pgs-localize QA render not found at {path}; '
                           f'not recorded')
    # Each mesh's `.mtl` and texture go in beside it. These retextures are
    # projective-UV, so each is a single atlas at a name derived from the mesh --
    # but that is a property of this path, not something a reader should have to
    # know, and the CIELab master's `.tif` is the file anyone measures off.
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

    # Copy to the processed directory, then drop the working directory.
    # --no-publish stops here instead: the dataset is finished either way -- the
    # metadata record was closed above -- it just isn't anywhere anything else
    # can read, which is the point when you want to look it over in place.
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
