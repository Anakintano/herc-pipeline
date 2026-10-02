#!/usr/bin/env python3
#SBATCH --mail-type=END
#SBATCH --job-name=pipeline-webify
#SBATCH --output=logs/pipeline-webify_%A_out.txt
#SBATCH --time=1:00:00

import argparse
import logging
import re
import sys
from datetime import datetime as dt, timezone as tz
from pathlib import Path
from typing import Optional, Sequence
import json

from educelab.hpc.lmod import module
from educelab.hpc.local import run
from educelab.hpc.perf import timedelta_str
from educelab.hpc.slurm import add_cwd_to_path

# add cwd to path so the local cluster/common modules import under slurm
add_cwd_to_path()
from cluster import load_profile
from common import (Layout, PROCESSED_TYPE_WEB,
                    SLURM_JOB_ID, SLURM_NODE_NAME, UBER_JOB_ID, setup_logging,
                    log_container, find_n, require_n, resolve_container,
                    resolve_overlay, run_container, step,
                    publish as publish_dataset)
from pipeline_spectral import ENHANCEMENT_PASSES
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

# Hardcoded image-derivative parameters. Recorded in the dataset metadata as
# part of parameters.processing for forensic transparency.
#
# These are web/preview derivatives only; full-resolution, full-bit-depth
# masters live in the upstream spectral dataset and are distributed separately.
# 'full' is retained at web quality so the group can share a full-size JPEG with
# media without pulling the TIFF master. The rest form a small preview ladder:
# 2048 (lightbox), 1024 (inline embed), 640 (thumbnail).
IMAGE_RESOLUTIONS = ['full', 2048, 1024, 640]
IMAGE_QUALITY = 95
PREPPY_ARGS = ['--keep-tmp']

# Scene units for the object manifest. Recon autoscales the reconstruction to
# real-world centimeters via the MVG sample-square (pgs-recon --mvg-autoscale),
# so the delivered geometry is in cm — matching preppy's default scene unit.
MESH_UNITS = 'cm'

# The reordered IR940 texture in the PGS dataset: the 940 nm band as one flat
# ortho image, at the resolution its retexture atlas carries
# (pipeline_recon.stage_finish).
IR940_ORTHO_GLOB = '*_IR940_reordered.tif'

# Credit / copyright line stamped into every object manifest.
CREDIT = '(c) University of Kentucky. All rights reserved.'

# No-data back-fill color, applied to the default (color) variant only. The
# spectral and PGS retextures fill unprojected texels with pure black
# (pgs-retexture --empty-color 0); declaring that as the no-data color makes
# preppy dilate the nearest chart pixels over those black edges before KTX2
# encoding, so mipmaps don't bleed black into the atlas. Applied to color alone:
# on the analytical IR passes (IR1050 FE*, PGS IR940) a legitimately-black texel
# carries carbon/ink signal that must not be dilated over, so those variants
# keep their raw atlas.
RGB_NODATA_FILL = '#000000'

# Whether the finished dataset is moved out of the working directory into the
# processed tree. On for every real run; --no-publish is for looking at a test
# build, where what you want -- the glb variants, the object manifest, the JPEG
# ladder -- is easier to reach where it was made than in the processed tree, and
# a throwaway derivative set has no business being published at all.
PUBLISH_DEFAULT = True

_PUBLISH_FLAG_TOKENS = {'--publish': True, '--no-publish': False}


def publishes(flags: Sequence[str] = ()) -> bool:
    """Whether a run with these flags publishes its dataset, per --no-publish.

    Lets the submitter learn from an operator's stage flags that there will be
    nothing at the published path for an archive transfer to send, without
    running the job first. The last token wins, as argparse would have it.

    The twin of `pipeline_registration.publishes()`; this script takes no `--`
    either, so every flag it is handed is its own.
    """
    publish = PUBLISH_DEFAULT
    for token in flags:
        if token in _PUBLISH_FLAG_TOKENS:
            publish = _PUBLISH_FLAG_TOKENS[token]
    return publish


# The '_webify_<timestamp>' the submitter appends to the pipeline name when it
# builds the job name (submit_webify_pipeline.queue_pipeline).
_JOB_NAME_SUFFIX = re.compile(r'_webify_\d{8}_\d{6}$')

# The '_<stage>_<timestamp>' every submitter appends when it names a dataset
# directory (submit_uber_pipeline.py: '{pipeline_name}_{suffix}_{ts}').
_DATASET_SUFFIX = re.compile(r'_[A-Za-z0-9]+_\d{8}_\d{6}$')


def pipeline_name_from_dataset(dataset_name: str) -> str:
    """The pipeline name a parent dataset directory was built from.

    'PHerc0010Cr01_reg_20240103_000000' -> 'PHerc0010Cr01'. Splitting on the
    first underscore instead truncated the names that legitimately carry one
    ('PHercParis_2Cr01' -> 'PHercParis'), which published the run beside its
    parent rather than under the same object. A name in some other shape is
    handed back whole, since there is no suffix to be sure of dropping.
    """
    return _DATASET_SUFFIX.sub('', dataset_name)


def object_id_from_job_name(job_name: str) -> str:
    """The preppy object id for a run publishing under `job_name`.

    Taken from the dataset name rather than the display titles so the id carries
    the submitter's zero padding: 'PHerc0010Cr01', not the 'PHerc10Cr1' that
    'P.Herc. 10' + 'Cr. 1' reduces to. The titles are operator-editable and
    unpadded by design, and an id built from them drifted from the directory the
    dataset sits in.

    Underscores survive, since a pipeline name legitimately carries them
    ('PHercParis_2', 'PHerc0021Cr1_Fackelmann'); anything else a freeform --name
    might hold does not.
    """
    return re.sub(r'[^A-Za-z0-9_]', '', _JOB_NAME_SUFFIX.sub('', job_name))


def find_ir940_ortho(pgs_dir: Path, logger) -> Optional[Path]:
    """The reordered IR940 texture in a PGS dataset, or None if it has none.

    The one optional input this stage takes. The recon stage only began writing
    the image at pipeline 2.2.0, and a web dataset built from an older PGS
    parent is a perfectly good one with a shorter image ladder -- requiring it
    would instead make every earlier reconstruction unwebifiable without
    re-running the whole recon.

    More than one is a miss rather than a pick: two reordered textures in a
    dataset means something upstream is not what this stage thinks it is, and
    silently deploying whichever sorted first would bury that.
    """
    found, msg = find_n(pgs_dir, IR940_ORTHO_GLOB)
    if found is None:
        logger.warning(f'no reordered IR940 texture in {pgs_dir} ({msg}); the '
                       f'PGS dataset predates pipeline 2.2.0 -- deploying '
                       f'without the IR940 image ladder')
    return found


def _build_format_args(jpg_dir: Path):
    """Build the ImageMagick `convert` operator list for the multi-resolution
    derivative ladder. Driven by IMAGE_RESOLUTIONS / IMAGE_QUALITY so the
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
    parser.add_argument('--pgs-dir', required=True, type=str,
                        help='Path to processed PGS dataset (source of the '
                             'PGS IR940 mesh variant)')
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
    env_args.add_argument('--working-root', type=Path, default=_LAYOUT.working_dir)
    # Passed explicitly by the submitter (see pipeline_recon.py's note): the flat
    # default is the standalone-run fallback, not where the pipeline publishes.
    env_args.add_argument('--processed-root', type=Path,
                          default=_LAYOUT.processed_dir(PROCESSED_TYPE_WEB))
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
    cnt_args.add_argument('--prep-container', type=Path, default=None,
                          help='preppy container (default: newest preppy*.sif '
                               'in the containers dir)')
    cnt_args.add_argument('--overlay-root', type=Path, default=_PROFILE.overlay_dir)
    args = parser.parse_args()

    # set up logging
    setup_logging(args.log_level)
    logger = logging.getLogger('pipeline-webify')

    # setup job
    spec_dir = Path(args.spec_dir) / 'Processed'
    reg_dir = Path(args.reg_dir)
    pgs_dir = Path(args.pgs_dir)
    job_start = dt.now(tz.utc)
    if args.name is not None:
        job_name = args.name
    else:
        dir_name = pipeline_name_from_dataset(reg_dir.name)
        job_name = f'{dir_name}_webify_{job_start.strftime("%Y%m%d_%H%M%S")}'
    object_id = object_id_from_job_name(job_name)
    working_dir = args.working_root / job_name
    processed_dir = args.processed_root / job_name
    voyager_dir = working_dir / 'voyager'
    jpg_dir = working_dir / 'jpg'

    # containers and overlays
    prep_container = args.prep_container or resolve_container(
        'preppy', _PROFILE.containers_dir)

    prep_overlay = resolve_overlay(prep_container, args.overlay_root)

    # report job info
    logger.info(f'object id: {object_id}')
    logger.info(f'job name: {job_name}'
                f'{f" ({UBER_JOB_ID})" if UBER_JOB_ID is not None else ""}')
    logger.info(f'spectral dataset directory: {str(spec_dir)}')
    logger.info(f'registration dataset directory: {str(reg_dir)}')
    logger.info(f'pgs dataset directory: {str(pgs_dir)}')
    logger.info(f'working directory: {str(working_dir)}')
    logger.info(f'processed directory: {str(processed_dir)}')
    logger.info(f'node: {SLURM_NODE_NAME}, slurm job id: {SLURM_JOB_ID}')
    log_container(logger, 'preppy', prep_container, prep_overlay)

    # load apptainer
    logger.info('loading apptainer')
    module('load', *_PROFILE.apptainer_modules)

    # set up working directories
    for d in working_dir, voyager_dir, jpg_dir:
        d.mkdir(exist_ok=True, parents=True)

    # Initialize dataset metadata: read both parents, verify sample
    # consistency, write the dataset record.
    logger.info('initializing dataset metadata')
    spec_parent_dir = Path(args.spec_dir)
    spec_parent = pipeline_meta.build_parent_entry(
        'spectral', spec_parent_dir,
        pipeline_meta.DATASET_TYPE_SPECTRAL_PROCESSED)
    reg_parent = pipeline_meta.build_parent_entry(
        'registration', reg_dir, pipeline_meta.DATASET_TYPE_REGISTRATION)
    pgs_parent = pipeline_meta.build_parent_entry(
        'pgs', pgs_dir, pipeline_meta.DATASET_TYPE_PGS_PROCESSED)
    parent_samples = {
        'registration': pipeline_meta.get_parent_sample(reg_dir),
        'spectral': pipeline_meta.get_parent_sample(spec_parent_dir),
        'pgs': pipeline_meta.get_parent_sample(pgs_dir),
    }
    canonical_sample = pipeline_meta.verify_sample_consistency(
        parent_samples, override=args.skip_uuid_mismatch)
    overrides = ['skip_uuid_mismatch'] if args.skip_uuid_mismatch else []
    containers_meta = [
        pipeline_meta.container_entry(
            'preppy', prep_container, prep_overlay),
    ]
    processing_params = {
        'group_title': args.group_title,
        'item_title': args.item_title,
        'object_id': object_id,
        'skip_uuid_mismatch': args.skip_uuid_mismatch,
        'image_resolutions': list(IMAGE_RESOLUTIONS),
        'image_quality': IMAGE_QUALITY,
        'preppy_args': list(PREPPY_ARGS),
        'mesh_units': MESH_UNITS,
        'rgb_nodata_fill': RGB_NODATA_FILL,
    }
    job_metadata = pipeline_meta.initial_metadata(
        dataset_type=pipeline_meta.DATASET_TYPE_WEB,
        pipeline_name='pipeline_webify',
        parents=[spec_parent, reg_parent, pgs_parent],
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

    # get list of mesh files from processed directory
    # '*_CIELAB.obj' and not the old '*RGB.obj': registration now also emits an
    # 8-bit '*_sRGB.obj' convenience mesh, which the old glob would match -- and
    # with cnt=1 that is a hard failure rather than a wrong pick, but either way
    # the web derivatives must come off the 16bpc CIELab master. Converting Lab
    # to sRGB once, here, from full depth is the whole reason this stage exists;
    # sourcing the already-quantized sRGB atlas would stack a second generation
    # of loss under preppy's KTX2 encode for no gain.
    cielab_mesh = require_n(reg_dir, '*_CIELAB.obj', logger=logger)
    # Every IR1050 enhancement-pass mesh (FE1..FEn, one per
    # pipeline_spectral.ENHANCEMENT_PASSES entry); each becomes its own variant.
    ir_meshes = sorted(require_n(reg_dir, '*IR1050_FE*.obj',
                                 cnt=len(ENHANCEMENT_PASSES), logger=logger))
    # The PGS-native 940 nm mesh (photometric-stereo geometry retextured from the
    # 940 nm band by the recon/PGS stage) — surfaced as its own variant.
    ir940_mesh = require_n(pgs_dir, '*_IR940.obj', logger=logger)
    rgb_img = require_n(spec_dir, '*_PSC.tif', logger=logger)
    # 2D image ladder from the spectral dataset: only the 1050 nm IR band (the
    # meshed wavelength) across its enhancement passes (FE1..FEn). The spectral
    # 940 nm band is surfaced on the web as a 3D mesh variant (above) and gets
    # no flat-image ladder; the 940 nm image deployed below is the PGS one.
    ir_imgs = require_n(spec_dir, '*M1050IR*_FE*.tif',
                        cnt=len(ENHANCEMENT_PASSES), logger=logger)
    # The PGS rig's 940 nm band as a flat image. Optional, and the only input
    # here that is -- see find_ir940_ortho.
    ir940_ortho = find_ir940_ortho(pgs_dir, logger)

    # generate multiscale images
    with step(logger, 'generating web versions of image files'):
        formats = _build_format_args(jpg_dir)
        logger.info(f' - {rgb_img.name}')
        run_container([
            'convert', str(rgb_img), '-quiet', '-colorspace', 'sRGB', *formats
        ], container=prep_container, overlay=prep_overlay)
        for ir_img in ir_imgs:
            logger.info(f' - {ir_img.name}')
            run_container([
                'convert', str(ir_img), '-quiet', *formats
            ], container=prep_container, overlay=prep_overlay)
        # No -colorspace: this one is already the 8-bit band the retexture was
        # built from, as are the spectral IR images above. Only the CIELab
        # colour master needs converting.
        if ir940_ortho is not None:
            logger.info(f' - {ir940_ortho.name}')
            run_container([
                'convert', str(ir940_ortho), '-quiet', *formats
            ], container=prep_container, overlay=prep_overlay)

    # write preppy batch file
    with step(logger, 'writing prep batch file'):
        # preppy consumes a flat array of objects, each with a flat variants[]
        # (one self-contained glb per variant, one manifest per object). The
        # color and IR meshes are variants of a single object so the viewer
        # toggles between them with the camera fixed. Color is the default
        # variant, and keeps the 'rgb' suffix/label it has always had: that is
        # what it is by the time preppy has encoded it, and the published
        # variant names are a stable web contract. The id/prefix those names are
        # built on comes from the dataset name, not the display titles -- see
        # object_id_from_job_name.
        variants = [
            {
                'suffix': 'rgb',
                'label': 'Spectral RGB',
                'obj': str(cielab_mesh),
                'default': True,
                'nodataFill': RGB_NODATA_FILL,
            },
        ]
        for mesh in ir_meshes:
            match = re.search(r'FE\d+', mesh.stem)
            fe = match.group(0) if match else mesh.stem
            variants.append({
                'suffix': f'ir1050_{fe.lower()}',
                'label': f'IR 1050 ({fe})',
                'obj': str(mesh),
            })
        variants.append({
            'suffix': 'pgs_ir940',
            'label': 'PGS IR 940',
            'obj': str(ir940_mesh),
        })
        prep_meta = [
            {
                'id': object_id,
                'prefix': object_id,
                'title': f'{args.group_title}, {args.item_title}',
                'inventory': args.group_title,
                'credit': CREDIT,
                'units': MESH_UNITS,
                'variants': variants,
            }
        ]
        prep_meta_file = voyager_dir / 'preppy.json'
        with prep_meta_file.open('w') as f:
            json.dump(prep_meta, f)

    # generate web versions
    with step(logger, 'generating web versions of mesh files'):
        run_container([
            'preppy',
            '-i', str(prep_meta_file),
            '-o', str(voyager_dir),
            *PREPPY_ARGS,
        ], container=prep_container, overlay=prep_overlay)

    # package intermediate files
    with step(logger, 'packaging intermediate files'):
        run(['tar',
             '-czf', str(working_dir / 'intermediate.tar.gz'),
             '-C', str(working_dir),
             'voyager/tmp',
             'voyager/preppy.json',
             '--remove-files',
             ])

    # Finalize dataset metadata: hash outputs, set complete=true.
    logger.info('finalizing dataset metadata')
    # Recorded here rather than with the rest of the processing parameters: the
    # record is opened before the parents are globbed, and this is the one
    # parameter that is not settled until they have been. It says a missing
    # IR940 ladder was the parent's age and not a conversion that failed.
    job_metadata['parameters']['processing']['ir940_ortho_ladder'] = (
        ir940_ortho is not None)
    jpg_files = sorted(jpg_dir.glob('*.jpg'))
    outputs = {
        'voyager_package': pipeline_meta.directory_entries(
            voyager_dir, working_dir),
        'web_jpgs': pipeline_meta.file_entries(jpg_files, working_dir),
        'intermediate_archive': pipeline_meta.file_entry(
            working_dir / 'intermediate.tar.gz', working_dir),
    }
    pipeline_meta.finalize(working_dir, job_metadata, outputs)

    # Copy to the processed directory, then drop the working directory.
    # --no-publish stops here instead: the dataset is finished either way -- the
    # metadata record was closed above -- it just isn't anywhere anything else
    # can read, which is the point when you want to look at the derivatives
    # before they are published.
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
    with report_stage('WEB'):
        main()
