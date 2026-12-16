"""Submit the registration-only pipeline: stage, 2D->3D registration, archive.

`submit_uber_pipeline.py` with everything but the registration removed; see
`submit_recon_pipeline.py` and `submit_spectral_pipeline.py` for the two halves
that produce what this one consumes. Everything genuinely shared is imported
rather than copied. Every job here is CPU-only, so there is no
`--gpu`/`--gpu-partition`.

What makes this submitter different from the other two is that its inputs are
*processed* datasets -- a published PGS reconstruction and a published spectral
enhancement -- selected with the same picker, against the `PGSProcessed` and
`SpectralProcessed` hercdb types. Two consequences run through the whole file:

* A processed dataset's recorded `path` is already relative to the data root, so
  `common.raw_dataset_path()`'s Dailies shim -- which every other submitter
  applies to its inputs -- must *not* be applied here. `_processed_problem()`
  gates that assumption instead of trusting it.
* The other submitters spot somebody else's config by the dataset key it carries
  (`pgs` is the tell for the spectral one, `spec` for the recon one). That cannot
  work here, because both keys are this submitter's own. The tell is the
  record's `type` instead, which is the check that actually matters: an uber or
  recon config's `pgs` is a *raw* scan, and registering against raw dailies would
  find no mesh and no enhanced bands. So, unlike its siblings, this submitter
  does not run a third of an uber config -- it refuses it, interactively as well
  as headlessly.

Two tri-state flags exist for testing a registration: `--no-archive` (drop the
closing transfer) and `--no-publish` (a `pipeline_registration.py` flag that
leaves the whole working directory in place, and therefore implies
`--no-archive`). Tri-state so that unset defers to a loaded config and a
debugging batch resubmits unchanged.

See README.md's "Cut-down submitters" and "Headless batches".
"""
import argparse
import sys
import uuid
from datetime import datetime as dt, timezone as tz
from html import escape
from pathlib import Path

from prompt_toolkit import print_formatted_text as print_fmt, HTML

from educelab.hpc.slurm import add_cwd_to_path

# add cwd to path so the local cluster/common modules import under slurm
add_cwd_to_path()
import cluster
import metadata as pipeline_meta
# The publish rule lives with the script that applies it, so this submitter can
# never decide a run publishes when the stage job would not -- the same reason
# the recon submitter imports pipeline_recon.
import pipeline_registration
from common import (Layout, REL_PROCESSED_DIR, PROCESSED_TYPE_REG,
                    processed_rel_dir, setup_logging, load_config_file)
from educelab.globus import config as globus_config, login as globus_login
from hercdb_backend import make_backend, add_backend_args, export_client_env
from _hercdb_compat import check_hercdb_version

# The uber submitter owns the shared machinery. Module-qualified for the
# package-internal helpers (leading underscore), imported by name for the rest.
import submit_uber_pipeline as uber
from submit_pipeline import queue_archive, success_status
from submit_uber_pipeline import (PGS_PROCESSED, SPECTRAL_PROCESSED,
                                  build_pipelines, object_name,
                                  print_pipelines, prompt_add_item,
                                  prompt_names, prompt_save_configs,
                                  record_name, run_batch, select_dataset)

# Stages this pipeline knows about, in dependency order. `reg` is the only one
# that produces a dataset; see queue_pipeline() for why it can't be disabled.
STAGE_KEYS = ('staging', 'reg', 'archive')

# Each input's config key, hercdb type and display label. One table, so
# selecting, checking, staging and recording agree.
_INPUTS = (('pgs', PGS_PROCESSED, 'PGS'),
           ('spec', SPECTRAL_PROCESSED, 'Spectral'))

# Keys kept when a saved batch file is reloaded. The job id must be new and run
# options come from the command line. The output path is recorded but never an
# input, as its stage always runs.
_CFG_REQUIRED_KEYS = ('pipeline_name', 'pgs', 'spec', 'group_title',
                      'item_title')
_CFG_OPTIONAL_KEYS = ('artifact_uuid', 'object_name', 'stages')

# Also required, and non-blank, when unattended. Without artifact_uuid the run
# would never be recorded in hercdb. `pgs` and `spec` are checked separately;
# see _processed_problem().
_HEADLESS_REQUIRED_KEYS = ('pipeline_name', 'group_title', 'item_title',
                           'artifact_uuid')
_HEADLESS_DATASET_KEYS = tuple(key for key, _t, _l in _INPUTS)

# No foreign dataset key marks somebody else's config here -- see the module
# docstring. Passed explicitly rather than left to default, because the default
# is `pgs`, which would reject every config this submitter writes.
_HEADLESS_FOREIGN_KEYS = ()

# Containers this pipeline needs. The headless preflight resolves them too, so a
# missing one is refused before anything is queued.
_CONTAINERS = ('pgs-recon', 'registration-toolkit')


def _processed_problem(ds, ds_type, label):
    """Why a dataset record cannot drive this pipeline, or None if it can.

    The two rules that are this submitter's alone; a record that is an object
    with a usable path is assumed, since that much is the shared dataset check in
    `uber.preflight_batch()`.

    `type`, when the record carries one, must be the processed type asked for.
    This is what keeps raw dailies out of the registration job; see the module
    docstring for why the usual uber-config tell can't do it here.

    `path` must be under `Processed/`. A processed dataset's path is
    data-root-relative as hercdb holds it -- it is the `output_path` the
    producing pipeline recorded -- so nothing re-roots it the way
    `common.raw_dataset_path()` re-roots a raw daily. A record following the raw
    convention would stage a path that exists on neither endpoint and hand the
    job a directory that isn't there, two hours after it was queued.

    Checked in that order because a raw record fails both, and which record it is
    is the more useful thing to be told. The path rule is left to catch what it
    alone can: a record of the right type whose path was written the wrong way.
    """
    # Absent rather than wrong is let through: a record that doesn't say what it
    # is predates the type, and the picker already asked hercdb for this type.
    recorded = ds.get('type')
    if recorded and str(recorded) != ds_type:
        return (f'{label} dataset is a {recorded} record, not {ds_type}; this '
                f'pipeline registers published datasets, not raw scans')
    path = str(ds.get('path'))
    if Path(path).parts[:1] != REL_PROCESSED_DIR.parts:
        return (f'{label} dataset path is not under {REL_PROCESSED_DIR}/: '
                f'{path!r}. A processed dataset is recorded relative to the '
                f'data root, unlike a raw one.')
    return None


def _processed_problems(cfgs):
    """`_processed_problem()` over a whole batch file, for the headless preflight.

    Only the rules `uber.preflight_batch()` cannot state. Anything it has already
    reported about a key is skipped here rather than said twice -- a rejection
    listing is read by whoever has to fix the file.
    """
    problems = []
    for i, cfg in enumerate(cfgs if isinstance(cfgs, list) else []):
        if not isinstance(cfg, dict):
            continue
        for key, ds_type, label in _INPUTS:
            ds = cfg.get(key)
            # Everything below this guard is the shared dataset check's to
            # report: missing key, not an object, no path, unusable path.
            if not isinstance(ds, dict):
                continue
            path = ds.get('path')
            if not isinstance(path, str) or not path.strip():
                continue
            if uber._dataset_path_problem(path) is not None:
                continue
            problem = _processed_problem(ds, ds_type, label)
            if problem is not None:
                problems.append(f'{uber._entry_label(i, cfg)}: {problem}')
    return problems


def _camera_file_problem(profile):
    """Why the stage job's default camera file cannot be read, or None.

    Checked at submission for the same reason the containers are: it is deployed
    to the cluster's configs dir rather than shipping with the code (see
    `pipeline_registration.SPECTRAL_CAMERA_FILE`), so a cluster it was never
    copied to has no camera for pgs-localize to resect against -- and the job
    only discovers that after its turn in the queue.

    The rule itself lives with the script that reads the file, so the uber
    submitter -- which queues the same REG stage -- checks the same thing.
    """
    return pipeline_registration.camera_file_problem(profile)


def _with_publish_flag(flags, publish):
    """A reg stage's flags with `--publish`/`--no-publish` stated, or unchanged.

    `publish` is None when the operator didn't pass the flag, leaving whatever the
    config's flags said. The token goes last, which is what makes the command line
    beat one a config already carried: argparse takes the last of a repeated
    option.

    Simpler than the recon submitter's twin, which must keep its token out of the
    pgs-recon passthrough: `pipeline_registration.py` takes no `--`, so there is
    no half of the list this has to avoid.
    """
    flags = list(flags)
    if publish is None:
        return flags
    return [*flags, '--publish' if publish else '--no-publish']


def _reg_stage_problems(cfgs, archive=None, publish=None):
    """What an unattended batch's reg flags say that only this script can read.

    One rule, and without it it is a mid-batch `sys.exit(1)` from
    queue_pipeline() with the entries before it already in the scheduler:
    `--no-publish` means nothing reaches the processed tree, so an archive
    transfer of it would ask Globus for a path that does not exist.

    `archive` and `publish` are applied here exactly as queue_pipeline() applies
    them, so the preflight and the submission cannot read one entry differently;
    None means the flag wasn't passed and the entry decides. Only entries whose
    `flags` survived uber._stages_problems() are checked.
    """
    problems = []
    if not isinstance(cfgs, list):
        return problems
    for i, cfg in enumerate(cfgs):
        if not isinstance(cfg, dict):
            continue
        stages = cfg.get('stages') or {}
        stage = stages.get('reg')
        if stage is None:
            # No stages block, or none for this stage: the same as an empty flag
            # list, which a command-line override still applies to.
            flags = []
        elif not isinstance(stage, dict):
            continue
        else:
            flags = stage.get('flags')
            if not isinstance(flags, list) or not all(isinstance(f, str)
                                                      for f in flags):
                continue
        flags = _with_publish_flag(flags, publish)
        # The entry's own archive stage, which defaults to enabled, unless the
        # command line overrode it.
        archiving = archive
        if archiving is None:
            entry_archive = stages.get('archive')
            archiving = (entry_archive.get('enabled')
                         if isinstance(entry_archive, dict) else True)
        if archiving and not pipeline_registration.publishes(flags):
            problems.append(
                f'{uber._entry_label(i, cfg)}: reg stage flags say '
                f'--no-publish, so nothing will reach the processed tree, but '
                f'the archive stage is enabled and would transfer it. Disable '
                f'the archive stage too (or pass --no-archive), or drop '
                f'--no-publish.')
    return problems


def configure_pipeline(tray):
    """Configure one registration pipeline, or None if the tray has no usable pair."""
    datasets = {}
    for i, (key, ds_type, label) in enumerate(_INPUTS):
        if i:
            print()
        print(f'Selecting processed {label} dataset...')
        datasets[key] = select_dataset(tray, ds_type)

    missing = [label for key, _t, label in _INPUTS if datasets[key] is None]
    if missing:
        # escape(): record_name() is built from free-text hercdb fields, and an
        # unescaped '&' or '<' in one makes HTML() raise mid-batch.
        print_fmt(HTML(f'<ansiyellow>No complete processed '
                       f'{" or ".join(missing)} dataset for '
                       f'{escape(record_name(tray))}; skipping.</ansiyellow>'))
        print()
        return None

    # The picker asked hercdb for these types, so the type rule is a backstop
    # here. The path rule is not: it is the one thing standing between a
    # mis-recorded dataset and a two-hour job with nothing to read.
    for key, ds_type, label in _INPUTS:
        problem = _processed_problem(datasets[key], ds_type, label)
        if problem is not None:
            print_fmt(HTML(f'<ansiyellow>{escape(problem)}; skipping '
                           f'{escape(record_name(tray))}.</ansiyellow>'))
            print()
            return None

    pname, group_title, item_title = prompt_names(tray)

    # pipeline_name also names every file in the dataset; the titles are only
    # labels. object_name is never prompted for: it decides where data lands, so
    # it comes from the tray record.
    return {'pipeline_name': pname, 'object_name': object_name(tray),
            **datasets, 'group_title': group_title,
            'item_title': item_title, 'artifact_uuid': tray['uuid']}


def pipeline_from_config(cfg):
    """Project a saved config down to the arguments for a fresh submission."""
    pipeline = uber.pipeline_from_config(cfg, _CFG_REQUIRED_KEYS,
                                         _CFG_OPTIONAL_KEYS)
    # Checked in the loader, which every reload goes through, so a bad entry is
    # refused before earlier ones are queued.
    for key, ds_type, label in _INPUTS:
        ds = pipeline[key]
        if not isinstance(ds, dict) or not str(ds.get('path') or '').strip():
            raise ValueError(f'config {label.lower()} dataset must be an '
                             f'object with a path, got {ds!r}')
        problem = _processed_problem(ds, ds_type, label)
        if problem is not None:
            raise ValueError(f'config {problem}')
    return pipeline


def queue_pipeline(pipeline_name, pgs, spec, group_title, item_title,
                   object_name=None, archive=None, publish=None, dry_run=False,
                   cpu_partition=None, artifact_uuid=None, record=None,
                   layout=None, **kwargs):
    # Shadows the imported object_name() for this function's body, which needs
    # the config value rather than the tray helper. Backstop gate: see the same
    # call in submit_uber_pipeline.queue_pipeline().
    object_name = uber._require_object_name(object_name, group_title)

    # The cluster this run submits against; see the same block in
    # submit_uber_pipeline.queue_pipeline().
    if layout is None:
        layout = Layout(cluster.load_profile())
    profile = layout.profile
    data_dir = layout.data_dir

    if cpu_partition is None:
        cpu_partition = profile.cpu_partition

    # Nothing in this pipeline uses CUDA, so every job is CPU-only.
    cpu_job_args = ['-A', profile.cpu_account, '-p', cpu_partition]

    # create uber job ID
    uber_job_id = kwargs.get('uber_job_id', 'uber-' + str(uuid.uuid4())[:8])

    # pipeline timestamp
    now = dt.now(tz.utc)
    ts = now.strftime('%Y%m%d_%H%M%S')

    # pipeline metadata
    sample_title = f'{group_title}, {item_title}'
    title_line = f'{sample_title} [{uber_job_id}]'
    print(title_line)
    print('-' * len(title_line))

    # Used exactly as hercdb recorded them. Published paths are already relative
    # to the data root, so they skip raw_dataset_path(); _processed_problem()
    # checks that.
    pgs_path = Path(pgs['path'])
    spec_path = Path(spec['path'])

    # config
    config = {
        'pipeline_name': pipeline_name,
        'object_name': object_name,
        'pgs': pgs,
        'spec': spec,
        'group_title': group_title,
        'item_title': item_title,
        'dry_run': dry_run,
        'cpu_partition': cpu_partition,
        'uber_job_id': uber_job_id,
        'artifact_uuid': artifact_uuid,
    }
    # Keep only the stages this pipeline has, so the saved config doesn't list
    # stages that never ran. A stage missing from the input defaults to enabled.
    given = kwargs.get('stages') or {}
    config['stages'] = {k: given.get(k, {'enabled': True, 'flags': []})
                        for k in STAGE_KEYS}

    # None means the flag wasn't given, so a loaded config wins. Written into
    # the config so it records what ran; reloading it keeps archiving off until
    # --archive.
    if archive is not None:
        config['stages']['archive'] = {**config['stages']['archive'],
                                       'enabled': archive}

    # Goes in the reg stage's flags, so a saved config and a resubmission keep
    # it.
    config['stages']['reg'] = {
        **config['stages']['reg'],
        'flags': _with_publish_flag(config['stages']['reg']['flags'], publish)}

    # determine the stages we're going to queue
    run_staging = config['stages']['staging']['enabled']
    run_reg = config['stages']['reg']['enabled']
    run_archive = config['stages']['archive']['enabled']

    # An unpublished dataset has nothing to archive. main() handles the flags,
    # so only a batch file asking for both gets here; say so rather than drop a
    # stage.
    publishing = pipeline_registration.publishes(
        config['stages']['reg']['flags'])
    if run_reg and run_archive and not publishing:
        print_fmt(HTML(
            '<ansired>ERROR: the reg stage flags say --no-publish, so no '
            'dataset will be written to the processed tree, but the archive '
            'stage is enabled and would transfer it. Disable the archive stage '
            'too, or drop --no-publish.</ansired>'))
        if not dry_run:
            sys.exit(1)

    # This stage is the whole pipeline, so disabling it leaves nothing to do.
    # Only a hand-edited batch file can get here.
    if not run_reg:
        print_fmt(HTML('<ansired>ERROR: Registration stage disabled, but it is '
                       'the only stage of this pipeline that produces a '
                       'dataset; there is nothing left to run.</ansired>'))
        if not dry_run:
            sys.exit(1)

    # Relative to the data root; see common.processed_rel_dir(). This stage
    # always runs, so there is never an existing dataset to reuse.
    reg_out_path = (processed_rel_dir(object_name, PROCESSED_TYPE_REG) /
                    f'{pipeline_name}_reg_{ts}')

    # Resolved now so a missing container fails at submission, and passed to the
    # jobs so a newer one can't be picked up mid-run. A dry run reports a miss
    # instead of exiting.
    pgs_recon_c = rt_c = None
    if run_reg:
        pgs_recon_c = uber._resolve_stage_container(
            'pgs-recon', profile.containers_dir, dry_run)
        rt_c = uber._resolve_stage_container(
            'registration-toolkit', profile.containers_dir, dry_run)

        # The camera file the stage job will read, checked here for the same
        # reason and reported the same way: a dry run says so and keeps going.
        problem = _camera_file_problem(profile)
        if problem is not None:
            if dry_run:
                print_fmt(HTML(f'<ansiyellow>WARNING: {escape(problem)} '
                               f'(dry run: continuing)</ansiyellow>'))
            else:
                print_fmt(HTML(f'<ansired>ERROR: {escape(problem)}</ansired>'))
                sys.exit(1)

    # Job id log. Opened only once the checks above can no longer bail out, so a
    # run that stops before queueing anything doesn't leave an empty
    # <uber-job-id>.id in the shared dir.
    id_log = None
    if not dry_run:
        id_log = (layout.shared_dir / f'{uber_job_id}.id').open('w')

    queue = uber.StageQueue(uber_job_id, cpu_job_args, id_log, dry_run,
                            layout.log_dir,
                            gpu_gres=profile.gpu_gres)

    # Stage data
    tx_id = queue.stage(
        'stage', 'Staging transfer',
        uber._transfer_args(profile.archive_endpoint, profile.cluster_endpoint,
                            f'Data staging ({uber_job_id})',
                            [pgs_path, spec_path]),
        enabled=run_staging)

    # Queue registration job
    config['reg_out_path'] = str(reg_out_path)
    # Minted here rather than by the job so hercdb has it from submission on.
    reg_uuid = pipeline_meta.new_dataset_uuid()
    # Reports `archiving` while an archive job follows it.
    with success_status('archiving' if run_archive else None):
        reg_id = queue.stage(
            'reg', '2D->3D registration',
            ['pipeline_registration.py',
             '--pgs-dir', str(data_dir / pgs_path),
             '--spec-dir', str(data_dir / spec_path),
             # The submitter owns the published location; the stage's own
             # --processed-root default is for standalone runs only.
             '--processed-root', str(data_dir / reg_out_path.parent),
             '--name', reg_out_path.name,
             '--dataset-uuid', reg_uuid,
             '--output-stem', pipeline_name,
             '--pgs-container', str(pgs_recon_c),
             '--rt-container', str(rt_c),
             *config['stages']['reg']['flags']],
            deps=[tx_id], enabled=run_reg, out_name=reg_out_path.name)

    # Data archive job: verifies, deletes the published and staged copies from
    # scratch, then reports REG completed.
    queue_archive(queue, layout, 'Archive registration results', 'REG',
                  reg_out_path, reg_id,
                  enabled=run_archive and reg_id is not None,
                  delete_inputs=[pgs_path, spec_path] if run_staging else ())

    if not dry_run:
        id_log.close()

    # Record in hercdb? None takes the run's default: off under --dry-run, and
    # off when nothing publishes -- hercdb would call a process complete at an
    # output_path nothing writes. Only the resolved stage flags know the second.
    if record is None:
        record = not dry_run and publishing
        if not record and not dry_run:
            print_fmt(HTML('<ansiyellow>--no-publish: nothing is published, so '
                           'the pipeline is not recorded in hercdb. Pass '
                           '--record-pipeline to record it anyway.'
                           '</ansiyellow>'))

    # Off by default for a dry run. Input paths go back exactly as hercdb
    # recorded them, so they resolve even if the run that made them was never
    # recorded.
    if record:
        stages_to_record = []
        if run_reg:
            stages_to_record.append(
                ('REG', [pgs['path'], spec['path']], str(reg_out_path), reg_id,
                 reg_uuid))
        uber._record_pipeline(uber_job_id, artifact_uuid, now.isoformat(),
                              stages_to_record)

    return uber_job_id, config


def main():
    # See submit_uber_pipeline.main(): keeps plain print() output in order with
    # the print_fmt() warnings when stdout is piped or redirected.
    sys.stdout.reconfigure(line_buffering=True)

    parser = argparse.ArgumentParser(
        description='Submit the registration-only pipeline (stage, 2D->3D '
                    'registration, archive) over two already-published '
                    'datasets.')
    parser.add_argument('--list-pipeline-ids',
                        action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--load-config', type=str)
    parser.add_argument('--dry-run', '-n', action='store_true',
                        help='Report job information but don\'t queue jobs. '
                             'Implies --no-record-pipeline, so nothing is '
                             'written to hercdb; pass --record-pipeline to '
                             'exercise the write path anyway (records get '
                             'placeholder slurm ids).')
    parser.add_argument('--record-pipeline',
                        action=argparse.BooleanOptionalAction, default=None,
                        help='Record submitted pipelines/processes in hercdb '
                             '(default: on for a real submission, off under '
                             '--dry-run).')
    # Tri-state on purpose (see queue_pipeline): unset leaves the decision to
    # the loaded config's `stages`, so reloading a batch that had archiving off
    # doesn't need the flag repeated, and `--archive` can turn it back on.
    parser.add_argument('--archive', action=argparse.BooleanOptionalAction,
                        default=None,
                        help='Transfer the finished dataset back to the '
                             'archive endpoint (default: on, or whatever a '
                             'loaded config recorded). --no-archive leaves the '
                             'dataset on the cluster only, which is what you '
                             'want while testing: nothing is uploaded, and the '
                             'saved config records that it was not.')
    # Passed through to pipeline_registration.py as a reg stage flag; tri-state
    # for the same reason as --archive. Implies --no-archive (see below), so the
    # usual debugging invocation is this flag on its own.
    parser.add_argument('--publish', action=argparse.BooleanOptionalAction,
                        default=None,
                        help='Move the finished dataset into the cluster\'s '
                             'Processed/ tree (default: on, or whatever a '
                             'loaded config\'s reg flags recorded). '
                             '--no-publish leaves the whole working directory '
                             'in place for inspection -- the pgs-localize '
                             'report, the QA renders and the alignment diffs '
                             'included -- publishes nothing, and turns the '
                             'archive transfer off with it. It is not recorded in '
                             'hercdb either.')
    parser.add_argument('--cluster', default=None,
                        help='Cluster profile to submit against (overrides '
                             '$EL_CLUSTER and the config\'s active key).')
    parser.add_argument('--cpu-partition', default=None,
                        help='Queue jobs on provided partition '
                             '(default: active cluster\'s CPU partition)')
    parser.add_argument('--log-level',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR',
                                 'CRITICAL'], type=str.upper, default='INFO')
    add_backend_args(parser)
    uber.add_headless_args(parser)
    args = parser.parse_args()
    uber.validate_headless_args(parser, args)
    # Nothing lands in the processed tree for an archive transfer to send, so
    # asking for both is a contradiction rather than a preference.
    if args.publish is False and args.archive:
        parser.error('--archive cannot be used with --no-publish: an unpublished '
                     'dataset stays in the working directory, and there is '
                     'nothing at the published path to transfer')
    # The implication, so the debugging case is one flag rather than two. Said
    # out loud, because a run that uploads nothing is worth being sure about.
    archive = args.archive
    if args.publish is False and archive is None:
        archive = False
        print_fmt(HTML('<ansiyellow>--no-publish: nothing will be published to '
                       'the processed tree, so the archive transfer is off '
                       'too.</ansiyellow>'))
    # Set before anything can reach a prompt or a login, so the top-level
    # interrupt handler below knows not to call an EOF a clean cancel.
    uber.set_headless(args.non_interactive)
    setup_logging(args.log_level, exclude=['neo4j', 'asyncio', 'globus_sdk'])

    # Resolve the cluster once, up front, and pin it so the queued worker jobs
    # inherit the same one via --export=ALL; see submit_uber_pipeline.main().
    profile = cluster.load_profile(args.cluster)
    cluster.export_cluster(profile)
    layout = Layout(profile)
    print(f'Cluster: {profile.name}')

    hercdb_version = check_hercdb_version()
    print(f'Using educelab-hercdb {hercdb_version}.')

    print(f'Connecting to database ({args.backend} backend)...')
    # The shared selection and recording helpers live in submit_uber_pipeline and
    # read that module's `backend`, so install it there rather than keeping a
    # second one here.
    uber.set_backend(make_backend(args))

    # Let the stage jobs know which hercdb to report status to (never the token).
    export_client_env(args)

    status = uber.backend.check()
    color = 'ansigreen' if status else 'ansired'
    print_fmt(HTML(f'Connected: <{color}>{str(status).lower()}</{color}>'))
    if not status:
        print('Connection failed.')
        sys.exit(1)
    print()

    pipelines = []
    get_pipeline = True

    # load batch file (if requested)
    path = None
    if args.load_config is not None:
        path = Path(args.load_config)
        if path.exists():
            print(f'Loading batch file: {str(path)}...')
            # ValueError covers both a malformed file (json.JSONDecodeError) and
            # a well-formed one holding something other than a list of configs;
            # either way, report it instead of dumping a traceback.
            try:
                cfgs = load_config_file(args.load_config)
                if not isinstance(cfgs, list):
                    raise ValueError(
                        f'expected a list of configs, got '
                        f'{type(cfgs).__name__}')
                if args.non_interactive:
                    # Before anything is projected, let alone queued:
                    # pipeline_from_config() raises on the first bad entry, and
                    # an unattended run wants every problem in the file at once.
                    problems = uber.preflight_batch(
                        cfgs, layout=layout,
                        required_keys=_HEADLESS_REQUIRED_KEYS,
                        dataset_keys=_HEADLESS_DATASET_KEYS,
                        foreign_dataset_keys=_HEADLESS_FOREIGN_KEYS,
                        stage_keys=STAGE_KEYS,
                        containers=_CONTAINERS,
                        save_path=args.save_configs,
                        # A dry run is side-effect-free and skips the login
                        # (which writes tokens to disk), so it cannot check this.
                        globus=not args.dry_run)
                    problems.extend(_processed_problems(cfgs))
                    # The flag half: what only this submitter can read out of an
                    # entry's reg flags, which is otherwise a mid-batch exit in
                    # queue_pipeline().
                    problems.extend(_reg_stage_problems(
                        cfgs, archive=archive, publish=args.publish))
                    # Per run rather than per entry, like the containers: every
                    # registration on this cluster reads the same camera.
                    camera_problem = _camera_file_problem(layout.profile)
                    if camera_problem is not None:
                        problems.append(camera_problem)
                    if problems:
                        uber.reject_batch(problems)
                pipelines = [pipeline_from_config(cfg) for cfg in cfgs]
            except (OSError, ValueError) as e:
                msg = f'could not load batch file {path}: {e}'
                if args.non_interactive:
                    uber.reject_batch([msg])
                sys.exit(f'ERROR: {msg}')
            print_pipelines(pipelines)
            # A headless run submits exactly the file it was given.
            get_pipeline = False if args.non_interactive else prompt_add_item()
        elif args.non_interactive:
            # Interactively this warns and falls through to the prompt loop.
            # Unattended there is no loop to fall through to, and a missing file
            # must not look like a batch that had nothing in it.
            uber.reject_batch([f'batch file does not exist: {path}'])
        else:
            print_fmt(HTML(f'<ansiyellow>Batch file does not exist: '
                           f'{str(path)}. Ignoring.</ansiyellow>'))
            print()

    # start prompt loop
    while get_pipeline:
        pipelines.extend(build_pipelines(configure=configure_pipeline))

        # print and prompt
        print_pipelines(pipelines)
        get_pipeline = prompt_add_item()

    # where to save the configurations after submission
    if args.non_interactive:
        # --save-configs replaces the prompt; the preflight has already checked
        # that the destination is writable and isn't about to be overwritten.
        cfgs_path = Path(args.save_configs) if args.save_configs else None
        save_configs = cfgs_path is not None
    else:
        print()
        cfgs_path, save_configs = prompt_save_configs()

    # make sure globus has a token. A headless run has already done this in the
    # preflight, where needing an interactive login was still a rejection.
    if not args.dry_run and not args.non_interactive:
        globus_login(globus_config.endpoint_uuids())

    # set up common dirs
    if not args.dry_run:
        layout.log_dir.mkdir(parents=True, exist_ok=True)
        layout.shared_dir.mkdir(parents=True, exist_ok=True)

    # Whether recording is on at all, for the unattended closing summary. The
    # per-pipeline call is queue_pipeline()'s -- only it has the resolved stage
    # flags -- and uber.record_expected_tally() reports what it decided.
    record = args.record_pipeline
    if record is None:
        record = not args.dry_run

    # Held by the caller rather than read off run_batch()'s return value: sbatch
    # exits the process when a submission fails, so a partial batch never gets
    # there. See uber.run_batch().
    queued = []
    uber.reset_record_tally()

    def submit():
        run_batch(
            pipelines,
            lambda p: queue_pipeline(**p,
                                     archive=archive,
                                     publish=args.publish,
                                     dry_run=args.dry_run,
                                     cpu_partition=args.cpu_partition,
                                     record=args.record_pipeline,
                                     layout=layout),
            shared_dir=layout.shared_dir,
            list_pipeline_ids=args.list_pipeline_ids,
            save_configs=save_configs, cfgs_path=cfgs_path,
            pipeline_ids=queued)

    if not args.non_interactive:
        submit()
        return

    # Unattended, every outcome must end in a summary line and a deliberate exit
    # code. Part of the batch may be queued, and sbatch's own 2 would read as
    # "nothing submitted, retry".
    try:
        submit()
    except SystemExit:
        pass
    except Exception as e:
        print_fmt(HTML(f'<ansired>ERROR: {escape(str(e))}</ansired>'))
    sys.exit(uber.report_headless_batch(path, len(pipelines), len(queued),
                                        record=record))


if __name__ == '__main__':
    # Ctrl-C at any prompt, and Ctrl-D at a text one, unwind to here. Both are
    # the operator saying "stop", so neither is worth a traceback. Anything
    # already queued has been reported by the finally block in main().
    try:
        main()
    except (KeyboardInterrupt, EOFError) as e:
        print()
        if uber.headless():
            # With no terminal this is a prompt reading a missing stdin, not an
            # operator stopping. Exit 1 so the caller checks for a
            # half-submitted batch.
            print_fmt(HTML(
                f'<ansired>ERROR: interrupted ({type(e).__name__}); a prompt or '
                f'a login tried to read stdin, and there is no terminal to read '
                f'it from. Check for queued pipelines before retrying.'
                f'</ansired>'))
            sys.exit(uber.EXIT_PARTIAL)
        print('Cancelled.')
        sys.exit(0)
