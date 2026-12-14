"""Submit the recon-only pipeline: stage, 3D reconstruction, archive.

`submit_uber_pipeline.py` with everything but the reconstruction removed, and
the mirror image of `submit_spectral_pipeline.py`. Everything genuinely shared
-- tray/dataset selection, naming, the raw-path shim, hercdb recording, the
recon chain, the batch-file and interrupt plumbing -- is imported rather than
copied, and the stage table is `pipeline_recon.RECON_STAGES`, so this submitter
cannot size or chain a job the stage script would not run.

Three tri-state flags exist for testing a reconstruction: `--no-archive` (drop
the closing transfer), `--no-publish` (a `pipeline_recon.py` flag that leaves
the whole working directory in place, and therefore implies `--no-archive`), and
`--mvs-smooth` (not a `pipeline_recon.py` flag, so it goes after the `--`, into
the passthrough). Tri-state so that unset defers to a loaded config and a
debugging batch resubmits unchanged.

See README.md's "Cut-down submitters".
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
# The recon stage table lives with the script that runs it, so this submitter
# can never size or chain a job whose stage range pipeline_recon.py would not
# run -- the same reason the uber submitter imports it.
import pipeline_recon
from common import (Layout, PROCESSED_TYPE_PGS,
                    REL_RAW_DIR_PGS, raw_dataset_path,
                    processed_rel_dir, setup_logging, load_config_file)
from educelab.globus import config as globus_config, login as globus_login
from hercdb_backend import make_backend, add_backend_args, export_client_env
from _hercdb_compat import check_hercdb_version

# The uber submitter owns the shared machinery. Module-qualified for the
# package-internal helpers (leading underscore), imported by name for the rest.
import submit_uber_pipeline as uber
from submit_pipeline import queue_archive, success_status
from submit_uber_pipeline import (PGS_RAW,
                                  build_pipelines, object_name, print_pipelines,
                                  prompt_add_item, prompt_names,
                                  prompt_save_configs, record_name, run_batch,
                                  select_dataset)

# Stages this pipeline knows about, in dependency order. `pgs` is the only one
# that produces a dataset; see queue_pipeline() for why it can't be disabled.
# It is also the only one that is more than a single job -- see
# pipeline_recon.RECON_STAGES for the chain it expands into.
STAGE_KEYS = ('staging', 'pgs', 'archive')

# Keys carried over from a saved batch file into a new submission. REQUIRED is
# what queue_pipeline() needs to run, OPTIONAL is kept when present so a reloaded
# batch behaves like the run that produced it. uber_job_id, use_gpu, dry_run and
# the partitions are deliberately dropped -- the id must be new each submission,
# the rest come from the current command line.
#
# `pgs_out_path` is dropped too: in the uber submitter it names an existing
# dataset to reuse when the stage is disabled, and here that stage can never be
# disabled. A saved config still *records* the path its run produced; it just
# isn't an input. `object_name` is carried over, since it decides where a
# resubmission publishes.
_CFG_REQUIRED_KEYS = ('pipeline_name', 'pgs', 'group_title', 'item_title')
_CFG_OPTIONAL_KEYS = ('artifact_uuid', 'object_name', 'stages')

# What an entry must carry to be submitted unattended, on top of loading at all.
# A superset of _CFG_REQUIRED_KEYS in two ways: every value must actually be
# there (a key present and blank is a generator bug, and nobody proofreads a
# generated file), and artifact_uuid is required rather than optional -- without
# it _record_pipeline() only warns, which unattended means a live pipeline hercdb
# has never heard of.
#
# `pgs` is listed separately because the check differs: it must be the dataset
# object queue_pipeline() reads a `path` out of, not a bare string.
_HEADLESS_REQUIRED_KEYS = ('pipeline_name', 'group_title', 'item_title',
                           'artifact_uuid')
_HEADLESS_DATASET_KEYS = ('pgs',)

# The dataset key that marks an entry as somebody else's config. `pgs` is this
# submitter's own input, so the uber-config tell is the spectral dataset -- an
# entry naming one is an uber (or spectral) config, whose spectral stage this
# submitter drops without a word. See uber.preflight_batch().
_HEADLESS_FOREIGN_KEYS = ('spec',)

# The containers this pipeline needs, both consumed by the recon chain:
# pgs-recon for everything pgs-* and registration-toolkit for the texture
# reordering in `finish`. Resolved in the headless preflight too, so a missing or
# misnamed .sif is a rejection with nothing queued rather than a chain that dies
# once it reaches the front of the queue.
_CONTAINERS = ('pgs-recon', 'registration-toolkit')


def configure_pipeline(tray):
    """Configure one recon pipeline, or None if the tray has no usable scan."""
    print('Selecting PGS dataset...')
    pgs = select_dataset(tray, PGS_RAW)

    if pgs is None:
        # escape(): record_name() is built from free-text hercdb fields, and an
        # unescaped '&' or '<' in one makes HTML() raise mid-batch.
        print_fmt(HTML(f'<ansiyellow>No complete PGS dataset for '
                       f'{escape(record_name(tray))}; skipping.</ansiyellow>'))
        print()
        return None

    pname, group_title, item_title = prompt_names(tray)

    # group_title/item_title label the pipeline in this script's output and in
    # the saved config. Unlike the uber pipeline, where they are passed to
    # pipeline_webify.py, nothing downstream here consumes them -- they are
    # still prompted for so a batch reads the same in all three tools' logs.
    #
    # object_name is not prompted for, in any submitter: it decides where the
    # data lands, so it comes from the structured tray record.
    return {'pipeline_name': pname, 'object_name': object_name(tray),
            'pgs': pgs, 'group_title': group_title,
            'item_title': item_title, 'artifact_uuid': tray['uuid']}


def pipeline_from_config(cfg):
    """Project a saved config down to the arguments for a fresh submission."""
    return uber.pipeline_from_config(cfg, _CFG_REQUIRED_KEYS,
                                     _CFG_OPTIONAL_KEYS)


def _with_publish_flag(flags, publish):
    """A pgs stage's flags with `--publish`/`--no-publish` stated, or unchanged.

    `publish` is None when the operator didn't pass the flag, leaving whatever the
    config's flags said.

    The token goes last in *this script's* half of the flag list, not at the end:
    everything after a `--` belongs to pgs-recon, which does not know this flag.
    Last in that half is what makes the command line beat a token the config carried,
    since argparse takes the last of a repeated option.
    """
    flags = list(flags)
    if publish is None:
        return flags
    head, tail = pipeline_recon.split_passthrough(flags)
    token = '--publish' if publish else '--no-publish'
    return [*head, token, *(['--', *tail] if tail else [])]


def _non_negative_int(value):
    """An argparse type for a count that may be zero but not negative.

    So `--mvs-smooth -1` is refused here on the login node rather than by
    pgs-recon in the third job of a chain.
    """
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f'{value!r} is not an integer')
    if number < 0:
        raise argparse.ArgumentTypeError(f'{value!r} must be zero or greater')
    return number


def _with_smooth_flag(flags, smooth):
    """A pgs stage's flags with `--mvs-smooth N` appended to the passthrough.

    The mirror image of `_with_publish_flag()`, which is the point: `--publish` is
    pipeline_recon.py's own flag and lands *before* the `--`, while this one is
    pgs-recon's and lands *after* it -- pipeline_recon.py would exit on it as an
    unrecognized option.

    `None` leaves whatever a loaded config said. Last in the passthrough, so the
    command line beats the config's value. Exactly one `--` is emitted whether or
    not the flags already had one.
    """
    flags = list(flags)
    if smooth is None:
        return flags
    head, tail = pipeline_recon.split_passthrough(flags)
    return [*head, '--', *tail, '--mvs-smooth', str(smooth)]


def _pgs_stage_problems(cfgs, archive=None, publish=None):
    """What an unattended batch's recon flags say that only this script can read.

    The recon-specific half of the headless preflight, and the reason this submitter
    needs one of its own. Both checks are otherwise a mid-batch `sys.exit(1)` from
    queue_pipeline(), with the entries before it already in the scheduler:

    * `--mvs-densify`/`--mvs-coarsen`/`--mvs-refine`/`--decimate-max-error` decide
      how many jobs a reconstruction *has*. `pipeline_recon.recon_shape()` raises on
      one smuggled into the pgs-recon passthrough, where it would change the shape
      unseen.
    * `--no-publish` means nothing reaches the processed tree, so an archive
      transfer of it would ask Globus for a path that does not exist.

    `archive` and `publish` are applied here exactly as queue_pipeline() applies
    them, so preflight and submission cannot read one entry differently; None means
    the flag wasn't passed and the entry decides. Only entries whose `flags`
    survived uber._stages_problems() are checked.
    """
    problems = []
    if not isinstance(cfgs, list):
        return problems
    for i, cfg in enumerate(cfgs):
        if not isinstance(cfg, dict):
            continue
        stages = cfg.get('stages') or {}
        stage = stages.get('pgs')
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
        where = uber._entry_label(i, cfg)
        flags = _with_publish_flag(flags, publish)
        try:
            pipeline_recon.recon_shape(flags)
        except ValueError as e:
            problems.append(f'{where}: pgs stage flags: {e}')
        # The entry's own archive stage, which defaults to enabled, unless the
        # command line overrode it.
        archiving = archive
        if archiving is None:
            entry_archive = stages.get('archive')
            archiving = (entry_archive.get('enabled')
                         if isinstance(entry_archive, dict) else True)
        if archiving and not pipeline_recon.publishes(flags):
            problems.append(
                f'{where}: pgs stage flags say --no-publish, so nothing will '
                f'reach the processed tree, but the archive stage is enabled '
                f'and would transfer it. Disable the archive stage too (or pass '
                f'--no-archive), or drop --no-publish.')
    return problems


def queue_pipeline(pipeline_name, pgs, group_title, item_title,
                   object_name=None, use_gpu=True, archive=None, publish=None,
                   smooth=None, dry_run=False, cpu_partition=None,
                   gpu_partition=None, artifact_uuid=None, record=None,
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
    if gpu_partition is None:
        gpu_partition = profile.gpu_partition

    # Allocation args for the recon chain's two CUDA jobs: densify and refine.
    # Both run OpenMVS binaries that a CUDA build of the container links against
    # libcuda, so they need a node with a driver. The rest of the chain, and both
    # transfers, are CPU-only, so --no-gpu moves only those two onto the CPU
    # account and partition rather than the whole reconstruction.
    gpu_enabled_job_args = [
        '-A', profile.gpu_account if use_gpu else profile.cpu_account,
        '-p', gpu_partition if use_gpu else cpu_partition,
    ]
    if use_gpu:
        gpu_enabled_job_args.append(f'--gres={profile.gpu_gres}')

    cpu_job_args = ['-A', profile.cpu_account, '-p', cpu_partition]
    g = ' [G]' if use_gpu else ''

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

    # config
    config = {
        'pipeline_name': pipeline_name,
        'object_name': object_name,
        'pgs': pgs,
        'group_title': group_title,
        'item_title': item_title,
        'use_gpu': use_gpu,
        'dry_run': dry_run,
        'cpu_partition': cpu_partition,
        'gpu_partition': gpu_partition,
        'uber_job_id': uber_job_id,
        'artifact_uuid': artifact_uuid,
    }
    # Project whatever we were handed onto the stages this pipeline actually
    # has. An uber config loads here (see the module docstring), and its
    # `stages` carries spec/reg/prep entries that nothing below reads -- keeping
    # them would write stages that never ran into the config we save. A stage
    # missing from the incoming dict defaults to enabled, the same as when no
    # stages are given at all, so a config naming only the stage it wants to
    # change can't KeyError on the ones it left out.
    given = kwargs.get('stages') or {}
    config['stages'] = {k: given.get(k, {'enabled': True, 'flags': []})
                        for k in STAGE_KEYS}

    # --archive/--no-archive, when it was passed. None means "whatever the
    # stages say", so an unpassed flag cannot overrule a loaded config -- which
    # is why this is a tri-state rather than a `default=True` bool. Applied to
    # `config['stages']` rather than to a separate variable so the saved config
    # records what actually ran: a run that did not archive must not save a
    # config claiming it did. The corollary is that reloading that config keeps
    # archiving off until the stage is re-enabled (with `--archive`, or by
    # editing the file), the same as any other carried-over stage.
    if archive is not None:
        config['stages']['archive'] = {**config['stages']['archive'],
                                       'enabled': archive}

    # --publish/--no-publish, likewise when it was passed. It is a pipeline_recon
    # flag rather than a stage of its own, so it is stated in the pgs stage's
    # flags -- which is also what gets it into the saved config, and so into a
    # resubmission, the same as any other recon flag.
    # --mvs-smooth goes in the same flag list but the other side of the `--`:
    # it is pgs-recon's flag, not pipeline_recon.py's (see _with_smooth_flag).
    # Same list, though, so it reaches every stage job on one command line and
    # lands in the saved config, which is what makes a resubmission smooth the
    # way this run did. Applied after publish, so a config records both.
    config['stages']['pgs'] = {
        **config['stages']['pgs'],
        'flags': _with_smooth_flag(
            _with_publish_flag(config['stages']['pgs']['flags'], publish),
            smooth)}

    # determine the stages we're going to queue
    run_staging = config['stages']['staging']['enabled']
    run_pgs = config['stages']['pgs']['enabled']
    run_archive = config['stages']['archive']['enabled']

    # An archive transfer of a dataset that was never published would ask Globus
    # for a path that does not exist. main() turns the archive off for a
    # --no-publish run, and refuses the two flags together when both were passed,
    # so reaching here means a batch file asking for both -- name it rather than
    # dropping a stage the file asked for, or queueing a transfer that cannot
    # work.
    publishing = pipeline_recon.publishes(config['stages']['pgs']['flags'])
    if run_pgs and run_archive and not publishing:
        print_fmt(HTML(
            '<ansired>ERROR: the pgs stage flags say --no-publish, so no '
            'dataset will be written to the processed tree, but the archive '
            'stage is enabled and would transfer it. Disable the archive stage '
            'too, or drop --no-publish.</ansired>'))
        if not dry_run:
            sys.exit(1)

    # The reconstruction is the whole point of this pipeline, so unlike the uber
    # submitter -- where a disabled stage means "reuse an existing dataset that
    # a later stage consumes" -- there is nothing to reuse it for. Staging would
    # copy a scan to the cluster that no job reads, and the archive transfer
    # depends on the last recon job, so it would be skipped. Only a hand-edited
    # batch file can get here; say so rather than queueing a no-op pipeline.
    if not run_pgs:
        print_fmt(HTML('<ansired>ERROR: PGS stage disabled, but it is the only '
                       'stage of this pipeline that produces a dataset; there '
                       'is nothing left to run.</ansired>'))
        if not dry_run:
            sys.exit(1)

    # Published dataset path, relative to the data root -- see
    # common.processed_rel_dir(). This stage always runs (a disabled `pgs` was
    # refused above), so there is no existing dataset to reuse and none of the
    # uber submitter's legacy-path handling applies here.
    pgs_out_path = (processed_rel_dir(object_name, PROCESSED_TYPE_PGS) /
                    f'{pipeline_name}_recon_{ts}')

    # Resolve the stage containers up front (newest version-sorted match per
    # name) so a missing or misnamed .sif fails here, interactively on the login
    # node, instead of once the chain reaches the front of the queue. Both are
    # passed explicitly to the stage jobs so the whole reconstruction pins one
    # consistent pair even if a newer container lands mid-run -- which matters
    # more here than anywhere else, since the chain spans five jobs and the
    # best part of a day. A dry run resolves them too -- that's the preflight
    # check worth having -- but reports a miss instead of exiting.
    pgs_recon_c = rt_c = None
    if run_pgs:
        pgs_recon_c = uber._resolve_stage_container(
            'pgs-recon', profile.containers_dir, dry_run)
        rt_c = uber._resolve_stage_container(
            'registration-toolkit', profile.containers_dir, dry_run)

    # Resolve the recon stage jobs up front, for the same reason as the
    # containers: the operator's extra recon flags decide the pipeline shape,
    # and therefore which stage jobs exist at all. A flag that can't be read
    # that way has to fail here, not in the third job of a chain.
    recon_plan = None
    if run_pgs:
        try:
            shape = pipeline_recon.recon_shape(
                config['stages']['pgs']['flags'])
        except ValueError as e:
            print_fmt(HTML(f'<ansired>ERROR: PGS stage flags: '
                           f'{escape(str(e))}</ansired>'))
            if not dry_run:
                sys.exit(1)
            shape = pipeline_recon.ReconShape(
                pipeline_recon.MVS_DENSIFY_DEFAULT,
                pipeline_recon.MVS_COARSEN_DEFAULT,
                pipeline_recon.MVS_REFINE_DEFAULT,
                bool(pipeline_recon.DECIMATE_MAX_ERROR_CM))
        recon_plan = pipeline_recon.recon_stage_plan(*shape)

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
    pgs_rel_path = raw_dataset_path(pgs['path'], REL_RAW_DIR_PGS)
    tx_id = queue.stage(
        'stage', 'Staging transfer',
        uber._transfer_args(profile.archive_endpoint, profile.cluster_endpoint,
                            f'Data staging ({uber_job_id})', [pgs_rel_path]),
        enabled=run_staging)

    # Queue the 3D recon jobs: one per stage, each sized for the stages it runs,
    # chained so the next starts only if the previous one succeeded, plus the
    # failure sentinel an OOM-killed stage needs (see submit_recon_chain).
    # pgs_id is the last stage's id -- the job that publishes the dataset -- so
    # the archive depends on it and it is the id recorded for the PGS process.
    config['pgs_out_path'] = str(pgs_out_path)
    # Minted here rather than by the job so hercdb has it from submission on.
    pgs_uuid = pipeline_meta.new_dataset_uuid()
    pgs_id = None
    if run_pgs:
        # The final stage reports `archiving` while an archive job follows it.
        with success_status('archiving' if run_archive else None):
            stage_ids, sentinel_id = uber.submit_recon_chain(
                queue.submit, uber_job_id, recon_plan,
                recon_args=[
                    '-i', str(data_dir / pgs_rel_path),
                    # --processed-root and -n rather than one path: `job_name` is
                    # also the working directory's name and the stem of every file
                    # inside the dataset ({name}.obj, {name}_depth.tif, ...).
                    '--processed-root', str(data_dir / pgs_out_path.parent),
                    '-n', pgs_out_path.name,
                    '--dataset-uuid', pgs_uuid,
                    '--pgs-container', str(pgs_recon_c),
                    '--rt-container', str(rt_c),
                    *config['stages']['pgs']['flags'],
                ],
                upstream_deps=[tx_id] if run_staging else [],
                cpu_job_args=cpu_job_args,
                gpu_job_args=gpu_enabled_job_args,
                log_dir=layout.log_dir)
        final_stage = recon_plan[-1][0].name
        pgs_id = stage_ids[final_stage]

        # The chain queues through queue.submit rather than queue.stage, so its
        # rows of the plan table are printed here -- same columns.
        for stage, _first, _last in recon_plan:
            gpu_tag = g if stage.gpu else ''
            label = f'3D reconstruction [{stage.name}]{gpu_tag}'
            name = pgs_out_path.name if stage.name == final_stage else ''
            print(f'{stage_ids[stage.name]: <10}{label: <32}{name}')
        print(f'{sentinel_id: <10}{"3D reconstruction [failed]": <32}')
    else:
        print(f'{"": <10}{f"3D reconstruction{g}": <32}{pgs_out_path.name}')

    # Data archive job: verifies, deletes the published and staged copies from
    # scratch, then reports PGS completed.
    queue_archive(queue, layout, 'Archive 3D reconstruction', 'PGS',
                  pgs_out_path, pgs_id,
                  enabled=run_archive and pgs_id is not None,
                  delete_inputs=[pgs_rel_path] if run_staging else ())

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

    # Record the submitted pipeline + its one process in hercdb. Off by default
    # under --dry-run (see main()), but callers can opt in to verify the write
    # path before a real submission, in which case the placeholder slurm id
    # printed above is what gets recorded. The output path is data-root-relative,
    # matching the config; the raw input path stays exactly as hercdb recorded it.
    if record:
        stages_to_record = []
        if run_pgs:
            stages_to_record.append(
                ('PGS', [pgs['path']], str(pgs_out_path), pgs_id, pgs_uuid))
        uber._record_pipeline(uber_job_id, artifact_uuid, now.isoformat(),
                              stages_to_record)

    return uber_job_id, config


def main():
    # See submit_uber_pipeline.main(): keeps plain print() output in order with
    # the print_fmt() warnings when stdout is piped or redirected.
    sys.stdout.reconfigure(line_buffering=True)

    parser = argparse.ArgumentParser(
        description='Submit the recon-only pipeline (stage, 3D '
                    'reconstruction, archive).')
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
    parser.add_argument('--gpu', action=argparse.BooleanOptionalAction,
                        default=True, help='Enable GPU reconstruction.')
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
    # Passed through to pipeline_recon.py as a pgs stage flag; tri-state for the
    # same reason as --archive. Implies --no-archive (see below), so the usual
    # debugging invocation is this flag on its own.
    parser.add_argument('--publish', action=argparse.BooleanOptionalAction,
                        default=None,
                        help='Move each finished dataset into the cluster\'s '
                             'Processed/ tree (default: on, or whatever a '
                             'loaded config\'s pgs flags recorded). '
                             '--no-publish leaves the whole working directory '
                             'in place for inspection, publishes nothing, and '
                             'turns the archive transfer off with it. It is not '
                             'recorded in hercdb either.')
    # Tri-state like --archive/--publish, but it reaches pgs-recon through
    # pipeline_recon.py's passthrough rather than being one of that script's own
    # flags -- see _with_smooth_flag(). Validated here so a bad value is a
    # login-node error rather than a job that dies on startup.
    parser.add_argument('--mvs-smooth', metavar='N',
                        type=_non_negative_int, default=None,
                        help='Mesh smoothing iterations for ReconstructMesh '
                             '(default: whatever a loaded config\'s pgs flags '
                             'recorded, else pgs-recon\'s own). 0 skips the '
                             'smoothing pass, which is the allocation behind '
                             'the reconstruct OOMs.')
    parser.add_argument('--cluster', default=None,
                        help='Cluster profile to submit against (overrides '
                             '$EL_CLUSTER and the config\'s active key).')
    parser.add_argument('--cpu-partition', default=None,
                        help='Queue CPU jobs on provided partition '
                             '(default: active cluster\'s CPU partition)')
    parser.add_argument('--gpu-partition', default=None,
                        help='Queue GPU jobs on provided partition '
                             '(default: active cluster\'s GPU partition)')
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
                        stage_keys=STAGE_KEYS,
                        foreign_dataset_keys=_HEADLESS_FOREIGN_KEYS,
                        containers=_CONTAINERS,
                        save_path=args.save_configs,
                        # A dry run is side-effect-free and skips the login
                        # (which writes tokens to disk), so it cannot check this.
                        globus=not args.dry_run)
                    # The recon-specific half: what only this submitter can
                    # read out of an entry's pgs flags, each of which is a
                    # mid-batch exit in queue_pipeline().
                    problems.extend(_pgs_stage_problems(
                        cfgs, archive=archive, publish=args.publish))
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
                                     use_gpu=args.gpu,
                                     archive=archive,
                                     publish=args.publish,
                                     smooth=args.mvs_smooth,
                                     dry_run=args.dry_run,
                                     cpu_partition=args.cpu_partition,
                                     gpu_partition=args.gpu_partition,
                                     record=args.record_pipeline,
                                     layout=layout),
            shared_dir=layout.shared_dir,
            list_pipeline_ids=args.list_pipeline_ids,
            save_configs=save_configs, cfgs_path=cfgs_path,
            pipeline_ids=queued)

    if not args.non_interactive:
        submit()
        return

    # Unattended, every way out of a submission has to end in this one summary
    # line and a deliberate exit code. Whatever went wrong, part of the batch may
    # already be in the scheduler, so neither sbatch's own exit status (it exits
    # the process with whatever the sbatch command returned, which could be the 2
    # that means "nothing was submitted, retry verbatim" here) nor a traceback's
    # exit 1 can be left to decide what the caller sees. run_batch()'s finally
    # block has already printed and saved the ids of whatever did queue.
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
            # With no terminal, none of this is an operator saying stop: it is a
            # prompt (or a login flow inside a dependency, as the Globus
            # command-line one does) reading a stdin that isn't there. Exiting 0
            # would report a clean run to a wrapper whose batch may be
            # half-submitted; 1 tells it to reconcile, which is the safe answer
            # either way given there is no duplicate protection on a retry. See
            # uber.headless() -- this holds with or without --non-interactive.
            print_fmt(HTML(
                f'<ansired>ERROR: interrupted ({type(e).__name__}); a prompt or '
                f'a login tried to read stdin, and there is no terminal to read '
                f'it from. Check for queued pipelines before retrying.'
                f'</ansired>'))
            sys.exit(uber.EXIT_PARTIAL)
        print('Cancelled.')
        sys.exit(0)
