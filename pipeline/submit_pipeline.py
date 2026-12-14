"""The parts of queueing a pipeline that do not depend on which pipeline it is.

`queue_one()` is `submit_spectral_pipeline.queue_pipeline` and
`submit_recon_pipeline.queue_pipeline` with the differences lifted out into a
`PipelineKind` descriptor and two callbacks. What is left is the same for all
four pipelines: the cluster and allocation resolution, the config and its stages
projection, the output path, container resolution, the id log, the staging
transfer, the archive gate (`queue_archive`), the failure sentinel and the
hercdb record.

**A submitter submits; it never chooses what to submit.** Nothing here knows
about a work-list -- that belongs to a wrapper (see `autoqueue`).

The two callbacks:

    preflight(ctx)   -> anything, stored on ctx.preflight. The last point at
                        which a submission may still bail out. None when a
                        pipeline has nothing to check.
    stage_graph(ctx) -> (publish_id, covered_ids). Queues the pipeline's own
                        work; returns the id of the job that publishes the
                        dataset, and every id the sentinel must cover. Passes
                        `--dataset-uuid ctx.dataset_uuid` to that job, which is
                        the UUID the hercdb record carries.
"""
import json
import os
import sys
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime as dt, timezone as tz
from pathlib import Path
from typing import Callable, Optional

from prompt_toolkit import print_formatted_text as print_fmt, HTML

import cluster
import metadata as pipeline_meta
import submit_uber_pipeline as uber
from common import Layout, processed_rel_dir, raw_dataset_path
from pipelines import PipelineKind


@dataclass
class Ctx:
    """Everything a `preflight` or `stage_graph` callback is handed."""
    kind: PipelineKind
    config: dict
    layout: Layout
    uber_job_id: str
    ts: str
    dry_run: bool
    cpu_job_args: list
    gpu_job_args: list
    queue: object                    # uber.StageQueue
    out_path: Path
    containers: dict                 # container name -> resolved .sif path
    input_paths: dict                # InputSpec.key -> data-root-relative Path
    use_gpu: bool = False
    dataset_uuid: str = None
    staging_id: object = None
    preflight: object = None

    @property
    def profile(self):
        return self.layout.profile

    @property
    def data_dir(self) -> Path:
        return self.layout.data_dir


def stage_keys(kind: PipelineKind) -> tuple:
    """The config stage keys every pipeline has, in dependency order."""
    return ('staging', kind.key, 'archive')


# --------------------------------------------------------------------------
# the archive gate
# --------------------------------------------------------------------------
#
# A stage's output counts as `completed` only once its archive copy is
# verified. The producing job reports `archiving`; the archive job verifies the
# transfer, deletes the scratch copies, then reports `completed`. Deleting
# before reporting means nothing gated on `completed` can stage into a path
# that is about to be deleted.

ARCHIVE_RECORD_SUFFIX = '.archive.json'


@contextmanager
def success_status(status):
    """Jobs queued inside this report `status` on success, not `completed`.

    `--export=ALL` copies the environment at sbatch time, so this reaches only
    the jobs queued inside the block. None leaves the default.
    """
    from hercdb_status import SUCCESS_STATUS_ENV
    old = os.environ.pop(SUCCESS_STATUS_ENV, None)
    if status:
        os.environ[SUCCESS_STATUS_ENV] = status
    try:
        yield
    finally:
        os.environ.pop(SUCCESS_STATUS_ENV, None)
        if old is not None:
            os.environ[SUCCESS_STATUS_ENV] = old


def archive_record_path(shared_dir, uber_job_id) -> Path:
    return Path(shared_dir) / f'{uber_job_id}{ARCHIVE_RECORD_SUFFIX}'


def write_archive_record(shared_dir, uber_job_id, **record):
    """Save what `archive_sweep.py` needs to queue this archive job again."""
    path = archive_record_path(shared_dir, uber_job_id)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps({'uber_job_id': uber_job_id, **record},
                              indent=2) + '\n')
    os.replace(tmp, path)


def queue_archive(queue, layout, label, proc_type, out_path, publish_id,
                  enabled, delete_inputs=()):
    """Queue the archive gate for `out_path`, afterok `publish_id`.

    Once the transfer is verified it deletes `out_path` and `delete_inputs` (the
    staged inputs) from scratch and reports `proc_type` completed. A failure
    leaves the Process `archiving` and everything on scratch. Returns the job id.
    """
    profile = layout.profile
    cmd = uber._transfer_args(
        profile.cluster_endpoint, profile.archive_endpoint,
        f'{label} ({queue.uber_job_id})', [out_path],
        proc_type=proc_type, report_archived=True,
        delete_after=[out_path, *delete_inputs])
    job_id = queue.stage('archive', label, cmd, deps=[publish_id],
                         enabled=enabled)
    if job_id is not None and not queue.dry_run:
        write_archive_record(layout.shared_dir, queue.uber_job_id,
                             proc_type=proc_type, label=label,
                             out_path=str(out_path), cmd=cmd)
    return job_id


def queue_one(kind: PipelineKind, pipeline_name, inputs, group_title,
              item_title, stage_graph: Callable,
              preflight: Optional[Callable] = None,
              object_name=None, dry_run=False, cpu_partition=None,
              gpu_partition=None, use_gpu=False, keep_staged=False,
              artifact_uuid=None, record=True, layout=None, **kwargs):
    """Queue one pipeline of `kind`. Returns `(uber_job_id, config)`.

    `inputs` maps each `InputSpec.key` to the dataset dict hercdb returned for
    it, so a single-input pipeline passes one entry and registration passes two.

    The step order below is load-bearing, in particular that `preflight` runs
    *before* the id log is opened: everything from there on has side effects, so
    a run that bails after it leaves an empty `<uber job id>.id` behind, and one
    that bails after the staging transfer leaves a queued job for a pipeline
    that will never exist.
    """
    object_name = uber._require_object_name(object_name, group_title)

    if layout is None:
        layout = Layout(cluster.load_profile())
    profile = layout.profile

    if cpu_partition is None:
        cpu_partition = profile.cpu_partition
    if gpu_partition is None:
        gpu_partition = profile.gpu_partition

    cpu_job_args = ['-A', profile.cpu_account, '-p', cpu_partition]
    # Resolved even for pipelines with no GPU stage: `stage_graph` decides
    # whether to use them, and a CPU-only pipeline simply never reads these.
    gpu_job_args = ['-A', profile.gpu_account if use_gpu else profile.cpu_account,
                    '-p', gpu_partition if use_gpu else cpu_partition]
    if use_gpu:
        gpu_job_args.append(f'--gres={profile.gpu_gres}')

    uber_job_id = kwargs.get('uber_job_id', 'uber-' + str(uuid.uuid4())[:8])

    now = dt.now(tz.utc)
    ts = now.strftime('%Y%m%d_%H%M%S')

    sample_title = f'{group_title}, {item_title}'
    title_line = f'{sample_title} [{uber_job_id}]'
    print(title_line)
    print('-' * len(title_line))

    config = {
        'pipeline_name': pipeline_name,
        'object_name': object_name,
        'group_title': group_title,
        'item_title': item_title,
        'dry_run': dry_run,
        'cpu_partition': cpu_partition,
        'uber_job_id': uber_job_id,
        'artifact_uuid': artifact_uuid,
    }
    for spec in kind.inputs:
        config[spec.key] = inputs[spec.key]
    # Only a pipeline with a CUDA stage records these, so a saved spectral config
    # is not given keys its run never had. The *resolved* partition, not the
    # argument, so the config says which one was used.
    if kind.gpu:
        config['use_gpu'] = use_gpu
        config['gpu_partition'] = gpu_partition

    # Project whatever we were handed onto the stages this pipeline has. An uber
    # config loads here, and its `stages` carries entries nothing below reads --
    # keeping them would write stages that never ran into the config we save. A
    # missing stage defaults to enabled, so a config naming only the stage it
    # wants to change cannot KeyError on the ones it left out.
    given = kwargs.get('stages') or {}
    config['stages'] = {k: given.get(k, {'enabled': True, 'flags': []})
                        for k in stage_keys(kind)}

    config['keep_staged'] = keep_staged

    run_staging = config['stages']['staging']['enabled']
    run_main = config['stages'][kind.key]['enabled']
    run_archive = config['stages']['archive']['enabled']

    # The producing stage is the whole point of the pipeline; unlike the uber
    # submitter there is nothing to reuse a disabled one for. Only a hand-edited
    # batch file gets here.
    if not run_main:
        # `processed_type` rather than `label` or `proc_type`: it is the word an
        # operator sees for this stage everywhere else ('PGS', 'Spectral',
        # 'Registration'), including the uber submitter's version of this message.
        print_fmt(HTML(
            f'<ansired>ERROR: {kind.processed_type} stage disabled, but it is '
            f'the only stage of this pipeline that produces a dataset; there is '
            f'nothing left to run.</ansired>'))
        if not dry_run:
            sys.exit(1)

    out_path = (processed_rel_dir(object_name, kind.processed_type) /
                f'{pipeline_name}_{kind.out_suffix}_{ts}')

    # Resolved up front on the login node so a missing or misnamed .sif fails
    # here rather than once the job reaches the front of the queue, and pinned
    # so a newer container landing mid-run cannot change what this run used.
    containers = {}
    if run_main:
        for name in kind.containers:
            containers[name] = uber._resolve_stage_container(
                name, profile.containers_dir, dry_run)

    # Each input as a data-root-relative path. Raw datasets are re-rooted by the
    # shim; processed ones are already recorded that way.
    input_paths = {}
    for spec in kind.inputs:
        path = inputs[spec.key]['path']
        input_paths[spec.key] = (raw_dataset_path(path, spec.rel_raw_dir)
                                 if spec.raw else Path(path))

    ctx = Ctx(kind=kind, config=config, layout=layout, uber_job_id=uber_job_id,
              ts=ts, dry_run=dry_run, cpu_job_args=cpu_job_args,
              gpu_job_args=gpu_job_args, queue=None, out_path=out_path,
              containers=containers, input_paths=input_paths, use_gpu=use_gpu,
              dataset_uuid=pipeline_meta.new_dataset_uuid())

    # The last chance to bail, and deliberately before the id log below.
    if preflight is not None:
        ctx.preflight = preflight(ctx)

    id_log = None
    if not dry_run:
        id_log = (layout.shared_dir / f'{uber_job_id}.id').open('w')

    ctx.queue = uber.StageQueue(uber_job_id, cpu_job_args, id_log, dry_run,
                                layout.log_dir,
                                gpu_gres=profile.gpu_gres)

    staged = [input_paths[spec.key] for spec in kind.inputs]
    ctx.staging_id = ctx.queue.stage(
        'stage', 'Staging transfer',
        uber._transfer_args(profile.stage_endpoint, profile.cluster_endpoint,
                            f'Data staging ({uber_job_id})', staged,
                            proc_type=kind.proc_type, report_label='staging'),
        enabled=run_staging)

    config[f'{kind.key}_out_path'] = str(out_path)
    publish_id, covered_ids = (None, [])
    if run_main:
        with success_status('archiving' if run_archive else None):
            publish_id, covered_ids = stage_graph(ctx)

    queue_archive(ctx.queue, layout, kind.archive_label, kind.proc_type,
                  out_path, publish_id,
                  enabled=run_archive and publish_id is not None,
                  delete_inputs=staged if run_staging and not keep_staged else ())

    # Over the staging and producing jobs, so a hard kill in either is reported
    # rather than leaving the Process at `submitted` forever. Not the archive:
    # its output exists, so its failure must leave the Process `archiving`.
    sentinel_id = uber.submit_failure_sentinel(
        ctx.queue.submit, uber_job_id, kind.proc_type,
        [ctx.staging_id, *covered_ids],
        cpu_job_args, layout.log_dir, notes=uber.HARD_KILL_NOTE,
        if_unreported=True)
    if sentinel_id is not None:
        # Printed like the stages above so the plan table accounts for every id
        # written to <uber job id>.id -- an unexplained extra id in that file is
        # exactly what makes an operator distrust the cancel instruction. The
        # label comes off the descriptor like every other row's.
        print(f'{sentinel_id: <10}{f"{kind.label} [failed]": <32}')

    if not dry_run:
        id_log.close()

    # The output path is data-root-relative, matching the config; each raw input
    # path stays exactly as hercdb recorded it or initialize_process cannot find
    # the dataset it names.
    if record:
        stages_to_record = []
        if run_main:
            stages_to_record.append(
                (kind.proc_type,
                 [inputs[spec.key]['path'] for spec in kind.inputs],
                 str(out_path), publish_id, ctx.dataset_uuid))
        uber._record_pipeline(uber_job_id, artifact_uuid, now.isoformat(),
                              stages_to_record)

    return uber_job_id, config
