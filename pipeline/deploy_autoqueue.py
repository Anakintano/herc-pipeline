#!/usr/bin/env python3
"""Keep the public catalog in step with hercdb's finished web datasets.

The dispatcher for `pipeline_deploy.py`, and a reconciliation rather than a
queue: each tick builds the whole desired catalog -- one dataset per artifact --
diffs it against `deployed.json`, and queues one staging transfer plus one
deploy job that closes the difference. The deploy job stays mechanical and never
reads hercdb; everything that needs the whole picture happens here.

**Selection is a stand-in.** An artifact's dataset is its newest usable
`WebProcessed`, the one the interactive submitter's picker would put first
(`worklist.newest_usable`). The plan is for hercdb to name a curated primary
dataset per artifact instead; when it does, `wanted()` is the one function to
replace.

**One artifact, one live object.** A replacement dataset usually keeps its
object id (it comes from the pipeline name) and simply overwrites the old one.
When it doesn't, the old object is retracted in the same run as the new one is
published, since `uuids.json` cannot name two objects for one artifact.

**Retractions are held, not trusted.** A short or empty list from hercdb reads
exactly like "take everything down", so a tick that would retract more than the
job's own `--max-retract` default, or more than `HOLD_SHARE` of the live
catalog, publishes as usual but retracts nothing. The held ids go to
`deploy-autoqueue.held-retractions` in the shared dir for a person to check and
release by hand (see `pipeline/README.md`).

**One deploy at a time.** `deployed.json` only changes when a deploy finishes,
so while one is queued or running every tick would see the same difference and
queue it again. A tick that finds its last chain still in squeue does nothing.
"""
import argparse
import json
import sys
import uuid as uuid_mod
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime as dt, timezone as tz
from pathlib import PurePosixPath

from educelab.hpc.slurm import add_cwd_to_path
from natsort import natsorted

# add cwd to path so the local cluster/common modules import under slurm
add_cwd_to_path()

import cluster
import pipelines
import submit_uber_pipeline as uber
from autoqueue import (Ledger, finish_tick, in_flight_pipeline_ids,
                       report_excluded, select)
from common import Layout, setup_logging
from hercdb_backend import make_backend, add_backend_args
from _hercdb_compat import check_hercdb_version
from pipeline_deploy import DEFAULT_MAX_RETRACT, STATE_NAME
from pipeline_webify import object_id_from_job_name
from worklist import newest_usable

# A failed deploy fails every dataset in its batch, so this is generous enough
# to ride out a transient Globus or ssh failure before parking anything.
DEFAULT_RETRY_CAP = 3

# The share of the live catalog a tick may retract without a person approving
# it. 20 of 30 and 20 of 800 are different events; the count alone misses that.
HOLD_SHARE = 0.2

LEDGER_NAME = 'deploy-autoqueue.jsonl'
HEARTBEAT_NAME = 'deploy-autoqueue.heartbeat'
HELD_NAME = 'deploy-autoqueue.held-retractions'


def wanted(backend):
    """The desired catalog, and which artifact owns each Web dataset path.

    Returns `({artifact_uuid: row}, {path: artifact_uuid})`. The path map covers
    every Web dataset seen, not just the chosen ones, so a deployed record can be
    traced back to its artifact from its `output_path` alone.

    Artifacts come from hercdb's pipelines, since a Web dataset only exists as
    the output of one. Any backend error propagates: a partial catalog would
    read as retractions.
    """
    uuids = sorted({pl.get('artifact_uuid') for pl in backend.get_pipelines()
                    or [] if pl.get('artifact_uuid')})
    rows, owner = {}, {}
    for uuid in uuids:
        datasets = backend.get_datasets_for_educelabid(
            uuid, pipelines.WEB.output_ds_type) or []
        for ds in datasets:
            if ds.get('path'):
                owner[ds['path']] = uuid
        ds = newest_usable(datasets)
        if ds:
            rows[uuid] = {
                'uuid': uuid,
                'path': ds['path'],
                'object_id': object_id_from_job_name(
                    PurePosixPath(ds['path']).name),
                'last_notes': None,
            }
    return rows, owner


@dataclass
class Plan:
    """What it takes to make `deployed.json` match the desired catalog."""
    publish: list = field(default_factory=list)   # rows, each with `replaces`
    retract: list = field(default_factory=list)   # object ids with no artifact
    skipped: list = field(default_factory=list)   # (row, reason)

    def retractions(self):
        return [*self.retract, *(o for r in self.publish for o in r['replaces'])]


def reconcile(rows, owner, state) -> Plan:
    """Diff the desired catalog against the deployed one.

    A deployed object belongs to the artifact that owns its `output_path` in
    hercdb, or failing that the EduceLab UUID its record carries. One that
    belongs to no artifact in `rows` is retracted. An artifact whose chosen
    dataset isn't the deployed one is published, and any other object it had
    live goes in that row's `replaces`, to be retracted in the same run.
    """
    live = {}
    plan = Plan()
    for oid, rec in natsorted(state.items(), key=lambda kv: kv[0]):
        artifact = owner.get(rec.get('output_path')) or rec.get('uuid')
        if artifact in rows:
            live.setdefault(artifact, []).append(oid)
        else:
            plan.retract.append(oid)
    live_owner = {oid: art for art, oids in live.items() for oid in oids}

    claims = Counter(row['object_id'] for row in rows.values())
    for artifact, row in natsorted(rows.items(), key=lambda kv: kv[1]['path']):
        oid = row['object_id']
        # The job refuses both of these outright, which would sink the batch.
        if claims[oid] > 1:
            plan.skipped.append(
                (row, f'object id {oid} is claimed by {claims[oid]} artifacts'))
            continue
        if oid in state and live_owner.get(oid) != artifact:
            plan.skipped.append(
                (row, f'object id {oid} is deployed for another artifact'))
            continue
        replaces = [o for o in live.get(artifact, []) if o != oid]
        current = (state.get(oid) or {}).get('output_path') == row['path']
        if current and not replaces:
            continue
        plan.publish.append({**row, 'replaces': replaces})
    return plan


def hold(plan, n_live):
    """Withhold a mass retraction; return the ids held, or [] if none were.

    Held means no retraction at all this tick, and no publish that depends on
    one: a replacement published without its old object retracted would give
    one artifact two live objects, which the job refuses.
    """
    ids = plan.retractions()
    if len(ids) <= DEFAULT_MAX_RETRACT and len(ids) <= HOLD_SHARE * n_live:
        return []
    plan.retract = []
    plan.publish = [r for r in plan.publish if not r['replaces']]
    return ids


def write_held(path, ids, tick, n_live):
    """Record the held ids for a person, in `--retract-file` format, or clear
    a stale hold once there is nothing left to hold."""
    if not ids:
        path.unlink(missing_ok=True)
        return
    path.write_text(
        f'# held by deploy tick {tick}: {len(ids)} retraction(s) against '
        f'{n_live} live object(s)\n'
        f'# check against hercdb, then: python3 pipeline_deploy.py '
        f'--retract-file {path} --max-retract {len(ids)}\n'
        + ''.join(f'{oid}\n' for oid in ids))


def ledger_history(ledger):
    """The uber job ids this dispatcher has queued, and how often it queued
    each dataset path."""
    ids, attempts = set(), Counter()
    try:
        with ledger.path.open() as f:
            for line in f:
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue
                if rec.get('disposition') == 'queued':
                    ids.add(rec.get('uber_job_id'))
                    attempts.update(rec.get('publish') or [])
    except FileNotFoundError:
        pass
    except OSError as e:
        print(f'WARNING: could not read ledger {ledger.path}: {e}')
    return ids, attempts


def read_state(deploy):
    path = deploy.state_dir / STATE_NAME
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as e:
        sys.exit(f'ERROR: cannot read deploy state {path}: {e}')


def queue_deploy(uber_job_id, paths, retract, profile, layout, dry_run):
    """Stage `paths` from the archive, then deploy them and retract `retract`."""
    cpu_job_args = ['-A', profile.cpu_account, '-p', profile.cpu_partition]
    id_log = None
    if not dry_run:
        id_log = (layout.shared_dir / f'{uber_job_id}.id').open('w')
    try:
        queue = uber.StageQueue(uber_job_id, cpu_job_args, id_log, dry_run,
                                layout.log_dir,
                                gpu_gres=profile.gpu_gres)
        tx_id = queue.stage(
            'deploy-stage', 'Staging transfer',
            uber._transfer_args(profile.archive_endpoint,
                                profile.cluster_endpoint,
                                f'Deploy staging ({uber_job_id})', paths),
            enabled=bool(paths))
        queue.stage(
            'deploy', 'Deploy to data host',
            ['pipeline_deploy.py', '--skip-invalid',
             *(f'--retract={oid}' for oid in retract), *paths],
            deps=[tx_id])
    finally:
        if id_log:
            id_log.close()


def build_parser():
    parser = argparse.ArgumentParser(
        description='Publish and retract catalog objects to match hercdb.')
    # A tick syncs everything that changed by default: the schedule is hours
    # apart, and the one chain it queues stages its datasets in one transfer.
    parser.add_argument('--limit', type=int, default=None,
                        help='Maximum datasets to publish this tick '
                             '(default: all of them).')
    parser.add_argument('--retry-cap', type=int, default=DEFAULT_RETRY_CAP,
                        help=f'Park a dataset after this many deploys that '
                             f'did not publish it (default: '
                             f'{DEFAULT_RETRY_CAP}).')
    parser.add_argument('--retry', action='append', default=[], metavar='PATH',
                        help='Ignore the retry cap for this dataset path. '
                             'Repeatable.')
    parser.add_argument('--retry-all', action='store_true',
                        help='Ignore the retry cap for every dataset not yet '
                             'deployed, this tick only.')
    parser.add_argument('--dry-run', '-n', action='store_true',
                        help='Report what would be deployed; queue nothing, '
                             'write no ledger, heartbeat or hold file.')
    parser.add_argument('--cluster', default=None,
                        help='Cluster profile to submit against (overrides '
                             '$EL_CLUSTER and the config\'s active key).')
    parser.add_argument('--log-level',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR',
                                 'CRITICAL'], type=str.upper, default='INFO')
    # One chain at a time, always; carried for finish_tick's summary.
    parser.set_defaults(max_in_flight=1)
    add_backend_args(parser)
    return parser


def skip_tick(ledger, tick, reason):
    ledger.append(tick=tick, disposition='tick-skipped', reason=reason)
    sys.exit(f'ERROR: {reason}; skipping this tick.')


def main(argv=None):
    """One tick: diff hercdb against the catalog, queue one deploy to close it."""
    sys.stdout.reconfigure(line_buffering=True)
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level, exclude=['neo4j', 'asyncio', 'globus_sdk'])

    profile = cluster.load_profile(args.cluster)
    cluster.export_cluster(profile)
    layout = Layout(profile)
    try:
        deploy = cluster.load_deploy_profile(profile)
    except RuntimeError as e:
        sys.exit(f'ERROR: {e}')
    tick = dt.now(tz.utc).strftime('%Y%m%dT%H%M%SZ')
    print(f'Cluster: {profile.name} | tick {tick}')

    check_hercdb_version()
    backend = make_backend(args)
    if not backend.check():
        sys.exit('ERROR: hercdb connection/auth check failed.')

    if not args.dry_run:
        layout.shared_dir.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(layout.shared_dir / LEDGER_NAME, enabled=not args.dry_run)
    queued_ids, attempts = ledger_history(ledger)

    on_cluster = in_flight_pipeline_ids()
    if on_cluster is None:
        skip_tick(ledger, tick, 'could not read squeue')
    in_flight = on_cluster & queued_ids
    if in_flight:
        print(f'Deploy in flight as {", ".join(sorted(in_flight))}; '
              f'nothing to do until it finishes.')
        finish_tick(layout, ledger, tick, args, submitted=[], candidates=[],
                    in_flight=in_flight, heartbeat_name=HEARTBEAT_NAME)
        return

    try:
        rows, owner = wanted(backend)
    except Exception as e:
        skip_tick(ledger, tick, f'could not build the work-list: {e}')
    state = read_state(deploy)
    if not rows and state:
        skip_tick(ledger, tick, f'hercdb lists no web datasets but '
                                f'{len(state)} object(s) are deployed')

    plan = reconcile(rows, owner, state)
    for row, reason in plan.skipped:
        print(f'  skip {row["path"]}: {reason}')

    held = hold(plan, len(state))
    if held:
        print(f'WARNING: holding {len(held)} retraction(s) against '
              f'{len(state)} live object(s); see '
              f'{layout.shared_dir / HELD_NAME}')
        ledger.append(tick=tick, disposition='retractions-held', ids=held,
                      live=len(state))
    if not args.dry_run:
        write_held(layout.shared_dir / HELD_NAME, held, tick, len(state))

    for row in plan.publish:
        row['attempts'] = attempts[row['path']]
    limit = len(plan.publish) if args.limit is None else args.limit
    retry = ({row['path'] for row in plan.publish} if args.retry_all
             else set(args.retry))
    selected, excluded = select(plan.publish, limit, args.retry_cap,
                                set(), {}, retry)
    report_excluded(excluded, ledger, tick)
    paths = [row['path'] for row in selected]
    retract = [*plan.retract, *(o for r in selected for o in r['replaces'])]

    print(f'Catalog: {len(rows)} wanted, {len(state)} deployed | '
          f'publishing {len(paths)} of {len(plan.publish)}, '
          f'retracting {len(retract)}')
    if not paths and not retract:
        print('Nothing to deploy.')
        finish_tick(layout, ledger, tick, args, submitted=[],
                    candidates=list(rows.values()), in_flight=in_flight,
                    heartbeat_name=HEARTBEAT_NAME)
        return

    if paths and not args.dry_run:
        layout.log_dir.mkdir(parents=True, exist_ok=True)
        from educelab.globus import config as globus_config, login as globus_login
        globus_login(globus_config.endpoint_uuids())

    # Logged before anything is queued, so no chain runs unrecorded.
    uber_job_id = 'uber-' + str(uuid_mod.uuid4())[:8]
    ledger.append(tick=tick, disposition='queued', uber_job_id=uber_job_id,
                  publish=paths, retract=retract)
    queue_deploy(uber_job_id, paths, retract, profile, layout, args.dry_run)

    finish_tick(layout, ledger, tick, args, submitted=[uber_job_id],
                candidates=list(rows.values()), in_flight=in_flight,
                heartbeat_name=HEARTBEAT_NAME)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print()
        print('Cancelled.')
        sys.exit(0)
