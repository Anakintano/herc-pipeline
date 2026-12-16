#!/usr/bin/env python3
"""Keep the public catalog in step with hercdb's finished web datasets.

The dispatcher for `pipeline_deploy.py`, and a reconciliation rather than a
queue: each tick builds the whole desired catalog -- one dataset per artifact --
diffs it against `deployed.json`, and queues one staging transfer plus one
deploy job that closes the difference. The deploy job stays mechanical and never
reads hercdb; everything that needs the whole picture happens here.

**Only released datasets are public.** hercdb's `released` flag means ready for
public consumption, so an unreleased dataset is never published. One already
live is replaced by its artifact's newest released dataset, or retracted if it
has none or the replacement isn't going out this tick. An older dataset only
stands in if it has the newest one's object id: a different id means it was built
under an earlier label, which may now be another tray's.

**Selection is a stand-in.** An artifact's dataset is its newest usable released
`WebProcessed` (`worklist.newest_usable`). The plan is for hercdb to name a curated
primary dataset per artifact instead; when it does, `wanted()` is the one
function to replace.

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


def object_id(ds):
    """The catalog id webify gave a dataset, from its directory name."""
    return object_id_from_job_name(PurePosixPath(ds['path']).name)


def wanted(backend):
    """The desired catalog, who owns each Web dataset path, and which of those
    paths are not released.

    Returns `({artifact_uuid: row}, {path: artifact_uuid}, {path})`. The path map
    covers every Web dataset seen, released or not, so a deployed record can be
    traced back to its artifact from its `output_path` alone.

    Artifacts come from hercdb's pipelines, since a Web dataset only exists as
    the output of one. Any backend error propagates: a partial catalog would
    read as retractions.
    """
    uuids = sorted({pl.get('artifact_uuid') for pl in backend.get_pipelines()
                    or [] if pl.get('artifact_uuid')})
    rows, owner, unreleased = {}, {}, set()
    for uuid in uuids:
        datasets = backend.get_datasets_for_educelabid(
            uuid, pipelines.WEB.output_ds_type) or []
        for ds in datasets:
            if ds.get('path'):
                owner[ds['path']] = uuid
                if ds.get('released') is not True:
                    unreleased.add(ds['path'])
        ds = newest_usable([d for d in datasets
                            if d.get('path') not in unreleased])
        if ds and object_id(ds) == object_id(newest_usable(datasets)):
            rows[uuid] = {
                'uuid': uuid,
                'path': ds['path'],
                'object_id': object_id(ds),
                'last_notes': None,
            }
    return rows, owner, unreleased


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

    An artifact may take over an object id live for another artifact only when
    that one is moving to a new id in the same run, as when two trays' labels
    were swapped in hercdb and both were rebuilt. Each row's `with` names the
    artifacts it must be published alongside; see `whole()`.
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
    pending = {}
    for artifact, row in natsorted(rows.items(), key=lambda kv: kv[1]['path']):
        oid = row['object_id']
        # The job refuses both of these outright, which would sink the batch.
        if claims[oid] > 1:
            plan.skipped.append(
                (row, f'object id {oid} is claimed by {claims[oid]} artifacts'))
            continue
        if oid in state and oid not in live_owner:
            plan.skipped.append(
                (row, f'object id {oid} is deployed for another artifact'))
            continue
        current = (state.get(oid) or {}).get('output_path') == row['path']
        if current and live.get(artifact) == [oid]:
            continue
        pending[artifact] = row

    def chain(artifact):
        """The artifacts whose ids this one's publish displaces, itself first,
        or None if one of them keeps its id."""
        seen = [artifact]
        while True:
            holder = live_owner.get(pending[seen[-1]]['object_id'], seen[-1])
            if holder in seen:
                return seen
            if holder not in pending:
                return None
            seen.append(holder)

    chains = {a: chain(a) for a in pending}
    group = {}
    for members in filter(None, chains.values()):
        merged = set(members).union(*(group.get(a, ()) for a in members))
        for a in merged:
            group[a] = merged
    taken = {row['object_id'] for a, row in pending.items()
             if chains[a] and live_owner.get(row['object_id'], a) != a}

    for artifact, row in pending.items():
        oid = row['object_id']
        if chains[artifact] is None:
            plan.skipped.append(
                (row, f'object id {oid} is deployed for another artifact'))
            continue
        replaces = [o for o in live.get(artifact, [])
                    if o != oid and o not in taken]
        others = sorted(group.get(artifact, {artifact}) - {artifact})
        plan.publish.append({**row, 'replaces': replaces, 'with': others})
    return plan


def whole(rows):
    """`rows` less any whose handover partners are not all among them.

    Half a handover breaks the deploy: the artifact left behind keeps the
    object id the other has just overwritten, so `uuids.json` would map its
    partner's UUID to two objects.
    """
    while True:
        chosen = {r.get('uuid') for r in rows}
        kept = [r for r in rows if chosen.issuperset(r.get('with') or ())]
        if len(kept) == len(rows):
            return kept
        rows = kept


def stranded(state, unreleased, publish, retract):
    """Live ids with an unreleased dataset that nothing else this tick takes
    down: their replacement was skipped, parked or left for a later tick."""
    going = {row['object_id'] for row in publish} | set(retract)
    return [oid for oid, rec in natsorted(state.items(), key=lambda kv: kv[0])
            if rec.get('output_path') in unreleased and oid not in going]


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
    plan.publish = whole([r for r in plan.publish if not r['replaces']])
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
    each dataset path since that path was last seen live."""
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
                elif rec.get('disposition') == 'published':
                    for path in rec.get('paths') or []:
                        attempts.pop(path, None)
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
        rows, owner, unreleased = wanted(backend)
    except Exception as e:
        skip_tick(ledger, tick, f'could not build the work-list: {e}')
    state = read_state(deploy)
    if not owner and state:
        skip_tick(ledger, tick, f'hercdb lists no web datasets but '
                                f'{len(state)} object(s) are deployed')

    plan = reconcile(rows, owner, state)
    for row, reason in plan.skipped:
        print(f'  skip {row["path"]}: {reason}')

    # A path that went live had no failures worth counting toward the cap.
    unsettled = {row['path'] for row in plan.publish}
    landed = sorted({rec.get('output_path') for rec in state.values()}
                    & set(attempts) - unsettled)
    if landed:
        ledger.append(tick=tick, disposition='published', paths=landed)

    held = hold(plan, len(state))

    for row in plan.publish:
        row['attempts'] = attempts[row['path']]
    limit = len(plan.publish) if args.limit is None else args.limit
    retry = ({row['path'] for row in plan.publish} if args.retry_all
             else set(args.retry))
    selected, excluded = select(plan.publish, limit, args.retry_cap,
                                set(), {}, retry)
    report_excluded(excluded, ledger, tick)
    kept = whole(selected)
    for row in selected:
        if row not in kept:
            print(f'  hold {row["path"]}: its handover partners were not '
                  f'selected this tick')

    chosen = Plan(publish=kept, retract=plan.retract)
    left = stranded(state, unreleased, kept, [*held, *chosen.retractions()])
    if held:
        held += left
    else:
        chosen.retract = [*chosen.retract, *left]
        held = hold(chosen, len(state))
    if held:
        print(f'WARNING: holding {len(held)} retraction(s) against '
              f'{len(state)} live object(s); see '
              f'{layout.shared_dir / HELD_NAME}')
        ledger.append(tick=tick, disposition='retractions-held', ids=held,
                      live=len(state))
    if not args.dry_run:
        write_held(layout.shared_dir / HELD_NAME, held, tick, len(state))

    paths = [row['path'] for row in chosen.publish]
    retract = chosen.retractions()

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
