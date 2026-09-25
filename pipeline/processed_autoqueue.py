"""The dispatcher tick for a pipeline that consumes published datasets.

`reg_autoqueue.py` and `web_autoqueue.py` differ only in their descriptor, their
submitter and their throttle defaults, so the tick itself lives here and each of
them is a docstring, its constants and a `main()`. The recon and spectral
dispatchers keep their own `main()` bodies: those two are what ECC runs live, and
`autoqueue.submit_one()` already serves them.

The one thing this does that `autoqueue.submit_one()` cannot is build a config
with **several** inputs. `submit_one()` keys on `kind.inputs[0]` and says so --
*"a multi-input pipeline needs a wrapper that builds its own config"* -- so this
is that wrapper, and the live recon path stays untouched.

Reclaim is deliberately absent. REG and WEB outputs are small and their jobs
quick, so nothing here deletes a published dataset; add it only if scratch
actually fills.
"""
import argparse
import sys
import uuid as uuid_mod
from datetime import datetime as dt, timezone as tz

import cluster
import worklist
from common import Layout, setup_logging
from hercdb_backend import make_backend, add_backend_args, export_client_env
from _hercdb_compat import check_hercdb_version

import submit_uber_pipeline as uber
from submit_uber_pipeline import default_names, object_name, run_batch
from autoqueue import (Ledger, as_tray, finish_tick, in_flight_pipeline_ids,
                       order_candidates, report_excluded, select)


def build_parser(description, per_tick, max_in_flight, retry_cap):
    """The flags every processed-input dispatcher takes.

    The same surface as `recon_autoqueue.py` minus the reclaim and
    `--report-ambiguous` options, which have nothing to act on here: ambiguity is
    a property of a raw scan spanning several objects, and by the time a
    registration is a candidate its inputs have already been published under one.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--limit', type=int, default=per_tick,
                        help=f'Maximum pipelines to submit this tick '
                             f'(default: {per_tick}).')
    parser.add_argument('--max-in-flight', type=int, default=max_in_flight,
                        help=f'Cap on pipelines running at once across all '
                             f'ticks (default: {max_in_flight}).')
    parser.add_argument('--retry-cap', type=int, default=retry_cap,
                        help=f'Skip an artifact after this many attempts '
                             f'(default: {retry_cap}).')
    parser.add_argument('--retry', action='append', default=[], metavar='PATH',
                        help='Ignore the retry cap for this dataset path. '
                             'Repeatable.')
    parser.add_argument('--order', choices=['pherc', 'date'], default='pherc',
                        help='Work through the backlog by P.Herc. number '
                             '(default) or oldest input first.')
    parser.add_argument('--dry-run', '-n', action='store_true',
                        help='Report what would be submitted; queue nothing, '
                             'record nothing, write no ledger or heartbeat.')
    parser.add_argument('--cluster', default=None,
                        help='Cluster profile to submit against (overrides '
                             '$EL_CLUSTER and the config\'s active key).')
    parser.add_argument('--log-level',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR',
                                 'CRITICAL'], type=str.upper, default='INFO')
    add_backend_args(parser)
    return parser


def submit_one(kind, queue_pipeline, row, layout, dry_run, record, ledger, tick):
    """Queue one pipeline for one work-list row, logging before it submits.

    The multi-input twin of `autoqueue.submit_one()`: same order of operations,
    but the config carries one key per `kind.inputs` entry instead of one.

    The id is minted here rather than inside `queue_pipeline` so the ledger entry
    lands *before* anything is queued. A crash after sbatch but before the log
    would leave jobs running that no later tick knows about; the reverse gap is
    harmless, since a record naming an id that never reached the scheduler
    matches nothing in squeue.
    """
    tray = as_tray(row)
    pipeline_name, group_title, item_title = default_names(tray)
    config = {
        'pipeline_name': pipeline_name,
        'object_name': object_name(tray),
        # queue_pipeline reads `path` off each of these and sends it back to
        # hercdb unmodified. Published datasets, so no Dailies-style re-rooting.
        **{spec.key: {'path': row['paths'][spec.key]} for spec in kind.inputs},
        'group_title': group_title,
        'item_title': item_title,
        'artifact_uuid': row['uuid'],
    }

    uber_job_id = 'uber-' + str(uuid_mod.uuid4())[:8]
    ledger.append(tick=tick, disposition='queued', path=row['path'],
                  uuid=row['uuid'], pherc=row['pherc'], cornice=row['cornice'],
                  pezzo=row['pezzo'], uber_job_id=uber_job_id,
                  attempt=row['attempts'] + 1,
                  paths=row['paths'])

    return queue_pipeline(
        **config, uber_job_id=uber_job_id, dry_run=dry_run, record=record,
        layout=layout)


def main(kind, queue_pipeline, description, ledger_name, heartbeat_name,
         per_tick, max_in_flight, retry_cap, argv=None):
    """One tick: decide what is ready, throttle it, queue it, leave a heartbeat."""
    sys.stdout.reconfigure(line_buffering=True)

    args = build_parser(description, per_tick, max_in_flight,
                        retry_cap).parse_args(argv)
    setup_logging(args.log_level, exclude=['neo4j', 'asyncio', 'globus_sdk'])

    # Resolve the cluster once and pin it, so the queued jobs inherit the same
    # one via --export=ALL. load_profile() deliberately does not export.
    profile = cluster.load_profile(args.cluster)
    cluster.export_cluster(profile)
    layout = Layout(profile)
    tick = dt.now(tz.utc).strftime('%Y%m%dT%H%M%SZ')
    print(f'Cluster: {profile.name} | tick {tick}')

    check_hercdb_version()
    backend = make_backend(args)
    uber.set_backend(backend)
    export_client_env(args)

    # Exit nonzero rather than logging and continuing: an expired token produces
    # a tick that "succeeds" doing nothing, which is invisible until someone
    # notices the backlog has not moved.
    if not backend.check():
        sys.exit('ERROR: hercdb connection/auth check failed.')

    candidates = worklist.candidates(kind, backend)
    # Created before the early returns below, because every path out of here
    # writes the ledger or the heartbeat -- including the ones that queue
    # nothing. A healthy "nothing to submit" tick would otherwise drop exactly
    # the heartbeat that says the schedule is still alive.
    if not args.dry_run:
        layout.shared_dir.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(layout.shared_dir / ledger_name, enabled=not args.dry_run)

    last_queued = ledger.last_queued_job()

    on_cluster = in_flight_pipeline_ids()
    if on_cluster is None:
        # Sit this one out rather than guess: a candidate stays ready until its
        # output is published, so proceeding without knowing what is running
        # would re-submit live work. Checked before the narrowing below, because
        # an empty set and "could not tell" must not look alike.
        ledger.append(tick=tick, disposition='tick-skipped',
                      reason='squeue unreadable', work_list=len(candidates))
        sys.exit('ERROR: could not read squeue; skipping this tick rather than '
                 'risk re-submitting work already in flight.')

    # Only *this* pipeline's runs count against its own cap. Every pipeline on
    # the cluster is named `uber-<id>-<stage>` whatever produced it, so
    # in_flight_pipeline_ids() cannot tell a registration from a reconstruction
    # -- and unnarrowed, a recon campaign at 20 in flight leaves a REG
    # dispatcher capped at 8 with no room, every tick, forever. The ledger is
    # what makes them separable: it records the id of everything this dispatcher
    # queued, so intersecting gives this pipeline's own live runs.
    #
    # The cost is that a REG someone submitted by hand is not counted, so the
    # cap can be exceeded by however many of those are running. That is a load
    # question, not a correctness one: hercdb `attempts` still sees the hand-run
    # and parks the artifact, so it cannot be submitted twice.
    in_flight = on_cluster & set(last_queued.values())

    room = max(0, args.max_in_flight - len(in_flight))
    limit = min(args.limit, room)

    print(f'Work-list: {len(candidates)} | in flight: {len(in_flight)}'
          f'/{args.max_in_flight} ({len(on_cluster)} pipelines on the cluster) '
          f'| submitting up to {limit}')
    ordered = order_candidates(candidates, args.order)
    selected, excluded = select(ordered, limit, args.retry_cap, in_flight,
                                last_queued, set(args.retry))

    report_excluded(excluded, ledger, tick)

    if not selected:
        print('Nothing to submit.')
        finish_tick(layout, ledger, tick, args, submitted=[],
                    candidates=candidates, in_flight=in_flight,
                    heartbeat_name=heartbeat_name)
        return

    if not args.dry_run:
        layout.log_dir.mkdir(parents=True, exist_ok=True)
        from educelab.globus import config as globus_config, login as globus_login
        globus_login(globus_config.endpoint_uuids())

    pipeline_ids, _cfgs = run_batch(
        selected,
        lambda row: submit_one(kind, queue_pipeline, row, layout, args.dry_run,
                               not args.dry_run, ledger, tick),
        shared_dir=layout.shared_dir,
        list_pipeline_ids=True,
        save_configs=False)

    finish_tick(layout, ledger, tick, args, submitted=pipeline_ids,
                candidates=candidates, in_flight=in_flight,
                heartbeat_name=heartbeat_name)
