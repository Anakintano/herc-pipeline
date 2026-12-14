#!/usr/bin/env python3
"""Unattended spectral dispatcher: submit N spectral pipelines per tick.

Runs on a schedule (scrontab) rather than at a prompt, so every decision the
interactive submitter asks an operator to make has to be made from data instead:

| interactive                       | here                                       |
|-----------------------------------|--------------------------------------------|
| type a P.Herc., pick a tray        | hercdb's spectral work-list                |
| pick a dataset from a list         | the work-list is already newest-per-artifact|
| accept/edit the three names        | `default_names()`, unedited                |
| decide when to stop               | the throttle                               |

It **imports** `submit_spectral_pipeline.queue_pipeline()` rather than driving
the CLI: `main()` there is the only interactive part, and `queue_pipeline()` is
not, so there is no TTY to fake and no prompt to answer.

What it does not do, deliberately:

- **Choose between candidates.** Ordering is P.Herc. then cornice/pezzo (or
  acquisition date under ``--order date``), both from hercdb properties. Nothing
  reads the archive or parses a dataset directory name to decide what runs.
- **Fall back to an older scan.** The work-list is one row per artifact, its
  newest complete scan. If that scan keeps failing, the artifact is parked at the
  retry cap for a human, not quietly satisfied with older data.
- **Guess about ambiguity.** Scans spanning several P.Herc. numbers have no
  single object directory to publish under; hercdb reports them separately and
  they are logged here, once, rather than being retried forever.

## Durable state

Two files under the layout's shared dir, both append-only:

``spectral-autoqueue.jsonl``
    The master log: one record per dataset the dispatcher acted on or
    deliberately excluded, plus a summary per tick. Written **before** the
    submission it describes, so a crash between `sbatch` and hercdb recording
    leaves evidence rather than a silent gap. It is also what stops a dataset
    being queued twice: a candidate whose last `queued` record names an uber job
    still in `squeue` is already in flight, and hercdb cannot know that (its
    Process stays `submitted` until the job reports).

    Datasets merely *not reached yet* are not logged. At ~3,500 candidates and an
    hourly tick that would be ~84k lines a day of "still waiting", burying the
    handful of records that say something happened.

``spectral-autoqueue.heartbeat``
    Rewritten each successful tick. Its staleness is the monitor: scrontab does
    not backfill missed intervals and silently disables an entry that gets
    cancelled, so "the last tick was 9 hours ago" is the only signal that the
    schedule has stopped.
"""
import argparse
import sys
from datetime import datetime as dt, timezone as tz

from educelab.hpc.slurm import add_cwd_to_path

# add cwd to path so the local cluster/common modules import under slurm
add_cwd_to_path()
import cluster
from common import Layout, setup_logging
from hercdb_backend import make_backend, add_backend_args, export_client_env
from _hercdb_compat import check_hercdb_version

import submit_uber_pipeline as uber
from submit_uber_pipeline import run_batch
import submit_spectral_pipeline as spectral
import pipelines
# The pipeline-agnostic half, extracted to `autoqueue`. Re-imported into this
# namespace rather than reached through the module, so `spectral_autoqueue.select`
# and friends still resolve for anything that had them here -- including
# tests/test_spectral_autoqueue.py, which is unchanged by the move and is the
# proof it was one. `sp` comes along for the same reason: that suite patches
# `subprocess.run` through this module's handle on it.
from autoqueue import (Ledger, as_tray, finish_tick, in_flight_pipeline_ids,
                       order_candidates, report_ambiguous, report_excluded,
                       select, sp, submit_one)

# Conservative starting point, both overridable. The per-tick cap is what an
# hourly schedule adds; the in-flight cap is what the cluster and Globus see at
# once and is the one that actually governs load. See the plan's §4a for why
# hourly ticks with a low per-tick cap beat rarer, larger batches.
DEFAULT_PER_TICK = 4
DEFAULT_MAX_IN_FLIGHT = 8

# Attempts past which a dataset is a human's problem. Counted from hercdb's SPEC
# Processes for that dataset, so it survives losing the ledger.
DEFAULT_RETRY_CAP = 2

LEDGER_NAME = 'spectral-autoqueue.jsonl'
HEARTBEAT_NAME = 'spectral-autoqueue.heartbeat'


def main():
    sys.stdout.reconfigure(line_buffering=True)

    parser = argparse.ArgumentParser(
        description='Submit spectral pipelines for unprocessed datasets.')
    parser.add_argument('--limit', type=int, default=DEFAULT_PER_TICK,
                        help=f'Maximum pipelines to submit this tick '
                             f'(default: {DEFAULT_PER_TICK}).')
    parser.add_argument('--max-in-flight', type=int,
                        default=DEFAULT_MAX_IN_FLIGHT,
                        help=f'Cap on pipelines running at once across all '
                             f'ticks (default: {DEFAULT_MAX_IN_FLIGHT}).')
    parser.add_argument('--retry-cap', type=int, default=DEFAULT_RETRY_CAP,
                        help=f'Skip a dataset after this many failed attempts '
                             f'(default: {DEFAULT_RETRY_CAP}).')
    parser.add_argument('--retry', action='append', default=[], metavar='PATH',
                        help='Ignore the retry cap for this dataset path. '
                             'Repeatable.')
    parser.add_argument('--order', choices=['pherc', 'date'], default='pherc',
                        help='Work through the backlog by P.Herc. number '
                             '(default) or oldest acquisition first.')
    parser.add_argument('--dry-run', '-n', action='store_true',
                        help='Report what would be submitted; queue nothing, '
                             'record nothing, write no ledger or heartbeat.')
    parser.add_argument('--report-ambiguous', action='store_true',
                        help='List the complete scans hercdb declines to assign '
                             'to one object (a tray spanning several P.Herc.) '
                             'and exit. These need a human to say where their '
                             'output belongs; nothing else surfaces them.')
    parser.add_argument('--cluster', default=None,
                        help='Cluster profile to submit against (overrides '
                             '$EL_CLUSTER and the config\'s active key).')
    parser.add_argument('--log-level',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR',
                                 'CRITICAL'], type=str.upper, default='INFO')
    add_backend_args(parser)
    args = parser.parse_args()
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

    if args.report_ambiguous:
        # A report, not part of a tick: these are excluded from the work-list by
        # construction, so an ordinary tick never sees them and would otherwise
        # never mention them. Queried on request rather than every tick because
        # it re-runs the same full scan for a set that changes only when the
        # database does.
        report_ambiguous(pipelines.SPEC, backend)
        return

    candidates = backend.get_unprocessed_spectral_datasets()
    # Created here rather than alongside the log dir at the submission below,
    # because the ledger and the heartbeat both live in it and every path out of
    # this function writes at least one of them -- including the two that queue
    # nothing. On a first deployment, or after scratch is purged, a healthy
    # "nothing to submit" tick would otherwise drop exactly the heartbeat that
    # says the schedule is still alive.
    if not args.dry_run:
        layout.shared_dir.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(layout.shared_dir / LEDGER_NAME, enabled=not args.dry_run)

    in_flight = in_flight_pipeline_ids()
    if in_flight is None:
        # Sit this one out rather than guess. Without squeue there is no way to
        # tell a dataset that is mid-pipeline from one that failed and is due a
        # retry, and both look identical on the work-list -- so proceeding would
        # re-submit live work. Nonzero exit and no heartbeat, so a persistent
        # failure shows up as a stale heartbeat instead of a quiet stall.
        ledger.append(tick=tick, disposition='tick-skipped',
                      reason='squeue unreadable', work_list=len(candidates))
        sys.exit('ERROR: could not read squeue; skipping this tick rather than '
                 'risk re-submitting work already in flight.')

    # Only this dispatcher's own runs count against its cap: every pipeline is
    # named `uber-<id>-<stage>`, so unnarrowed the other dispatchers' runs would
    # use up this one's slots. See processed_autoqueue for the trade-off.
    last_queued = ledger.last_queued_job()
    on_cluster = in_flight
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
                    heartbeat_name=HEARTBEAT_NAME)
        return

    if not args.dry_run:
        layout.log_dir.mkdir(parents=True, exist_ok=True)
        from educelab.globus import config as globus_config, login as globus_login
        globus_login(globus_config.endpoint_uuids())

    pipeline_ids, _cfgs = run_batch(
        selected,
        lambda row: submit_one(pipelines.SPEC, spectral.queue_pipeline, row,
                               layout, args.dry_run, not args.dry_run,
                               ledger, tick),
        shared_dir=layout.shared_dir,
        list_pipeline_ids=True,
        save_configs=False)

    finish_tick(layout, ledger, tick, args, submitted=pipeline_ids,
                candidates=candidates, in_flight=in_flight,
                heartbeat_name=HEARTBEAT_NAME)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print()
        print('Cancelled.')
        sys.exit(0)
