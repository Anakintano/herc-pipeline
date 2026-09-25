#!/usr/bin/env python3
"""Submit reconstructions for every PGS raw dataset that has none, unattended.

A wrapper in the `submit_pipeline` sense: its whole contribution is a selection
policy -- every `PGSRaw` with no completed PGS Process, in P.Herc. order, N at a
time -- plus the throttling that makes running it on a schedule safe. It adds
nothing to `submit_recon_pipeline.py`, and a differently-selecting campaign
(`"register P.Herc. 1, 3, 5 and 7"`) is a sibling script rather than a flag here.

Everything pipeline-agnostic lives in `autoqueue`; this module is the constants,
the descriptor reference and a `main()`.

**There is no automatic retry, and `--retry-cap 1` is doing two jobs.**

A blind retry costs ~90 core-hours, roughly 30x a spectral one, and recon
failures are overwhelmingly systematic -- no sample square, a missing
`metadata.json`, an OOM wanting a bigger `--mem` -- rather than transient. Worse,
a resubmission mints a new pipeline name and therefore a new working directory,
**throwing away the resumable state** that `pipeline/README.md`'s resume section
exists to use: the right response to a failed `refine` is to rerun that stage
against the working directory it left, not to redo the four stages before it.
So a failure parks the dataset and the ledger records the `uber_job_id` and
dataset name a human needs to find the working directory.

The cap is also what stops a hand-run being duplicated. `attempts` counts *every*
PGS Process on a dataset whatever its status, so a reconstruction someone
launched by hand -- which sits at `submitted` for 4-5 hours while its `PGSRaw`
stays on the work-list -- reads `attempts=1` here and is parked. Raising the cap
to 2 reopens that: a dataset with one prior attempt and a hand-run in flight
reads `1 < 2` and gets queued again, buying a duplicate reconstruction. Raising
it is therefore a design change, not a throttle adjustment, and
`tests/test_recon_autoqueue.py` pins the coupling.

**The throttle numbers are a starting point; set them from real ticks.**

`--limit` sits *below* `--max-in-flight`, unlike the spectral dispatcher's 8/8.
Four reconstructions submitted in one tick march through the chain in lockstep --
four `calibrate` jobs on 32 CPUs each at once, then four `refine` jobs contending
for a GPU and 224G apiece two hours later. A lower per-tick cap de-phases them,
which is what spreads the GPU and big-memory demand.

`--max-in-flight` is bounded by memory and CPU rather than by GPUs, which is not
what the design expected. Averaged over its 4.4 hours a pipeline occupies ~16.5
cores, ~136 GB and ~0.49 of a GPU, so ECC's five nodes (320 cores, 2,518 GiB, 20
H100s) support ~19 by CPU, ~18 by memory and ~41 by GPU. `refine` is most of
that footprint: 224G held for 44% of the pipeline's life.

**Published datasets are reclaimed; staged inputs are already someone else's
job.** The cleanup job deletes the staged raw as each pipeline archives. The
reclaim pass here deletes the *published* dataset `--keep-output-days` after its
archive was confirmed, on the evidence of the marker that job wrote and a
re-check that hercdb still calls the Process completed. Without it a campaign
accumulates ~33 GB per dataset and fills a 50 TB quota in under a fortnight at
eight in flight.

Age is the only rule. A free-space floor was built and removed: under a project
quota `shutil.disk_usage` reports the *filesystem*, which on ECC reads ~985 TB
against a 50 TB allocation, and no stable way to read the quota is available on
the cluster -- so the floor would have read as protection while never firing.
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
import submit_recon_pipeline as recon
import pipelines
from autoqueue import (Ledger, finish_tick, in_flight_pipeline_ids,
                       order_candidates, reclaim, report_ambiguous,
                       report_excluded, select, submit_one)

# Starting points, all overridable; see the module docstring for the arithmetic.
DEFAULT_PER_TICK = 2
DEFAULT_MAX_IN_FLIGHT = 8

# Not a tuning knob. See the module docstring.
DEFAULT_RETRY_CAP = 1

# Days a published dataset stays on scratch after its archive is confirmed. The
# copy that matters is on Seagate within minutes; this window is just-in-case.
DEFAULT_KEEP_OUTPUT_DAYS = 3

LEDGER_NAME = 'recon-autoqueue.jsonl'
HEARTBEAT_NAME = 'recon-autoqueue.heartbeat'


def main():
    sys.stdout.reconfigure(line_buffering=True)

    parser = argparse.ArgumentParser(
        description='Submit reconstructions for unprocessed PGS datasets.')
    parser.add_argument('--limit', type=int, default=DEFAULT_PER_TICK,
                        help=f'Maximum pipelines to submit this tick '
                             f'(default: {DEFAULT_PER_TICK}).')
    parser.add_argument('--max-in-flight', type=int,
                        default=DEFAULT_MAX_IN_FLIGHT,
                        help=f'Cap on pipelines running at once across all '
                             f'ticks (default: {DEFAULT_MAX_IN_FLIGHT}).')
    parser.add_argument('--retry-cap', type=int, default=DEFAULT_RETRY_CAP,
                        help=f'Skip a dataset after this many attempts '
                             f'(default: {DEFAULT_RETRY_CAP}). Raising this is '
                             f'a design change; see the module docstring.')
    parser.add_argument('--retry', action='append', default=[], metavar='PATH',
                        help='Ignore the retry cap for this dataset path. '
                             'Repeatable.')
    parser.add_argument('--keep-output-days', type=float,
                        default=DEFAULT_KEEP_OUTPUT_DAYS,
                        help=f'Delete a published dataset this long after its '
                             f'archive is confirmed (default: '
                             f'{DEFAULT_KEEP_OUTPUT_DAYS}).')
    parser.add_argument('--no-reclaim', action='store_true',
                        help='Skip the reclaim pass; submit only.')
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
        report_ambiguous(pipelines.PGS, backend)
        return

    candidates = backend.get_unprocessed_datasets(pipelines.PGS.proc_type)
    # Created here rather than at the submission below, because every path out
    # of this function writes the ledger or the heartbeat -- including the ones
    # that queue nothing. A healthy "nothing to submit" tick would otherwise
    # drop exactly the heartbeat that says the schedule is still alive.
    if not args.dry_run:
        layout.shared_dir.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(layout.shared_dir / LEDGER_NAME, enabled=not args.dry_run)

    in_flight = in_flight_pipeline_ids()
    if in_flight is None:
        # Sit this one out rather than guess. Without squeue there is no way to
        # tell a dataset that is mid-pipeline from one that failed and is due a
        # retry, and both look identical on the work-list -- so proceeding would
        # re-submit live work. Nonzero exit and no heartbeat, so a persistent
        # failure shows up as a stale heartbeat rather than a quiet stall.
        ledger.append(tick=tick, disposition='tick-skipped',
                      reason='squeue unreadable', work_list=len(candidates))
        sys.exit('ERROR: could not read squeue; skipping this tick rather than '
                 'risk re-submitting work already in flight.')

    # Reclaim before deciding what to submit, so a tick that frees space can use
    # it. Never inline: it queues one cleanup job and moves on.
    cpu_job_args = ['-A', profile.cpu_account, '-p', profile.cpu_partition]
    if not args.no_reclaim:
        reclaim(pipelines.PGS, backend, layout, ledger, tick,
                keep_days=args.keep_output_days, cpu_job_args=cpu_job_args,
                dry_run=args.dry_run)

    room = max(0, args.max_in_flight - len(in_flight))
    limit = min(args.limit, room)

    print(f'Work-list: {len(candidates)} | in flight: {len(in_flight)}'
          f'/{args.max_in_flight} | submitting up to {limit}')
    ordered = order_candidates(candidates, args.order)
    selected, excluded = select(ordered, limit, args.retry_cap, in_flight,
                                ledger.last_queued_job(), set(args.retry))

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
        lambda row: submit_one(pipelines.PGS, recon.queue_pipeline, row,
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
