#!/usr/bin/env python3
"""Find hercdb Processes whose jobs are gone and mark them failed.

A Process sits at `submitted` until one of its jobs reports. A hard kill -- a
blanket `scancel`, a node failure -- that also takes out the failure sentinel
leaves it there for good, and the dispatchers keep counting it as an attempt in
flight. This compares hercdb against squeue and sacct and says, per pipeline:

    killed          `submitted`, nothing left in squeue, every job ended without
                    the data job completing. `--apply` marks it `failed`.
    unreported      `submitted`, but the data job COMPLETED: it finished and its
                    report was lost. Left alone; look at its log.
    unknown         `submitted`, no `<pipeline>.id` file or no sacct record.
                    Left alone.
    not-archived    `completed`, but its `-archive` job did not complete, so the
                    output may not be on Seagate. `--mark-archiving` sets it
                    `archiving`, which hands it to archive_sweep.py.

Read-only unless `--apply`. Run on the cluster's login node with the venv
active: it needs squeue and sacct, and reads `<shared>/<pipeline>.id`.
"""
import argparse
import subprocess as sp
import sys
from datetime import datetime as dt, timedelta, timezone as tz

from educelab.hpc.slurm import add_cwd_to_path

# add cwd to path so the local cluster/common modules import under slurm
add_cwd_to_path()
import cluster
from common import Layout, setup_logging
from hercdb_backend import make_backend, add_backend_args
from hercdb_status import _MAX_NOTE
from _hercdb_compat import check_hercdb_version
from autoqueue import in_flight_pipeline_ids

# sacct states of a job that may still run. Anything else has ended.
_LIVE_STATES = {'PENDING', 'RUNNING', 'REQUEUED', 'RESIZING', 'SUSPENDED',
                'CONFIGURING', 'COMPLETING', 'REQUEUE_HOLD', 'REQUEUE_FED'}

# Pipeline summaries that may still hold a `submitted` Process.
_OPEN_SUMMARIES = {'running', 'partially_completed', 'unknown(error)'}

DEFAULT_ARCHIVE_DAYS = 60


def read_job_ids(shared_dir, pipeline_id):
    """Job ids from `<shared>/<pipeline>.id`, or None if there is no such file."""
    try:
        text = (shared_dir / f'{pipeline_id}.id').read_text()
    except FileNotFoundError:
        return None
    return [line.strip() for line in text.splitlines() if line.strip()]


def parse_sacct(text):
    """`sacct -X -n -P -o JobID,JobName,State` output -> {job_id: (name, state)}.

    `State` can read `CANCELLED by 1234`; only the first word is kept.
    """
    jobs = {}
    for line in text.splitlines():
        parts = line.strip().split('|')
        if len(parts) < 3:
            continue
        job_id, name, state = parts[:3]
        jobs[job_id] = (name, state.split()[0] if state.split() else '')
    return jobs


def sacct_jobs(job_ids):
    """{job_id: (name, state)} for `job_ids`, or None if sacct failed."""
    jobs = {}
    for i in range(0, len(job_ids), 200):
        try:
            out = sp.run(['sacct', '-X', '-n', '-P', '-o', 'JobID,JobName,State',
                          '-j', ','.join(job_ids[i:i + 200])],
                         capture_output=True, text=True, timeout=120)
        except (OSError, sp.SubprocessError) as e:
            print(f'WARNING: could not run sacct: {e}')
            return None
        if out.returncode != 0:
            print(f'WARNING: sacct exited {out.returncode}: {out.stderr.strip()}')
            return None
        jobs.update(parse_sacct(out.stdout))
    return jobs


def stage_of(pipeline_id, job_name):
    """`uber-1a2b3c4d-recon-finish` -> `recon-finish`."""
    return job_name.removeprefix(f'{pipeline_id}-')


def classify(process, pipeline_id, jobs):
    """One `submitted` or `completed` Process -> (category, detail), or None.

    `jobs` is this pipeline's sacct records, None if there were none to read.
    None means nothing to report.
    """
    if process['status'] == 'submitted':
        if not jobs:
            return 'unknown', 'no job ids or no sacct record'
        if any(state in _LIVE_STATES for _n, state in jobs.values()):
            return None
        data = jobs.get(process.get('slurm_id') or '')
        if data and data[1] == 'COMPLETED':
            return 'unreported', f'{stage_of(pipeline_id, data[0])} COMPLETED'
        return 'killed', ', '.join(
            f'{stage_of(pipeline_id, name)} {state}'
            for _id, (name, state) in sorted(jobs.items()))

    if process['status'] == 'completed' and jobs:
        archives = [state for name, state in jobs.values()
                    if name.endswith('-archive')]
        if archives and 'COMPLETED' not in archives:
            return 'not-archived', f'archive {", ".join(archives)}'
    return None


def started_since(summary, cutoff):
    """Whether a pipeline summary's `start_time` is on or after `cutoff`."""
    try:
        return dt.fromisoformat(summary.get('start_time', '')[:10]).date() >= cutoff
    except ValueError:
        return False


def main():
    sys.stdout.reconfigure(line_buffering=True)

    parser = argparse.ArgumentParser(
        description='Mark hercdb Processes whose jobs are gone as failed.')
    parser.add_argument('--apply', action='store_true',
                        help='Mark the `killed` Processes failed. Without it, '
                             'only report.')
    parser.add_argument('--mark-archiving', action='store_true',
                        help='With --apply, also mark the `not-archived` '
                             'Processes archiving, so archive_sweep.py archives '
                             'them. Needs a hercdb server that accepts it.')
    parser.add_argument('--note', default='killed',
                        help='Prefix for the failure note, e.g. "pscratch-full '
                             'shutdown 2026-10-06" (default: killed).')
    parser.add_argument('--archive-days', type=int,
                        default=DEFAULT_ARCHIVE_DAYS,
                        help='Check the archive job of completed pipelines '
                             'started in the last N days (default: '
                             f'{DEFAULT_ARCHIVE_DAYS}; 0 skips the check).')
    parser.add_argument('--cluster', default=None,
                        help='Cluster profile (overrides $EL_CLUSTER and the '
                             'config\'s active key).')
    parser.add_argument('--log-level',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR',
                                 'CRITICAL'], type=str.upper, default='INFO')
    add_backend_args(parser)
    args = parser.parse_args()
    setup_logging(args.log_level, exclude=['neo4j', 'asyncio'])

    layout = Layout(cluster.load_profile(args.cluster))
    check_hercdb_version()
    backend = make_backend(args)
    if not backend.check():
        sys.exit('ERROR: hercdb connection/auth check failed.')

    live = in_flight_pipeline_ids(include_stuck=True)
    if live is None:
        sys.exit('ERROR: could not read squeue; refusing to guess what is live.')

    cutoff = (dt.now(tz.utc) - timedelta(days=args.archive_days)).date()
    summaries = [
        s for s in backend.get_pipelines()
        if s['pipeline_id'] not in live
        and (s['status'] in _OPEN_SUMMARIES
             or (args.archive_days and s['status'] == 'completed'
                 and started_since(s, cutoff)))]
    print(f'{len(live)} pipeline(s) live in squeue; checking {len(summaries)}.')

    found = []  # (category, pipeline_id, proc_type, detail)
    for s in summaries:
        pid = s['pipeline_id']
        processes = [p for p in backend.get_pipeline_stages(pid) or []
                     if p.get('status') in ('submitted', 'completed')]
        if not processes:
            continue
        job_ids = read_job_ids(layout.shared_dir, pid)
        jobs = sacct_jobs(job_ids) if job_ids else None
        for p in processes:
            result = classify(p, pid, jobs)
            if result:
                found.append((result[0], pid, p['proc_type'], result[1]))

    for category in ('killed', 'unreported', 'unknown', 'not-archived'):
        rows = [f for f in found if f[0] == category]
        if not rows:
            continue
        print(f'\n{category} ({len(rows)}):')
        for _c, pid, proc_type, detail in rows:
            print(f'  {pid}  {proc_type:4}  {detail}')

    killed = [f for f in found if f[0] == 'killed']
    if killed:
        print('\nWorking directories of killed pipelines (not deleted):')
        for _c, pid, _t, _d in killed:
            for d in sorted(layout.working_dir.glob(f'{pid}-*')):
                print(f'  {d}')

    if not args.apply:
        if killed:
            print(f'\nDry run: --apply would mark {len(killed)} Process(es) '
                  'failed.')
        return

    now = dt.now(tz.utc).isoformat()
    marked = 0
    for _c, pid, proc_type, detail in killed:
        note = f'{args.note}: {detail}'[:_MAX_NOTE]
        if backend.update_process_status(pid, proc_type, 'failed', now,
                                         notes=note) is None:
            print(f'WARNING: hercdb has no {proc_type} process for {pid}')
        else:
            marked += 1
    print(f'\nMarked {marked} Process(es) failed.')

    if not args.mark_archiving:
        return
    flipped = 0
    for category, pid, proc_type, detail in found:
        if category != 'not-archived':
            continue
        if backend.update_process_status(
                pid, proc_type, 'archiving', now,
                notes=f'{args.note}: {detail}'[:_MAX_NOTE]) is None:
            print(f'WARNING: could not mark {pid} {proc_type} archiving '
                  '(server too old?)')
        else:
            flipped += 1
    print(f'Marked {flipped} Process(es) archiving.')


if __name__ == '__main__':
    main()
