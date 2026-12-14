#!/usr/bin/env python3
"""Re-queue archive jobs that failed, and clear scratch of what is archived.

A pipeline's archive job (`submit_pipeline.queue_archive`) moves its Process
from `archiving` to `completed`. When it fails, or is killed, the Process stays
`archiving` and its output stays on scratch. Each tick this finds those
pipelines and queues their archive job again: at most `--max-retries` times, at
least `--retry-spacing` hours apart. After that it gives up, lists the pipeline
in `<shared>/archive-sweep.needs-attention` and exits 1 once so the tick mails.
A human fixes the cause and passes `--retry <pipeline id>`.

It never marks anything `failed`: the output exists, and `failed` would put its
input back on the work-list.

`--backfill` is the one-off for data that predates the archive gate. It compares
each dataset directory on scratch with the archive (`check_archived`) and queues
a delete of those whose every file is on the archive at the same size. It writes
nothing to the archive, so a truncated scratch copy can never replace a good
one; a dataset with anything missing is listed and kept. Run it with the
dispatchers paused.
"""
import argparse
import json
import os
import sys
from datetime import datetime as dt, timedelta, timezone as tz
from pathlib import Path, PurePosixPath

from educelab.hpc.slurm import add_cwd_to_path

# add cwd to path so the local cluster/common modules import under slurm
add_cwd_to_path()
import cluster
from common import (Layout, REL_PROCESSED_DIR, REL_RAW_DIR_PGS,
                    REL_RAW_DIR_SPEC, setup_logging)
from hercdb_backend import make_backend, add_backend_args
from _hercdb_compat import check_hercdb_version
from autoqueue import Ledger, in_flight_pipeline_ids
from submit_pipeline import archive_record_path

LEDGER_NAME = 'archive-sweep.jsonl'
NEEDS_ATTENTION_NAME = 'archive-sweep.needs-attention'

DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_SPACING_HOURS = 1.0

# Dataset directories, as (root, depth below it): Processed/<obj>/<type>/<ds>,
# Dailies/<day>/<ds> and Dailies/Spectral/<day>/<ds>.
BACKFILL_ROOTS = ((REL_PROCESSED_DIR, 3), (REL_RAW_DIR_SPEC, 2),
                  (REL_RAW_DIR_PGS, 2))
BACKFILL_CHUNK = 200


def requeue_history(ledger_path):
    """{pipeline id: [time of each re-queue]} and the set already given up on."""
    history, gave_up = {}, set()
    try:
        lines = Path(ledger_path).read_text().splitlines()
    except FileNotFoundError:
        return history, gave_up
    for line in lines:
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        pid = rec.get('uber_job_id')
        if rec.get('disposition') == 'requeued' and pid:
            history.setdefault(pid, []).append(dt.fromisoformat(rec['time']))
        elif rec.get('disposition') == 'gave-up' and pid:
            gave_up.add(pid)
        elif rec.get('disposition') == 'retry-reset' and pid:
            history.pop(pid, None)
            gave_up.discard(pid)
    return history, gave_up


def decide(times, now, max_retries, spacing):
    """'requeue', 'wait' or 'give-up' for a pipeline re-queued at `times`."""
    if len(times) >= max_retries:
        return 'give-up'
    if times and now - max(times) < spacing:
        return 'wait'
    return 'requeue'


def archive_command(record, process, layout):
    """The archive job's command: the saved one, else rebuilt from hercdb.

    A rebuilt one deletes only the output, since which inputs were staged is
    not recorded anywhere else.
    """
    if record:
        return record['label'], record['cmd']
    from submit_uber_pipeline import _transfer_args
    out = process.get('output_dataset_path')
    if not out:
        return None, None
    profile = layout.profile
    label = f'Archive {process["proc_type"]} output'
    return label, _transfer_args(
        profile.cluster_endpoint, profile.archive_endpoint, label, [out],
        proc_type=process['proc_type'], report_archived=True,
        delete_after=[out])


def read_record(layout, pid):
    try:
        return json.loads(archive_record_path(layout.shared_dir, pid).read_text())
    except (OSError, ValueError):
        return None


def queue_archive_job(pid, label, cmd, layout, dry_run):
    """Queue one archive job for `pid`, appending its id to `<pid>.id`."""
    from submit_uber_pipeline import StageQueue
    profile = layout.profile
    cpu_job_args = ['-A', profile.cpu_account, '-p', profile.cpu_partition]
    id_log = None if dry_run else (layout.shared_dir / f'{pid}.id').open('a')
    try:
        queue = StageQueue(pid, cpu_job_args, id_log, dry_run, layout.log_dir,
                           gpu_gres=profile.gpu_gres)
        return queue.stage('archive', label, cmd)
    finally:
        if id_log:
            id_log.close()


def sweep(args, layout, backend):
    """One tick. Returns the exit status."""
    live = in_flight_pipeline_ids(include_stuck=True)
    if live is None:
        print('ERROR: could not read squeue; skipping this tick.')
        return 1

    ledger_path = layout.shared_dir / LEDGER_NAME
    ledger = Ledger(ledger_path, enabled=not args.dry_run)
    for pid in args.retry:
        ledger.append(disposition='retry-reset', uber_job_id=pid)
    history, gave_up = requeue_history(ledger_path)
    if args.dry_run:
        for pid in args.retry:
            history.pop(pid, None)
            gave_up.discard(pid)

    now = dt.now(tz.utc)
    spacing = timedelta(hours=args.retry_spacing)
    archiving = [s['pipeline_id'] for s in backend.get_pipelines()
                 if s['status'] == 'archiving' and s['pipeline_id'] not in live]
    print(f'{len(archiving)} pipeline(s) archiving with nothing in squeue.')

    newly_stuck, stuck = [], []
    for pid in archiving:
        record = read_record(layout, pid)
        for process in backend.get_pipeline_stages(pid) or []:
            if process.get('status') != 'archiving':
                continue
            label, cmd = archive_command(record, process, layout)
            times = history.get(pid, [])
            action = decide(times, now, args.max_retries, spacing)
            if cmd is None:
                action = 'give-up'
            if action == 'wait':
                print(f'  wait  {pid}: re-queued {len(times)} time(s), last '
                      f'{max(times):%H:%M}')
                continue
            if action == 'give-up':
                stuck.append(f'{pid}\t{process["proc_type"]}\t'
                             f'{process.get("output_dataset_path")}\t'
                             f'{process.get("notes") or ""}')
                if pid not in gave_up:
                    newly_stuck.append(pid)
                    gave_up.add(pid)
                    ledger.append(disposition='gave-up', uber_job_id=pid,
                                  attempts=len(times),
                                  notes=process.get('notes'))
                continue
            job_id = queue_archive_job(pid, label, cmd, layout, args.dry_run)
            print(f'  requeue {pid} ({process["proc_type"]}) as {job_id} '
                  f'[{len(times) + 1}/{args.max_retries}]')
            ledger.append(disposition='requeued', uber_job_id=pid,
                          proc_type=process['proc_type'], job_id=job_id,
                          attempt=len(times) + 1)

    if not args.dry_run:
        try:
            (layout.shared_dir / NEEDS_ATTENTION_NAME).write_text(
                ''.join(f'{line}\n' for line in stuck))
        except OSError as e:
            print(f'WARNING: could not write {NEEDS_ATTENTION_NAME}: {e}')
    if stuck:
        print(f'{len(stuck)} pipeline(s) need attention; see '
              f'{layout.shared_dir / NEEDS_ATTENTION_NAME}')
    if newly_stuck:
        print('Gave up on: ' + ', '.join(newly_stuck))
        return 1
    return 0


# --------------------------------------------------------------------------
# backfill
# --------------------------------------------------------------------------

def _subdirs(path):
    with os.scandir(path) as entries:
        return [Path(e.path) for e in entries if e.is_dir(follow_symlinks=False)]


def dataset_dirs(data_dir, min_age):
    """Data-root-relative dataset directories on scratch, older than `min_age`."""
    cutoff = (dt.now(tz.utc) - min_age).timestamp()
    found = []
    for root, depth in BACKFILL_ROOTS:
        level = [data_dir / root] if (data_dir / root).is_dir() else []
        for i in range(depth):
            level = [s for d in level for s in _subdirs(d)]
            if root == REL_RAW_DIR_PGS and i == 0:
                # Dailies/Spectral is a root of its own, not a day.
                level = [p for p in level if p.name != REL_RAW_DIR_SPEC.name]
        found.extend(p.relative_to(data_dir) for p in level
                     if p.stat().st_mtime < cutoff)
    return sorted(found)


def fully_archived(checker, rel, workers):
    """Whether every file under `rel` is on the archive at the same size."""
    import check_archived
    report = check_archived.run(checker, PurePosixPath(rel), workers)
    return not report.missing and not report.unchecked, report


def backfill(args, layout):
    """Queue deletes for scratch datasets already on the archive. Returns status."""
    import check_archived
    from educelab.globus import config
    from pipeline_transfer import _login_with_retry
    import logging

    profile = layout.profile
    src = config.get_endpoint(profile.cluster_endpoint)
    dst = config.get_endpoint(profile.archive_endpoint)
    tc = _login_with_retry([src['uuid'], dst['uuid']],
                           logging.getLogger('archive-sweep'))
    checker = check_archived.Checker(
        tc, src['uuid'], dst['uuid'], PurePosixPath(src.get('basedir', '/')),
        PurePosixPath(dst.get('basedir', '/')))

    candidates = dataset_dirs(layout.data_dir, timedelta(hours=args.min_age))
    print(f'{len(candidates)} dataset dir(s) on scratch older than '
          f'{args.min_age} h.')
    deletable, kept = [], []
    for rel in candidates:
        ok, report = fully_archived(checker, rel, args.workers)
        if ok:
            deletable.append(rel)
            continue
        why = (f'{len(report.missing)} missing/differing'
               if report.missing else 'could not list')
        kept.append(rel)
        print(f'  keep {rel}: {why}')

    print(f'{len(deletable)} on the archive, {len(kept)} kept.')
    if not deletable:
        return 0
    if args.dry_run:
        for rel in deletable:
            print(f'  would delete {rel}')
        return 0

    from educelab.hpc.slurm import sbatch
    from submit_uber_pipeline import _job_args
    tick = dt.now(tz.utc).strftime('%Y%m%dT%H%M%SZ')
    cpu_job_args = ['-A', profile.cpu_account, '-p', profile.cpu_partition]
    layout.log_dir.mkdir(parents=True, exist_ok=True)
    for i in range(0, len(deletable), BACKFILL_CHUNK):
        chunk = deletable[i:i + BACKFILL_CHUNK]
        # Not named `uber-*`, so no dispatcher counts it as a pipeline.
        job_id, _ = sbatch([
            *_job_args('backfill', f'{tick}-{i // BACKFILL_CHUNK}',
                       cpu_job_args, layout.log_dir),
            '--time=04:00:00',
            'pipeline_cleanup.py', *(str(p) for p in chunk)])
        print(f'Queued delete of {len(chunk)} dataset(s) as {job_id}.')
    return 0


def main():
    sys.stdout.reconfigure(line_buffering=True)

    parser = argparse.ArgumentParser(
        description='Re-queue failed archive jobs; with --backfill, delete '
                    'scratch datasets already on the archive.')
    parser.add_argument('--max-retries', type=int, default=DEFAULT_MAX_RETRIES,
                        help='Re-queues per pipeline before giving up '
                             f'(default: {DEFAULT_MAX_RETRIES}).')
    parser.add_argument('--retry-spacing', type=float,
                        default=DEFAULT_RETRY_SPACING_HOURS, metavar='HOURS',
                        help='Minimum hours between re-queues of one pipeline '
                             f'(default: {DEFAULT_RETRY_SPACING_HOURS}).')
    parser.add_argument('--retry', action='append', default=[],
                        metavar='PIPELINE_ID',
                        help='Reset the retry count of a pipeline given up on. '
                             'Repeatable.')
    parser.add_argument('--backfill', action='store_true',
                        help='Instead of sweeping, delete scratch datasets '
                             'whose every file is on the archive.')
    parser.add_argument('--min-age', type=float, default=24, metavar='HOURS',
                        help='With --backfill, skip datasets modified more '
                             'recently than this (default: %(default)s).')
    parser.add_argument('--workers', type=int, default=4,
                        help='With --backfill, directories listed concurrently '
                             '(default: %(default)s).')
    parser.add_argument('--dry-run', '-n', action='store_true',
                        help='Report what would be queued; queue nothing, '
                             'write no ledger.')
    parser.add_argument('--cluster', default=None,
                        help='Cluster profile (overrides $EL_CLUSTER and the '
                             'config\'s active key).')
    parser.add_argument('--log-level',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR',
                                 'CRITICAL'], type=str.upper, default='INFO')
    add_backend_args(parser)
    args = parser.parse_args()
    setup_logging(args.log_level, exclude=['neo4j', 'asyncio', 'globus_sdk'])

    profile = cluster.load_profile(args.cluster)
    cluster.export_cluster(profile)
    layout = Layout(profile)

    if args.backfill:
        sys.exit(backfill(args, layout))

    check_hercdb_version()
    backend = make_backend(args)
    if not backend.check():
        sys.exit('ERROR: hercdb connection/auth check failed.')
    if not args.dry_run:
        layout.shared_dir.mkdir(parents=True, exist_ok=True)
        layout.log_dir.mkdir(parents=True, exist_ok=True)
    sys.exit(sweep(args, layout, backend))


if __name__ == '__main__':
    main()
