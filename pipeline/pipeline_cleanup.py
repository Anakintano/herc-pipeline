#!/usr/bin/env python3
#SBATCH --job-name=pipeline-cleanup
#SBATCH --output=logs/pipeline-cleanup_%A_out.txt
#SBATCH --time=00:20:00
"""Delete data this pipeline staged onto scratch, once it is safely archived.

Queued `afterok` on the archive transfer: staged data may only be deleted once
its copy is provably on Seagate, and a failed archive must leave everything in
place for diagnosis. A separate job rather than a flag on the transfer, because
a flag could not express that edge.

Takes a list of paths, not a pipeline -- the reclaimer (`autoqueue.py`, later)
is its second caller, batching aged-out published outputs into one of these.

**Reports nothing to hercdb, and must not.** `report_stage` is last-writer-wins
on `(pipeline_id, proc_type)`, and by the time this runs `finish` has written
`PGS=completed`. Reporting a failure here would replace that with `failed`,
putting the dataset back on the dispatcher's work-list and buying a duplicate
90-core-hour reconstruction to fix a stranded directory. Nothing here imports
`hercdb_status`, so that is structural. Failures surface as the job's own
`--mail-type=FAIL`.
"""
import argparse
import json
import logging
import os
import shutil
import sys
from datetime import datetime as dt, timezone as tz
from pathlib import Path

from educelab.hpc.slurm import add_cwd_to_path

# add cwd to path so the local cluster/common modules import under slurm
add_cwd_to_path()
from cluster import load_profile
from common import Layout, UBER_JOB_ID, setup_logging, step

# Resolved from $EL_CLUSTER, no --cluster flag, as in pipeline_recon.py.
_LAYOUT = Layout(load_profile())

MARKER_SUFFIX = '.archived'

# `Dailies/<date>/<dataset>` is three levels, `Processed/<obj>/<type>/<dataset>`
# four. Two is a floor that admits every real target and refuses `Dailies` or
# `Processed` themselves -- "never a glob, never a parent", made structural.
MIN_DEPTH = 2


def resolve_target(rel_path, data_dir: Path) -> Path:
    """`rel_path` as an absolute path under `data_dir`, or raise ValueError.

    Resolves before checking, so `..` and symlinks pointing out of the tree are
    refused rather than followed.
    """
    if Path(rel_path).is_absolute():
        raise ValueError(f'{rel_path}: paths must be relative to the data root')

    target = (data_dir / rel_path).resolve()
    root = data_dir.resolve()
    if not target.is_relative_to(root):
        raise ValueError(f'{rel_path}: resolves outside the data root '
                         f'({target})')
    depth = len(target.relative_to(root).parts)
    if depth < MIN_DEPTH:
        raise ValueError(f'{rel_path}: only {depth} level(s) under the data '
                         f'root; refusing to delete a parent directory')
    return target


def dir_size(path: Path) -> int:
    """Bytes held by `path`, following no symlinks. Best-effort."""
    if path.is_file() or path.is_symlink():
        return path.lstat().st_size
    total = 0
    for root, _, files in os.walk(path, followlinks=False):
        for name in files:
            try:
                total += (Path(root) / name).lstat().st_size
            except OSError:
                pass
    return total


def human(size: int) -> str:
    for unit in ('B', 'KiB', 'MiB', 'GiB', 'TiB'):
        if size < 1024 or unit == 'TiB':
            return f'{size:.1f} {unit}' if unit != 'B' else f'{size} B'
        size /= 1024


def write_marker(output_path, proc_type, uber_job_id, shared_dir: Path,
                 logger) -> None:
    """Record that `output_path` reached the archive, as `<uber id>.archived`.

    This job is the only thing standing where "this dataset is on Seagate"
    becomes true. The reclaimer will refuse to delete a published output that
    has no marker, so this is the evidence for the one irreversible operation in
    the campaign -- hence the atomic replace.
    """
    shared_dir.mkdir(parents=True, exist_ok=True)
    marker = shared_dir / f'{uber_job_id}{MARKER_SUFFIX}'
    payload = {
        'uber_job_id': uber_job_id,
        'proc_type': proc_type,
        'output_path': str(output_path),
        'archived_at': dt.now(tz.utc).isoformat(),
    }
    tmp = marker.with_suffix(f'{MARKER_SUFFIX}.tmp')
    tmp.write_text(json.dumps(payload, indent=2) + '\n')
    os.replace(tmp, marker)
    logger.info(f'wrote archive marker: {marker}')


def remove(target: Path, logger) -> int:
    """Delete `target`; return the bytes it held.

    Missing is not an error: a half-finished cleanup is re-run by hand, and a
    re-run must not fail on what the first attempt already got.
    """
    if not target.exists():
        logger.info(f'already gone: {target}')
        return 0
    size = dir_size(target)
    if target.is_dir() and not target.is_symlink():
        shutil.rmtree(target)
    else:
        target.unlink()
    logger.info(f'removed {target} ({human(size)})')
    return size


def main():
    parser = argparse.ArgumentParser(
        description='Delete staged or reclaimed data under the cluster data '
                    'root. Reports nothing to hercdb by design.')
    parser.add_argument('path', nargs='+',
                        help='Data-root-relative path to delete, e.g. '
                             'Dailies/20230222/20230222_092403_PHerc1049Cr11_x')
    parser.add_argument('--mark-archived', default=None, metavar='OUT_PATH',
                        help='Data-root-relative path this pipeline published, '
                             'recorded as <uber job id>.archived before '
                             'anything is deleted. The reclaimer omits it.')
    parser.add_argument('--proc-type', default=None,
                        help='Process type the marker records (e.g. PGS). '
                             'Required with --mark-archived.')
    parser.add_argument('--dry-run', '-n', action='store_true',
                        help='Report what would be deleted and exit.')
    parser.add_argument('--log-level',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR',
                                 'CRITICAL'], type=str.upper, default='INFO')
    args = parser.parse_args()

    setup_logging(args.log_level)
    logger = logging.getLogger('pipeline-cleanup')

    if args.mark_archived and not args.proc_type:
        parser.error('--mark-archived requires --proc-type')
    if args.mark_archived and not UBER_JOB_ID:
        parser.error('--mark-archived needs $UBER_JOB_ID to name the marker')

    data_dir = _LAYOUT.data_dir
    logger.info(f'data root: {data_dir}')

    # Vet every path before deleting any, so a bad argument fails with nothing
    # half-done.
    targets = []
    for rel in args.path:
        try:
            targets.append(resolve_target(rel, data_dir))
        except ValueError as e:
            logger.error(f'refusing to delete {e}')
            sys.exit(1)

    if args.dry_run:
        for target in targets:
            size = human(dir_size(target)) if target.exists() else 'absent'
            logger.info(f'would remove {target} ({size})')
        if args.mark_archived:
            logger.info(f'would mark archived: {args.mark_archived}')
        return

    # Marker and deletes fail independently: neither half's failure should cost
    # the other. The marker goes first so a failed delete still leaves it.
    failed = []

    if args.mark_archived:
        try:
            write_marker(args.mark_archived, args.proc_type, UBER_JOB_ID,
                         _LAYOUT.shared_dir, logger)
        except OSError as e:
            logger.error(f'could not write archive marker: {e}')
            failed.append('marker')

    freed = 0
    for target in targets:
        try:
            with step(logger, f'removing {target.name}'):
                freed += remove(target, logger)
        except OSError as e:
            logger.error(f'could not remove {target}: {e}')
            failed.append(str(target))

    logger.info(f'freed {human(freed)} across {len(targets)} path(s)')

    if failed:
        # Nonzero so the job mails -- the only signal until the dispatcher's
        # --min-free-tb guard exists. It reaches no further; see the docstring.
        logger.error(f'{len(failed)} cleanup operation(s) failed: '
                     f'{", ".join(failed)}')
        sys.exit(1)


if __name__ == '__main__':
    main()
