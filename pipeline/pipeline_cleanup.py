#!/usr/bin/env python3
#SBATCH --job-name=pipeline-cleanup
#SBATCH --output=logs/pipeline-cleanup_%A_out.txt
#SBATCH --time=00:20:00
"""Delete data from scratch once its copy is verified on Seagate.

`delete_paths()` is what the archive job (`pipeline_transfer.py --delete-after`)
calls after a checksum-verified transfer and before it reports `completed`, so
nothing downstream can stage into a path that is about to be deleted. As a
script it deletes by hand, e.g. what `archive_sweep.py --backfill` lists.

**Reports nothing to hercdb, and must not.** `report_stage` is last-writer-wins
on `(pipeline_id, proc_type)`. Reporting a failure here would put the dataset
back on the dispatcher's work-list and buy a duplicate 90-core-hour
reconstruction to fix a stranded directory. Nothing here imports
`hercdb_status`, so that is structural. Failures surface as a nonzero exit.
"""
import argparse
import logging
import os
import shutil
import sys
from pathlib import Path

from educelab.hpc.slurm import add_cwd_to_path

# add cwd to path so the local cluster/common modules import under slurm
add_cwd_to_path()
from cluster import load_profile
from common import Layout, setup_logging, step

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


def delete_paths(rel_paths, logger, data_dir=None, dry_run=False):
    """Delete data-root-relative `rel_paths`; return the ones that failed.

    Every path is vetted before any is deleted, so a bad one fails with nothing
    half-done. Never raises for a path; the caller decides what a failure means.
    """
    if data_dir is None:
        # Resolved from $EL_CLUSTER, as in pipeline_recon.py.
        data_dir = Layout(load_profile()).data_dir
    logger.info(f'data root: {data_dir}')

    targets = []
    for rel in rel_paths:
        try:
            targets.append(resolve_target(rel, data_dir))
        except ValueError as e:
            logger.error(f'refusing to delete {e}')
            return list(rel_paths)

    if dry_run:
        for target in targets:
            size = human(dir_size(target)) if target.exists() else 'absent'
            logger.info(f'would remove {target} ({size})')
        return []

    failed, freed = [], 0
    for target in targets:
        try:
            with step(logger, f'removing {target.name}'):
                freed += remove(target, logger)
        except OSError as e:
            logger.error(f'could not remove {target}: {e}')
            failed.append(str(target))
    logger.info(f'freed {human(freed)} across {len(targets)} path(s)')
    return failed


def main():
    parser = argparse.ArgumentParser(
        description='Delete data under the cluster data root. Reports nothing '
                    'to hercdb by design.')
    parser.add_argument('path', nargs='+',
                        help='Data-root-relative path to delete, e.g. '
                             'Dailies/20230222/20230222_092403_PHerc1049Cr11_x')
    parser.add_argument('--dry-run', '-n', action='store_true',
                        help='Report what would be deleted and exit.')
    parser.add_argument('--log-level',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR',
                                 'CRITICAL'], type=str.upper, default='INFO')
    args = parser.parse_args()

    setup_logging(args.log_level)
    logger = logging.getLogger('pipeline-cleanup')

    failed = delete_paths(args.path, logger, dry_run=args.dry_run)
    if failed:
        logger.error(f'{len(failed)} path(s) not deleted: {", ".join(failed)}')
        sys.exit(1)


if __name__ == '__main__':
    main()
