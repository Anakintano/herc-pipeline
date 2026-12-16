#!/usr/bin/env python3
"""Check that everything under Processed/ on the cluster is also on the archive.

Walks the tree on both Globus endpoints with `operation_ls` and reports each
cluster file or directory the archive lacks, or holds at a different size.
Files only on the archive are expected (scratch is cleared) and not reported.
Read-only on both endpoints; run it by hand, from any host with a Globus login.

A missing directory is reported once, not file by file. `--dirs-only` is the
quick check: it compares directories alone, down to the dataset level, so it
finds a dataset that was never archived without listing any files. Items newer
than `--min-age` are listed separately, since a pipeline may still be archiving
them.

Exit status: 0 everything is archived, 1 something is missing or differs,
2 some directory could not be listed (so the check is incomplete).
"""
import argparse
import logging
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from datetime import datetime as dt, timedelta, timezone as tz
from pathlib import PurePosixPath
from typing import Dict, List, Optional

import globus_sdk
from educelab.globus import config

from common import REL_PROCESSED_DIR, setup_logging
from pipeline_transfer import _login_with_retry

LS_ATTEMPTS = 3
LS_RETRY_WAIT = 10


class NotFound(Exception):
    """The directory does not exist on that endpoint."""


@dataclass
class Missing:
    """A cluster path absent from the archive, or present at another size."""
    path: PurePosixPath
    kind: str                       # 'dir', 'file' or 'size'
    files: Optional[int] = 1        # None: not counted (--dirs-only)
    bytes: int = 0
    newest: Optional[dt] = None
    detail: str = ''


@dataclass
class Report:
    missing: List[Missing] = field(default_factory=list)
    unchecked: Dict[PurePosixPath, str] = field(default_factory=dict)
    dirs_checked: int = 0
    files_checked: int = 0


def parse_mtime(entry) -> Optional[dt]:
    """An `operation_ls` entry's `last_modified`, or None if absent/unparseable."""
    try:
        return dt.fromisoformat(entry['last_modified'])
    except (KeyError, TypeError, ValueError):
        return None


def newer(a: Optional[dt], b: Optional[dt]) -> Optional[dt]:
    return max(a, b) if a and b else a or b


def ls(tc, endpoint_uuid, path, dirs_only=False) -> Dict[str, dict]:
    """Entries of one directory by name, paging and retrying 5xx.

    Raises NotFound for a missing directory; other API errors propagate.
    """
    entries, offset = {}, 0
    while True:
        for attempt in range(1, LS_ATTEMPTS + 1):
            try:
                kw = {'filter': 'type:dir'} if dirs_only else {}
                page = tc.operation_ls(endpoint_uuid, path=str(path),
                                       show_hidden=True, offset=offset, **kw)
                break
            except globus_sdk.TransferAPIError as e:
                if e.http_status == 404 or 'NotFound' in (e.code or ''):
                    raise NotFound(path) from e
                if attempt == LS_ATTEMPTS or e.http_status < 500:
                    raise
                time.sleep(LS_RETRY_WAIT)
        for entry in page['DATA']:
            entries[entry['name']] = entry
        offset += len(page['DATA'])
        if not page.get('has_next_page') or not page['DATA']:
            return entries


class Checker:
    """Compares directories. With `max_depth` set, compares directories only,
    no deeper than that many path components below the data root."""

    def __init__(self, tc, src_uuid, dst_uuid, src_root, dst_root,
                 max_depth=None):
        self.tc = tc
        self.src_uuid, self.dst_uuid = src_uuid, dst_uuid
        self.src_root, self.dst_root = src_root, dst_root
        self.max_depth = max_depth

    def tally(self, rel, mtime=None) -> Missing:
        """Count a directory's files on the cluster, for a missing-dir entry."""
        if self.max_depth is not None:
            return Missing(rel, 'dir', files=None, newest=mtime)
        m = Missing(rel, 'dir', files=0)
        pending = [rel]
        while pending:
            d = pending.pop()
            try:
                entries = ls(self.tc, self.src_uuid, self.src_root / d)
            except (NotFound, globus_sdk.TransferAPIError):
                m.detail = f'could not count all of it ({d})'
                continue
            for name, e in entries.items():
                if e['type'] == 'dir':
                    pending.append(d / name)
                else:
                    m.files += 1
                    m.bytes += e.get('size') or 0
                    m.newest = newer(m.newest, parse_mtime(e))
        return m

    def compare(self, rel):
        """Compare one directory. Returns (missing, file count, subdirs to visit)."""
        dirs_only = self.max_depth is not None
        src = ls(self.tc, self.src_uuid, self.src_root / rel, dirs_only)
        try:
            dst = ls(self.tc, self.dst_uuid, self.dst_root / rel, dirs_only)
        except NotFound:
            return [self.tally(rel)], 0, []

        missing, subdirs, nfiles = [], [], 0
        for name, s in sorted(src.items()):
            path, d = rel / name, dst.get(name)
            if s['type'] == 'dir':
                if d is None:
                    missing.append(self.tally(path, parse_mtime(s)))
                elif d['type'] == 'dir':
                    if not dirs_only or len(path.parts) < self.max_depth:
                        subdirs.append(path)
                else:
                    missing.append(Missing(path, 'dir', files=0,
                                           detail='a file on the archive'))
                continue
            nfiles += 1
            size, mtime = s.get('size') or 0, parse_mtime(s)
            if d is None:
                missing.append(Missing(path, 'file', bytes=size, newest=mtime))
            elif d.get('size') != s.get('size'):
                missing.append(Missing(
                    path, 'size', bytes=size, newest=mtime,
                    detail=f'cluster {size} B, archive {d.get("size")} B'))
        return missing, nfiles, subdirs


def run(checker, root, workers) -> Report:
    """Compare the tree under `root`, `workers` directories at a time."""
    report = Report()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        running = {pool.submit(checker.compare, root): root}
        while running:
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for fut in done:
                rel = running.pop(fut)
                try:
                    missing, nfiles, subdirs = fut.result()
                except NotFound:
                    report.unchecked[rel] = 'not found on the cluster'
                    continue
                except globus_sdk.TransferAPIError as e:
                    report.unchecked[rel] = f'{e.code}: {e.message}'
                    continue
                report.dirs_checked += 1
                report.files_checked += nfiles
                report.missing.extend(missing)
                for d in subdirs:
                    running[pool.submit(checker.compare, d)] = d
                if report.dirs_checked % 500 == 0:
                    logging.info(f'{report.dirs_checked} directories checked')
    report.missing.sort(key=lambda m: m.path)
    return report


def human(n: int) -> str:
    for unit in ('B', 'KB', 'MB', 'GB', 'TB'):
        if n < 1024 or unit == 'TB':
            return f'{n:.0f} {unit}' if unit == 'B' else f'{n:.1f} {unit}'
        n /= 1024


def repair_paths(missing: List[Missing]) -> List[PurePosixPath]:
    """What to hand `pipeline_transfer.py`: missing dirs as-is, files by parent."""
    paths = {m.path if m.kind == 'dir' else m.path.parent for m in missing}
    # Drop anything already covered by an ancestor in the list.
    return sorted(p for p in paths if not any(a in paths for a in p.parents))


def print_section(title, items):
    print(f'\n{title} ({len(items)}):')
    for m in items:
        when = m.newest.strftime('%Y-%m-%d %H:%M') if m.newest else '?'
        extra = f'; {m.detail}' if m.detail else ''
        if m.files is None:
            print(f'  {m.path}  [dir, modified {when}{extra}]')
            continue
        what = {'dir': f'dir, {m.files} files', 'file': 'file',
                'size': 'size differs'}[m.kind]
        print(f'  {m.path}  [{what}, {human(m.bytes)}, newest {when}{extra}]')


def print_report(report, args, min_age):
    cutoff = dt.now(tz.utc) - min_age
    recent, stale = [], []
    for m in report.missing:
        (recent if m.newest and m.newest > cutoff else stale).append(m)

    files = ('directories only, to depth '
             f'{args.depth}' if args.dirs_only
             else f'{report.files_checked} files')
    print(f'Checked {report.dirs_checked} directories ({files}) under '
          f'{args.path} ({args.source_endpoint} -> '
          f'{args.destination_endpoint}).')
    if stale:
        print_section('NOT ON THE ARCHIVE', stale)
    if recent:
        print_section(f'Modified within {args.min_age} h, may still be '
                      f'archiving', recent)
    if report.unchecked:
        print(f'\nCOULD NOT CHECK ({len(report.unchecked)}):')
        for p, why in sorted(report.unchecked.items()):
            print(f'  {p}  [{why}]')
    if stale:
        print('\nTo copy them (checksum sync, so already-copied files are '
              'skipped):')
        print(f'  python3 pipeline_transfer.py -s {args.source_endpoint} '
              f'-d {args.destination_endpoint} \\\n    '
              + ' \\\n    '.join(str(p) for p in repair_paths(stale)))
    if not report.missing and not report.unchecked:
        print('Everything is on the archive.')


def main(argv=None):
    parser = argparse.ArgumentParser(
        description='Report cluster Processed/ data missing from the archive.')
    parser.add_argument('path', nargs='?', default=str(REL_PROCESSED_DIR),
                        help='Tree to check, relative to both endpoints\' '
                             'basedir (default: %(default)s). Narrow it with '
                             'e.g. Processed/PHerc0037.')
    parser.add_argument('--source-endpoint', '-s', default=None,
                        help='Cluster endpoint name (default: the cluster '
                             'profile\'s cluster_endpoint).')
    parser.add_argument('--destination-endpoint', '-d', default=None,
                        help='Archive endpoint name (default: the cluster '
                             'profile\'s archive_endpoint).')
    parser.add_argument('--cluster', default=None,
                        help='Cluster profile to take endpoint names from '
                             '(overrides $EL_CLUSTER and the active key).')
    parser.add_argument('--min-age', type=float, default=24, metavar='HOURS',
                        help='Report items modified more recently than this '
                             'separately (default: %(default)s).')
    parser.add_argument('--dirs-only', action='store_true',
                        help='Quick check: compare directories only, no '
                             'files, down to --depth.')
    parser.add_argument('--depth', type=int, default=3,
                        help='With --dirs-only, levels below Processed/ to '
                             'compare (default: %(default)s, the '
                             '<OBJECT>/<TYPE>/<dataset> level).')
    parser.add_argument('--workers', type=int, default=4,
                        help='Directories listed concurrently '
                             '(default: %(default)s).')
    parser.add_argument('--log-level',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR',
                                 'CRITICAL'], type=str.upper, default='INFO')
    args = parser.parse_args(argv)
    setup_logging(args.log_level, exclude=['globus_sdk'])
    logger = logging.getLogger('check-archived')

    if not (args.source_endpoint and args.destination_endpoint):
        from cluster import load_profile
        profile = load_profile(args.cluster)
        args.source_endpoint = args.source_endpoint or profile.cluster_endpoint
        args.destination_endpoint = (args.destination_endpoint
                                     or profile.archive_endpoint)

    src = config.get_endpoint(args.source_endpoint)
    dst = config.get_endpoint(args.destination_endpoint)
    tc = _login_with_retry([src['uuid'], dst['uuid']], logger)

    max_depth = (len(REL_PROCESSED_DIR.parts) + args.depth
                 if args.dirs_only else None)
    checker = Checker(tc, src['uuid'], dst['uuid'],
                      PurePosixPath(src.get('basedir', '/')),
                      PurePosixPath(dst.get('basedir', '/')), max_depth)
    report = run(checker, PurePosixPath(args.path), args.workers)
    print_report(report, args, timedelta(hours=args.min_age))

    if report.unchecked:
        sys.exit(2)
    sys.exit(1 if report.missing else 0)


if __name__ == '__main__':
    main()
