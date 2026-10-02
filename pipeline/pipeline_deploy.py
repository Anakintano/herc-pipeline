#!/usr/bin/env python3
#SBATCH --mail-type=END
#SBATCH --job-name=pipeline-deploy
#SBATCH --output=logs/pipeline-deploy_%A_out.txt
#SBATCH --time=01:00:00
"""Publish staged webify datasets to the data host.

Takes published Web datasets that are already on this cluster and puts them in
front of the public: each object's preppy catalog directory and JPEG ladder onto
the data host, then the regenerated catalog index and UUID lookup at its root.
`--retract` takes objects back down, in the reverse order. The website serves
that catalog through a symlink at its own `data/`, so the viewer reads the same
files at the same relative paths and nothing here touches the site.

Mechanical, and deliberately so. It reads no database and writes none -- which
object deserves publishing is a curation decision made elsewhere, and this script
is handed the answer as a list of paths.

The record of what is live is `deployed.json` in the deploy state directory,
which is both the diff input and what the index is regenerated from. It is
written only after the uploads it describes succeed, so an interrupted run
redeploys the same objects next time rather than losing them.
"""

import argparse
import fcntl
import json
import logging
import re
import shlex
import shutil
import subprocess as sp
import sys
import tempfile
import time
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import datetime as dt, timezone as tz
from pathlib import Path, PurePosixPath
from typing import Dict, List, Optional, Sequence, Tuple

from educelab.hpc.perf import timedelta_str
from educelab.hpc.slurm import add_cwd_to_path
from natsort import natsorted

# add cwd to path so the local cluster/common modules import under slurm
add_cwd_to_path()
from cluster import load_deploy_profile, load_profile
from common import Layout, SLURM_JOB_ID, SLURM_NODE_NAME, setup_logging, step

_PROFILE = load_profile()
_LAYOUT = Layout(_PROFILE)

# The two halves of the catalog on the data host. `voyager/` is preppy's own
# output, copied verbatim; `jpg/` is ours and stays outside it because
# `preppy --prune` deletes files no manifest references.
VOYAGER_DIR = 'voyager'
JPG_DIR = 'jpg'

# The deploy's own files, in its state directory. The index and the UUID
# lookup are staged there, then published at the catalog root under the same
# names.
STATE_NAME = 'deployed.json'
INDEX_NAME = 'index.json'
UUIDS_NAME = 'uuids.json'
LOCK_NAME = '.lock'

# `-i` itemizes what moved, which is the only record of an upload that survives
# in the job log. `--timeout` turns a stalled connection into an exit the
# runner retries, rather than a job that hangs until its wall time.
RSYNC = ['rsync', '-a', '-i', '--timeout=300']

# Exit codes that mean the connection failed rather than the command: rsync's
# socket, protocol-stream and timeout errors, and ssh's own 255. Every command
# the runner issues is safe to repeat, so these are retried.
_TRANSIENT_EXITS = {10, 12, 30, 35, 255}

# Waits between attempts, in seconds; one more attempt than there are waits.
RETRY_WAITS = (30, 60, 120)

# An object id names a directory on the data host that a retraction deletes, so
# it has to be exactly one ordinary path component.
_OBJECT_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]*')

# More retractions than this in one run need `--max-retract`. A list that shrank
# by accident reads exactly like a mass retraction, and the cost of a wrong one
# is re-staging every object from the archive.
DEFAULT_MAX_RETRACT = 10

# Objects removed per ssh call, which keeps the remote command line well short
# of any ARG_MAX however many are retracted.
_REMOVE_BATCH = 200

# Sort position for an object whose sample numbers aren't integers ('Scorze 3',
# a missing Cornice). Sorts last, deterministically, rather than raising: a
# catalog that refuses to build over one odd tray helps nobody.
_UNSORTABLE = 10 ** 9


class Runner:
    """Runs the uploads.

    One seam, so a dry run is one flag and a test can assert the *order* the
    uploads happened in -- which is the whole correctness argument. Exits the job
    on a failure, naming the step, after retrying one that looks like a dropped
    connection: a rerun rsync resends only what didn't arrive.
    """

    def __init__(self, logger, dry_run: bool = False):
        self.logger = logger
        self.dry_run = dry_run

    def __call__(self, cmd: Sequence[str], *, step_name: str = 'command') -> None:
        cmd = [str(c) for c in cmd]
        if self.dry_run:
            self.logger.info(f'--dry-run: would run: {" ".join(cmd)}')
            return
        self.logger.debug(f'running: {" ".join(cmd)}')
        for attempt, wait in enumerate((*RETRY_WAITS, None), start=1):
            try:
                sp.run(cmd, check=True)
                return
            except sp.CalledProcessError as e:
                if wait is None or e.returncode not in _TRANSIENT_EXITS:
                    sys.exit(f'ERROR: {step_name} failed (exit {e.returncode}): '
                             f'{" ".join(cmd)}')
                self.logger.warning(
                    f'{step_name}: connection failed (exit {e.returncode}), '
                    f'retrying in {wait}s [{attempt}/{len(RETRY_WAITS) + 1}]')
                time.sleep(wait)
            except OSError as e:
                sys.exit(f'ERROR: {step_name} could not run: {e}')


@dataclass(frozen=True)
class WebObject:
    """One object's worth of a webify dataset, validated and ready to upload."""
    object_id: str
    dataset: Path          # the staged dataset directory
    output_path: str       # data-root-relative, as hercdb records it
    uuid: Optional[str]    # the EduceLab UUID of the physical artifact
    group_title: str       # 'P.Herc. 118'
    item_title: str        # 'Cr. 1'
    sort: Tuple            # numeric position in the catalog
    pipeline_id: Optional[str]
    jpgs: Tuple[Path, ...]

    def record(self, now: str) -> Dict:
        """This object's `deployed.json` record."""
        return {
            'output_path': self.output_path,
            'pipeline_id': self.pipeline_id,
            'uuid': self.uuid,
            'deployed_at': now,
            'group_title': self.group_title,
            'item_title': self.item_title,
            'sort': list(self.sort),
        }


def _sort_key(sample: Dict, object_id: str) -> Tuple:
    """Catalog position: papyrus number, then tray, then id as the tiebreak."""
    def num(value):
        try:
            return int(value)
        except (TypeError, ValueError):
            return _UNSORTABLE

    return num(sample.get('Papyrus')), num(sample.get('Cornice')), object_id


def _load_json(path: Path, what: str) -> Dict:
    try:
        with path.open(encoding='utf8') as f:
            return json.load(f)
    except OSError as e:
        sys.exit(f'ERROR: cannot read {what} ({path}): {e}')
    except ValueError as e:
        sys.exit(f'ERROR: {what} is not valid JSON ({path}): {e}')


def read_dataset(dataset: Path, data_root: Path) -> WebObject:
    """Validate one published webify dataset and pull out what publishing needs.

    The checks mirror `herc-website/tools/build-catalog-index.py`'s, and are
    fatal here rather than warnings: this runs unattended, and every one of them
    is a catalog that renders nothing for that object.
    """
    if not dataset.is_dir():
        sys.exit(f'ERROR: no such dataset directory: {dataset}')

    meta = _load_json(dataset / 'metadata.json', 'dataset metadata')
    if not meta.get('complete'):
        sys.exit(f'ERROR: {dataset.name} is not marked complete; refusing to '
                 f'publish an unfinished dataset')

    processing = (meta.get('parameters') or {}).get('processing') or {}
    object_id = processing.get('object_id')
    if not object_id:
        sys.exit(f'ERROR: {dataset.name} has no parameters.processing.object_id '
                 f'(webify older than the object-id change?)')

    index = _load_json(dataset / VOYAGER_DIR / 'index.json', 'catalog index')
    objects = index.get('objects') or []
    if len(objects) != 1:
        sys.exit(f'ERROR: {dataset.name}: expected exactly 1 object in '
                 f'{VOYAGER_DIR}/index.json, found {len(objects)}')
    entry = objects[0]
    if entry.get('id') != object_id:
        sys.exit(f'ERROR: {dataset.name}: index id {entry.get("id")!r} does not '
                 f'match the dataset\'s object id {object_id!r}')

    manifest_path = dataset / VOYAGER_DIR / object_id / 'manifest.json'
    manifest = _load_json(manifest_path, 'object manifest')
    if manifest.get('id') != object_id:
        sys.exit(f'ERROR: {dataset.name}: manifest id {manifest.get("id")!r} '
                 f'does not match {object_id!r}')
    defaults = [v for v in manifest.get('variants') or [] if v.get('default')]
    if len(defaults) != 1:
        sys.exit(f'ERROR: {object_id}: needs exactly one default variant, '
                 f'found {len(defaults)}')

    try:
        output_path = dataset.resolve().relative_to(data_root.resolve())
    except ValueError:
        # Outside the data root: a hand-run over a working directory. Recorded as
        # given, since nothing downstream resolves it back to a path.
        output_path = dataset

    jpg_dir = dataset / JPG_DIR
    jpgs = tuple(sorted(jpg_dir.glob('*.jpg'))) if jpg_dir.is_dir() else ()

    return WebObject(
        object_id=object_id,
        dataset=dataset,
        output_path=output_path.as_posix(),
        uuid=(meta.get('sample') or {}).get('EduceLab UUID') or None,
        group_title=processing.get('group_title') or object_id,
        item_title=processing.get('item_title') or '',
        sort=_sort_key(meta.get('sample') or {}, object_id),
        pipeline_id=(meta.get('environment') or {}).get('uber_job_id'),
        jpgs=jpgs,
    )


def read_datasets(datasets: Sequence[Path], data_root: Path,
                  skip_invalid: bool, logger) -> List[WebObject]:
    """`read_dataset()` over a batch, optionally dropping the ones that fail.

    `skip_invalid` is for the dispatcher, whose batches are whatever hercdb
    listed: one bad dataset would otherwise hold back every object queued with
    it, every tick. The dispatcher's retry cap parks one that keeps failing.
    """
    objects = []
    for d in datasets:
        try:
            objects.append(read_dataset(d if d.is_absolute() else data_root / d,
                                        data_root))
        except SystemExit as e:
            if not skip_invalid:
                raise
            logger.error(f'skipping {d}: {e}')
    return objects


def select(objects: Sequence[WebObject], state: Dict, force: bool,
           logger) -> List[WebObject]:
    """The objects whose deployed record doesn't already name this dataset.

    Two datasets for one object in one batch is refused rather than resolved:
    which is newer is a curation answer, and guessing it here would publish one
    and silently drop the other.
    """
    seen = {}
    for obj in objects:
        if obj.object_id in seen:
            sys.exit(f'ERROR: two datasets for {obj.object_id} in one batch: '
                     f'{seen[obj.object_id]} and {obj.output_path}')
        seen[obj.object_id] = obj.output_path

    selected = []
    for obj in objects:
        deployed = (state.get(obj.object_id) or {}).get('output_path')
        if deployed == obj.output_path and not force:
            logger.info(f' - {obj.object_id}: already deployed from this '
                        f'dataset, skipping (--force to redeploy)')
            continue
        if deployed:
            logger.info(f' - {obj.object_id}: replacing {deployed}')
        else:
            logger.info(f' - {obj.object_id}: new')
        selected.append(obj)
    return selected


def select_retractions(object_ids: Sequence[str], state: Dict,
                       publishing: Sequence[WebObject], logger) -> List[str]:
    """The ids to take down: those deployed, in order, without repeats.

    An id that isn't deployed is skipped rather than refused, so a retraction
    that already happened is safe to repeat. One being published in the same
    run is refused, since the caller can't mean both.
    """
    publishing_ids = {obj.object_id for obj in publishing}
    selected = []
    for oid in object_ids:
        if not _OBJECT_ID.fullmatch(oid):
            sys.exit(f'ERROR: {oid!r} is not a valid object id')
        if oid in publishing_ids:
            sys.exit(f'ERROR: {oid} is both published and retracted in one run')
        if oid in selected:
            continue
        if oid not in state:
            logger.info(f' - {oid} is not deployed, nothing to retract')
            continue
        logger.info(f' - {oid}: retracting {state[oid].get("output_path")}')
        selected.append(oid)
    return selected


def _records(state: Dict) -> List[Tuple[str, Dict]]:
    """Every deployed object in catalog order."""
    return sorted(state.items(),
                  key=lambda kv: (tuple(kv[1].get('sort') or ()), kv[0]))


def build_index(state: Dict) -> List[Dict]:
    """The viewer's sidebar tree: one group per P.Herc., one leaf per tray.

    Manifest paths are relative to the catalog root, which the viewer resolves
    against its own `data/` -- the same directory, reached through the web
    host's symlink -- and which resolve the same way on the data host directly.

    Groups and their leaves are natural-sorted by title, so the order doesn't
    depend on the sort keys recorded by whichever run deployed each object.
    """
    groups: Dict[str, List[Dict]] = {}
    for oid, rec in state.items():
        groups.setdefault(rec.get('group_title') or oid, []).append({
            'title': rec.get('item_title') or oid,
            'object': oid,
            'manifest': f'{VOYAGER_DIR}/{oid}/manifest.json',
        })
    return [{'title': title,
             'subitems': natsorted(leaves,
                                   key=lambda s: (s['title'], s['object']))}
            for title, leaves in natsorted(groups.items(),
                                           key=lambda kv: kv[0])]


def build_uuid_map(state: Dict) -> Dict[str, Dict]:
    """EduceLab UUID -> the object published for that artifact.

    One-to-one, since a UUID is assigned to a single object, so two objects
    claiming one is refused rather than resolved: it means a dataset was built
    against the wrong sample, or an object was republished under a new id with
    the old one still live. An object with no UUID is left out rather than keyed
    under a placeholder a lookup could match.
    """
    by_uuid: Dict[str, Dict] = {}
    for oid, rec in _records(state):
        uuid = rec.get('uuid')
        if not uuid:
            continue
        if uuid in by_uuid:
            sys.exit(f'ERROR: {by_uuid[uuid]["object"]} and {oid} both claim '
                     f'EduceLab UUID {uuid}; refusing to publish either')
        by_uuid[uuid] = {'object': oid,
                         'manifest': f'{VOYAGER_DIR}/{oid}/manifest.json'}
    return dict(sorted(by_uuid.items()))


def _write_json(path: Path, data, logger, dry_run: bool = False) -> None:
    """Write a generated file, or under a dry run say what it would have held."""
    if dry_run:
        size = len(data)
        logger.info(f'--dry-run: would write {path} ({size} object(s))')
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write('\n')
    logger.info(f' - wrote {path}')


@contextmanager
def shared_ssh(deploy):
    """Yield an ssh command whose connections share one login to the data host.

    Every rsync and removal would otherwise open its own connection, two per
    object, and the data host resets them once they arrive too fast. The first
    command opens a master connection and the rest ride on it.

    The control socket lives under /tmp rather than $TMPDIR, whose per-job path
    on a compute node can push it past the ~100-character socket path limit.
    """
    control_dir = Path(tempfile.mkdtemp(prefix='deploy-ssh-', dir='/tmp'))
    identity = [] if deploy.ssh_identity is None else \
        ['-i', str(deploy.ssh_identity)]
    ssh = ['ssh', *identity,
           '-o', 'ControlMaster=auto',
           '-o', f'ControlPath={control_dir}/%C',
           '-o', 'ControlPersist=120',
           '-o', 'ServerAliveInterval=30']
    try:
        yield ssh
    finally:
        # Only if a master was opened: a dry run or a test never opens one.
        if any(control_dir.iterdir()):
            sp.run([*ssh, '-O', 'exit', deploy.data_host], capture_output=True)
        shutil.rmtree(control_dir, ignore_errors=True)


def _remote_dir(host: str, path: PurePosixPath) -> str:
    """An rsync destination, with the trailing slash rsync reads as "into"."""
    return f'{host}:{path}/'


def _mkpath(path: PurePosixPath) -> List[str]:
    """Create the destination directory as part of the transfer.

    `--mkpath` would say this in one flag but needs rsync 3.2.3 on both ends;
    this idiom works against whatever the hosts are running.
    """
    return ['--rsync-path', f'mkdir -p {path} && rsync']


def upload_object(run: Runner, deploy, obj: WebObject, ssh) -> None:
    """Put one object's assets on the data host.

    `--delete` is scoped to the object's own directories, which is what collects
    the previous generation's hashed assets when a rebuilt object replaces one.
    """
    voyager_src = obj.dataset / VOYAGER_DIR / obj.object_id
    voyager_dst = deploy.data_root / VOYAGER_DIR / obj.object_id
    run([*RSYNC, '--delete', *_mkpath(voyager_dst), '-e', shlex.join(ssh),
         f'{voyager_src}/', _remote_dir(deploy.data_host, voyager_dst)],
        step_name=f'{obj.object_id} catalog upload')

    if not obj.jpgs:
        return
    jpg_dst = deploy.data_root / JPG_DIR / obj.object_id
    run([*RSYNC, '--delete', *_mkpath(jpg_dst), '-e', shlex.join(ssh),
         f'{obj.dataset / JPG_DIR}/', _remote_dir(deploy.data_host, jpg_dst)],
        step_name=f'{obj.object_id} jpg upload')


def upload_root_file(run: Runner, deploy, src: Path, ssh) -> None:
    """Publish one generated file at the catalog root, under its own name.

    rsync writes it under a temporary name and renames it, so a reader never
    sees half of one.
    """
    dst = deploy.data_root / src.name
    run([*RSYNC, *_mkpath(deploy.data_root), '-e', shlex.join(ssh), src,
         f'{deploy.data_host}:{dst}'],
        step_name=f'{src.name} upload')


def delete_objects(run: Runner, deploy, object_ids: Sequence[str],
                   ssh) -> None:
    """Remove retracted objects' directories from the data host, in batches."""
    for i in range(0, len(object_ids), _REMOVE_BATCH):
        batch = object_ids[i:i + _REMOVE_BATCH]
        paths = [deploy.data_root / d / oid
                 for oid in batch for d in (VOYAGER_DIR, JPG_DIR)]
        run([*ssh, deploy.data_host, 'rm', '-rf', '--',
             *[shlex.quote(str(p)) for p in paths]],
            step_name=f'removal of {len(batch)} object(s)')


def read_retract_file(path: Path) -> List[str]:
    """Object ids from a retraction list, one per line."""
    try:
        lines = path.read_text(encoding='utf8').splitlines()
    except OSError as e:
        sys.exit(f'ERROR: cannot read retraction list ({path}): {e}')
    ids = (line.split('#', 1)[0].strip() for line in lines)
    return [oid for oid in ids if oid]


@contextmanager
def deploy_lock(state_dir: Path):
    """Hold the state directory for the length of one run.

    Two runs regenerating the index from the same record at once would each
    publish a catalog missing the other's objects.
    """
    state_dir.mkdir(parents=True, exist_ok=True)
    with (state_dir / LOCK_NAME).open('w') as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            sys.exit(f'ERROR: another deploy holds {state_dir / LOCK_NAME}')
        yield


def main():
    parser = argparse.ArgumentParser(
        description='Publish staged webify datasets to the data host.')
    parser.add_argument('datasets', nargs='*', type=Path,
                        help='Published Web dataset directories, absolute or '
                             'relative to the data root')
    parser.add_argument('--retract', action='append', default=[],
                        metavar='OBJECT_ID',
                        help='Take a deployed object down; repeatable')
    parser.add_argument('--retract-file', type=Path, metavar='PATH',
                        help='Object ids to take down, one per line; blank '
                             'lines and # comments are ignored')
    parser.add_argument('--max-retract', type=int, default=DEFAULT_MAX_RETRACT,
                        metavar='N',
                        help='Refuse to retract more than N deployed objects in '
                             'one run (default: %(default)s)')
    parser.add_argument('--skip-invalid', action='store_true',
                        help='Log a dataset that fails validation and publish '
                             'the rest, rather than refusing the whole run')
    parser.add_argument('--force', action='store_true',
                        help='Redeploy an object even when its deployed record '
                             'already names this dataset')
    parser.add_argument('--dry-run', '-n', action='store_true',
                        help='Validate the datasets and report what would be '
                             'published; upload nothing and write no state')
    parser.add_argument('--log-level',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR',
                                 'CRITICAL'], type=str.upper, default='INFO')

    env_args = parser.add_argument_group('workflow')
    env_args.add_argument('--data-root', type=Path, default=_LAYOUT.data_dir)
    args = parser.parse_args()
    if args.retract_file:
        args.retract = [*read_retract_file(args.retract_file), *args.retract]
    if not args.datasets and not args.retract:
        parser.error('nothing to do: give datasets to publish, or --retract')

    setup_logging(args.log_level)
    logger = logging.getLogger('pipeline-deploy')
    job_start = dt.now(tz.utc)

    try:
        deploy = load_deploy_profile(_PROFILE)
    except RuntimeError as e:
        sys.exit(f'ERROR: {e}')

    logger.info(f'cluster: {_PROFILE.name}')
    logger.info(f'data host: {deploy.data_host}:{deploy.data_root}')
    logger.info(f'state: {deploy.state_dir}')
    logger.info(f'node: {SLURM_NODE_NAME}, slurm job id: {SLURM_JOB_ID}')

    lock = nullcontext() if args.dry_run else deploy_lock(deploy.state_dir)
    with lock:
        run_deploy(args, deploy, logger)

    logger.info(f'done ({timedelta_str(dt.now(tz.utc) - job_start)})')


def run_deploy(args, deploy, logger) -> None:
    run = Runner(logger, dry_run=args.dry_run)

    with step(logger, 'reading staged datasets'):
        objects = read_datasets(args.datasets, args.data_root,
                                args.skip_invalid, logger)

    state_path = deploy.state_dir / STATE_NAME
    state = _load_json(state_path, 'deploy state') if state_path.exists() else {}
    logger.info(f'{len(state)} object(s) already deployed')

    for obj in objects:
        if obj.uuid is None:
            logger.warning(f'{obj.object_id} has no EduceLab UUID in its sample '
                           f'record; it will be missing from {UUIDS_NAME}')

    logger.info('selecting datasets to publish')
    selected = select(objects, state, args.force, logger)
    retracted = select_retractions(args.retract, state, objects, logger)
    if len(retracted) > args.max_retract:
        sys.exit(f'ERROR: would retract {len(retracted)} objects, more than '
                 f'--max-retract {args.max_retract}; check the list, then '
                 f'rerun with a higher --max-retract')
    if not selected and not retracted:
        logger.info('nothing to publish or retract.')
        return

    # In memory only until the uploads that back it have succeeded. Both
    # generated files are built now so a UUID collision stops the run before
    # anything is uploaded.
    now = dt.now(tz.utc).isoformat()
    new_state = dict(state)
    for obj in selected:
        new_state[obj.object_id] = obj.record(now)
    for oid in retracted:
        del new_state[oid]
    index_data = build_index(new_state)
    uuid_data = build_uuid_map(new_state)

    with shared_ssh(deploy) as ssh:
        if selected:
            with step(logger, f'uploading {len(selected)} object(s)'):
                for obj in selected:
                    logger.info(f' - {obj.object_id} ({len(obj.jpgs)} jpg)')
                    upload_object(run, deploy, obj, ssh)

        # The index and lookup only now, so neither names an asset that isn't up.
        with step(logger, 'publishing the catalog index'):
            index = deploy.state_dir / INDEX_NAME
            uuids = deploy.state_dir / UUIDS_NAME
            _write_json(index, index_data, logger, args.dry_run)
            _write_json(uuids, uuid_data, logger, args.dry_run)
            upload_root_file(run, deploy, index, ssh)
            upload_root_file(run, deploy, uuids, ssh)

        # Retracted assets only once no published index names them.
        if retracted:
            with step(logger, f'removing {len(retracted)} object(s)'):
                delete_objects(run, deploy, retracted, ssh)

    # Last: a record written before its upload would make the next run skip an
    # object that never made it, or never finish removing one.
    _write_json(state_path, new_state, logger, args.dry_run)
    logger.info(f'deployed {len(selected)}, retracted {len(retracted)} '
                f'object(s)')


if __name__ == '__main__':
    main()
