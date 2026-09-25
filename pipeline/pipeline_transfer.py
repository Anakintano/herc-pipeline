#!/usr/bin/env python3
#SBATCH --mail-type=END
#SBATCH --job-name=pipeline-transfer
#SBATCH --output=logs/pipeline-transfer_%A_out.txt
#SBATCH --time=01:00:00

import argparse
import json
import logging
import sys
import time
from datetime import datetime as dt, timezone as tz
from pathlib import PurePosixPath

import globus_sdk
from educelab.globus import config, login
from educelab.hpc.slurm import add_cwd_to_path

# add cwd to path so the local cluster/common modules import under slurm
add_cwd_to_path()
from common import setup_logging


LOGIN_ATTEMPTS = 3
LOGIN_RETRY_WAIT = 30


def _login_with_retry(uuids, logger):
    """`login()`, retried past a transient endpoint probe failure.

    `login()` checks each endpoint with `operation_ls('/')`, so a data transfer
    node that does not answer fails the job in seconds. That is worst for the
    archive job, which runs *after* the reconstruction it archives: unretried,
    a timeout there marks the process failed and the dispatcher re-queues ~90
    core-hours of finished work. Only 5xx is retried; a 4xx is a consent or
    permission problem that will not improve.
    """
    for attempt in range(1, LOGIN_ATTEMPTS + 1):
        try:
            return login(uuids)
        except globus_sdk.TransferAPIError as e:
            if attempt == LOGIN_ATTEMPTS or e.http_status < 500:
                raise
            logger.warning(f'endpoint probe failed ({e.code}), retrying in '
                           f'{LOGIN_RETRY_WAIT}s [{attempt}/{LOGIN_ATTEMPTS}]')
            time.sleep(LOGIN_RETRY_WAIT)


def _is_exists_error(e: globus_sdk.TransferAPIError) -> bool:
    """Whether a failed `operation_mkdir` failed because the directory is there.

    Globus reports it in the error code (`ExternalError.MkdirFailed.Exists`) with
    the message text as the fallback. Matches `educelab.globus.cp`, which has to
    make the same call for the same reason.
    """
    return 'Exists' in (e.code or '') or 'exist' in (e.message or '').lower()


def _mkdir(tc, endpoint_uuid, path, logger) -> None:
    """Create one directory on `endpoint_uuid`, treating "already there" as done.

    Raises TransferAPIError for anything else -- a missing ancestor, which the
    caller retries around, or a real problem such as a permission error, which
    must fail the job.
    """
    try:
        tc.operation_mkdir(endpoint_uuid, path)
        logger.debug(f'created destination directory: {path}')
    except globus_sdk.TransferAPIError as e:
        if not _is_exists_error(e):
            raise
        logger.debug(f'destination directory exists: {path}')


def ensure_dst_dir(tc, endpoint_uuid, root, rel_dir, logger) -> None:
    """Make `root / rel_dir` exist on the destination endpoint.

    Globus creates the *leaf* of a recursive transfer itself but nothing above it,
    and `operation_mkdir` is single-path with no `parents` flag while `TransferData`
    has no create-parents option (globus_sdk 4.8.1), so the walk is ours.

    Costs one API call in the steady state and one per level the first time a
    P.Herc. is published. Two archive jobs racing on the shared object directory is
    benign, since `_mkdir` treats "Exists" as success.
    """
    path = str(root / rel_dir)
    try:
        _mkdir(tc, endpoint_uuid, path, logger)
        return
    except globus_sdk.TransferAPIError as e:
        # Most likely a missing ancestor -- the API does not distinguish that
        # from anything else it refuses, so try the walk before giving up.
        logger.debug(f'mkdir {path} failed ({e.code}); creating ancestors')

    # Shallowest first, and only within the endpoint's own root: `parents` ends
    # with '.', which is that root and is not ours to create.
    for ancestor in reversed(list(rel_dir.parents)[:-1]):
        _mkdir(tc, endpoint_uuid, str(root / ancestor), logger)
    _mkdir(tc, endpoint_uuid, path, logger)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('path', nargs='+', help='relative/path/')
    parser.add_argument('--source-endpoint', '-s', required=True,
                        choices=config.endpoint_names(),
                        help='Recognized name of Globus endpoint')
    parser.add_argument('--destination-endpoint', '-d', required=True,
                        choices=config.endpoint_names(),
                        help='Recognized name of Globus endpoint')
    parser.add_argument('--label')
    # Status reporting is opt-in, and off by default, because this script serves
    # every pipeline that moves data. The uber submitter's transfers are not part
    # of any one proc_type and must keep reporting nothing; the spectral
    # pipeline's staging and archive jobs *are* two thirds of its SPEC stage, and
    # pass these so a failure in either says which one it was.
    parser.add_argument('--report-proc-type', default=None,
                        help='hercdb Process type this transfer is part of '
                             '(e.g. SPEC). Enables failure reporting.')
    parser.add_argument('--report-label', default=None,
                        help='Which job of that stage this is (e.g. staging, '
                             'archive), recorded in the Process notes.')
    parser.add_argument('--log-level',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR',
                                 'CRITICAL'], type=str.upper, default='INFO')
    args = parser.parse_args()

    # set up logging
    setup_logging(args.log_level, exclude=['globus_sdk'])
    logger = logging.getLogger('pipeline-transfer')

    if args.report_proc_type is None:
        _transfer(args, logger)
        return
    # final=False: a transfer is never the job that completes a proc_type, so it
    # reports failure only. See hercdb_status's module docstring.
    from hercdb_status import report_stage
    with report_stage(args.report_proc_type, final=False,
                      label=args.report_label):
        _transfer(args, logger)


def _transfer(args, logger):
    """Run one Globus transfer to completion, or exit nonzero."""

    # get endpoint config (uuid and optional basedir)
    src = config.get_endpoint(args.source_endpoint)
    dst = config.get_endpoint(args.destination_endpoint)
    src_root = PurePosixPath(src.get('basedir', '/'))
    dst_root = PurePosixPath(dst.get('basedir', '/'))
    logging.info(f'source endpoint: {args.source_endpoint}, '
                 f'destination endpoint: {args.destination_endpoint}')

    # run the login flow for the needed endpoints
    uuids = [src['uuid'], dst['uuid']]
    logger.debug(f'logging in to Globus endpoints: {", ".join(uuids)}')
    try:
        tc = _login_with_retry(uuids, logger)
    except RuntimeError:
        logger.exception('failed to login to database')
        sys.exit(1)

    now_str = dt.now(tz=tz.utc).strftime('%m/%d/%Y, %H:%M:%S')
    label = args.label or f'Pipeline transfer ({now_str})'
    logger.info(f'building transfer task: {label}')
    # sync_level='checksum': skips bytes already on scratch, and still repairs
    # a file a died-partway transfer left truncated, which 'mtime' would skip.
    tx = globus_sdk.TransferData(source_endpoint=src['uuid'],
                                 destination_endpoint=dst['uuid'],
                                 label=label, notify_on_succeeded=False,
                                 sync_level='checksum')

    dst_dirs = []
    for d in args.path:
        src_path = str(src_root / d)
        dst_path = str(dst_root / d)

        # Check path type: 'file', 'dir', 'invalid_symlink'
        # Unix only: 'chr', 'blk', 'pipe', 'other'
        pathtype = tc.operation_stat(src['uuid'], src_path).get('type')
        recursive = pathtype == 'dir'

        logger.debug(f'{src_path} -> {dst_path} (recursive: {recursive})')
        tx.add_item(src_path, dst_path, recursive=recursive)

        # The directory this item lands *in*. Globus creates the item itself.
        # Deduplicated because a staging transfer's several items usually share
        # one -- three processed datasets of the same object, for instance.
        parent = PurePosixPath(d).parent
        if parent != PurePosixPath('.') and parent not in dst_dirs:
            dst_dirs.append(parent)

    # Create them before submitting: a transfer into a directory that does not
    # exist fails per-item, hours later, with an error about the item rather than
    # the tree. Anything but a missing ancestor (a permission error, say) fails
    # the job here with the API's own message -- the transfer could not have
    # succeeded either.
    for rel_dir in dst_dirs:
        try:
            ensure_dst_dir(tc, dst['uuid'], dst_root, rel_dir, logger)
        except globus_sdk.TransferAPIError as e:
            logger.error(f'failed to create destination directory '
                         f'{dst_root / rel_dir}: {e.message}')
            sys.exit(1)

    logger.info('starting transfer...')
    try:
        task = tc.submit_transfer(tx)
    except globus_sdk.TransferAPIError as e:
        logger.error(f'failed to submit transfer task: {e.message}')
        sys.exit(1)
    task_id = task['task_id']

    # Wait for completion, checking for an error event every time task_wait
    # returns. Transfers here typically run minutes, not hours, so poll on the
    # SDK's default 10-second cadence to fail fast on an early error.
    while not tc.task_wait(task_id):
        task_events = \
            tc.task_event_list(task_id, query_params={'filter': 'is_error:1'})['DATA']
        if len(task_events):
            logger.debug(task_events)
            e = task_events[0]
            err_desc = e['description']
            err_path = '.'
            details = json.loads(e['details'])['context'][0]
            if 'path' in details.keys():
                err_path = f": '{details['path']}'"
            logger.error(f'transfer failed. {err_desc}{err_path}')
            tc.cancel_task(task_id)
            sys.exit(1)

    task_info = tc.get_task(task_id)
    if task_info['status'] == 'FAILED':
        err_desc = task_info['fatal_error']['description']
        logger.error(f'transfer task failed: {err_desc}')
        sys.exit(1)
    logger.info('done.')


if __name__ == "__main__":
    main()
