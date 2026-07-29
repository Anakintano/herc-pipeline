#!/usr/bin/env python3
#SBATCH --mail-type=END
#SBATCH --job-name=pipeline-transfer
#SBATCH --output=logs/pipeline-transfer_%A_out.txt
#SBATCH --time=01:00:00

import argparse
import json
import logging
import os
import sys
from datetime import datetime as dt, timezone as tz
from pathlib import PurePosixPath

import globus_sdk
from educelab.globus import config, login

sys.path.append(os.getcwd())
from common import setup_logging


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
    parser.add_argument('--log-level',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR',
                                 'CRITICAL'], type=str.upper, default='INFO')
    args = parser.parse_args()

    # set up logging
    setup_logging(args.log_level, exclude=['globus_sdk'])
    logger = logging.getLogger('pipeline-transfer')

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
        tc = login(uuids)
    except RuntimeError:
        logger.exception('failed to login to database')
        sys.exit(1)

    label = args.label
    if args.label is None:
        now = dt.now(tz=tz.utc)
        now_str = now.strftime('%m/%d/%Y, %H:%M:%S')
        label = f'Pipeline transfer ({now_str})'
    logger.info(f'building transfer task: {label}')
    tx = globus_sdk.TransferData(source_endpoint=src['uuid'],
                                 destination_endpoint=dst['uuid'],
                                 label=label, notify_on_succeeded=False)

    for d in args.path:
        src_path = str(src_root / d)
        dst_path = str(dst_root / d)

        # Check path type: 'file', 'dir', 'invalid_symlink'
        # Unix only: 'chr', 'blk', 'pipe', 'other'
        pathtype = tc.operation_stat(src['uuid'], src_path).get('type')
        recursive = pathtype == 'dir'

        logger.debug(f'{src_path} -> {dst_path} (recursive: {recursive})')
        tx.add_item(src_path, dst_path, recursive=recursive)

    logger.info('starting transfer...')
    try:
        task = tc.submit_transfer(tx)
    except globus_sdk.TransferAPIError as e:
        logger.error(f'failed to submit transfer task: {e.message}')
        sys.exit(1)
    task_id = task['task_id']

    # wait for completion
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
