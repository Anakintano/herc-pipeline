import argparse
import sys
from copy import deepcopy

from prompt_toolkit import prompt
from prompt_toolkit.validation import Validator

from educelab.hpc.slurm import add_cwd_to_path

# add cwd to path so the local cluster/common modules import under slurm
add_cwd_to_path()
import cluster
from common import (setup_logging, load_config_file, save_config_file,
                    LOG_DIR, SHARED_DIR)
from submit_uber_pipeline import (checkboxlist_prompt, in_range, queue_pipeline,
                                  prompt_save_configs)
from educelab.globus import config as globus_config, login as globus_login
from time import sleep


def config_name(cfg):
    return f'{cfg["group_title"]}, {cfg["item_title"]}'


def print_configs(cfgs):
    print('--------------')
    print('Configurations')
    print('--------------')
    for i, p in enumerate(cfgs):
        print(f'{i + 1: 3}) {p["group_title"]}, {p["item_title"]}')
    print()


def validate_main_opts(s: str) -> bool:
    return s.lower().strip() in ('e', 'edit', 'r', 'remove', 's', 'submit',
                                 'c', 'cancel')


def validate_edit_opts(s: str) -> bool:
    return s.lower().strip() in ('m', 'metadata', 's', 'stages',
                                 'd', 'datasets', 'f', 'flags',
                                 'a', 'accept', 'c', 'cancel')


def validate_edit_meta_opts(s: str) -> bool:
    return s.lower().strip() in ('p', 'pipeline', 'g', 'group', 'i', 'item',
                                 'c', 'cancel')


def validate_edit_flag_opts(s: str) -> bool:
    return s.lower().strip() in ('a', 'add', 'e', 'edit', 'r', 'remove',
                                 's', 'save', 'c', 'cancel')


_ERR_BADOPT = 'Unrecognized option.'
_ERR_RANGE = 'Value not in range.'
_STAGE_KEYS = ('staging', 'pgs', 'spec', 'reg', 'prep', 'archive')
_STAGE_REQ = ('staging', 'archive')
_STAGE_LABELS = ('Staging', 'PGS', 'Spectral', 'Registration', 'Web prep',
                 'Archive')


def edit_flags(label, flags):
    orig_flags = flags
    flags = deepcopy(flags)

    while True:
        print()
        msg = f'{label} flags'
        print('-' * len(msg))
        print(msg)
        print('-' * len(msg))
        for idx, flag in enumerate(flags):
            print(f'{idx + 1: 3}) {flag}')
        if len(flags) == 0:
            print()

        validator = Validator.from_callable(validate_edit_flag_opts, error_message=_ERR_BADOPT)
        res = prompt('[A]dd, [E]dit, [R]emove, [S]ave, or [C]ancel? ',
                     validator=validator)
        res = res.lower().strip()

        # handle cancel
        if res in ('c', 'cancel'):
            flags = orig_flags
            break

        # handle submit
        elif res in ('s', 'save'):
            break

        # handle add
        elif res in ('a', 'add'):
            val = prompt('Add one or more space-separated flags: ')
            val = val.strip()
            if len(val) == 0:
                print('Provided empty flag!')
                continue
            new_flags = val.split(' ')
            flags.extend(new_flags)
            print(f'Added {len(new_flags)} flags.')

        # handle edit
        elif res in ('e', 'edit'):
            if len(flags) == 0:
                print('No flags to edit!')
                continue
            l, h = 1, len(flags)
            validator = Validator.from_callable(in_range(l, h), error_message=_ERR_RANGE)
            idx = int(prompt(f'Select flag to edit [{l}-{h}]: ', validator=validator))
            val = prompt('Edit flag: ', default=flags[idx-1])
            flags[idx - 1] = val.strip()

        # handle remove
        elif res in ('r', 'remove'):
            if len(flags) == 0:
                print('No flags to remove!')
                continue
            l, h = 1, len(flags)
            validator = Validator.from_callable(in_range(l, h), error_message=_ERR_RANGE)
            idx = int(prompt(f'Select flag to remove [{l}-{h}]: ', validator=validator))
            d = flags.pop(idx - 1)
            print(f'Removed flag: {d}')

    return flags


def edit_cfg(cfg):
    orig_cfg = cfg
    cfg = deepcopy(cfg)

    while True:
        print()
        msg = f'Editing {config_name(cfg)}'
        print('-' * len(msg))
        print(msg)
        print('-' * len(msg))
        print('METADATA')
        print(f'  Pipeline name: {cfg["pipeline_name"]}')
        print(f'  Group title: {cfg["group_title"]}')
        print(f'  Item title: {cfg["item_title"]}')
        print(f'  Pipeline ID: {cfg.get("uber_job_id", None)}')
        print(f'{"STAGE": <25}DATASET')
        for idx, (label, (stage, val)) in enumerate(
                zip(_STAGE_LABELS, cfg['stages'].items())):
            prefix = '*' if val["enabled"] else ' '
            suffix = ''
            if stage in ('pgs', 'spec', 'reg', 'prep'):
                suffix = cfg.get(f'{stage}_out_name', '---')
            print(f'  [{prefix}] {idx + 1}) {label: <16}{suffix}')

        res = prompt('[M]etadata, [S]tages, [D]atasets, [F]lags, '
                     '[A]ccept, or [C]ancel? ',
                     validator=Validator.from_callable(validate_edit_opts,
                                                       error_message=_ERR_BADOPT))
        res = res.lower().strip()

        if res in ('c', 'cancel'):
            print('Discarding edits.')
            cfg = orig_cfg
            break

        elif res in ('a', 'accept'):
            print('Saving edits.')
            break

        elif res in ('m', 'metadata'):
            res = prompt(
                '[P]ipeline name, [G]roup title, [I]tem title, or [C]ancel? ',
                validator=Validator.from_callable(validate_edit_meta_opts,
                                                  error_message=_ERR_BADOPT))
            res = res.lower().strip()
            if res in ('p', 'pipeline'):
                key = 'pipeline_name'
                label = 'pipeline name'
            elif res in ('g', 'group'):
                key = 'group_title'
                label = 'group title'
            elif res in ('i', 'item'):
                key = 'item_title'
                label = 'item title'
            else:
                continue

            val = prompt(f'Edit {label}: ', default=cfg[key])
            cfg[key] = val.strip()
            print(f'Updated {label} to "{cfg[key]}"')

        elif res in ('s', 'stages'):
            vals = tuple(zip(cfg['stages'].keys(), _STAGE_LABELS))
            defaults = [k for k in cfg['stages'].keys() if
                        cfg['stages'][k]['enabled']]
            selected = checkboxlist_prompt(
                'Select enabled stages [SPACE to select, ENTER to accept]:',
                values=vals, default=defaults)
            for key in cfg['stages'].keys():
                cfg['stages'][key]['enabled'] = (
                        key in selected or key in _STAGE_REQ)

        elif res in ('d', 'datasets'):
            l, h = 2, 5
            validator = Validator.from_callable(in_range(l, h), error_message=_ERR_RANGE)
            idx = int(prompt(f'Select stage [{l}-{h}]: ', validator=validator))
            key = _STAGE_KEYS[idx - 1]
            key = f'{key}_out_name'
            label = _STAGE_LABELS[idx - 1]
            current_val = cfg.get(key, '')
            new_val = prompt(f'Enter existing {label} dataset name: ', default=current_val)
            cfg[key] = new_val.strip()

        elif res in ('f', 'flags'):
            l, h = 1, len(_STAGE_KEYS)
            validator = Validator.from_callable(in_range(l, h), error_message=_ERR_RANGE)
            idx = int(prompt(f'Select stage [{l}-{h}]: ', validator=validator))
            key = _STAGE_KEYS[idx - 1]
            label = _STAGE_LABELS[idx - 1]
            f = edit_flags(label, cfg['stages'][key]['flags'])
            cfg['stages'][key]['flags'] = f

    return cfg


def main():
    # See submit_uber_pipeline.main(): keeps plain print() output in order with
    # the print_fmt() warnings when stdout is piped or redirected.
    sys.stdout.reconfigure(line_buffering=True)

    parser = argparse.ArgumentParser()
    parser.add_argument('--list-pipeline-ids',
                        action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--config', '-c', type=str, required=True)
    parser.add_argument('--gpu', action=argparse.BooleanOptionalAction,
                        default=True, help='Enable GPU reconstruction.')
    parser.add_argument('--dry-run', '-n', action='store_true',
                        help='Report job information but don\'t queue jobs.')
    parser.add_argument('--cluster', default=None,
                        help='Cluster profile to submit against (overrides '
                             '$EL_CLUSTER and the config\'s active key).')
    parser.add_argument('--cpu-partition', default=None,
                        help='Queue jobs on provided partition '
                             '(default: active cluster\'s CPU partition)')
    parser.add_argument('--gpu-partition', default=None,
                        help='Queue GPU jobs on provided partition '
                             '(default: active cluster\'s GPU partition)')
    parser.add_argument('--log-level',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR',
                                 'CRITICAL'], type=str.upper, default='INFO')

    # hidden opts
    parser.add_argument('-a', '--admin-mode', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('-o', '--offline', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    setup_logging(args.log_level, exclude=['neo4j', 'asyncio', 'globus_sdk'])

    # Honor --cluster (falls back to $EL_CLUSTER / active key) and pin it so the
    # queued worker jobs inherit the same cluster via --export=ALL.
    cluster.set_active(args.cluster)
    print(f'Cluster: {cluster.CLUSTER}')

    # admin mode:
    #  - disable required stages
    #  - allow offline mode
    if args.admin_mode:
        global _STAGE_REQ
        _STAGE_REQ = tuple()
    else:
        args.offline = False

    # Load the config
    print('Loading config file...')
    cfgs = load_config_file(args.config)
    for c in cfgs:
        if 'stages' not in c.keys():
            c['stages'] = {k: {'enabled': True, 'flags': []} for k in
                           _STAGE_KEYS}
    print(f'Loaded {len(cfgs)} pipeline configuration(s).')
    print()

    # Select the entries to resubmit
    record_ids = checkboxlist_prompt(
        'Select one or more pipelines to resubmit '
        '[SPACE to select, ENTER to accept]:',
        [(i, config_name(c)) for i, c in enumerate(cfgs)])

    # Report selection
    if len(record_ids) == 0:
        print('No pipelines selected.')
        sys.exit(1)
    print(f'Selected {len(record_ids)} pipeline(s).')
    pipelines = [cfgs[i] for i in record_ids]

    # Offer to edit entries
    offer_edit = True
    while offer_edit:
        print()
        if len(pipelines) == 0:
            print('Queue is empty. Exiting.')
            sys.exit(0)
        print_configs(pipelines)

        validator = Validator.from_callable(validate_main_opts, error_message=_ERR_BADOPT)
        res = prompt('[E]dit, [R]emove, [S]ubmit, or [C]ancel? ', validator=validator)
        res = res.lower().strip()

        # handle cancel
        if res in ('c', 'cancel'):
            print('Cancelled.')
            sys.exit(0)

        # handle submit
        elif res in ('s', 'submit'):
            offer_edit = False

        # handle edit
        elif res in ('e', 'edit'):
            l, h = 1, len(pipelines)
            validator = Validator.from_callable(in_range(l, h), error_message=_ERR_RANGE)
            idx = int(prompt(f'Select pipeline to edit [{l}-{h}]: ',
                             validator=validator))
            pipelines[idx - 1] = edit_cfg(pipelines[idx - 1])

        # handle remove
        elif res in ('r', 'remove'):
            l, h = 1, len(pipelines)
            validator = Validator.from_callable(in_range(l, h), error_message=_ERR_RANGE)
            idx = int(prompt(f'Select pipeline to remove [{l}-{h}]: ',
                             validator=validator))
            d = pipelines.pop(idx - 1)
            print(f'Removed pipeline: {config_name(d)}')

    # request whether to save configurations after submission
    print()
    cfgs_path, save_configs = prompt_save_configs()

    # make sure globus has a token
    if not args.dry_run and not args.offline:
        globus_login(globus_config.endpoint_uuids())

    # set up common dirs
    if not args.dry_run:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        SHARED_DIR.mkdir(parents=True, exist_ok=True)

    # queue pipeline
    print('Queueing pipelines...')
    pipeline_ids = []
    cfgs = []
    for p in pipelines:
        print()
        p['use_gpu'] = args.gpu
        p['dry_run'] = args.dry_run
        p['cpu_partition'] = args.cpu_partition
        p['gpu_partition'] = args.gpu_partition
        p.pop('partition', None)
        pid, cfg = queue_pipeline(**p)
        pipeline_ids.append(pid)
        cfgs.append(cfg)
        sleep(1)

    # list pipeline IDs
    if args.list_pipeline_ids:
        print()
        print('Pipeline IDs')
        print('------------')
        for pid in pipeline_ids:
            print(pid)

    # save configurations to file (if requested)
    if save_configs:
        print()
        print('Saving configuration file...', end='')
        save_config_file(cfgs_path, cfgs)
        print('Done.')


if __name__ == '__main__':
    main()
