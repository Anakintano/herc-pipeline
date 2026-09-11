import argparse
import sys
from copy import deepcopy

from prompt_toolkit import prompt
from prompt_toolkit.validation import Validator

from educelab.hpc.slurm import add_cwd_to_path

# add cwd to path so the local cluster/common modules import under slurm
add_cwd_to_path()
import cluster
from common import (setup_logging, load_config_file, default_stages,
                    Layout, UBER_STAGES)
# Module-qualified for the package-internal helpers (leading underscore),
# imported by name for the rest -- the same split submit_spectral_pipeline.py uses.
import submit_uber_pipeline as uber
from submit_uber_pipeline import (checkboxlist_prompt, in_range, queue_pipeline,
                                  print_pipelines, prompt_save_configs,
                                  run_batch)
from educelab.globus import config as globus_config, login as globus_login


def config_name(cfg):
    return f'{cfg["group_title"]}, {cfg["item_title"]}'


def validate_main_opts(s: str) -> bool:
    return s.lower().strip() in ('e', 'edit', 'r', 'remove', 's', 'submit',
                                 'c', 'cancel')


def validate_edit_opts(s: str) -> bool:
    return s.lower().strip() in ('m', 'metadata', 's', 'stages',
                                 'd', 'datasets', 'f', 'flags',
                                 'a', 'accept', 'c', 'cancel')


def validate_edit_meta_opts(s: str) -> bool:
    return s.lower().strip() in ('p', 'pipeline', 'o', 'object', 'g', 'group',
                                 'i', 'item', 'c', 'cancel')


def validate_edit_flag_opts(s: str) -> bool:
    return s.lower().strip() in ('a', 'add', 'e', 'edit', 'r', 'remove',
                                 's', 'save', 'c', 'cancel')


_ERR_BADOPT = 'Unrecognized option.'
_ERR_RANGE = 'Value not in range.'
# Stage keys that may not be disabled. Derived from the shared table; cleared
# by --admin-mode (see main()).
_STAGE_REQ = tuple(s.key for s in UBER_STAGES if s.required)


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
        print(f'  Object name: {cfg.get("object_name") or "(derived)"}')
        print(f'  Group title: {cfg["group_title"]}')
        print(f'  Item title: {cfg["item_title"]}')
        print(f'  Pipeline ID: {cfg.get("uber_job_id", None)}')
        print(f'{"STAGE": <25}DATASET')
        for idx, st in enumerate(UBER_STAGES):
            prefix = '*' if cfg['stages'][st.key]['enabled'] else ' '
            suffix = ''
            if st.dataset:
                # `*_out_name` is the pre-object-layout spelling: a bare dataset
                # name rather than a data-root-relative path. Show whichever the
                # config carries, since queue_pipeline() reads either.
                suffix = (cfg.get(f'{st.key}_out_path')
                          or cfg.get(f'{st.key}_out_name') or '---')
            print(f'  [{prefix}] {idx + 1}) {st.label: <16}{suffix}')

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
            # This editor bypasses pipeline_from_config() entirely, so it is the
            # only gate an edited config passes through. Refuse the edit rather
            # than let a blank object name reach queue_pipeline() -- which queues
            # one pipeline at a time, so failing there would leave the earlier
            # pipelines of the batch already in the scheduler.
            try:
                uber._require_object_name(cfg.get('object_name'),
                                          cfg.get('group_title'))
            except ValueError as e:
                print(f'ERROR: {e}')
                continue
            print('Saving edits.')
            break

        elif res in ('m', 'metadata'):
            res = prompt(
                '[P]ipeline name, [O]bject name, [G]roup title, [I]tem title, '
                'or [C]ancel? ',
                validator=Validator.from_callable(validate_edit_meta_opts,
                                                  error_message=_ERR_BADOPT))
            res = res.lower().strip()
            if res in ('p', 'pipeline'):
                key = 'pipeline_name'
                label = 'pipeline name'
            elif res in ('o', 'object'):
                key = 'object_name'
                label = 'object name'
            elif res in ('g', 'group'):
                key = 'group_title'
                label = 'group title'
            elif res in ('i', 'item'):
                key = 'item_title'
                label = 'item title'
            else:
                continue

            # .get(): a config predating object_name has no such key, and the
            # editor is where you supply one.
            val = prompt(f'Edit {label}: ', default=cfg.get(key) or '')
            cfg[key] = val.strip()
            print(f'Updated {label} to "{cfg[key]}"')

        elif res in ('s', 'stages'):
            vals = tuple((s.key, s.label) for s in UBER_STAGES)
            defaults = [s.key for s in UBER_STAGES
                        if cfg['stages'][s.key]['enabled']]
            selected = checkboxlist_prompt(
                'Select enabled stages [SPACE to select, ENTER to accept]:',
                values=vals, default=defaults)
            for s in UBER_STAGES:
                cfg['stages'][s.key]['enabled'] = (
                        s.key in selected or s.key in _STAGE_REQ)

        elif res in ('d', 'datasets'):
            # Numbered as in the table printed above, but only the stages that
            # own a dataset are selectable -- validated against the table so a
            # new stage cannot leave a stale range behind.
            choices = {i + 1: s for i, s in enumerate(UBER_STAGES) if s.dataset}
            l, h = min(choices), max(choices)
            validator = Validator.from_callable(
                lambda v: v.strip().isdigit() and int(v) in choices,
                error_message=_ERR_RANGE)
            idx = int(prompt(f'Select stage [{l}-{h}]: ', validator=validator))
            stage = choices[idx].key
            key = f'{stage}_out_path'
            legacy_key = f'{stage}_out_name'
            label = choices[idx].label
            # A data-root-relative path, not a bare name: it is read verbatim, so
            # it can name a dataset in the old flat tree or in the object-scoped
            # one, whichever the dataset is actually in.
            current_val = cfg.get(key) or ''
            new_val = prompt(f'Enter existing {label} dataset path '
                             f'(e.g. Processed/PHerc0037/PGS/<dataset>): ',
                             default=current_val)
            cfg[key] = new_val.strip()
            # Drop the pre-object-layout key so the config carries one answer.
            # queue_pipeline() prefers `*_out_path`, so leaving it would only make
            # the display disagree with what runs.
            cfg.pop(legacy_key, None)

        elif res in ('f', 'flags'):
            l, h = 1, len(UBER_STAGES)
            validator = Validator.from_callable(in_range(l, h), error_message=_ERR_RANGE)
            idx = int(prompt(f'Select stage [{l}-{h}]: ', validator=validator))
            st = UBER_STAGES[idx - 1]
            f = edit_flags(st.label, cfg['stages'][st.key]['flags'])
            cfg['stages'][st.key]['flags'] = f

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

    # Resolve the cluster once, up front, and pin it so the queued worker jobs
    # inherit the same one via --export=ALL; see submit_uber_pipeline.main().
    profile = cluster.load_profile(args.cluster)
    cluster.export_cluster(profile)
    layout = Layout(profile)
    print(f'Cluster: {profile.name}')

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
            c['stages'] = default_stages()
    # Batch preflight for the object name, over the whole file and before
    # anything is queued -- queue_pipeline() runs one pipeline at a time, so a
    # bad entry N would otherwise leave 1..N-1 in the scheduler. Resolving here
    # (rather than only validating) also means a pre-object-layout config warns
    # once, and shows its derived object name in the editor.
    try:
        for c in cfgs:
            c['object_name'] = uber._require_object_name(
                c.get('object_name'), c.get('group_title'))
    except ValueError as e:
        sys.exit(f'ERROR: could not load config file {args.config}: {e}')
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
        print_pipelines(pipelines, title='Configurations')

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
        layout.log_dir.mkdir(parents=True, exist_ok=True)
        layout.shared_dir.mkdir(parents=True, exist_ok=True)

    def queue(p):
        p['use_gpu'] = args.gpu
        p['dry_run'] = args.dry_run
        p['cpu_partition'] = args.cpu_partition
        p['gpu_partition'] = args.gpu_partition
        p['layout'] = layout
        return queue_pipeline(**p)

    run_batch(pipelines, queue,
              shared_dir=layout.shared_dir,
              list_pipeline_ids=args.list_pipeline_ids,
              save_configs=save_configs, cfgs_path=cfgs_path)


if __name__ == '__main__':
    # Matches submit_uber_pipeline.py: Ctrl-C at any prompt, and Ctrl-D at a
    # text one, exit the same way the explicit [C]ancel option does rather than
    # raising through to a traceback.
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print()
        print('Cancelled.')
        sys.exit(0)
