import argparse
import os
import sys
import uuid
from datetime import datetime as dt, timezone as tz
from pathlib import Path
from time import sleep

from educelab import hercdb
from natsort import natsorted
from prompt_toolkit import print_formatted_text as print_fmt, HTML, prompt
from prompt_toolkit.application import Application
from prompt_toolkit.key_binding.defaults import load_key_bindings
from prompt_toolkit.key_binding.key_bindings import KeyBindings, \
    merge_key_bindings
from prompt_toolkit.layout import Layout
from prompt_toolkit.layout.containers import HSplit
from prompt_toolkit.validation import Validator
from prompt_toolkit.widgets import CheckboxList, Label

# Need to add PWD to PATH for slurm: https://stackoverflow.com/a/39574373
sys.path.append(os.getcwd())
from common import (DATA_DIR, LOG_DIR, PROCESSED_DIR_PGS, PROCESSED_DIR_SPEC,
                    PROCESSED_DIR_REG, PROCESSED_DIR_WEB, CPU_ACCOUNT,
                    GPU_ACCOUNT, CPU_PARTITION, GPU_PARTITION, SHARED_DIR,
                    setup_logging, sbatch, save_config_file, load_config_file)
import globus_login as tx

db: hercdb.GraphDBConnection


def checkboxlist_prompt(
        title: str = "",
        values=None,
        default=None,
        cancel_value=None,
        style=None,
        async_: bool = False,
):
    """From:
    https://github.com/prompt-toolkit/python-prompt-toolkit/issues/756#issuecomment-1294742392"""

    # Create the radio list
    radio_list = CheckboxList(values, default)
    # Remove the enter key binding so that we can augment it
    radio_list.control.key_bindings.remove("enter")

    bindings = KeyBindings()

    # Replace the enter key binding to select the value and also submit it
    @bindings.add("enter")
    def exit_with_value(event):
        """
        Pressing Enter will exit the user interface, returning the highlighted value.
        """
        # radio_list._handle_enter()
        event.app.exit(result=radio_list.current_values)

    @bindings.add("c-c")
    def backup_exit_with_value(event):
        """
        Pressing Ctrl-C will exit the user interface with the cancel_value.
        """
        event.app.exit(result=cancel_value)

    # Create and run the mini inline application
    application = Application(
        layout=Layout(HSplit([Label(title), radio_list])),
        key_bindings=merge_key_bindings([load_key_bindings(), bindings]),
        mouse_support=False,
        style=style,
        full_screen=False,
    )
    if async_:
        return application.run_async()
    else:
        return application.run()


def in_range(min_val, max_val):
    def valid(s):
        try:
            v = int(s)
            return min_val <= v <= max_val
        except ValueError:
            return False

    return valid


def not_empty(s):
    return len(s) > 0


def y_or_n(s):
    return s.lower() in ('y', 'yes', 'n', 'no', '')


def str_to_bool(s):
    if s.lower() in ('y', 'yes'):
        return True
    if s.lower() in ('n', 'no', ''):
        return False
    else:
        raise RuntimeError(f'Not a valid bool str: {s}')


NotEmpty = Validator.from_callable(not_empty, error_message='No input provided')
IsYesNo = Validator.from_callable(y_or_n, error_message='Must be y/n')


def pad_int_str(s, pad):
    try:
        i = int(s)
        s = f'{i:0{pad}}'
    except ValueError:
        pass
    return s


def record_sort(r):
    ret = r['cr']['human_name']
    if r['pz'] is not None:
        ret += ', ' + r['pz']['human_name']
    return ret


def record_name(record):
    if 'ph' in record.keys():
        pherc = record['ph']['human_name']
    else:
        pherc = record['pherc']['human_name']
    cr = record['cr']['human_name']
    is_scorze = 'Scorze' in cr or 'Scorza' in cr
    pz = ''
    if 'pz' in record.keys() and record['pz'] is not None:
        pz = f", Pz. {record['pz']['human_name']}"
    return f'P.Herc. {pherc}, {"" if is_scorze else "Cr. "}{cr}{pz}'


def select_samples():
    pherc = prompt('Enter P.Herc. number: ', validator=NotEmpty)

    records = db.list_cornici_pezzi(pherc)
    if len(records) == 0 or (len(records) == 1 and records[0]['cr'] is None and records[0]['pz'] is None):
        print('No trays found.')
        return None

    print(f'Found {len(records)} items.')
    print()
    records = natsorted(records, key=record_sort)
    record_ids = checkboxlist_prompt(
        'Select one or more trays [SPACE to select, ENTER to accept]:',
        [(i, record_name(e)) for i, e in enumerate(records)])

    if record_ids is None or len(record_ids) == 0:
        return None

    print()
    print(f'Selected {len(record_ids)} items:')
    pad = 3
    results = []
    for idx in record_ids:
        item = records[idx]
        print(f'{len(results) + 1: {pad}}) {record_name(item)}')
        result = {'pherc': dict(item['ph']), 'cr': dict(item['cr'])}
        if item['pz'] is not None:
            result['pz'] = dict(item['pz'])
        results.append(result)

    return results


def select_dataset(item, ds_type):
    ds_kwargs = {}
    if 'pz' in item.keys():
        ds_kwargs['pezzo'] = item['pz']['human_name']
    else:
        ds_kwargs['cornice'] = item['cr']['name']
    datasets = db.find_datasets(ds_type, item['pherc']['name'], **ds_kwargs)
    # TODO: return if len 0

    # sort by path, newest first
    datasets = natsorted(datasets, reverse=True, key=lambda x: x['path'])

    # select dataset
    print(f'Found {len(datasets)} datasets (newest first, complete only):')
    pad = 3
    filtered = []
    for i, ds in enumerate(datasets):
        if ds['complete'] == 'False':
            continue
        name = ds['path']
        ci = len(filtered)
        print(f'{ci + 1: {pad}}) {name} [{ds["uuid"][:8]}]')
        filtered.append(ds)

    l, h = 1, len(filtered)
    validator = Validator.from_callable(in_range(l, h),
                                        error_message=f'Value not in range.')
    # auto-select if only one dataset
    if h == 1:
        idx = 1
    else:
        idx = int(
            prompt(f'Select dataset [{l}-{h}]: ', validator=validator, default='1'))
    ds = filtered[idx - 1]
    print(f'Selected: {ds["path"]}')
    return ds


def build_pipelines():
    # Select the sample/object
    items = None
    while items is None:
        items = select_samples()
    print()

    pipelines = []
    for idx, item in enumerate(items):
        msg = f'Configuring {idx + 1} of {len(items)} - {record_name(item)}'
        print('-' * len(msg))
        print(msg)
        print('-' * len(msg))
        print()
        pipelines.append(configure_pipeline(item))
    return pipelines


def configure_pipeline(item):
    print('Selecting PGS dataset...')
    pgs = select_dataset(item, hercdb.PGSRawType)

    print()
    print('Selecting Spectral dataset...')
    spec = select_dataset(item, hercdb.SpectralRawType)

    # build default pipeline name
    pherc = item['pherc']['name']
    cr = item['cr']['name']
    crh = item['cr']['human_name']
    cr = cr.replace('Scorza', 'Scorze')
    crh = crh.replace('Scorza', 'Scorze')
    is_scorze = 'Scorze' in cr or 'Scorze' in crh
    pname = f'PHerc{pad_int_str(pherc, 4)}Cr{pad_int_str(cr, 2)}'
    pname = ''.join(x if x.isalnum() else '_' for x in pname)

    # build default group and item titles
    # TODO: Handle pezzi
    group_title = f'P.Herc. {pherc}'
    item_title = f'{"" if is_scorze else "Cr. "}{crh}'

    print()
    pname = prompt(f'Edit pipeline name: ', default=pname)
    group_title = prompt('Edit group title: ', default=group_title)
    item_title = prompt('Edit item title: ', default=item_title)
    print()

    return {'pipeline_name': pname, 'pgs': pgs, 'spec': spec,
            'group_title': group_title, 'item_title': item_title}


def print_pipelines(pipelines):
    print('Pipeline queue')
    print('--------------')
    for i, p in enumerate(pipelines):
        print(f'{i + 1: 3}) {p["group_title"]}, {p["item_title"]}')
    print()


def prompt_add_item():
    c = prompt('Add another item to queue (yN)? ', validator=IsYesNo)
    return str_to_bool(c)


def prompt_save_configs():
    c = prompt('Save configs to file (yN)? ', validator=IsYesNo)
    save_configs = str_to_bool(c)
    cfgs_path = None
    if save_configs:
        cfgs_path = Path(prompt('Enter file name (.json): '))
        if cfgs_path.suffix != '.json':
            cfgs_path = cfgs_path.with_suffix('.json')
        if cfgs_path.exists():
            save_configs = prompt(
                f'File exists: {str(cfgs_path)}. Overwrite? (yN): ',
                validator=IsYesNo)
            save_configs = str_to_bool(save_configs)
    return cfgs_path, save_configs


def queue_pipeline(pipeline_name, pgs, spec, group_title, item_title,
                   use_gpu=True, dry_run=False, cpu_partition=None,
                   gpu_partition=None, **kwargs):
    if cpu_partition is None:
        cpu_partition = CPU_PARTITION
    if gpu_partition is None:
        gpu_partition = GPU_PARTITION

    # allocation args
    gpu_enabled_job_args = [
        f'-A', GPU_ACCOUNT if use_gpu else CPU_ACCOUNT,
        f'-p', gpu_partition if use_gpu else cpu_partition,
    ]
    if use_gpu:
        gpu_enabled_job_args.append('--gres=gpu:1')
    g = ' [G]' if use_gpu else ''

    # create uber job ID
    # TODO: Always create a new one?
    uber_job_id = kwargs.get('uber_job_id', 'uber-' + str(uuid.uuid4())[:8])

    # job id log
    id_log = None
    if not dry_run:
        id_log_path = SHARED_DIR / f'{uber_job_id}.id'
        id_log = id_log_path.open('w')

    # pipeline timestamp
    now = dt.now(tz.utc)
    ts = now.strftime("%Y%m%d_%H%M%S")

    # pipeline metadata
    sample_title = f'{group_title}, {item_title}'
    title_line = f'{sample_title} [{uber_job_id}]'
    print(title_line)
    print('-' * len(title_line))

    # config
    stage_keys = ('staging', 'pgs', 'spec', 'reg', 'prep', 'archive')
    config = {
        'pipeline_name': pipeline_name,
        'pgs': pgs,
        'spec': spec,
        'group_title': group_title,
        'item_title': item_title,
        'use_gpu': use_gpu,
        'dry_run': dry_run,
        'cpu_partition': cpu_partition,
        'gpu_partition': gpu_partition,
        'uber_job_id': uber_job_id
    }
    if 'stages' in kwargs.keys():
        config['stages'] = kwargs['stages']
    else:
        config['stages'] = {k: {'enabled': True, 'flags': []} for k in
                            stage_keys}

    # determine the stages we're going to queue
    run_staging = config['stages']['staging']['enabled']
    run_pgs = config['stages']['pgs']['enabled']
    run_spec = config['stages']['spec']['enabled']
    run_reg = config['stages']['reg']['enabled']
    run_prep = config['stages']['prep']['enabled']
    run_archive = config['stages']['archive']['enabled']

    # generate the output names
    pgs_out_name = f'{pipeline_name}_recon_{ts}'
    if not run_pgs:
        if 'pgs_out_name' in kwargs.keys():
            pgs_out_name = Path(kwargs['pgs_out_name'])
        else:
            print_fmt(HTML('<ansired>ERROR: PGS stage disabled but did not '
                           'provide an existing processed dataset</ansired>'))
            if not dry_run:
                sys.exit(1)
    pgs_out_path = PROCESSED_DIR_PGS / pgs_out_name

    spec_out_name = f'{pipeline_name}_spec_{ts}'
    if not run_spec:
        if 'spec_out_name' in kwargs.keys():
            spec_out_name = Path(kwargs['spec_out_name'])
        else:
            print_fmt(HTML('<ansired>ERROR: Spectral stage disabled but did not '
                           'provide an existing processed dataset</ansired>'))
            if not dry_run:
                sys.exit(1)
    spec_out_path = PROCESSED_DIR_SPEC / spec_out_name

    reg_out_name = f'{pipeline_name}_reg_{ts}'
    if not run_reg:
        if 'reg_out_name' in kwargs.keys():
            reg_out_name = Path(kwargs['reg_out_name'])
        else:
            print_fmt(HTML('<ansired>ERROR: Registration stage disabled but '
                           'did not provide an existing processed '
                           'dataset</ansired>'))
            if not dry_run:
                sys.exit(1)
    reg_out_path = PROCESSED_DIR_REG / reg_out_name

    prep_out_name = f'{pipeline_name}_webify_{ts}'
    if not run_prep:
        if 'prep_out_name' in kwargs.keys():
            prep_out_name = Path(kwargs['prep_out_name'])
        else:
            print_fmt(HTML('<ansired>ERROR: Web prep stage disabled but '
                           'did not provide an existing processed '
                           'dataset</ansired>'))
            if not dry_run:
                sys.exit(1)
    prep_out_path = PROCESSED_DIR_WEB / prep_out_name

    # Stage data
    tx_id = None
    if run_staging:
        if not dry_run:
            # Construct list of data to transfer
            # always transfer raw data
            data_paths = [pgs['path'], spec['path']]
            # Transfer pre-processed data to cluster if we're not generating it
            # Note: We ignore webify data as nothing depends on the last stage
            for is_enabled, path in ((run_pgs, pgs_out_path),
                                     (run_spec, spec_out_path),
                                     (run_reg, reg_out_path)):
                # add path relative to local data directory
                if not is_enabled:
                    data_paths.append(str(path.relative_to(DATA_DIR)))

            tx_id, _ = sbatch([
                f'-p', cpu_partition,
                f'--mail-type=FAIL,REQUEUE',
                f'--export=ALL,UBER_JOB_ID={uber_job_id}',
                f'--job-name={uber_job_id}-stage',
                f'--output={str(LOG_DIR)}/%x.%j.out.txt',
                '--time=00:20:00',
                'pipeline_transfer.py',
                '-s', 'seagate03',
                '-d', 'lcc',
                '--label', f'Data staging ({uber_job_id})',
                '--log-level', 'debug',
                *data_paths
            ])
            id_log.write(f'{tx_id}\n')
        else:
            tx_id = '######'
    print(f'{"" if tx_id is None else tx_id: <10}{"Staging transfer": <32}')

    # Queue 3D recon job
    pgs_raw_path = DATA_DIR / pgs['path']
    pgs_id = None
    config['pgs_out_name'] = str(pgs_out_name)
    if run_pgs:
        if not dry_run:
            deps = []
            if run_staging:
                deps.append(tx_id)
            deps = [f'--dependency=afterok:{":".join(deps)}'] if len(deps) else []
            pgs_id, _ = sbatch([
                *gpu_enabled_job_args,
                f'--mail-type=FAIL,REQUEUE',
                f'--export=ALL,UBER_JOB_ID={uber_job_id}',
                f'--job-name={uber_job_id}-recon',
                f'--output={str(LOG_DIR)}/%x.%j.out.txt',
                *deps,
                '--cpus-per-task=32',
                '--mem=148G',
                '--time=12:00:00',
                'pipeline_recon.py',
                '-i', str(pgs_raw_path),
                '-n', pgs_out_name,
                *config['stages']['pgs']['flags']
            ])
            id_log.write(f'{pgs_id}\n')
        else:
            pgs_id = '######'
    print(
        f'{"" if pgs_id is None else pgs_id: <10}{f"3D reconstruction{g}": <32}{pgs_out_path.name}')

    # Queue spectral enhancement job
    spec_raw_path = DATA_DIR / spec['path']
    spec_id = None
    config['spec_out_name'] = str(spec_out_name)
    if run_spec:
        if not dry_run:
            deps = []
            if run_staging:
                deps.append(tx_id)
            deps = [f'--dependency=afterok:{":".join(deps)}'] if len(deps) else []
            spec_id, _ = sbatch([
                f'-p', cpu_partition,
                f'--mail-type=FAIL,REQUEUE',
                f'--export=ALL,UBER_JOB_ID={uber_job_id}',
                f'--job-name={uber_job_id}-spec',
                f'--output={str(LOG_DIR)}/%x.%j.out.txt',
                *deps,
                '--cpus-per-task=16',
                '--time=00:10:00',
                'pipeline_spectral.py',
                '-i', str(spec_raw_path),
                '-n', spec_out_name,
                *config['stages']['spec']['flags']
            ])
            id_log.write(f'{spec_id}\n')
        else:
            spec_id = '######'
    print(
        f'{"" if spec_id is None else spec_id: <10}{"Spectral enhancement": <32}{spec_out_path.name}')

    # Queue registration job
    reg_id = None
    config['reg_out_name'] = str(reg_out_name)
    if run_reg:
        if not dry_run:
            deps = []
            if run_staging:
                deps.append(tx_id)
            if run_pgs:
                deps.append(pgs_id)
            if run_spec:
                deps.append(spec_id)
            deps = [f'--dependency=afterok:{":".join(deps)}'] if len(deps) else []
            reg_id, _ = sbatch([
                f'-p', cpu_partition,
                f'--mail-type=FAIL,REQUEUE',
                f'--export=ALL,UBER_JOB_ID={uber_job_id}',
                f'--job-name={uber_job_id}-reg',
                f'--output={str(LOG_DIR)}/%x.%j.out.txt',
                *deps,
                '--cpus-per-task=16',
                '--time=00:20:00',
                'pipeline_registration.py',
                '--pgs-dir', str(pgs_out_path),
                '--spec-dir', str(spec_out_path),
                '--name', reg_out_name,
                '--output-stem', pipeline_name,
                *config['stages']['reg']['flags']
            ])
            id_log.write(f'{reg_id}\n')
        else:
            reg_id = '######'
    print(
        f'{"" if reg_id is None else reg_id: <10}{"2D->3D registration": <32}{reg_out_path.name}')

    # Queue webify prep job
    prep_id = None
    config['prep_out_name'] = str(prep_out_name)
    if run_prep:
        if not dry_run:
            deps = []
            if run_staging:
                deps.append(tx_id)
            if run_spec:
                deps.append(spec_id)
            if run_reg:
                deps.append(reg_id)
            deps = [f'--dependency=afterok:{":".join(deps)}'] if len(deps) else []
            prep_id, _ = sbatch([
                f'-p', cpu_partition,
                f'--mail-type=FAIL,REQUEUE',
                f'--export=ALL,UBER_JOB_ID={uber_job_id}',
                f'--job-name={uber_job_id}-webify',
                f'--output={str(LOG_DIR)}/%x.%j.out.txt',
                *deps,
                '--cpus-per-task=16',
                '--time=00:30:00',
                'pipeline_webify.py',
                '--spec-dir', str(spec_out_path),
                '--reg-dir', str(reg_out_path),
                '--name', prep_out_name,
                '--group-title', group_title,
                '--item-title', item_title,
                *config['stages']['prep']['flags']
            ])
            id_log.write(f'{prep_id}\n')
        else:
            prep_id = '######'
    print(
        f'{"" if prep_id is None else prep_id: <10}{"Web prep": <32}{prep_out_path.name}')

    # Data archive jobs
    for job_id, out_path, msg in (
            (pgs_id, pgs_out_path, 'Archive 3D reconstruction'),
            (spec_id, spec_out_path, 'Archive spectral enhancements'),
            (reg_id, reg_out_path, 'Archive registration results'),
            (prep_id, prep_out_path, 'Archive web-friendly versions')):
        if run_archive:
            if job_id is None:
                continue
            elif not dry_run:
                tx_id, _ = sbatch([
                    f'-p', cpu_partition,
                    f'--mail-type=FAIL,REQUEUE',
                    f'--export=ALL,UBER_JOB_ID={uber_job_id}',
                    f'--job-name={uber_job_id}-archive',
                    f'--output={str(LOG_DIR)}/%x.%j.out.txt',
                    f'--dependency=afterok:{job_id}',
                    '--time=00:20:00',
                    'pipeline_transfer.py',
                    '-s', 'lcc',
                    '-d', 'seagate03',
                    '--label', f'{msg} ({uber_job_id})',
                    '--log-level', 'debug',
                    str(out_path.relative_to(DATA_DIR))
                ])
                id_log.write(f'{tx_id}\n')
            else:
                tx_id = '######'
        print(f'{"" if tx_id is None else tx_id: <10}{msg}')

    if not dry_run:
        id_log.close()

    return uber_job_id, config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--list-pipeline-ids',
                        action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--load-config', type=str)
    parser.add_argument('--dry-run', '-n', action='store_true',
                        help='Report job information but don\'t queue jobs.')
    parser.add_argument('--gpu', action=argparse.BooleanOptionalAction,
                        default=True, help='Enable GPU reconstruction.')
    parser.add_argument('--cpu-partition', default=CPU_PARTITION,
                        help='Queue CPU jobs on provided partition')
    parser.add_argument('--gpu-partition', default=GPU_PARTITION,
                        help='Queue GPU jobs on provided partition')
    parser.add_argument('--log-level',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR',
                                 'CRITICAL'], type=str.upper, default='INFO')
    args = parser.parse_args()
    setup_logging(args.log_level, exclude=['neo4j', 'asyncio', 'globus_sdk'])

    print(f'Connecting to database...')
    hercdb.config.request_required()
    global db
    db = hercdb.connect()
    status = db.verify_connection()
    color = 'ansigreen' if status else 'ansired'
    print_fmt(HTML(f'Connected: <{color}>{str(status).lower()}</{color}>'))
    if not status:
        print('Connection failed.')
        sys.exit(1)
    print()

    pipelines = []
    get_pipeline = True

    # load batch file (if requested)
    if args.load_config is not None:
        path = Path(args.load_config)
        if path.exists():
            print(f'Loading batch file: {str(path)}...')
            cfgs = load_config_file(args.load_config)
            pipelines = [{k: cfg[k] for cfg in cfgs for k in ('pipeline_name', 'pgs', 'spec', 'group_title', 'item_title')}]
            print_pipelines(pipelines)
            get_pipeline = prompt_add_item()
        else:
            print_fmt(HTML(
                f'<ansiyellow>Batch file does not exist: {str(path)}. Ignoring.</ansiyellow>'))
            print()

    # start prompt loop
    while get_pipeline:
        p = build_pipelines()
        pipelines.extend(p)

        # print and prompt
        print_pipelines(pipelines)
        get_pipeline = prompt_add_item()

    # request whether to save configurations after submission
    print()
    cfgs_path, save_configs = prompt_save_configs()

    # make sure globus has a token
    if not args.dry_run:
        tx.login([v['uuid'] for v in tx.ENDPOINTS.values()])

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
        pid, cfg = queue_pipeline(**p,
                                  use_gpu=args.gpu,
                                  dry_run=args.dry_run,
                                  cpu_partition=args.cpu_partition,
                                  gpu_partition=args.gpu_partition)
        pipeline_ids.append(pid)
        cfgs.append(cfg)
        sleep(1)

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
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
