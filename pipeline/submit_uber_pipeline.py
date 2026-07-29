import argparse
import os
import re
import sys
import uuid
from datetime import datetime as dt, timezone as tz
from html import escape
from pathlib import Path
from time import sleep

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

from educelab.hpc.slurm import sbatch, add_cwd_to_path

# add cwd to path so the local cluster/common modules import under slurm
add_cwd_to_path()
import cluster
from common import (DATA_DIR, LOG_DIR, PROCESSED_DIR_PGS, PROCESSED_DIR_SPEC,
                    PROCESSED_DIR_REG, PROCESSED_DIR_WEB, SHARED_DIR,
                    CONTAINERS_DIR, setup_logging, save_config_file,
                    load_config_file, resolve_container)
from educelab.globus import config as globus_config, login as globus_login
from hercdb_backend import make_backend, add_backend_args
from _hercdb_compat import check_hercdb_version

# Dataset-type identifiers understood by both hercdb backends.
PGS_RAW = 'PGSRaw'
SPECTRAL_RAW = 'SpectralRaw'

# TEMPORARY: Raw datasets live under Dailies/ on both the archive and the
# cluster, but hercdb records their paths relative to that root rather than to
# the data root, so the staging transfer asked Globus for a path that exists on
# neither endpoint. The two raw types have different roots: PGS dailies sit
# directly in Dailies/, spectral ones a level down in Dailies/Spectral/. Put the
# missing root back on when building filesystem/transfer paths. Remove these
# (and the _raw_dataset_path() calls) once hercdb returns paths relative to the
# data root -- the shim is idempotent, so a fixed database keeps working in the
# meantime.
REL_RAW_DIR_PGS = Path('Dailies')
REL_RAW_DIR_SPEC = Path('Dailies/Spectral')

# Data-access backend (direct Neo4j or REST client); set in main().
backend = None


def _require_backend():
    if backend is None:
        raise RuntimeError(
            'hercdb backend is not configured; main() must run (and set '
            'the backend) before this function is called.')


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


def sanitize_name(s):
    """Reduce `s` to alphanumerics plus single underscores.

    Every non-alphanumeric character still becomes an underscore, but a run of
    them collapses to one and leading/trailing runs are dropped. Subdivision
    displayNames carry punctuation and spaces (a Cornice named
    ``1, Fackelmann.``), which one-underscore-per-character turned into
    ``PHerc0021Cr1__Fackelmann_``. `isalnum` (rather than an ASCII character
    class) keeps accented letters in Italian names intact.
    """
    out = ''.join(x if x.isalnum() else '_' for x in s)
    return re.sub(r'_+', '_', out).strip('_')


def record_sort(tray):
    return (tray['cornice'] or '') + ', ' + (tray['pezzo'] or '')


def record_name(tray):
    pherc = tray['pherc']
    cr = tray['cornice']
    pz = tray['pezzo']
    is_scorze = bool(cr) and ('Scorze' in cr or 'Scorza' in cr)
    cr_part = f', {"" if is_scorze else "Cr. "}{cr}' if cr else ''
    pz_part = f', Pz. {pz}' if pz else ''
    return f'P.Herc. {pherc}{cr_part}{pz_part}'


def _add_trays(trays, skipped, base, educelabids):
    """Expand a subdivision node into one tray per assigned UUID.

    Each tray needs an EduceLabID UUID to look up datasets. Nodes with no
    UUID can't be scanned through this tool, so they go into ``skipped``
    (logged, not selectable). In current data every UUID-bearing
    Cornice/Pezzo has exactly one UUID; the loop just makes >1 safe too.
    """
    uuids = [u for u in (educelabids or []) if u]
    if not uuids:
        skipped.append(base)
        return
    for u in uuids:
        tray = dict(base)
        tray['uuid'] = u
        trays.append(tray)


def resolve_pherc(name):
    """Fuzzy-resolve a name that didn't match a PHerc exactly.

    Shows ranked candidates and lets the user pick one; returns the chosen
    PHerc displayName, or None if there's no match or the user declines.
    """
    _require_backend()
    candidates = backend.resolve(name)
    if not candidates:
        print(f'No P.Herc. matching {name!r}.')
        return None
    print(f'No exact match for {name!r}. Closest matches:')
    pad = 3
    for i, c in enumerate(candidates):
        print(f'{i + 1: {pad}}) {c["displayName"]} (score {c["score"]})')
    print(f'{0: {pad}}) None of these')
    validator = Validator.from_callable(in_range(0, len(candidates)),
                                        error_message='Value not in range.')
    idx = int(prompt(f'Select P.Herc. [0-{len(candidates)}]: ',
                     validator=validator, default='1'))
    if idx == 0:
        return None
    return candidates[idx - 1]['displayName']


def select_samples():
    _require_backend()
    pherc = prompt('Enter P.Herc. number: ', validator=NotEmpty)

    subs = backend.get_subdivisions(pherc)
    if subs is None:
        pherc = resolve_pherc(pherc)
        if pherc is None:
            print('No trays found.')
            return None
        subs = backend.get_subdivisions(pherc)
        if subs is None:
            print('No trays found.')
            return None

    pherc_name = subs['pherc']['displayName']
    trays = []
    skipped = []
    for cr in subs['cornici']:
        base = {'pherc': pherc_name, 'type': 'Cornice',
                'cornice': cr['displayName'], 'pezzo': None}
        _add_trays(trays, skipped, base, cr['educelabids'])
    for pz in subs['pezzi']:
        parent = pz.get('parent') or {}
        cr_name = parent.get('displayName') if parent.get('type') == 'Cornice' else None
        base = {'pherc': pherc_name, 'type': 'Pezzo',
                'cornice': cr_name, 'pezzo': pz['displayName']}
        _add_trays(trays, skipped, base, pz['educelabids'])

    if skipped:
        print(f'Skipping {len(skipped)} tray(s) with no UUID assigned:')
        for s in skipped:
            print(f'  - {record_name(s)}')

    if len(trays) == 0:
        print('No trays found.')
        return None

    print(f'Found {len(trays)} tray(s).')
    print()
    trays = natsorted(trays, key=record_sort)
    record_ids = checkboxlist_prompt(
        'Select one or more trays [SPACE to select, ENTER to accept]:',
        [(i, record_name(e)) for i, e in enumerate(trays)])

    if record_ids is None or len(record_ids) == 0:
        return None

    print()
    print(f'Selected {len(record_ids)} items:')
    pad = 3
    results = []
    for idx in record_ids:
        item = trays[idx]
        print(f'{len(results) + 1: {pad}}) {record_name(item)}')
        results.append(item)

    return results


def _is_usable(ds):
    """Whether a dataset record can actually drive a pipeline stage.

    ``complete`` is stored as the string "True"/"False"/"unknown", but hercdb
    only writes the property when it's truthy (see
    ``graph_loader.add_pgs_raw_node``), so a record may carry no ``complete``
    key at all. Whitelisting "True" covers all three cases: explicitly
    incomplete, "unknown" (what the scan loader records for a blank or
    unparseable value), and never set. A record with no ``path`` is unusable
    regardless -- that path is what the stage jobs are pointed at.
    """
    return str(ds.get('complete')) == 'True' and bool(ds.get('path'))


def _raw_dataset_path(path, rel_raw_dir):
    """Re-root a raw dataset's hercdb path under `rel_raw_dir` (see its comment).

    Returns a path relative to the data root, suitable for a transfer item or
    for joining onto DATA_DIR. Pass REL_RAW_DIR_PGS or REL_RAW_DIR_SPEC -- the
    two raw types are recorded relative to different roots. A path that already
    starts with the root passes through unchanged, so this stays correct once
    hercdb starts returning data-root-relative paths.

    Only for paths handed to Globus or a stage job -- paths sent *back* to
    hercdb (``_record_pipeline``'s input datasets) must stay exactly as the
    database recorded them or the lookup misses.
    """
    p = Path(path)
    if p.parts[:len(rel_raw_dir.parts)] == rel_raw_dir.parts:
        return p
    return rel_raw_dir / p


def select_dataset(tray, ds_type):
    _require_backend()
    datasets = backend.get_datasets_for_educelabid(tray['uuid'], ds_type) or []

    # sort by path, newest first
    datasets = natsorted(datasets, reverse=True, key=lambda x: x.get('path') or '')

    # select dataset
    filtered = [ds for ds in datasets if _is_usable(ds)]
    hidden = len(datasets) - len(filtered)
    note = f', {hidden} incomplete/unusable hidden' if hidden else ''
    print(f'Found {len(filtered)} dataset(s) (newest first, complete only'
          f'{note}):')
    pad = 3
    for ci, ds in enumerate(filtered):
        print(f'{ci + 1: {pad}}) {ds["path"]} [{str(ds.get("uuid", ""))[:8]}]')

    if len(filtered) == 0:
        print('  (no complete datasets)')
        return None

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
        cfg = configure_pipeline(item)
        if cfg is not None:
            pipelines.append(cfg)
    return pipelines


def configure_pipeline(tray):
    print('Selecting PGS dataset...')
    pgs = select_dataset(tray, PGS_RAW)

    print()
    print('Selecting Spectral dataset...')
    spec = select_dataset(tray, SPECTRAL_RAW)

    if pgs is None or spec is None:
        missing = ', '.join(m for m, v in (('PGS', pgs), ('Spectral', spec))
                            if v is None)
        print_fmt(HTML(f'<ansiyellow>No complete {missing} dataset for '
                       f'{record_name(tray)}; skipping.</ansiyellow>'))
        print()
        return None

    # build default pipeline name
    pherc = tray['pherc']
    cr = (tray['cornice'] or '').replace('Scorza', 'Scorze')
    pz = tray['pezzo'] or ''
    is_scorze = 'Scorze' in cr
    pname = f'PHerc{pad_int_str(pherc, 4)}'
    if cr:
        pname += f'Cr{pad_int_str(cr, 2)}'
    if pz:
        pname += f'Pz{pad_int_str(pz, 2)}'
    pname = sanitize_name(pname)

    # build default group and item titles
    group_title = f'P.Herc. {pherc}'
    item_bits = []
    if cr:
        item_bits.append(f'{"" if is_scorze else "Cr. "}{cr}')
    if pz:
        item_bits.append(f'Pz. {pz}')
    item_title = ', '.join(item_bits) if item_bits else group_title

    print()
    pname = prompt(f'Edit pipeline name: ', default=pname)
    group_title = prompt('Edit group title: ', default=group_title)
    item_title = prompt('Edit item title: ', default=item_title)
    print()

    return {'pipeline_name': pname, 'pgs': pgs, 'spec': spec,
            'group_title': group_title, 'item_title': item_title,
            'artifact_uuid': tray['uuid']}


# Keys carried over from a saved batch file into a new submission. REQUIRED is
# what queue_pipeline() needs to run at all; OPTIONAL is kept when present so a
# reloaded batch behaves like the run that produced it -- artifact_uuid keeps
# hercdb recording working, and stages (with the matching *_out_name) preserves
# any stage the saved run had disabled. Everything else in a saved config is
# dropped deliberately: uber_job_id must be new for each submission, and
# use_gpu/dry_run/partitions come from the current command line.
_CFG_REQUIRED_KEYS = ('pipeline_name', 'pgs', 'spec', 'group_title',
                      'item_title')
_CFG_OPTIONAL_KEYS = ('artifact_uuid', 'stages', 'pgs_out_name',
                      'spec_out_name', 'reg_out_name', 'prep_out_name')


def pipeline_from_config(cfg):
    """Project a saved config down to the arguments for a fresh submission.

    Raises ValueError if the entry isn't a config object or is missing a
    required key, so a stale or hand-edited batch file says what's wrong
    instead of raising KeyError/TypeError somewhere further down.
    """
    if not isinstance(cfg, dict):
        raise ValueError(f'expected a config object, got {type(cfg).__name__}')
    missing = [k for k in _CFG_REQUIRED_KEYS if k not in cfg]
    if missing:
        raise ValueError(
            f'config is missing required key(s): {", ".join(missing)}')
    pipeline = {k: cfg[k] for k in _CFG_REQUIRED_KEYS}
    pipeline.update({k: cfg[k] for k in _CFG_OPTIONAL_KEYS if k in cfg})
    return pipeline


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


def _record_pipeline(uber_job_id, artifact_uuid, start_iso, stages):
    """Write the submitted pipeline + its processes to hercdb (best-effort).

    ``stages`` is an ordered list of
    ``(proc_type, input_paths, output_path, slurm_id)`` for the stages that were
    queued, in dependency order. Warns and continues on any individual failure
    so a recording problem never blocks submission. No-op when no backend is
    configured (e.g. resubmit_uber_pipeline.py) or no artifact UUID is known.
    """
    if backend is None:
        return
    if not artifact_uuid:
        print_fmt(HTML('<ansiyellow>No artifact UUID; skipping pipeline '
                       'recording.</ansiyellow>'))
        return

    # The backends map "not found" to None, but anything else -- a 5xx, an
    # expired token, a dropped connection -- arrives as an exception. The jobs
    # are already in the scheduler by the time we get here, so catch it: a
    # recording problem must never abort the rest of the batch.
    try:
        pl = backend.initialize_pipeline(uber_job_id, artifact_uuid, start_iso)
    except Exception as e:
        print_fmt(HTML(f'<ansiyellow>Could not record pipeline {uber_job_id}: '
                       f'{escape(str(e))}</ansiyellow>'))
        return
    if pl is None:
        print_fmt(HTML(
            f'<ansiyellow>Could not record pipeline {uber_job_id} (artifact '
            f'UUID {artifact_uuid} not found?); skipping processes.'
            f'</ansiyellow>'))
        return

    n = 0
    for proc_type, input_paths, output_path, slurm_id in stages:
        try:
            res = backend.initialize_process(
                uber_job_id, proc_type, input_paths, output_path,
                str(slurm_id), start_iso)
        except Exception as e:
            print_fmt(HTML(f'<ansiyellow>Could not record {proc_type} process '
                           f'for {uber_job_id}: {escape(str(e))}</ansiyellow>'))
            continue
        if res is None:
            print_fmt(HTML(
                f'<ansiyellow>Could not record {proc_type} process for '
                f'{uber_job_id} (missing input dataset or upstream output?).'
                f'</ansiyellow>'))
        else:
            n += 1
    print(f'Recorded pipeline {uber_job_id} ({n} process(es)).')


def _resolve_stage_container(name, dry_run):
    """Resolve a stage container, tolerating a missing one on a dry run.

    A real submission has to stop here (``resolve_container`` exits), so a
    missing or misnamed .sif surfaces on the login node rather than hours into
    the queued pipeline. A dry run queues nothing, so it reports the miss and
    keeps going instead -- one absent container shouldn't hide the rest of the
    plan, and seeing every missing container in one pass is the point of the
    preflight. Returns None when the container couldn't be resolved.
    """
    try:
        return resolve_container(name, CONTAINERS_DIR)
    except SystemExit as e:
        if not dry_run:
            raise
        # Reuse resolve_container's message (it names the glob and the dir),
        # minus its ERROR: prefix -- on a dry run this is a warning.
        print_fmt(HTML(f'<ansiyellow>WARNING: '
                       f'{escape(str(e).removeprefix("ERROR: "))} '
                       f'(dry run: continuing)</ansiyellow>'))
        return None


def queue_pipeline(pipeline_name, pgs, spec, group_title, item_title,
                   use_gpu=True, dry_run=False, cpu_partition=None,
                   gpu_partition=None, artifact_uuid=None, record=True,
                   **kwargs):
    if cpu_partition is None:
        cpu_partition = cluster.CPU_PARTITION
    if gpu_partition is None:
        gpu_partition = cluster.GPU_PARTITION

    # allocation args
    gpu_enabled_job_args = [
        f'-A', cluster.GPU_ACCOUNT if use_gpu else cluster.CPU_ACCOUNT,
        f'-p', gpu_partition if use_gpu else cpu_partition,
    ]
    if use_gpu:
        gpu_enabled_job_args.append(f'--gres={cluster.GPU_GRES}')

    # CPU-only jobs (transfer/spectral/registration/webify/archive) run on the
    # CPU account and partition. The account was previously fixed by the
    # #SBATCH -A header in each script; it's now passed explicitly so it tracks
    # the active cluster profile.
    cpu_job_args = ['-A', cluster.CPU_ACCOUNT, '-p', cpu_partition]
    g = ' [G]' if use_gpu else ''

    # create uber job ID
    # TODO: Always create a new one?
    uber_job_id = kwargs.get('uber_job_id', 'uber-' + str(uuid.uuid4())[:8])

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
        'uber_job_id': uber_job_id,
        'artifact_uuid': artifact_uuid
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

    # Resolve stage containers up front (newest version-sorted match per name)
    # so a missing or misnamed .sif fails here, interactively on the login node,
    # instead of hours into the queued pipeline. Each is passed explicitly to
    # the stage job so the whole run pins one consistent set even if a newer
    # container lands mid-run. Only the containers the submitted stages need are
    # resolved. A dry run resolves them too -- that's the preflight check worth
    # having -- but reports a miss instead of exiting (see
    # _resolve_stage_container); the resolved paths go unused there, since no
    # job is queued.
    pgs_recon_c = rt_c = spec_an_c = prep_c = None
    if run_pgs or run_reg:
        pgs_recon_c = _resolve_stage_container('pgs-recon', dry_run)
        rt_c = _resolve_stage_container('registration-toolkit', dry_run)
    if run_spec:
        spec_an_c = _resolve_stage_container('spectral-analysis', dry_run)
    if run_prep:
        prep_c = _resolve_stage_container('preppy', dry_run)

    # Job id log. Opened only once the checks above (stage output names,
    # container resolution) can no longer bail out, so a run that stops before
    # queueing anything doesn't leave an empty <uber-job-id>.id in SHARED_DIR.
    id_log = None
    if not dry_run:
        id_log = (SHARED_DIR / f'{uber_job_id}.id').open('w')

    # Stage data
    tx_id = None
    if run_staging:
        if not dry_run:
            # Construct list of data to transfer
            # always transfer raw data
            data_paths = [str(_raw_dataset_path(pgs['path'],
                                                REL_RAW_DIR_PGS)),
                          str(_raw_dataset_path(spec['path'],
                                                REL_RAW_DIR_SPEC))]
            # Transfer pre-processed data to cluster if we're not generating it
            # Note: We ignore webify data as nothing depends on the last stage
            for is_enabled, path in ((run_pgs, pgs_out_path),
                                     (run_spec, spec_out_path),
                                     (run_reg, reg_out_path)):
                # add path relative to local data directory
                if not is_enabled:
                    data_paths.append(str(path.relative_to(DATA_DIR)))

            tx_id, _ = sbatch([
                *cpu_job_args,
                f'--mail-type=FAIL,REQUEUE',
                f'--export=ALL,UBER_JOB_ID={uber_job_id}',
                f'--job-name={uber_job_id}-stage',
                f'--output={str(LOG_DIR)}/%x.%j.out.txt',
                '--time=00:20:00',
                'pipeline_transfer.py',
                '-s', 'herc-archive',
                '-d', 'herc-cluster',
                '--label', f'Data staging ({uber_job_id})',
                '--log-level', 'debug',
                *data_paths
            ])
            id_log.write(f'{tx_id}\n')
        else:
            tx_id = '######'
    print(f'{"" if tx_id is None else tx_id: <10}{"Staging transfer": <32}')

    # Queue 3D recon job
    pgs_raw_path = DATA_DIR / _raw_dataset_path(pgs['path'], REL_RAW_DIR_PGS)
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
                '--mem=168G',
                '--time=12:00:00',
                'pipeline_recon.py',
                '-i', str(pgs_raw_path),
                '-n', pgs_out_name,
                '--pgs-container', str(pgs_recon_c),
                '--rt-container', str(rt_c),
                *config['stages']['pgs']['flags']
            ])
            id_log.write(f'{pgs_id}\n')
        else:
            pgs_id = '######'
    print(
        f'{"" if pgs_id is None else pgs_id: <10}{f"3D reconstruction{g}": <32}{pgs_out_path.name}')

    # Queue spectral enhancement job
    spec_raw_path = DATA_DIR / _raw_dataset_path(spec['path'], REL_RAW_DIR_SPEC)
    spec_id = None
    config['spec_out_name'] = str(spec_out_name)
    if run_spec:
        if not dry_run:
            deps = []
            if run_staging:
                deps.append(tx_id)
            deps = [f'--dependency=afterok:{":".join(deps)}'] if len(deps) else []
            spec_id, _ = sbatch([
                *cpu_job_args,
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
                '--spec-an-container', str(spec_an_c),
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
                *cpu_job_args,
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
                '--pgs-container', str(pgs_recon_c),
                '--rt-container', str(rt_c),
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
            if run_pgs:
                deps.append(pgs_id)
            if run_spec:
                deps.append(spec_id)
            if run_reg:
                deps.append(reg_id)
            deps = [f'--dependency=afterok:{":".join(deps)}'] if len(deps) else []
            prep_id, _ = sbatch([
                *cpu_job_args,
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
                '--pgs-dir', str(pgs_out_path),
                '--name', prep_out_name,
                '--group-title', group_title,
                '--item-title', item_title,
                '--prep-container', str(prep_c),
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
        # Job id of this archive transfer only. Kept out of tx_id, which holds
        # the staging transfer's id -- reusing it printed the staging id beside
        # every archive line when the archive stage was disabled.
        archive_id = None
        if run_archive:
            if job_id is None:
                continue
            elif not dry_run:
                archive_id, _ = sbatch([
                    *cpu_job_args,
                    f'--mail-type=FAIL,REQUEUE',
                    f'--export=ALL,UBER_JOB_ID={uber_job_id}',
                    f'--job-name={uber_job_id}-archive',
                    f'--output={str(LOG_DIR)}/%x.%j.out.txt',
                    f'--dependency=afterok:{job_id}',
                    '--time=00:20:00',
                    'pipeline_transfer.py',
                    '-s', 'herc-cluster',
                    '-d', 'herc-archive',
                    '--label', f'{msg} ({uber_job_id})',
                    '--log-level', 'debug',
                    str(out_path.relative_to(DATA_DIR))
                ])
                id_log.write(f'{archive_id}\n')
            else:
                archive_id = '######'
        print(f'{"" if archive_id is None else archive_id: <10}{msg}')

    if not dry_run:
        id_log.close()

    # Record the submitted pipeline + processes in hercdb. Off by default under
    # --dry-run (see main()), but callers can still opt in to verify the write
    # path before a real submission, in which case the placeholder slurm ids
    # printed above are what gets recorded. Stages are recorded in dependency
    # order: REG/WEB match the upstream output nodes that PGS/SPEC/REG create.
    if record:
        stages_to_record = []
        if run_pgs:
            stages_to_record.append(
                ('PGS', [pgs['path']], str(pgs_out_path), pgs_id))
        if run_spec:
            stages_to_record.append(
                ('SPEC', [spec['path']], str(spec_out_path), spec_id))
        if run_reg:
            stages_to_record.append(
                ('REG', [str(pgs_out_path), str(spec_out_path)],
                 str(reg_out_path), reg_id))
        if run_prep:
            stages_to_record.append(
                ('WEB', [str(reg_out_path)], str(prep_out_path), prep_id))
        _record_pipeline(uber_job_id, artifact_uuid, now.isoformat(),
                         stages_to_record)

    return uber_job_id, config


def main():
    # Line-buffer stdout. prompt_toolkit's print_fmt flushes on every call
    # while plain print() block-buffers whenever stdout isn't a TTY, so piping
    # or redirecting a run (`| tee submit.log`) otherwise reorders the warnings
    # relative to the surrounding output.
    sys.stdout.reconfigure(line_buffering=True)

    parser = argparse.ArgumentParser()
    parser.add_argument('--list-pipeline-ids',
                        action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--load-config', type=str)
    parser.add_argument('--dry-run', '-n', action='store_true',
                        help='Report job information but don\'t queue jobs. '
                             'Implies --no-record-pipeline, so nothing is '
                             'written to hercdb; pass --record-pipeline to '
                             'exercise the write path anyway (records get '
                             'placeholder slurm ids).')
    parser.add_argument('--record-pipeline',
                        action=argparse.BooleanOptionalAction, default=None,
                        help='Record submitted pipelines/processes in hercdb '
                             '(default: on for a real submission, off under '
                             '--dry-run).')
    parser.add_argument('--gpu', action=argparse.BooleanOptionalAction,
                        default=True, help='Enable GPU reconstruction.')
    parser.add_argument('--cluster', default=None,
                        help='Cluster profile to submit against (overrides '
                             '$EL_CLUSTER and the config\'s active key).')
    parser.add_argument('--cpu-partition', default=None,
                        help='Queue CPU jobs on provided partition '
                             '(default: active cluster\'s CPU partition)')
    parser.add_argument('--gpu-partition', default=None,
                        help='Queue GPU jobs on provided partition '
                             '(default: active cluster\'s GPU partition)')
    parser.add_argument('--log-level',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR',
                                 'CRITICAL'], type=str.upper, default='INFO')
    add_backend_args(parser)
    args = parser.parse_args()
    setup_logging(args.log_level, exclude=['neo4j', 'asyncio', 'globus_sdk'])

    # Honor --cluster (falls back to $EL_CLUSTER / active key) and pin it so the
    # queued worker jobs inherit the same cluster via --export=ALL.
    cluster.set_active(args.cluster)
    print(f'Cluster: {cluster.CLUSTER}')

    hercdb_version = check_hercdb_version()
    print(f'Using educelab-hercdb {hercdb_version}.')

    print(f'Connecting to database ({args.backend} backend)...')
    global backend
    backend = make_backend(args)

    # Mirror the resolved (non-secret) client config into the environment so
    # the per-stage SLURM jobs inherit it via `sbatch --export=ALL` and know
    # which host to report status to. This makes it work whether the config
    # came from ~/.hercdb_client.env or from --host/--port/--scheme flags.
    # HERCDB_TOKEN is deliberately NOT mirrored here: --export=ALL forwards
    # the *entire* environment to every stage job, so putting the bearer
    # token in it would expose it via `scontrol show job`, core dumps, etc.
    # Compute-node jobs instead read the token directly from
    # ~/.hercdb_client.env (see hercdb_backend._cfg_val and
    # pipeline/README.md's hercdb section).
    if args.backend == 'client':
        os.environ['HERCDB_HOST'] = args.host
        os.environ['HERCDB_PORT'] = str(args.port)
        os.environ['HERCDB_SCHEME'] = args.scheme

    status = backend.check()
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
            # ValueError covers both a malformed file (json.JSONDecodeError)
            # and a well-formed one holding something other than a list of
            # configs; either way, report it instead of dumping a traceback.
            try:
                cfgs = load_config_file(args.load_config)
                if not isinstance(cfgs, list):
                    raise ValueError(
                        f'expected a list of configs, got '
                        f'{type(cfgs).__name__}')
                pipelines = [pipeline_from_config(cfg) for cfg in cfgs]
            except (OSError, ValueError) as e:
                sys.exit(f'ERROR: could not load batch file {path}: {e}')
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
        globus_login(globus_config.endpoint_uuids())

    # set up common dirs
    if not args.dry_run:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        SHARED_DIR.mkdir(parents=True, exist_ok=True)

    # Whether to record in hercdb. Unset (None) means "use the default for this
    # kind of run": on for a real submission, off for a dry run -- a dry run
    # should have no side effects, and records written with placeholder slurm ids
    # can only be removed by an admin running el-hercdb-pipeline-cleanup.
    # Explicitly passing --record-pipeline with --dry-run still writes them, so
    # the write path can be verified before a real submission.
    record = args.record_pipeline
    if record is None:
        record = not args.dry_run

    # Queue pipelines. Reporting and saving happen in the finally block below:
    # educelab-hpc's sbatch exits the process when a submission fails, so
    # without it a failure partway through a batch would discard the record of
    # the pipelines that already went to the scheduler -- whose jobs are queued
    # and are only tracked by their uber job id.
    print('Queueing pipelines...')
    pipeline_ids = []
    cfgs = []
    try:
        for p in pipelines:
            print()
            pid, cfg = queue_pipeline(**p,
                                      use_gpu=args.gpu,
                                      dry_run=args.dry_run,
                                      cpu_partition=args.cpu_partition,
                                      gpu_partition=args.gpu_partition,
                                      record=record)
            pipeline_ids.append(pid)
            cfgs.append(cfg)
            sleep(1)
    finally:
        if len(pipeline_ids) < len(pipelines):
            print()
            print_fmt(HTML(
                f'<ansired>Stopped after {len(pipeline_ids)} of '
                f'{len(pipelines)} pipeline(s). Any stages already queued for '
                f'the interrupted pipeline are still in the scheduler; cancel '
                f'them with `scancel --name=&lt;uber job id&gt;` using the id '
                f'in its block above.</ansired>'))

        if args.list_pipeline_ids and pipeline_ids:
            print()
            print('Pipeline IDs')
            print('------------')
            for pid in pipeline_ids:
                print(pid)

        # save configurations to file (if requested)
        if save_configs and cfgs:
            print()
            print('Saving configuration file...', end='')
            try:
                save_config_file(cfgs_path, cfgs)
                print('Done.')
            except OSError as e:
                print()
                print_fmt(HTML(f'<ansired>ERROR: could not save '
                               f'{escape(str(cfgs_path))}: '
                               f'{escape(str(e))}</ansired>'))


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(0)
