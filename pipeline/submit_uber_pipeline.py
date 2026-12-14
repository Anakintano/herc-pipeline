import argparse
import os
import re
import sys
import uuid
from datetime import datetime as dt, timezone as tz
from html import escape
from pathlib import Path
from time import sleep

from globus_sdk.login_flows import LocalServerEnvironmentalLoginError
from natsort import natsorted
from prompt_toolkit import print_formatted_text as print_fmt, HTML, prompt
from prompt_toolkit.application import Application
from prompt_toolkit.key_binding.defaults import load_key_bindings
from prompt_toolkit.key_binding.key_bindings import KeyBindings, \
    merge_key_bindings
# Aliased: `Layout` in this module means common.Layout, the cluster's directory
# layout, which is threaded through every queueing function here. prompt_toolkit's
# is needed once, by the checkbox prompt.
from prompt_toolkit.layout import Layout as PromptLayout
from prompt_toolkit.layout.containers import HSplit
from prompt_toolkit.validation import Validator
from prompt_toolkit.widgets import CheckboxList, Label

from educelab.hpc.slurm import sbatch, add_cwd_to_path

# add cwd to path so the local cluster/common modules import under slurm
add_cwd_to_path()
import cluster
# The recon stage table lives with the script that runs it, so the submitter can
# never size or chain a job whose stage range pipeline_recon.py would not run.
import pipeline_recon
# Likewise for the camera file the REG stage resects against: the rule lives with
# the script that reads it.
import pipeline_registration
# The pipelines' own semver, recorded on the hercdb Pipeline node so a submission
# can be tied to the code that made it, not just to the dataset records it writes.
import metadata as pipeline_meta
from common import (Layout, REL_PROCESSED_DIR, PROCESSED_TYPE_PGS,
                    PROCESSED_TYPE_SPEC, PROCESSED_TYPE_REG,
                    PROCESSED_TYPE_WEB,
                    STAGE_RESOURCES, default_stages, dataset_is_usable,
                    record_name, record_sort,
                    REL_RAW_DIR_PGS, REL_RAW_DIR_SPEC, raw_dataset_path,
                    processed_rel_dir, setup_logging, save_config_file,
                    load_config_file, resolve_container)
from educelab.globus import config as globus_config, login as globus_login
from hercdb_backend import make_backend, add_backend_args, export_client_env
from _hercdb_compat import check_hercdb_version

# Dataset-type identifiers understood by both hercdb backends. Spelled once, here,
# because the two resolve them differently -- the direct backend by DatasetType
# *value*, the REST server by DatasetType *name* -- so a member whose name and
# value disagree works through one backend and raises through the other. See
# hercdb_backend's module docstring.
PGS_RAW = 'PGSRaw'
SPECTRAL_RAW = 'SpectralRaw'

# The processed counterparts, consumed by submit_registration_pipeline.py and
# submit_webify_pipeline.py, which run over published datasets rather than raw
# scans. A record of any of these types must carry `complete`
# (common.dataset_is_usable() filters the picker on it, so records without it are
# invisible) and a data-root-relative `path` -- the `output_path` the producing
# pipeline recorded, with no Dailies-style re-rooting (see
# common.raw_dataset_path).
#
# `Registered` is the odd spelling: hercdb names the registration *output* type
# that way, not `RegistrationProcessed`, and the name is what both backends
# resolve on -- see hercdb_backend's module docstring.
PGS_PROCESSED = 'PGSProcessed'
SPECTRAL_PROCESSED = 'SpectralProcessed'
REGISTRATION_PROCESSED = 'Registered'

# Exit codes for an unattended batch run (see add_headless_args()). There is no
# duplicate protection anywhere below -- a resubmitted batch mints fresh job ids
# and fresh timestamped datasets rather than colliding with the first run -- so
# the exit code is the only thing telling a caller whether a retry is safe.
# Same convention as list_datasets.py: 0 fine, 1 trouble, 2 refused.
EXIT_OK = 0
EXIT_PARTIAL = 1
EXIT_REJECTED = 2

# Data-access backend (direct Neo4j or REST client); set in main().
backend = None

# Whether --non-interactive was asked for; set by main() before anything can
# reach a prompt. Read only through headless(), which also covers the case
# nobody asked for -- see there for what the distinction is worth.
_headless = False


def set_backend(b):
    """Point this module's selection and recording helpers at a hercdb backend.

    ``select_samples()``, ``select_dataset()``, ``resolve_pherc()`` and
    ``_record_pipeline()`` all read the module-level ``backend``.
    submit_spectral_pipeline.py reuses those, so it needs a supported way to
    install its own backend rather than assigning another module's global.
    """
    global backend
    backend = b


def set_headless(on=True):
    """Mark this process as an unattended run. See ``headless()``."""
    global _headless
    _headless = bool(on)


def headless():
    """True when this run must never prompt, and must never exit 0 by accident.

    ``--non-interactive`` is the asked-for mode. The tty check is the landmine
    underneath it, which is why it applies whether the flag was passed or not: with
    stdin redirected or closed the *first* prompt raises EOFError, which the
    top-level handler used to report as `Cancelled.` and exit 0 -- so a wrapper
    checking the exit code saw a clean run that had queued nothing. An operator
    pressing Ctrl-D at a real prompt still means "stop", and still exits 0.
    """
    if _headless:
        return True
    try:
        return not sys.stdin.isatty()
    except (AttributeError, ValueError):
        # No stdin at all, or a closed one; either way nobody can answer.
        return True


def _require_backend():
    if backend is None:
        raise RuntimeError(
            'hercdb backend is not configured; main() must run (and set '
            'the backend) before this function is called.')


def checkboxlist_prompt(title: str = "", values=None, default=None):
    """From:
    https://github.com/prompt-toolkit/python-prompt-toolkit/issues/756#issuecomment-1294742392

    Ctrl-C raises KeyboardInterrupt rather than returning a cancel value, so
    that interrupting a selection list behaves like interrupting a `prompt()`
    and unwinds to the same handler. The upstream snippet returned a sentinel,
    which every caller here would have had to test for before using the result.
    """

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
        event.app.exit(result=radio_list.current_values)

    @bindings.add("c-c")
    def exit_with_interrupt(event):
        """
        Pressing Ctrl-C will abandon the selection and raise KeyboardInterrupt.
        """
        event.app.exit(exception=KeyboardInterrupt)

    # Create and run the mini inline application
    application = Application(
        layout=PromptLayout(HSplit([Label(title), radio_list])),
        key_bindings=merge_key_bindings([load_key_bindings(), bindings]),
        mouse_support=False,
        full_screen=False,
    )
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


class GoBack(Exception):
    """Raised by `prompt_step` when the operator asks for the previous question.

    Carries whatever was in the field at the time, so `prompt_fields` can offer
    that back rather than the answer the field started from: going back to fix a
    typo two questions up must not quietly discard the answer you were part-way
    through typing.
    """

    def __init__(self, text=''):
        super().__init__(text)
        self.text = text


# What goes back one question in a `prompt_fields` sequence. Both keys are free
# to take: no prompt in this tool passes a `history`, so Ctrl-P has no earlier
# line to recall, and Up has nowhere to move the cursor in a single-line field.
BACK_KEYS = ('up', 'c-p')


def prompt_step(message, **kwargs):
    """`prompt()` that raises `GoBack` on `BACK_KEYS` instead of answering.

    Only useful inside a sequence that knows what "back" means; a lone question
    should stay a plain `prompt()`, since a key that unwinds to a question that
    isn't there would just look broken.
    """
    bindings = KeyBindings()

    def go_back(event):
        event.app.exit(exception=GoBack(event.app.current_buffer.text))

    # One binding per key, not `add(*BACK_KEYS)`: that would bind the *sequence*
    # Up-then-Ctrl-P, and neither key alone would do anything.
    for key in BACK_KEYS:
        bindings.add(key)(go_back)

    return prompt(message, key_bindings=bindings, **kwargs)


def prompt_fields(fields):
    """Ask each `(label, default)` in `fields` in order, with a way back.

    Returns the accepted values in the order asked. The back keys re-ask the previous
    field with the answer it was given, keeping text typed into the field being left.

    Every field below the one you walk back to is asked again, which is the point:
    the later answers are usually derived from the earlier ones, and their previous
    values are still the defaults, so ENTER accepts them unchanged.
    """
    values = [default for _, default in fields]
    if len(fields) > 1:
        print_fmt(HTML('<ansibrightblack>(Up or Ctrl-P goes back to the '
                       'previous question)</ansibrightblack>'))
    i = 0
    while i < len(fields):
        label, _ = fields[i]
        try:
            values[i] = prompt_step(f'{label}: ', default=values[i])
        except GoBack as back:
            values[i] = back.text
            i = max(i - 1, 0)
        else:
            i += 1
    return values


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

    if len(record_ids) == 0:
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


def select_dataset(tray, ds_type):
    _require_backend()
    datasets = backend.get_datasets_for_educelabid(tray['uuid'], ds_type) or []

    # sort by path, newest first
    datasets = natsorted(datasets, reverse=True, key=lambda x: x.get('path') or '')

    # select dataset
    filtered = [ds for ds in datasets if dataset_is_usable(ds)]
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
                                        error_message='Value not in range.')
    # auto-select if only one dataset
    if h == 1:
        idx = 1
    else:
        idx = int(
            prompt(f'Select dataset [{l}-{h}]: ', validator=validator, default='1'))
    ds = filtered[idx - 1]
    print(f'Selected: {ds["path"]}')
    return ds


def _object_name_from_number(number):
    """``37`` -> ``PHerc0037``. The one spelling of the object-directory name."""
    return sanitize_name('PHerc' + pad_int_str(number, 4))


def object_name(tray):
    """``PHerc0037`` -- the object directory a tray's outputs are published under.

    The P.Herc. number alone, deliberately: the cornice/pezzo designation is already
    in every dataset name, and the question asked of the archive spans cornici. A
    mixed-object tray lands under whichever number the operator searched.

    Built from the structured tray record rather than by parsing a dataset name, so
    an operator-edited ``pipeline_name`` can never move data. A non-numeric
    displayName passes through: ``Paris 2`` -> ``PHercParis_2``.
    """
    return _object_name_from_number(tray['pherc'])


def default_names(tray):
    """Default pipeline name and display titles for a tray.

    Returns ``(pipeline_name, group_title, item_title)``. Shared with
    submit_spectral_pipeline.py: the pipeline name is what every output dataset
    directory is built from, so the two submitters must not name the same tray
    differently.
    """
    pherc = tray['pherc']
    cr = (tray['cornice'] or '').replace('Scorza', 'Scorze')
    pz = tray['pezzo'] or ''
    is_scorze = 'Scorze' in cr

    # The object name is the pipeline name's prefix, so the padding rule lives in
    # one place and a dataset always sits under a directory its own name starts
    # with.
    pname = object_name(tray)
    if cr:
        pname += f'Cr{pad_int_str(cr, 2)}'
    if pz:
        pname += f'Pz{pad_int_str(pz, 2)}'
    pname = sanitize_name(pname)

    group_title = f'P.Herc. {pherc}'
    item_bits = []
    if cr:
        item_bits.append(f'{"" if is_scorze else "Cr. "}{cr}')
    if pz:
        item_bits.append(f'Pz. {pz}')
    item_title = ', '.join(item_bits) if item_bits else group_title

    return pname, group_title, item_title


def prompt_names(tray):
    """Offer `default_names` for editing, returning what the operator accepted.

    Asked as one `prompt_fields` sequence rather than three separate prompts, so
    a name noticed to be wrong while typing the titles can still be fixed --
    the three are one object's data, and the ENTER that accepted the first of
    them is not a decision anyone means to be final.
    """
    pname, group_title, item_title = default_names(tray)
    print()
    pname, group_title, item_title = prompt_fields(
        [('Edit pipeline name', pname),
         ('Edit group title', group_title),
         ('Edit item title', item_title)])
    print()
    return pname, group_title, item_title


def build_pipelines(configure=None):
    """Select trays and configure one pipeline per tray.

    `configure` is the per-tray configuration step, defaulting to this module's
    `configure_pipeline`; submit_spectral_pipeline.py passes its own, which asks
    for a spectral dataset only. A configure function returning None drops that
    tray from the batch.
    """
    if configure is None:
        configure = configure_pipeline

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
        cfg = configure(item)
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
        # escape(): record_name() is built from free-text hercdb fields, and an
        # unescaped '&' or '<' in one makes HTML() raise mid-batch.
        print_fmt(HTML(f'<ansiyellow>No complete {missing} dataset for '
                       f'{escape(record_name(tray))}; skipping.</ansiyellow>'))
        print()
        return None

    pname, group_title, item_title = prompt_names(tray)

    # object_name is not prompted for: it decides where the data lands, and it is
    # derived from the structured tray record on purpose. A misfiled run is fixed
    # in resubmit_uber_pipeline.py's [M]etadata menu.
    return {'pipeline_name': pname, 'object_name': object_name(tray),
            'pgs': pgs, 'spec': spec, 'group_title': group_title,
            'item_title': item_title, 'artifact_uuid': tray['uuid']}


# Keys carried over from a saved batch file into a new submission. REQUIRED is
# what queue_pipeline() needs to run at all; OPTIONAL is kept when present so a
# reloaded batch behaves like the run that produced it -- artifact_uuid keeps
# hercdb recording working, object_name keeps a reloaded batch publishing where
# the original did, and stages (with the matching *_out_path) preserves any stage
# the saved run had disabled. Everything else in a saved config is dropped
# deliberately: uber_job_id must be new for each submission, and
# use_gpu/dry_run/partitions come from the current command line.
#
# The `*_out_name` keys are the pre-object-layout spelling of `*_out_path`, still
# accepted so a config saved before that change keeps resolving to the flat
# `Processed/<TYPE>/` tree its run actually published to. See queue_pipeline().
_CFG_REQUIRED_KEYS = ('pipeline_name', 'pgs', 'spec', 'group_title',
                      'item_title')
_CFG_OPTIONAL_KEYS = ('artifact_uuid', 'object_name', 'stages',
                      'pgs_out_path', 'spec_out_path', 'reg_out_path',
                      'prep_out_path', 'pgs_out_name', 'spec_out_name',
                      'reg_out_name', 'prep_out_name')


def _object_name_from_group_title(group_title):
    """Derive an object name from a display title: ``P.Herc. 37`` -> ``PHerc0037``.

    The legacy path only. A config saved before `object_name` existed has no
    structured tray record left to build one from, and `group_title` is the only
    field that still carries the P.Herc. number. For an unedited title this
    produces exactly what `object_name()` would have.
    """
    number = str(group_title or '').removeprefix('P.Herc.').strip()
    return _object_name_from_number(number)


def _single_component_problem(value, key):
    """Why `value` cannot serve as one directory name, if it can't.

    `object_name` and `pipeline_name` are both editable and both land in a
    filesystem path *and* a Globus path. A separator in either quietly nests the
    tree -- and splits the stage job's two arguments, ``spec_out_path.parent`` and
    ``.name`` -- while `..` climbs out of Processed/ altogether. Neither *fails*:
    the pipeline runs, then archives and records a location nobody asked for.

    One rule, stated once, so the two names cannot drift apart.
    """
    text = str(value)
    if '/' in text or '\\' in text or text in ('.', '..'):
        return (f'config has a {key} that is not a single directory name: '
                f'{value!r}')
    return None


def _dataset_path_problem(path):
    """Why a config's dataset path cannot be trusted to stay in the data root.

    Every raw path goes through common.raw_dataset_path(), whose join is
    ``rel_raw_dir / p`` -- and that is `p` itself when `p` is absolute, since pathlib
    drops the left operand. The later ``data_dir / rel`` collapses the same way, so
    an absolute value reads whatever it points at and says nothing; `..` walks out by
    hand. A generator emitting a full local path would otherwise get a
    working-looking run over the wrong tree.
    """
    p = Path(str(path))
    if p.is_absolute():
        return (f'must be relative to the raw data root, got the absolute path '
                f'{str(path)!r}')
    if '..' in p.parts:
        return (f"must not climb out of the raw data root with '..': "
                f'{str(path)!r}')
    return None


def _require_object_name(name, group_title):
    """The object directory a pipeline's datasets are published under.

    `name` is the config's `object_name`, or None when the key is absent. Absent
    means "config predates the object layout", so the name is derived from
    `group_title` and the derivation is announced. Present but blank is a hard
    **error**: absent means "derive it", blank means someone edited it and meant
    something.

    Raises ValueError in `pipeline_from_config()`'s shape. Every caller must reach
    this before any job is queued -- the submitters queue one pipeline at a time, so
    failing mid-batch would leave 1..N-1 in the scheduler.
    """
    if name is not None:
        name = str(name).strip()
        if not name:
            raise ValueError(
                'config has a blank object_name; set it to the object '
                'directory the datasets belong under (e.g. PHerc0037), or '
                'remove the key entirely to derive it from group_title')
        # One directory, not a path -- see _single_component_problem().
        problem = _single_component_problem(name, 'object_name')
        if problem is not None:
            raise ValueError(problem)
        return name

    derived = _object_name_from_group_title(group_title)
    print_fmt(HTML(f'<ansiyellow>Config has no object_name; deriving '
                   f'{escape(derived)} from group title '
                   f'{escape(str(group_title))}. Output will be published under '
                   f'Processed/{escape(derived)}/.</ansiyellow>'))
    return derived


def pipeline_from_config(cfg, required=None, optional=None):
    """Project a saved config down to the arguments for a fresh submission.

    Raises ValueError if the entry isn't a config object, is missing a required key,
    or names a blank object, so a stale or hand-edited batch file says what's wrong
    before the batch loop has queued anything.

    `required`/`optional` default to this module's key sets; the cut-down submitters
    pass their own, which are subsets.
    """
    if required is None:
        required = _CFG_REQUIRED_KEYS
    if optional is None:
        optional = _CFG_OPTIONAL_KEYS
    if not isinstance(cfg, dict):
        raise ValueError(f'expected a config object, got {type(cfg).__name__}')
    missing = [k for k in required if k not in cfg]
    if missing:
        raise ValueError(
            f'config is missing required key(s): {", ".join(missing)}')
    pipeline = {k: cfg[k] for k in required}
    pipeline.update({k: cfg[k] for k in optional if k in cfg})
    # Checked beside object_name rather than only in the headless preflight:
    # both are single directory names, both reach here on every reload, and a
    # config that would publish outside its object directory should be refused
    # wherever it is replayed.
    if 'pipeline_name' in pipeline:
        problem = _single_component_problem(pipeline['pipeline_name'],
                                            'pipeline_name')
        if problem is not None:
            raise ValueError(problem)
    # Resolved (rather than copied) so a legacy config carries a real object name
    # forward and the derivation warning fires once, here, instead of once per
    # queued pipeline.
    pipeline['object_name'] = _require_object_name(cfg.get('object_name'),
                                                  cfg.get('group_title'))
    return pipeline


def add_headless_args(parser):
    """The arguments that let a submitter run a batch file unattended.

    Kept here with the rest of the batch-file plumbing, beside the preflight it
    turns on, so wiring a second submitter up is wiring rather than a port. Only
    submit_spectral_pipeline.py passes these today; the uber submitter's
    headless surface (GPU allocation, four datasets, disabled stages pointing at
    existing paths) is undesigned.
    """
    group = parser.add_argument_group(
        'headless operation',
        'Submit a batch file with nobody watching: no prompts, one whole-file '
        'preflight before anything is queued, and an exit code that says '
        'whether anything was submitted.')
    group.add_argument('--non-interactive', action='store_true',
                       help='Never prompt, and never exit 0 without having '
                            'done the work. Requires --load-config, whose '
                            'entries must be complete configs (see the '
                            'README). Exits 0 when every pipeline queued and '
                            'recorded, 2 when the batch was refused before '
                            'anything was queued, 1 when part of it is now in '
                            'the scheduler.')
    group.add_argument('--save-configs', type=str, default=None, metavar='PATH',
                       help='Write the submitted batch to PATH instead of '
                            'asking. Refused if PATH already exists: it is the '
                            'only durable record tying each uber job id to the '
                            'dataset it published.')
    return group


def validate_headless_args(parser, args):
    """Reject the argument combinations argparse itself cannot express."""
    if args.non_interactive and args.load_config is None:
        parser.error('--non-interactive requires --load-config: there is '
                     'nothing to submit without a batch file, and nothing may '
                     'be prompted for')
    if args.save_configs is not None and not args.non_interactive:
        parser.error('--save-configs requires --non-interactive; an '
                     'interactive run asks where to save instead')


def _nonempty_str(value):
    return isinstance(value, str) and bool(value.strip())


def _entry_label(i, cfg):
    """``entry 3 (P.Herc. 37, Cr. 2)`` -- how a preflight problem names an entry.

    1-based, matching the numbering print_pipelines() gives the same batch.
    """
    label = f'entry {i + 1}'
    titles = []
    if isinstance(cfg, dict):
        titles = [cfg[k].strip() for k in ('group_title', 'item_title')
                  if _nonempty_str(cfg.get(k))]
    if titles:
        label += f' ({", ".join(titles)})'
    return label


def _save_path_problems(path):
    """Why ``--save-configs PATH`` could not be written, if it couldn't.

    run_batch() writes that file from its `finally` block, once the batch is in the
    scheduler, where a collision or an unwritable directory surfaces far too late to
    act on -- and the saved config is the only durable record tying an uber job id to
    the dataset path its run published. An existing file is never overwritten:
    unattended there is no one to answer the overwrite prompt, and the file it would
    replace is the record of an earlier live batch.
    """
    if path.exists():
        return [f'--save-configs {path} already exists; it is the only record '
                f'of what an earlier batch submitted, so it will not be '
                f'overwritten']
    parent = path.parent
    if not parent.is_dir():
        return [f'--save-configs directory does not exist: {parent}']
    if not os.access(parent, os.W_OK):
        return [f'--save-configs directory is not writable: {parent}']
    return []


def _globus_problem():
    """Authorize Globus for this run's transfers, or say why an operator must.

    ``login()`` is silent once a host has been authorized and turns interactive only
    when consent changes, a session requirement (MFA, wrong identity) fires, or the
    token is revoked. Unattended nobody can satisfy that, and the SDK's flow reads
    the auth code from stdin: with no terminal it raises EOFError from inside the
    login, which is why this cannot be left to a guard on our own prompts.

    Done in the preflight, where a failure is a rejection with nothing queued. Every
    failure is caught, not just the interactive ones: a run that cannot transfer has
    nothing to do.
    """
    try:
        globus_login(globus_config.endpoint_uuids())
    except (EOFError, RuntimeError, LocalServerEnvironmentalLoginError) as e:
        return (f'Globus needs an interactive login on this host and there is '
                f'no terminal to do it in ({type(e).__name__}: {e}). Run '
                f'`el-globus-login` here once, then retry this batch.')
    except Exception as e:
        return f'Globus authorization failed ({type(e).__name__}: {e})'
    return None


def _stages_problems(stages):
    """Why an entry's ``stages`` block would break the submitter that reads it.

    The name check in preflight_batch() asks only *which* stages an entry names, and
    nothing defaults the inside of one that was given -- a submitter fills in whole
    stages an entry left out and then reads ``['enabled']`` and ``['flags']``
    straight off the ones it did supply. So a half-written stage passes the name
    check and raises from inside the submission loop, once the entries before it are
    already in the scheduler.

    A falsy `stages` is absent, not malformed: that is the spelling every submitter
    already treats as "default every stage".
    """
    if not stages:
        return []
    if not isinstance(stages, dict):
        return [f"'stages' must be an object keyed by stage name, got "
                f"{type(stages).__name__} ({stages!r})"]

    problems = []
    for name, stage in stages.items():
        if not isinstance(stage, dict):
            problems.append(
                f"stage {name!r} must be an object with 'enabled' and "
                f"'flags', got {type(stage).__name__} ({stage!r})")
            continue
        if not isinstance(stage.get('enabled'), bool):
            problems.append(
                f"stage {name!r} needs a boolean 'enabled', got "
                f"{stage.get('enabled')!r}")
        flags = stage.get('flags')
        if not isinstance(flags, list) or not all(_nonempty_str(f)
                                                  for f in flags):
            problems.append(
                f"stage {name!r} needs a 'flags' list of strings (empty if the "
                f"stage takes none), got {flags!r}")
    return problems


def preflight_batch(cfgs, *, layout, required_keys, dataset_keys, stage_keys,
                    foreign_dataset_keys=('pgs',), containers=(),
                    save_path=None, allow_uber=False, globus=False):
    """Everything that must hold before an unattended batch queues anything.

    Returns human-readable problems, each naming the entry it came from, and queues
    nothing whatever it finds. One pass over the whole file, reporting all of it,
    because nobody proofreads a generated batch and because the submitters queue one
    pipeline at a time -- a bad entry N discovered the slow way leaves 1..N-1 live in
    the scheduler.

    Per entry: ``required_keys`` must be non-empty strings, and each of
    ``dataset_keys`` must be an **object** with a non-empty ``path`` (a bare string
    is refused rather than normalized -- a second accepted spelling would make a
    generator bug look like a working run). An entry carrying stages outside
    ``stage_keys``, or one of ``foreign_dataset_keys``, is an uber config, which
    loads interactively by design but *silently* drops what it cannot run, so it is
    refused unless ``allow_uber``. ``foreign_dataset_keys`` must be named by the
    caller: ``pgs`` is the tell for the spectral submitter and ``spec`` for the recon
    one, each being the *other* one's own required input.

    Per run: ``containers`` are resolved up front (reported rather than exited on, so
    one missing .sif doesn't hide the rest of the file), ``save_path`` must be
    writable and must not exist, and ``globus`` performs the login the transfers
    need -- the only check here with a side effect, hence opt-in and off under
    --dry-run.
    """
    if not isinstance(cfgs, list):
        return [f'expected a list of configs, got {type(cfgs).__name__}']

    problems = []
    if not cfgs:
        # Otherwise a batch of nothing is a zero-pipeline success, which reads
        # to a caller exactly like a batch that worked.
        problems.append('batch file has no entries')

    for i, cfg in enumerate(cfgs):
        where = _entry_label(i, cfg)
        if not isinstance(cfg, dict):
            problems.append(f'{where}: expected a config object, got '
                            f'{type(cfg).__name__}')
            continue

        for key in required_keys:
            if key not in cfg:
                problems.append(f'{where}: missing required key {key!r}')
            elif not _nonempty_str(cfg[key]):
                problems.append(f'{where}: {key!r} must be a non-empty string, '
                                f'got {cfg[key]!r}')

        # Reported here as well as raised by pipeline_from_config(), so it lands
        # in the one whole-file listing with every other problem instead of
        # stopping the batch at the first bad entry.
        if _nonempty_str(cfg.get('pipeline_name')):
            problem = _single_component_problem(cfg['pipeline_name'],
                                                'pipeline_name')
            if problem is not None:
                problems.append(f'{where}: {problem}')

        for key in dataset_keys:
            if key not in cfg:
                problems.append(f'{where}: missing required key {key!r}')
            elif not isinstance(cfg[key], dict):
                problems.append(
                    f'{where}: {key!r} must be an object with a path, got '
                    f'{type(cfg[key]).__name__} ({cfg[key]!r})')
            elif not _nonempty_str(cfg[key].get('path')):
                problems.append(f'{where}: {key!r} has no path')
            else:
                problem = _dataset_path_problem(cfg[key]['path'])
                if problem is not None:
                    problems.append(f'{where}: {key!r} path {problem}')

        if not allow_uber:
            extra = [k for k in (cfg.get('stages') or {})
                     if k not in stage_keys]
            foreign = [k for k in foreign_dataset_keys if k in cfg]
            if foreign or extra:
                detail = (f'its {", ".join(extra)} stage(s) cannot run here'
                          if extra else
                          f'it names a {", ".join(foreign)} dataset')
                problems.append(
                    f'{where}: this is an uber config ({detail}), and whatever '
                    f'this submitter cannot run it drops without a word. Submit '
                    f'it interactively if that is what you meant.')

        problems.extend(f'{where}: {p}'
                        for p in _stages_problems(cfg.get('stages')))

        # Resolved rather than only validated, so an entry with no object_name
        # announces the name it derived here, once, as it does interactively.
        try:
            _require_object_name(cfg.get('object_name'), cfg.get('group_title'))
        except ValueError as e:
            problems.append(f'{where}: {e}')

    if save_path is not None:
        problems.extend(_save_path_problems(Path(save_path)))

    for name in containers:
        try:
            # dry_run=False: report the miss instead of exiting, but do not let
            # it pass as resolvable the way a dry run's warning does.
            _resolve_stage_container(name, layout.profile.containers_dir, False)
        except SystemExit as e:
            problems.append(str(e).removeprefix('ERROR: '))

    if globus:
        problem = _globus_problem()
        if problem is not None:
            problems.append(problem)

    return problems


def reject_batch(problems):
    """Report why an unattended batch was refused and exit without queueing."""
    print()
    print_fmt(HTML('<ansired>Batch rejected; nothing was '
                   'submitted.</ansired>'))
    for problem in problems:
        print_fmt(HTML(f'<ansired>  - {escape(str(problem))}</ansired>'))
    sys.exit(EXIT_REJECTED)


def report_headless_batch(batch_path, n_total, n_queued, record=True):
    """Print an unattended run's closing summary and return its exit code.

    The exit code is the only duplicate protection this tool has, so the closing line
    has to be unambiguous: the batch file, how much of it reached the scheduler, and
    how much of that hercdb knows about. A pipeline that queued but did not record is
    invisible to anything reading hercdb -- including whatever decides the next batch
    -- so it counts as trouble.

    ``record=False`` (a dry run, or --no-record-pipeline) means no recording was
    asked for, so there is nothing to hold against the run. With it on, the
    denominator is ``record_expected_tally()`` rather than the batch size: a
    pipeline a submitter deliberately left unrecorded (a --no-publish run) never
    asked, so it is not a miss.
    """
    n_recorded = record_tally()
    n_expected = record_expected_tally()
    parts = [f'queued {n_queued}/{n_total}']
    parts.append(f'recorded {n_recorded}/{n_expected}' if record
                 else 'recording off')
    ok = n_queued == n_total and (not record or n_recorded == n_expected)
    color = 'ansigreen' if ok else 'ansired'
    print()
    print_fmt(HTML(f'<{color}>Batch {escape(str(batch_path))}: '
                   f'{", ".join(parts)}.</{color}>'))
    return EXIT_OK if ok else EXIT_PARTIAL


def print_pipelines(pipelines, title='Pipeline queue'):
    """The numbered batch listing. `title` is what the resubmit editor calls it."""
    print('-' * len(title))
    print(title)
    print('-' * len(title))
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


# Pipelines fully recorded in hercdb since the last reset_record_tally(). Counted
# on the module rather than returned because queue_pipeline() is what calls
# _record_pipeline(), and its return value is the config the batch file is saved
# from. An unattended run needs the count for its closing summary: recording
# failures are warnings on purpose (the jobs are already in the scheduler by
# then, so a recording problem must never abort the rest of a batch), and a
# warning nobody reads is exactly what report_headless_batch() exists to catch.
_n_recorded = 0

# Pipelines that *asked* to be recorded over the same window, and so the
# denominator the closing summary holds the tally to. Not the batch size:
# recording is per pipeline, and a --no-publish run deliberately doesn't.
_n_record_expected = 0


def reset_record_tally():
    global _n_recorded, _n_record_expected
    _n_recorded = 0
    _n_record_expected = 0


def record_tally():
    """How many pipelines _record_pipeline() has fully recorded in hercdb."""
    return _n_recorded


def record_expected_tally():
    """How many pipelines _record_pipeline() was asked to record."""
    return _n_record_expected


def _record_pipeline(uber_job_id, artifact_uuid, start_iso, stages):
    """Write the submitted pipeline + its processes to hercdb (best-effort).

    ``stages`` is an ordered list of ``(proc_type, input_paths, output_path,
    slurm_id, dataset_uuid)`` for the stages that were queued, in dependency
    order. ``dataset_uuid`` is the one handed to that stage's job, so hercdb and
    the output's metadata.json agree on it from submission on. Warns and
    continues on any individual failure so a recording problem never blocks
    submission. No-op when no backend is configured or no artifact UUID is known.

    Counts a pipeline in ``record_expected_tally()`` on every call, and in
    ``record_tally()`` only when it *and* every one of its processes landed.

    The Pipeline node carries ``metadata.PIPELINE_VERSION``, the same semver the
    stages write into each dataset's ``software.pipeline.version`` -- so a
    submission that never produced a dataset still says which code queued it.
    """
    global _n_recorded, _n_record_expected
    _n_record_expected += 1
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
        pl = backend.initialize_pipeline(
            uber_job_id, artifact_uuid, start_iso,
            version=pipeline_meta.PIPELINE_VERSION)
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
    for proc_type, input_paths, output_path, slurm_id, dataset_uuid in stages:
        try:
            res = backend.initialize_process(
                uber_job_id, proc_type, input_paths, output_path,
                str(slurm_id), start_iso, output_dataset_uuid=dataset_uuid)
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
    if n == len(stages):
        _n_recorded += 1
    print(f'Recorded pipeline {uber_job_id} ({n} process(es)).')


def _resolve_stage_container(name, containers_dir, dry_run):
    """Resolve a stage container, tolerating a missing one on a dry run.

    A real submission has to stop here (``resolve_container`` exits), so a
    missing or misnamed .sif surfaces on the login node rather than hours into
    the queued pipeline. A dry run queues nothing, so it reports the miss and
    keeps going instead -- one absent container shouldn't hide the rest of the
    plan, and seeing every missing container in one pass is the point of the
    preflight. Returns None when the container couldn't be resolved.
    """
    try:
        return resolve_container(name, containers_dir)
    except SystemExit as e:
        if not dry_run:
            raise
        # Reuse resolve_container's message (it names the glob and the dir),
        # minus its ERROR: prefix -- on a dry run this is a warning.
        print_fmt(HTML(f'<ansiyellow>WARNING: '
                       f'{escape(str(e).removeprefix("ERROR: "))} '
                       f'(dry run: continuing)</ansiyellow>'))
        return None


def report_interrupted_batch(n_queued, n_total, shared_dir):
    """Warn that a batch stopped partway, and say how to cancel what is queued.

    The cancel command reads the job-id log rather than matching on job name: every
    job of a pipeline is named `<uber job id>-<something>` and never the bare id, so
    `scancel --name` -- which matches exactly, and exits 0 silently when it matches
    nothing -- would look like it had cancelled the batch without touching it.
    """
    print()
    print_fmt(HTML(
        f'<ansired>Stopped after {n_queued} of {n_total} pipeline(s). Any '
        f'stages already queued for the interrupted pipeline are still in the '
        f'scheduler; cancel them with `scancel $(cat '
        f'{escape(str(shared_dir))}/&lt;uber job id&gt;.id)`, using the id in '
        f'its block above.</ansired>'))


def run_batch(pipelines, queue, shared_dir, list_pipeline_ids=True,
              save_configs=False, cfgs_path=None, pipeline_ids=None):
    """Queue a batch of pipelines, reporting what got queued whatever happens.

    `queue(config)` submits one pipeline and returns its `(uber_job_id, config)`.
    `shared_dir` is the one thing this needs of the layout: the interrupt message
    names the job-id logs. `pipeline_ids` lets a caller keep the ids of what did get
    queued even when this never returns them.

    The reporting and saving live in the `finally` block on purpose: educelab-hpc's
    `sbatch` exits the process when a submission fails, and an interrupt partway
    through a batch must not look like a clean cancel. Either way the pipelines
    already sent to the scheduler are running and are tracked only by their uber job
    ids, so those ids have to be printed and saved even on the way out.

    Shared by all three drivers so none of them can lose that record: the
    resubmitter used to do this reporting *after* the try/finally, so an sbatch
    failure mid-batch discarded exactly the ids the block exists to preserve.
    """
    print('Queueing pipelines...')
    if pipeline_ids is None:
        pipeline_ids = []
    cfgs = []
    try:
        for i, p in enumerate(pipelines):
            print()
            pid, cfg = queue(p)
            pipeline_ids.append(pid)
            cfgs.append(cfg)
            # Space the submissions out, but not after the last one -- that
            # second is pure wall time on the way to the summary.
            if i + 1 < len(pipelines):
                sleep(1)
    finally:
        if len(pipeline_ids) < len(pipelines):
            report_interrupted_batch(len(pipeline_ids), len(pipelines),
                                     shared_dir)

        if list_pipeline_ids and pipeline_ids:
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

    return pipeline_ids, cfgs


def _dependency(kind, job_ids, separator=':'):
    """One --dependency argument, or nothing when there is nothing to wait on.

    `separator` is ':' for AND and '?' for OR: `afternotok:a:b` waits for *both*
    to fail, `afternotok:a?afternotok:b` for either.
    """
    job_ids = [j for j in job_ids if j is not None]
    if not job_ids:
        return []
    if separator == '?':
        clause = '?'.join(f'{kind}:{j}' for j in job_ids)
    else:
        clause = f'{kind}:' + ':'.join(str(j) for j in job_ids)
    return [f'--dependency={clause}']


def _job_args(uber_job_id, name, alloc, log_dir, mail=True):
    """The sbatch options every job of a pipeline shares.

    Stated once so the log destination, the exported uber job id and the
    `<uber job id>-<name>` job-name convention cannot drift between stages -- the
    cancel instruction in `report_interrupted_batch` depends on that naming, and the
    id log is the only record tying a slurm id back to a pipeline.

    `--export=ALL` is also how the resolved cluster reaches the job: main() pinned it
    into `$EL_CLUSTER` with `cluster.export_cluster()`. `mail=False` is for the recon
    stage jobs, whose failure sentinel is the one email a broken reconstruction
    sends.
    """
    args = list(alloc)
    if mail:
        args.append('--mail-type=FAIL,REQUEUE')
    args.extend([
        f'--export=ALL,UBER_JOB_ID={uber_job_id}',
        f'--job-name={uber_job_id}-{name}',
        f'--output={str(log_dir)}/%x.%j.out.txt',
    ])
    return args


# Memory for a transfer job, which runs globus_sdk and a polling loop.
TRANSFER_MEM = '1G'


def _transfer_args(src, dst, label, paths, proc_type=None, report_label=None,
                   report_archived=False, delete_after=()):
    """A pipeline_transfer.py invocation, for a staging or an archive job.

    `proc_type`/`report_label` opt this transfer into hercdb failure reporting as
    one job of a larger stage. Omitted here by default: this submitter's
    transfers are not part of any single proc_type, so they report nothing, as
    before.

    `report_archived` (with `proc_type`) makes it the archive gate instead: it
    reports `completed` once verified and never `failed`. `delete_after` names
    cluster paths it deletes once verified; see `submit_pipeline.queue_archive`.
    """
    return [
        'pipeline_transfer.py',
        '-s', src,
        '-d', dst,
        '--label', label,
        '--log-level', 'debug',
        *(['--report-proc-type', proc_type] if proc_type else []),
        *(['--report-label', report_label] if report_label else []),
        *(['--report-archived'] if report_archived else []),
        *(a for p in delete_after for a in ('--delete-after', str(p))),
        *(str(p) for p in paths),
    ]


# What a sentinel writes when nothing else did. A hard kill -- OOM, timeout,
# scancel, node failure -- terminates a job without running any Python, so no
# stage reports and the Process would otherwise sit at `submitted` forever.
HARD_KILL_NOTE = ('no stage reported a failure; probable hard kill (OOM, '
                  'timeout, scancel or node failure) -- see slurm logs')


def submit_failure_sentinel(submit, uber_job_id, proc_type, deps, cpu_job_args,
                            log_dir, name=None, notes=None,
                            if_unreported=False):
    """Queue the job that records `proc_type` failed when no stage survived to.

    `deps` are the jobs it watches: `afternotok` on all of them separated by `?`
    (OR), so it fires when any one fails, including a job cancelled because its
    dependency never ran. Returns None -- queueing nothing -- when every dep is
    None, so a pipeline with all its stages disabled leaves no orphan sentinel.

    `name` is the job-name suffix and defaults to `<proc_type>-failed`. It is a
    parameter because a sentinel is named for what it *covers*, not for the
    proc_type it reports: `spec-failed` and `pgs-failed` span a whole stage,
    both transfers included, while `submit_recon_chain`'s spans only the recon
    jobs -- the uber submitter's transfers report no proc_type at all -- so that
    one stays `recon-failed`.

    `if_unreported` is what stops it overwriting a note a job did manage to
    write: it runs last, so an unconditional write would replace
    "archive: transfer failed" with its own generic text.

    --kill-on-invalid-dep=yes deletes it once the pipeline succeeds and the
    dependency can no longer be satisfied; SLURM reports that under
    INVALID_DEPEND, which is deliberately not in --mail-type, so a clean run
    stays quiet. This is also the one job of a pipeline that carries
    --mail-type: the stage jobs are silent so a failure sends one mail.
    """
    deps = list(deps)
    if not any(i is not None for i in deps):
        return None
    return submit([
        *_job_args(uber_job_id, name or f'{proc_type.lower()}-failed',
                   cpu_job_args, log_dir),
        *_dependency('afternotok', deps, separator='?'),
        '--kill-on-invalid-dep=yes',
        '--time=00:05:00',
        'hercdb_status.py', proc_type, 'failed',
        *(['--if-unreported'] if if_unreported else []),
        *(['--notes', notes] if notes else []),
    ])


class StageQueue:
    """Queues one pipeline's jobs, printing the plan table as it goes.

    Holds the four things every stage submission needs: the uber job id, the CPU
    allocation args, the id log (None on a dry run), and the log directory. A class
    rather than a closure so it can be handed to the other submitters without
    capturing a whole `queue_pipeline` frame. `log_dir` is passed in rather than read
    off a module constant because it is per-cluster.

    Shared by all the submitters, so the job-name convention, log destination,
    dry-run placeholder, id log and plan-table column widths are the same in each.

    `gpu_gres` is the profile's, and only its name is used: to ask for zero GPUs
    on a transfer job, since a CPU partition may still be made of GPU nodes.
    """

    def __init__(self, uber_job_id, cpu_job_args, id_log, dry_run, log_dir,
                 gpu_gres=None):
        self.uber_job_id = uber_job_id
        self.cpu_job_args = list(cpu_job_args)
        self.id_log = id_log
        self.dry_run = dry_run
        self.log_dir = log_dir
        self.gpu_gres = gpu_gres

    def transfer_alloc(self):
        """The allocation for a `pipeline_transfer.py` job: one core, a little
        memory, no GPU. Globus moves the data; the job only waits on it."""
        args = ['--cpus-per-task=1', f'--mem={TRANSFER_MEM}']
        if self.gpu_gres:
            args.append(f'--gres={self.gpu_gres.rsplit(":", 1)[0]}:0')
        return args

    def submit(self, args):
        """Queue one job, or fake it on a dry run, logging the id either way."""
        if self.dry_run:
            return '######'
        job_id, _ = sbatch(args)
        self.id_log.write(f'{job_id}\n')
        return job_id

    def stage(self, name, label, cmd, deps=(), enabled=True, out_name=''):
        """Queue one stage job and print its row of the plan table.

        `name` is both the job-name suffix and the key into `common.STAGE_RESOURCES`,
        so a stage's wall time, CPU count and memory come from the table rather than
        this call site.
        A `pipeline_transfer.py` job takes `transfer_alloc()` instead of the
        table's CPU count, whichever stage it is.

        A disabled stage queues nothing and prints a blank id, which is how the table
        shows that the dataset on that row is being reused rather than produced. `deps`
        may contain None -- a stage that isn't running has no id -- and `_dependency`
        drops those.
        """
        job_id = None
        if enabled:
            res = STAGE_RESOURCES[name]
            cpus = res.get('cpus')
            alloc = (self.transfer_alloc() if cmd[0] == 'pipeline_transfer.py'
                     else [f'--cpus-per-task={cpus}'] if cpus else [])
            job_id = self.submit([
                *_job_args(self.uber_job_id, name, self.cpu_job_args,
                           self.log_dir),
                *_dependency('afterok', deps),
                # Without this a stage whose upstream failed sits PENDING with
                # DependencyNeverSatisfied indefinitely (this site does not set
                # kill_invalid_depend globally). Harmless interactively -- an
                # operator notices and cancels -- but unattended those zombies
                # accumulate, and anything counting `uber-*` jobs in squeue to
                # decide how much is in flight would fill its quota with them and
                # quietly stop submitting.
                '--kill-on-invalid-dep=yes',
                *alloc,
                f'--time={res["time"]}',
                *cmd,
            ])
        print(f'{"" if job_id is None else job_id: <10}{label: <32}{out_name}')
        return job_id


def print_recon_plan(plan, stage_ids, out_name, use_gpu):
    """Print one plan-table row per recon stage job.

    `submit_recon_chain` deliberately prints nothing -- it is given a `submit`
    callable and has no opinion about the table -- so every caller that queues a
    chain needs these rows. Shared rather than copied so the column widths stay
    the same as `StageQueue.stage`'s, which is what makes the table a table.

    Only the last stage names the dataset, because it is the one that publishes
    it. The sentinel row is the caller's to print: what it covers, and therefore
    what it should be labelled, differs between callers.
    """
    g = ' [G]' if use_gpu else ''
    final_stage = plan[-1][0].name
    for stage, _first, _last in plan:
        gpu_tag = g if stage.gpu else ''
        label = f'3D reconstruction [{stage.name}]{gpu_tag}'
        name = out_name if stage.name == final_stage else ''
        print(f'{stage_ids[stage.name]: <10}{label: <32}{name}')


def submit_recon_chain(submit, uber_job_id, plan, recon_args, upstream_deps,
                       cpu_job_args, gpu_job_args, log_dir, sentinel=True):
    """Queue one recon job per stage, chained, plus a failure sentinel by default.

    `submit` takes an sbatch argument list and returns the new job's id, so the
    caller owns dry-run handling and the job-id log. `plan` comes from
    `pipeline_recon.recon_stage_plan()`; `recon_args` is the pipeline_recon.py
    command line every stage shares, minus --stage.

    Returns `(stage_ids, sentinel_id)`. The last stage's id is the one downstream
    stages depend on: it is the job that publishes the dataset.

    `sentinel=False` returns `(stage_ids, None)` and queues no sentinel, for a
    caller whose PGS stage is wider than this chain. A recon-only submitter's
    staging and archive transfers *do* report PGS, so all of its jobs are one
    stage and only a sentinel covering every one of them closes the hard-kill
    hole -- but this function cannot queue that sentinel, because the archive
    job is queued after it returns. Such a caller suppresses this one and calls
    `submit_failure_sentinel` itself once it has all the ids.
    """
    stage_ids = {}
    deps = list(upstream_deps)
    for stage, _first, _last in plan:
        alloc = gpu_job_args if stage.gpu else cpu_job_args
        job_id = submit([
            *_job_args(uber_job_id, f'recon-{stage.name}', alloc, log_dir,
                       mail=False),
            *_dependency('afterok', deps),
            # Same reason as StageQueue.stage: without it a stage whose upstream
            # failed sits PENDING with DependencyNeverSatisfied indefinitely. One
            # failed chain strands up to four of these, so unattended they
            # accumulate faster here than anywhere else.
            '--kill-on-invalid-dep=yes',
            f'--cpus-per-task={stage.cpus}',
            f'--mem={stage.mem}',
            f'--time={stage.time}',
            'pipeline_recon.py',
            '--stage', stage.name,
            *recon_args,
        ])
        stage_ids[stage.name] = job_id
        deps = [job_id]

    # Failure sentinel. An OOM-killed stage job reports nothing (it never runs
    # Python again), and every job after it is cancelled for
    # DependencyNeverSatisfied -- so without this, a failed reconstruction
    # leaves its hercdb Process at `submitted` forever and nobody is mailed.
    #
    # Named `recon-failed` rather than `pgs-failed` because it covers only these
    # jobs: this caller's transfers report no proc_type (see _transfer_args), so
    # they are not part of the PGS stage the way a stage submitter's are.
    sentinel_id = None
    if sentinel:
        sentinel_id = submit_failure_sentinel(
            submit, uber_job_id, 'PGS', stage_ids.values(), cpu_job_args,
            log_dir, name='recon-failed', notes=HARD_KILL_NOTE,
            if_unreported=True)
    return stage_ids, sentinel_id


def queue_pipeline(pipeline_name, pgs, spec, group_title, item_title,
                   object_name=None, use_gpu=True, dry_run=False,
                   cpu_partition=None, gpu_partition=None, artifact_uuid=None,
                   record=True, layout=None, **kwargs):
    # `object_name` shadows the module-level object_name() for the body of this
    # function. It has to: the parameter name is the config key, and configs are
    # splatted in as **p. Nothing here needs the function -- a tray record is not
    # in scope by this point.
    #
    # Backstop gate (Phase 1): both submitters resolve this in
    # pipeline_from_config() and resubmit_uber_pipeline.py after every edit, so
    # reaching here unresolved means a direct or programmatic caller. Raising is
    # safe -- nothing has been queued and no id log is open yet.
    object_name = _require_object_name(object_name, group_title)

    # The cluster this run submits against, as a value: every account,
    # partition, gres, container and absolute path below comes off it, so one
    # pipeline cannot end up half on one cluster and half on another. main()
    # resolves it from --cluster and passes it down; the fallback resolves the
    # same way `main()` would, for a direct or programmatic caller.
    if layout is None:
        profile = cluster.load_profile()
        cluster.export_cluster(profile)
        layout = Layout(profile)
    profile = layout.profile
    data_dir = layout.data_dir

    if cpu_partition is None:
        cpu_partition = profile.cpu_partition
    if gpu_partition is None:
        gpu_partition = profile.gpu_partition

    # Allocation args for the recon chain's two CUDA jobs: densify and refine.
    # Both run OpenMVS binaries that a CUDA build of the container links against
    # libcuda, so they need a node with a driver -- refine's first split run
    # died on `libcuda.so.1: cannot open shared object file`. The rest of the
    # chain is CPU-only, so --no-gpu moves only those two onto the CPU account
    # and partition rather than the whole reconstruction.
    gpu_enabled_job_args = [
        '-A', profile.gpu_account if use_gpu else profile.cpu_account,
        '-p', gpu_partition if use_gpu else cpu_partition,
    ]
    if use_gpu:
        gpu_enabled_job_args.append(f'--gres={profile.gpu_gres}')

    # CPU-only jobs (transfer/spectral/registration/webify/archive) run on the
    # CPU account and partition. The account was previously fixed by the
    # #SBATCH -A header in each script; it's now passed explicitly so it tracks
    # the active cluster profile.
    cpu_job_args = ['-A', profile.cpu_account, '-p', cpu_partition]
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
    config = {
        'pipeline_name': pipeline_name,
        'object_name': object_name,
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
        config['stages'] = default_stages()

    # determine the stages we're going to queue
    run_staging = config['stages']['staging']['enabled']
    run_pgs = config['stages']['pgs']['enabled']
    run_spec = config['stages']['spec']['enabled']
    run_reg = config['stages']['reg']['enabled']
    run_prep = config['stages']['prep']['enabled']
    run_archive = config['stages']['archive']['enabled']

    # Published dataset paths, relative to the data root. One string addresses a
    # dataset everywhere -- under the data dir on the cluster, under the collection's
    # basedir on the archive, in the saved config, in metadata.json's
    # parents[].path and in hercdb -- because the two trees mirror each other.
    #
    # This is also the authoritative location: it is passed to the stage job as
    # --processed-root, rather than both sides independently composing a path from
    # the same constant and agreeing by luck.
    def out_path(stage, type_name, suffix, label, enabled):
        """Where this stage's dataset is, whether we are about to produce it or not.

        A running stage gets a fresh timestamped path under the object. A disabled one
        reuses what the config names, **verbatim**: the saved path is the one that run
        actually published to, which is the entire reason old flat datasets and new
        object-scoped ones coexist with no migration and no fallback probing.

        Do NOT reintroduce deriving a location from a bare dataset name -- it silently
        re-points every pre-object-layout config at a directory that does not exist. The
        legacy `*_out_name` branch below is the one exception.
        """
        fresh = processed_rel_dir(object_name, type_name) / \
            f'{pipeline_name}_{suffix}_{ts}'
        if enabled:
            return fresh
        if f'{stage}_out_path' in kwargs.keys():
            return Path(kwargs[f'{stage}_out_path'])
        if f'{stage}_out_name' in kwargs.keys():
            return REL_PROCESSED_DIR / type_name / kwargs[f'{stage}_out_name']
        print_fmt(HTML(f'<ansired>ERROR: {label} stage disabled but did not '
                       f'provide an existing processed dataset</ansired>'))
        if not dry_run:
            sys.exit(1)
        return fresh

    pgs_out_path = out_path('pgs', PROCESSED_TYPE_PGS, 'recon', 'PGS', run_pgs)
    spec_out_path = out_path('spec', PROCESSED_TYPE_SPEC, 'spec', 'Spectral',
                             run_spec)
    reg_out_path = out_path('reg', PROCESSED_TYPE_REG, 'reg', 'Registration',
                            run_reg)
    prep_out_path = out_path('prep', PROCESSED_TYPE_WEB, 'webify', 'Web prep',
                             run_prep)

    # Each output's UUID, minted here rather than by its job so hercdb has it from
    # submission on. Only used for the stages this run produces.
    pgs_uuid, spec_uuid, reg_uuid, prep_uuid = (
        pipeline_meta.new_dataset_uuid() for _ in range(4))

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
    containers_dir = profile.containers_dir
    if run_pgs or run_reg:
        pgs_recon_c = _resolve_stage_container('pgs-recon', containers_dir,
                                               dry_run)
        rt_c = _resolve_stage_container('registration-toolkit', containers_dir,
                                        dry_run)
    if run_reg:
        # The camera file the REG stage reads, checked here for the same reason
        # and reported the same way: it is deployed to the cluster's configs dir
        # rather than shipped with the code, and a cluster it was never copied to
        # would otherwise take the recon and spectral stages first and then fail.
        problem = pipeline_registration.camera_file_problem(profile)
        if problem is not None:
            if dry_run:
                print_fmt(HTML(f'<ansiyellow>WARNING: {escape(problem)} '
                               f'(dry run: continuing)</ansiyellow>'))
            else:
                print_fmt(HTML(f'<ansired>ERROR: {escape(problem)}</ansired>'))
                sys.exit(1)

    if run_spec:
        spec_an_c = _resolve_stage_container('spectral-analysis',
                                             containers_dir, dry_run)
    if run_prep:
        prep_c = _resolve_stage_container('preppy', containers_dir, dry_run)

    # Resolve the recon stage jobs up front, for the same reason as the
    # containers: the operator's extra recon flags decide the pipeline shape,
    # and therefore which stage jobs exist at all. A flag that can't be read
    # that way has to fail here, not in the third job of a chain.
    recon_plan = None
    if run_pgs:
        try:
            shape = pipeline_recon.recon_shape(
                config['stages']['pgs']['flags'])
        except ValueError as e:
            print_fmt(HTML(f'<ansired>ERROR: PGS stage flags: '
                           f'{escape(str(e))}</ansired>'))
            if not dry_run:
                sys.exit(1)
            shape = pipeline_recon.ReconShape(
                pipeline_recon.MVS_DENSIFY_DEFAULT,
                pipeline_recon.MVS_COARSEN_DEFAULT,
                pipeline_recon.MVS_REFINE_DEFAULT,
                bool(pipeline_recon.DECIMATE_MAX_ERROR_CM))
        recon_plan = pipeline_recon.recon_stage_plan(*shape)

    # Job id log. Opened only once the checks above (stage output names,
    # container resolution) can no longer bail out, so a run that stops before
    # queueing anything doesn't leave an empty <uber-job-id>.id in the shared dir.
    id_log = None
    if not dry_run:
        id_log = (layout.shared_dir / f'{uber_job_id}.id').open('w')

    queue = StageQueue(uber_job_id, cpu_job_args, id_log, dry_run,
                       layout.log_dir,
                       gpu_gres=profile.gpu_gres)

    # Stage data: always the raw inputs, plus any pre-processed dataset this run
    # is reusing rather than generating. Webify output is ignored -- nothing
    # depends on the last stage. These are already relative to the data root,
    # which is what a transfer item is on either endpoint.
    data_paths = [str(raw_dataset_path(pgs['path'], REL_RAW_DIR_PGS)),
                  str(raw_dataset_path(spec['path'], REL_RAW_DIR_SPEC))]
    data_paths.extend(str(path) for is_enabled, path in (
        (run_pgs, pgs_out_path),
        (run_spec, spec_out_path),
        (run_reg, reg_out_path)) if not is_enabled)

    tx_id = queue.stage(
        'stage', 'Staging transfer',
        _transfer_args(profile.stage_endpoint, profile.cluster_endpoint,
                       f'Data staging ({uber_job_id})', data_paths),
        enabled=run_staging)

    # Queue the 3D recon jobs: one per stage, each sized for the stages it runs,
    # chained so the next starts only if the previous one succeeded. pgs_id is
    # the last stage's id -- the job that publishes the dataset -- so everything
    # downstream depends on it and it is the id recorded for the PGS process.
    pgs_raw_path = data_dir / raw_dataset_path(pgs['path'], REL_RAW_DIR_PGS)
    pgs_id = None
    config['pgs_out_path'] = str(pgs_out_path)
    if run_pgs:
        stage_ids, sentinel_id = submit_recon_chain(
            queue.submit, uber_job_id, recon_plan,
            recon_args=[
                '-i', str(pgs_raw_path),
                # --processed-root and -n rather than one path: `job_name` is also
                # the working directory's name and the stem of every file inside
                # the dataset ({name}.obj, {name}_depth.tif, ...).
                '--processed-root', str(data_dir / pgs_out_path.parent),
                '-n', pgs_out_path.name,
                '--dataset-uuid', pgs_uuid,
                '--pgs-container', str(pgs_recon_c),
                '--rt-container', str(rt_c),
                *config['stages']['pgs']['flags'],
            ],
            upstream_deps=[tx_id] if run_staging else [],
            cpu_job_args=cpu_job_args,
            gpu_job_args=gpu_enabled_job_args,
            log_dir=layout.log_dir)
        final_stage = recon_plan[-1][0].name
        pgs_id = stage_ids[final_stage]

        print_recon_plan(recon_plan, stage_ids, pgs_out_path.name, use_gpu)
        print(f'{sentinel_id: <10}{"3D reconstruction [failed]": <32}')
    else:
        print(f'{"": <10}{f"3D reconstruction{g}": <32}{pgs_out_path.name}')

    # Queue spectral enhancement job
    spec_raw_path = data_dir / raw_dataset_path(spec['path'], REL_RAW_DIR_SPEC)
    config['spec_out_path'] = str(spec_out_path)
    spec_id = queue.stage(
        'spec', 'Spectral enhancement',
        ['pipeline_spectral.py',
         '-i', str(spec_raw_path),
         '--processed-root', str(data_dir / spec_out_path.parent),
         '-n', spec_out_path.name,
         '--dataset-uuid', spec_uuid,
         '--spec-an-container', str(spec_an_c),
         *config['stages']['spec']['flags']],
        deps=[tx_id], enabled=run_spec, out_name=spec_out_path.name)

    # Queue registration job
    config['reg_out_path'] = str(reg_out_path)
    reg_id = queue.stage(
        'reg', '2D->3D registration',
        ['pipeline_registration.py',
         '--pgs-dir', str(data_dir / pgs_out_path),
         '--spec-dir', str(data_dir / spec_out_path),
         '--processed-root', str(data_dir / reg_out_path.parent),
         '--name', reg_out_path.name,
         '--dataset-uuid', reg_uuid,
         '--output-stem', pipeline_name,
         '--pgs-container', str(pgs_recon_c),
         '--rt-container', str(rt_c),
         *config['stages']['reg']['flags']],
        deps=[tx_id, pgs_id, spec_id], enabled=run_reg,
        out_name=reg_out_path.name)

    # Queue webify prep job
    config['prep_out_path'] = str(prep_out_path)
    prep_id = queue.stage(
        'webify', 'Web prep',
        ['pipeline_webify.py',
         '--spec-dir', str(data_dir / spec_out_path),
         '--reg-dir', str(data_dir / reg_out_path),
         '--pgs-dir', str(data_dir / pgs_out_path),
         '--processed-root', str(data_dir / prep_out_path.parent),
         '--name', prep_out_path.name,
         '--dataset-uuid', prep_uuid,
         '--group-title', group_title,
         '--item-title', item_title,
         '--prep-container', str(prep_c),
         *config['stages']['prep']['flags']],
        deps=[tx_id, pgs_id, spec_id, reg_id], enabled=run_prep,
        out_name=prep_out_path.name)

    # Data archive jobs
    for job_id, dataset_path, msg in (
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
            archive_id = queue.submit([
                *_job_args(uber_job_id, 'archive', cpu_job_args,
                           layout.log_dir),
                *_dependency('afterok', [job_id]),
                *queue.transfer_alloc(),
                f'--time={STAGE_RESOURCES["archive"]["time"]}',
                *_transfer_args(profile.cluster_endpoint,
                                profile.archive_endpoint,
                                f'{msg} ({uber_job_id})', [dataset_path]),
            ])
        print(f'{"" if archive_id is None else archive_id: <10}{msg}')

    if not dry_run:
        id_log.close()

    # Record the submitted pipeline + processes in hercdb. Off by default under
    # --dry-run, but callers can opt in to verify the write path before a real
    # submission, in which case the placeholder slurm ids printed above are what gets
    # recorded. Stages go in dependency order.
    #
    # Output paths are data-root-relative, matching the config and metadata.json's
    # parents[].path; raw *input* paths stay exactly as hercdb recorded them (see
    # common.raw_dataset_path) or the lookup misses. REG/WEB's input lists are string
    # keys into their upstream processes' recorded output paths, so a
    # pre-object-layout dataset reused across pipelines logs "missing input dataset
    # or upstream output". Accepted: the database is still WIP.
    if record:
        stages_to_record = []
        if run_pgs:
            stages_to_record.append(
                ('PGS', [pgs['path']], str(pgs_out_path), pgs_id, pgs_uuid))
        if run_spec:
            stages_to_record.append(
                ('SPEC', [spec['path']], str(spec_out_path), spec_id,
                 spec_uuid))
        if run_reg:
            stages_to_record.append(
                ('REG', [str(pgs_out_path), str(spec_out_path)],
                 str(reg_out_path), reg_id, reg_uuid))
        if run_prep:
            stages_to_record.append(
                ('WEB', [str(reg_out_path)], str(prep_out_path), prep_id,
                 prep_uuid))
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

    # Resolve the cluster once, up front, and pin it so the queued worker jobs
    # inherit the same one via --export=ALL. --cluster wins, then $EL_CLUSTER,
    # then the config's active key. Everything per-cluster below -- accounts,
    # partitions, gres, containers, every absolute path -- is read off this
    # profile and its layout, so there is nothing left that could still be
    # answering for a different cluster.
    profile = cluster.load_profile(args.cluster)
    cluster.export_cluster(profile)
    layout = Layout(profile)
    print(f'Cluster: {profile.name}')

    hercdb_version = check_hercdb_version()
    print(f'Using educelab-hercdb {hercdb_version}.')

    print(f'Connecting to database ({args.backend} backend)...')
    set_backend(make_backend(args))

    # Let the stage jobs know which hercdb to report status to (never the token).
    export_client_env(args)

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
        layout.log_dir.mkdir(parents=True, exist_ok=True)
        layout.shared_dir.mkdir(parents=True, exist_ok=True)

    # Whether to record in hercdb. Unset (None) means "use the default for this
    # kind of run": on for a real submission, off for a dry run -- a dry run
    # should have no side effects, and records written with placeholder slurm ids
    # can only be removed by an admin running el-hercdb-pipeline-cleanup.
    # Explicitly passing --record-pipeline with --dry-run still writes them, so
    # the write path can be verified before a real submission.
    record = args.record_pipeline
    if record is None:
        record = not args.dry_run

    run_batch(
        pipelines,
        lambda p: queue_pipeline(**p,
                                 use_gpu=args.gpu,
                                 dry_run=args.dry_run,
                                 cpu_partition=args.cpu_partition,
                                 gpu_partition=args.gpu_partition,
                                 record=record,
                                 layout=layout),
        shared_dir=layout.shared_dir,
        list_pipeline_ids=args.list_pipeline_ids,
        save_configs=save_configs, cfgs_path=cfgs_path)


if __name__ == '__main__':
    # Ctrl-C at any prompt, and Ctrl-D at a text one, unwind to here. Both are
    # the operator saying "stop", so neither is worth a traceback. Anything
    # already queued has been reported by the finally block in main().
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print()
        print('Cancelled.')
        sys.exit(0)
