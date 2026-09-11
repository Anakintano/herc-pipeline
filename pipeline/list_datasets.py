"""List the raw datasets hercdb has recorded under one or more P.Herc. numbers.

A read-only companion to the submit drivers, for "what has been scanned for this
P.Herc.?" and, more often, "why isn't my scan showing up in the submitter?". It
therefore *shows* incomplete and pathless records rather than hiding them the
way ``select_dataset()`` does; ``--complete-only`` reproduces the submitter's
view.

Deliberately narrower: one backend call per P.Herc.
(``get_all_datasets_for_pherc``) rather than the submitter's
subdivisions-plus-per-tray walk, so a tray with no datasets does not appear at
all; paths are printed exactly as hercdb recorded them, keeping this script out
of the TEMPORARY ``raw_dataset_path()`` shim in common.py; and no ``--cluster``,
since nothing here touches the filesystem, Slurm or Globus.

See README.md's "Listing datasets".
"""
import argparse
import json
import sys

from natsort import natsorted
from prompt_toolkit import print_formatted_text as print_fmt, HTML, prompt
from prompt_toolkit.validation import Validator

from _hercdb_compat import check_hercdb_version
from common import (dataset_status, record_name, record_sort,
                    setup_logging)
from hercdb_backend import make_backend, add_backend_args

# Dataset types, keyed by the short name --type takes. The values are hercdb
# node labels, which is what a dataset record's `type` field holds -- note that
# flatbeds are labelled FlatbedScanDataset, not FlatbedScan (see the DatasetType
# name-vs-value note in hercdb_backend.py). Iteration order is the order type
# groups are printed in: the two the pipeline consumes first.
DS_TYPES = {
    'pgs': 'PGSRaw',
    'spectral': 'SpectralRaw',
    'flatbed': 'FlatbedScanDataset',
}

# The scan-completeness counters hercdb records, with the words to report them
# in. The loader always SETs these (a legitimate 0 is stored), so a missing key
# means an older record rather than a clean scan.
_COUNT_LABELS = (
    ('missing_files', 'missing'),
    ('zero_byte_files', 'zero-byte'),
    ('short_files', 'short'),
    ('bad_format_files', 'bad-format'),
)

# Exit codes. EXIT_ERROR exits immediately, so the only ordering that matters is
# max(EXIT_OK, EXIT_NOT_FOUND) over several P.Herc. numbers: one miss in a batch
# makes the whole run a miss.
EXIT_OK = 0
EXIT_ERROR = 1
EXIT_NOT_FOUND = 2

# Where human-facing output goes. --json hands stdout to the document, so main()
# repoints this at stderr in that mode; every message in this module goes
# through emit() rather than print() so that switch is total.
_STREAM = sys.stdout


def emit(*args, **kwargs):
    """print() to the stream reserved for human-facing output."""
    kwargs.setdefault('file', _STREAM)
    print(*args, **kwargs)


def dataset_type(ds):
    """A dataset's hercdb label, normalized to a string for grouping/sorting."""
    return ds.get('type') or ''


def status_detail(ds):
    """One line explaining a non-ok status, or '' if there's nothing to add."""
    bits = []
    complete = ds.get('complete')
    if complete is None:
        bits.append('completeness not recorded')
    elif str(complete) != 'True':
        bits.append(f'complete={complete}')
    for key, label in _COUNT_LABELS:
        count = ds.get(key)
        if count:
            bits.append(f'{count} {label}')
    return ', '.join(bits)


def dataset_date(ds):
    """Best available date as ``YYYY-MM-DD``, or ``?`` if neither is recorded.

    Prefers the scan's end over its start. These arrive as stringified Neo4j
    datetimes (``2024-06-12T14:33:00...``), so the date is the leading field.
    """
    raw = ds.get('date_end') or ds.get('date_start')
    if not raw:
        return '?'
    return str(raw).replace(' ', 'T').split('T')[0] or '?'


def _dataset_sort_key(ds):
    """Newest first by date, natural path order as the tiebreak.

    Used with ``reverse=True``, so a record with no date sorts last (''), and
    undated flatbed paths -- which are not date-prefixed the way raw PGS and
    spectral paths are -- still land in a sensible order within their group.
    """
    return (str(ds.get('date_end') or ds.get('date_start') or ''),
            ds.get('path') or '')


def filter_datasets(artifacts, types, complete_only):
    """Apply --type/--complete-only. Returns ``(artifacts, n_hidden)``.

    Artifacts left with no datasets are dropped. Only --complete-only
    contributes to ``n_hidden``: a type the caller filtered out was never
    something they were told about and then denied.
    """
    kept_artifacts = []
    hidden = 0
    for artifact in artifacts:
        kept = []
        for ds in artifact.get('datasets') or []:
            if types and dataset_type(ds) not in types:
                continue
            if complete_only and dataset_status(ds) != 'ok':
                hidden += 1
                continue
            kept.append(ds)
        if kept:
            kept_artifacts.append({**artifact, 'datasets': kept})
    return kept_artifacts, hidden


def resolve_pherc(backend, name, interactive):
    """Fuzzy-resolve a name that matched no P.Herc., returning a displayName.

    Mirrors ``submit_uber_pipeline.resolve_pherc``, with the backend passed in
    and one behavioural difference: the ranked candidates are always printed --
    they are the whole point of the message -- but the picker only opens when
    there is someone at a terminal to answer it. Piped or redirected, this
    prints the list and returns None, so a script gets an exit code instead of a
    prompt it can never answer.
    """
    candidates = backend.resolve(name)
    if not candidates:
        emit(f'No P.Herc. matching {name!r}.')
        return None
    emit(f'No exact match for {name!r}. Closest matches:')
    pad = 3
    for i, c in enumerate(candidates):
        emit(f'{i + 1: {pad}}) {c["displayName"]} (score {c["score"]})')
    if not interactive:
        emit('Re-run with one of these names.')
        return None
    emit(f'{0: {pad}}) None of these')
    validator = Validator.from_callable(
        lambda s: s.isdigit() and 0 <= int(s) <= len(candidates),
        error_message='Value not in range.')
    idx = int(prompt(f'Select P.Herc. [0-{len(candidates)}]: ',
                     validator=validator, default='1'))
    if idx == 0:
        return None
    return candidates[idx - 1]['displayName']


def fetch_pherc(backend, pherc, interactive, allow_resolve=True):
    """Look up one P.Herc. Returns ``(exit_code, resolved_name, artifacts)``.

    An empty result is ambiguous -- hercdb's dataset query returns nothing both for
    an unknown P.Herc. and for a real one never scanned. ``get_subdivisions`` tells
    the two apart, so the fuzzy-resolve prompt fires only on a name that isn't real.
    ``allow_resolve`` bounds that retry to one round, matching the submitter.
    """
    artifacts = backend.get_all_datasets_for_pherc(pherc)
    if artifacts:
        return EXIT_OK, pherc, artifacts

    subs = backend.get_subdivisions(pherc)
    if subs is not None:
        name = subs['pherc']['displayName']
        emit(f'P.Herc. {name}: no datasets recorded.')
        return EXIT_OK, name, []

    if not allow_resolve:
        emit(f'No P.Herc. matching {pherc!r}.')
        return EXIT_NOT_FOUND, pherc, []

    chosen = resolve_pherc(backend, pherc, interactive)
    if chosen is None:
        return EXIT_NOT_FOUND, pherc, []
    emit()
    return fetch_pherc(backend, chosen, interactive, allow_resolve=False)


def print_artifacts(artifacts, hidden):
    """Print one block per tray: trays natsorted, then grouped by dataset type."""
    for n, artifact in enumerate(natsorted(artifacts, key=record_sort)):
        if n:
            emit()
        emit(record_name(artifact))
        datasets = artifact['datasets']
        # Known types first, in pipeline order; anything hercdb grows later is
        # still printed rather than silently dropped.
        seen = {dataset_type(d) for d in datasets}
        order = [t for t in DS_TYPES.values() if t in seen]
        order += natsorted(seen - set(DS_TYPES.values()))
        for ds_type in order:
            emit(f'  {ds_type or "(untyped)"}')
            rows = [d for d in datasets if dataset_type(d) == ds_type]
            for ds in natsorted(rows, key=_dataset_sort_key, reverse=True):
                # A dataset can hang off a UUID that this artifact's UUID
                # replaced; hercdb pools those in, so flag them rather than let
                # a scan on a retired UUID read as a current one.
                predecessor = (ds.get('belongs_to_uuid')
                               and ds['belongs_to_uuid'] != artifact.get('uuid'))
                tag = ' (predecessor)' if predecessor else ''
                status = dataset_status(ds)
                path = ds.get('path') or '---'
                short_uuid = str(ds.get('uuid', ''))[:8]
                emit(f'    {status: <12}{dataset_date(ds): <12}{path}  '
                     f'[{short_uuid}]{tag}')
                if status != 'ok':
                    detail = status_detail(ds)
                    if detail:
                        # Align under the path column: 4 indent + 12 status + 12 date.
                        emit(f'{"": <28}{detail}')
    if hidden:
        # Unindented: this counts the whole P.Herc., not the last tray printed.
        emit(f'\n({hidden} incomplete/unusable dataset(s) hidden)')


def main():
    # See submit_uber_pipeline.main(): keeps plain print() output in order with
    # the print_fmt() warnings when stdout is piped or redirected.
    sys.stdout.reconfigure(line_buffering=True)

    parser = argparse.ArgumentParser(
        description='List the raw datasets hercdb has recorded for one or '
                    'more P.Herc. numbers.')
    parser.add_argument('pherc', nargs='*', metavar='PHERC',
                        help='P.Herc. number(s) to list. With none given, '
                             'prompts for one.')
    parser.add_argument('--type', action='append', dest='types',
                        choices=sorted(DS_TYPES),
                        help='Only list datasets of this type (repeatable; '
                             'default: all).')
    parser.add_argument('--complete-only', action='store_true',
                        help='Hide incomplete/pathless datasets, showing only '
                             'what submit_uber_pipeline.py would offer.')
    parser.add_argument('--json', action='store_true',
                        help='Write the matching dataset records to stdout as '
                             'JSON instead of a table; messages go to stderr.')
    parser.add_argument('--log-level',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR',
                                 'CRITICAL'], type=str.upper, default='INFO')
    add_backend_args(parser)
    args = parser.parse_args()
    setup_logging(args.log_level, exclude=['neo4j', 'asyncio', 'globus_sdk'])

    # --json owns stdout, so every human-facing line -- progress, warnings, the
    # fuzzy-match candidate list -- moves to stderr or it would corrupt the
    # document. For the same reason --json never prompts: there would be nothing
    # readable on stdout to prompt about.
    if args.json:
        global _STREAM
        _STREAM = sys.stderr
    interactive = sys.stdin.isatty() and not args.json

    emit(f'Using educelab-hercdb {check_hercdb_version()}.')
    emit(f'Connecting to database ({args.backend} backend)...')
    backend = make_backend(args)
    if not backend.check():
        print_fmt(HTML('<ansired>Connection failed.</ansired>'), file=_STREAM)
        sys.exit(EXIT_ERROR)

    numbers = args.pherc
    if not numbers:
        if not interactive:
            parser.error('no P.Herc. number given and stdin is not a terminal')
        numbers = [prompt('Enter P.Herc. number: ',
                          validator=Validator.from_callable(
                              lambda s: len(s) > 0,
                              error_message='No input provided'))]

    types = {DS_TYPES[t] for t in args.types} if args.types else None
    status = EXIT_OK
    payload = []
    for pherc in numbers:
        emit()
        code, name, artifacts = fetch_pherc(backend, pherc, interactive)
        status = max(status, code)
        artifacts, hidden = filter_datasets(artifacts, types,
                                            args.complete_only)
        if args.json:
            payload.append({'pherc': name, 'artifacts': artifacts})
        elif artifacts:
            print_artifacts(artifacts, hidden)
        elif code == EXIT_OK and (hidden or types):
            # The P.Herc. is real and has datasets; the filters removed them
            # all. Say so, rather than printing an empty block that reads like
            # nothing was ever scanned. (An unfiltered empty result has already
            # reported itself from fetch_pherc.)
            note = f'{hidden} incomplete/unusable hidden' if hidden \
                else 'none of the requested type(s)'
            emit(f'P.Herc. {name}: no datasets matched ({note}).')

    if args.json:
        json.dump(payload, sys.stdout, indent=2)
        sys.stdout.write('\n')

    sys.exit(status)


if __name__ == '__main__':
    # Matches the submit drivers: Ctrl-C at any prompt, and Ctrl-D at a text
    # one, are the operator saying "stop" and aren't worth a traceback. Nothing
    # here has side effects, so there is nothing to report on the way out.
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        emit()
        emit('Cancelled.')
        sys.exit(EXIT_OK)
