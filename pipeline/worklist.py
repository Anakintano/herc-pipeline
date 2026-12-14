"""A work-list for pipelines whose inputs are other pipelines' outputs.

REG and WEB consume published datasets, not raw scans. hercdb (0.3.12, #66)
builds their work-list server-side: `get_unprocessed_datasets('REG' | 'WEB')`
lists the artifacts whose every input type has a usable dataset and whose own
output type has none, one row per artifact, in one call.

That replaced the version built here, which asked hercdb for every artifact's
datasets one request at a time: about 6,000 requests per tick at 3,500
artifacts, every ten minutes. Their log lines filled the hercdb server's disk on
2026-10-23. The rules did not change in the move -- on the dev graph the server's
REG list matched the old one field for field -- so the dataset picked per input
is still the one the interactive submitter's picker puts at the top of its list.

Rows come back in the shape `autoqueue`'s helpers already read -- the same keys
hercdb's raw-scan work-list returns -- so `order_candidates()`, `select()` and
`as_tray()` work on them unchanged, plus a `paths` dict carrying one path per
input.

`newest_usable()` stays here for `deploy_autoqueue`, which still picks per
artifact.
"""
from natsort import natsorted

from common import dataset_is_usable


def newest_usable(datasets):
    """The dataset `select_dataset()` would have put first, or None.

    Newest-first by path rather than by date: these are timestamped output
    directories (`<name>_<suffix>_<ts>`), so the path *is* the chronology, and
    natsort is what keeps `_9` before `_10`.
    """
    datasets = natsorted(datasets or [], reverse=True,
                         key=lambda ds: ds.get('path') or '')
    for ds in datasets:
        if dataset_is_usable(ds):
            return ds
    return None


def candidates(kind, backend) -> list:
    """Rows for a pipeline whose inputs are other pipelines' outputs.

    One row per ready artifact, carrying a path per InputSpec in `kind.inputs`
    under `paths`, with `path` the first input's: the identity `select()`
    throttles and the ledger records, and what `--retry <path>` takes.

    Raises if a row's input keys are not `kind.inputs`' keys. hercdb names them
    in its own table, so a server that disagreed with `pipelines.py` would
    otherwise surface as a KeyError mid-submission, after part of a tick had
    been queued.
    """
    rows = backend.get_unprocessed_datasets(kind.proc_type) or []
    expected = {spec.key for spec in kind.inputs}
    for row in rows:
        got = set(row.get('paths') or {})
        if got != expected:
            raise ValueError(
                f"hercdb's {kind.proc_type} work-list names inputs {sorted(got)}, "
                f"but pipelines.{kind.proc_type} declares {sorted(expected)}")
    return rows
