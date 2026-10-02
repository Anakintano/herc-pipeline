"""A work-list for pipelines whose inputs are other pipelines' outputs.

`hercdb.find_unprocessed_datasets()` backs the recon and spectral dispatchers,
but it takes `'PGS'` or `'SPEC'` and raises on anything else: it walks *raw*
scans hanging off an EduceLabID, and REG and WEB consume published datasets that
hang off a Pipeline instead. So this builds the equivalent list client-side.

It is Seth's own interactive picker, run without an operator. `select_dataset()`
asks `get_datasets_for_educelabid(uuid, ds_type)`, natsorts newest-first and
keeps what `common.dataset_is_usable()` accepts; `_newest_usable()` below makes
exactly that choice, so an unattended run queues the dataset a human would have
been shown at the top of the list.

Rows come back in the shape `autoqueue`'s helpers already read -- the same keys
hercdb's own work-list returns -- so `order_candidates()`, `select()` and
`as_tray()` work on them unchanged, plus a `paths` dict carrying one path per
input.

**This is N calls per tick, not one.** Each artifact costs a lookup per input
type plus one for its own output. At this corpus size that is fine, and REG/WEB
ticks can run less often than recon's because the jobs are quick. The fix, if it
ever gets slow, is a hercdb-side processed-input work-list -- deliberately not in
scope here, which is why the whole thing is one function: a server-side query can
replace the body without touching a caller.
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


def _newest_usable(backend, uuid, ds_type):
    return newest_usable(backend.get_datasets_for_educelabid(uuid, ds_type))


def _pipelines_by_artifact(backend):
    """Every pipeline hercdb knows, grouped by the artifact it runs for.

    Oldest first within each artifact, so the last Process seen is the most
    recent one -- what `last_status`/`last_notes` should report. `start_time` is
    absent on a pipeline with no processes yet; those sort first and carry no
    status to report anyway.
    """
    grouped = {}
    for pl in backend.get_pipelines() or []:
        uuid = pl.get('artifact_uuid')
        if uuid:
            grouped.setdefault(uuid, []).append(pl)
    for pls in grouped.values():
        pls.sort(key=lambda pl: pl.get('start_time') or '')
    return grouped


def _attempts(backend, proc_type, pipelines):
    """How many Processes of `proc_type` this artifact has, and the last one's
    outcome.

    Counts every Process whatever its status, which is what the retry cap wants:
    a run someone launched by hand sits at `submitted` for the life of the job,
    and counting it is what stops the dispatcher queueing a second one alongside
    it. Same rule as hercdb's `attempts` for the raw work-list.

    An unreadable pipeline is skipped rather than raised on. It undercounts,
    which risks a duplicate submission; raising would abandon the whole tick.
    """
    n, last_status, last_notes = 0, None, None
    for pl in pipelines:
        try:
            stages = backend.get_pipeline_stages(pl['pipeline_id']) or []
        except Exception as e:
            print(f"WARNING: could not read stages for "
                  f"{pl.get('pipeline_id')}: {e}")
            continue
        for stage in stages:
            if stage.get('proc_type') == proc_type:
                n += 1
                last_status = stage.get('status')
                last_notes = stage.get('notes')
    return n, last_status, last_notes


def candidates(kind, backend) -> list:
    """Rows for a pipeline whose inputs are other pipelines' outputs.

    One row per ready artifact, carrying a path per InputSpec in `kind.inputs`.
    An artifact is ready when every input type has a usable dataset and the
    pipeline's own output type does not yet -- the second half is what keeps a
    finished artifact off the list, standing in for the `completed` Process check
    hercdb's raw work-list does.

    Judging "done" by the output dataset rather than by a completed Process is
    deliberate: it is the same evidence the submitter's own picker would use, so
    a pipeline that recorded `completed` but published nothing usable stays on
    the list rather than being silently dropped.
    """
    rows = []
    for uuid, pipelines in _pipelines_by_artifact(backend).items():
        if _newest_usable(backend, uuid, kind.output_ds_type):
            continue

        paths, dates = {}, []
        for spec in kind.inputs:
            ds = _newest_usable(backend, uuid, spec.ds_type)
            if ds is None:
                break
            paths[spec.key] = ds['path']
            dates.append(ds.get('date_end') or '')
        else:
            # Artifacts, not scans, so the tray fields come from the UUID bridge
            # rather than riding along on the row. No P.Herc. number means no
            # output directory to publish under -- the same reason hercdb's raw
            # work-list drops scans whose EduceLabID resolves to no artifact.
            artifact = backend.get_artifact(uuid)
            if not artifact or not artifact.get('pherc'):
                continue

            attempts, last_status, last_notes = _attempts(
                backend, kind.proc_type, pipelines)
            rows.append({
                'uuid': uuid,
                'pherc': artifact['pherc'],
                'cornice': artifact.get('cornice'),
                'pezzo': artifact.get('pezzo'),
                # The identity `select()` throttles and the ledger records. The
                # first input's path rather than a synthetic id: it is stable
                # while that input is, reads as something a human can go and
                # look at, and `--retry <path>` takes the same spelling. If the
                # upstream is reprocessed the path moves and the retry cap
                # resets, which is the right answer -- new input, new attempt.
                'path': paths[kind.inputs[0].key],
                'paths': paths,
                'date_end': max(dates) if dates else '',
                'attempts': attempts,
                'last_status': last_status,
                'last_notes': last_notes,
            })
    return rows
