"""The parts of an unattended wrapper that do not depend on which pipeline.

Throttling, a ledger, a heartbeat, and knowing what is already in flight. This
is what a *dispatcher* needs -- the `*_autoqueue.py` + scrontab kind of wrapper.
A short hand-run wrapper imports none of it and does not have to: picking a set
of trays and calling `queue_pipeline` in a loop is a dozen lines.

Extracted from `spectral_autoqueue.py`, which now imports it back; that module's
tests are unchanged, which is the proof this was a move rather than a rewrite.
"""
import json
import subprocess as sp
import uuid
from datetime import datetime as dt, timezone as tz
from pathlib import Path

from natsort import natsorted

from common import record_sort
from submit_uber_pipeline import default_names, object_name


# Every job of a pipeline is named `<uber job id>-<stage>`; the id itself is
# `uber-` + 8 hex characters (submit_pipeline.queue_one).
_UBER_PREFIX = 'uber-'


def in_flight_pipeline_ids(include_stuck=False):
    """Uber job ids with at least one job still queued or running, from squeue.

    `include_stuck` also counts jobs held on `DependencyNeverSatisfied`, for a
    caller asking "does anything of this pipeline still exist?" rather than
    "is it using a slot?".

    `squeue` rather than hercdb because it is authoritative about the cluster: a
    Process sits at `submitted` from the moment it is recorded until a job
    reports back, so hercdb cannot distinguish "running" from "died without
    reporting". Counted as distinct pipelines, not jobs -- one pipeline is four
    jobs and the throttle is about pipelines.

    Returns **None** when squeue could not be read, which is not the same as "an
    empty queue" and must not be treated as one. A dataset already in flight is
    still on hercdb's work-list -- its Process stays `submitted` until a job
    reports -- so the only thing keeping it from being submitted twice is
    recognising its job here. Guessing "nothing in flight" would therefore
    duplicate real work rather than merely over-subscribe. The caller skips the
    tick instead; at an hourly schedule that costs an hour.
    """
    try:
        out = sp.run(['squeue', '--me', '-h', '-o', '%j|%r'],
                     capture_output=True, text=True, timeout=60)
    except (OSError, sp.SubprocessError) as e:
        print(f'WARNING: could not read squeue: {e}')
        return None
    if out.returncode != 0:
        print(f'WARNING: squeue exited {out.returncode}: {out.stderr.strip()}')
        return None

    ids = set()
    for line in out.stdout.splitlines():
        name, _, reason = line.strip().partition('|')
        if not name.startswith(_UBER_PREFIX):
            continue
        # A job whose dependency can never be satisfied is not work in progress,
        # it is wreckage from a pipeline that already failed. Stage jobs carry
        # --kill-on-invalid-dep so these should not survive, but counting one as
        # in flight would permanently consume a slot -- and eight of them would
        # stop the dispatcher submitting anything while it still looked healthy.
        if reason.strip() == 'DependencyNeverSatisfied' and not include_stuck:
            continue
        # `<uber job id>-<stage>` -> the id. Stage names contain hyphens
        # (`spec-failed`), so split off exactly the two leading components.
        parts = name.split('-')
        if len(parts) >= 3:
            ids.add('-'.join(parts[:2]))
    return ids


class Ledger:
    """Append-only JSONL record of what the dispatcher did, and to what."""

    def __init__(self, path, enabled=True):
        self.path = Path(path)
        self.enabled = enabled

    def append(self, **record):
        """Add one record. Never raises: losing the log must not lose the run.

        A failure here is reported and swallowed because the alternative --
        aborting mid-tick -- would leave jobs queued with no record at all, which
        is the situation the ledger exists to prevent.
        """
        record.setdefault('time', dt.now(tz.utc).isoformat())
        if not self.enabled:
            return
        try:
            with self.path.open('a') as f:
                f.write(json.dumps(record, sort_keys=True) + '\n')
        except OSError as e:
            print(f'WARNING: could not write ledger {self.path}: {e}')

    def capped_paths(self):
        """Dataset paths already recorded as retry-capped.

        A parked dataset stays on the work-list and sorts to the front, so every
        later tick walks past it again. Recording it once keeps the ledger a
        record of what happened rather than of how often we looked.
        """
        capped = set()
        try:
            with self.path.open() as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        continue
                    if rec.get('disposition') == 'retry-capped' and rec.get('path'):
                        capped.add(rec['path'])
        except FileNotFoundError:
            pass
        except OSError as e:
            print(f'WARNING: could not read ledger {self.path}: {e}')
        return capped

    def last_queued_job(self):
        """Map dataset path -> the uber job id it was most recently queued as.

        Used to spot a candidate already in flight. A missing or unreadable
        ledger is treated as empty: the throttle and hercdb still bound what
        happens, so a lost ledger costs at worst a duplicate submission, not a
        runaway.
        """
        latest = {}
        try:
            with self.path.open() as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        continue
                    if rec.get('disposition') == 'queued' and rec.get('path'):
                        latest[rec['path']] = rec.get('uber_job_id')
        except FileNotFoundError:
            pass
        except OSError as e:
            print(f'WARNING: could not read ledger {self.path}: {e}')
        return latest


def as_tray(row):
    """The tray dict `object_name()` / `default_names()` expect.

    hercdb's work-list rows already carry the four fields those helpers read, in
    the same spelling the interactive path uses -- which is why naming a dataset
    without an operator needs no new logic, only the same two pure functions.
    """
    return {
        'uuid': row['uuid'],
        'pherc': row['pherc'],
        'cornice': row['cornice'],
        'pezzo': row['pezzo'],
    }


def order_candidates(rows, by='pherc'):
    """Sort the work-list into the order it should be worked through.

    `natsorted` rather than a plain sort because P.Herc. displayNames are
    strings: "118" sorts before "37" lexicographically, and non-numeric names
    like "Paris 2" have to land somewhere sane. This mirrors what
    `select_samples()` does for the interactive listing.
    """
    if by == 'date':
        return sorted(rows, key=lambda r: (r['date_end'] or '', r['path']))
    return natsorted(rows, key=lambda r: (r['pherc'] or '', record_sort(r)))


def select(rows, limit, retry_cap, in_flight_ids, last_queued, retry_paths=()):
    """Choose what to submit this tick; return (selected, excluded).

    `excluded` is a list of (row, reason) for the candidates deliberately passed
    over -- not for those simply beyond `limit`, which are just next in line.
    """
    selected, excluded = [], []
    for row in rows:
        if len(selected) >= limit:
            break
        path = row['path']
        job = last_queued.get(path)
        if job and job in in_flight_ids:
            # hercdb still lists it: its Process stays `submitted` until a job
            # reports, so without this the same dataset is queued every tick
            # until the first attempt finishes.
            excluded.append((row, f'in flight as {job}'))
            continue
        if row['attempts'] >= retry_cap and path not in retry_paths:
            excluded.append((
                row,
                f'{row["attempts"]} failed attempt(s), at the retry cap'
                + (f'; last: {row["last_notes"]}' if row['last_notes'] else '')))
            continue
        selected.append(row)
    return selected, excluded


def report_excluded(excluded, ledger, tick):
    """Print what this tick passed over, and ledger newly-parked datasets once.

    "In flight" is transient and repeats every tick, so it is printed and not
    kept. A retry cap is durable, so it is kept -- but only the first time, and
    the rest collapse to a count: the parked set grows for the life of a
    campaign and every tick walks the whole of it.
    """
    already = ledger.capped_paths()
    capped, fresh = [], []
    for row, reason in excluded:
        if 'retry cap' not in reason:
            print(f'  skip {row["path"]}: {reason}')
            continue
        capped.append(row)
        if row['path'] not in already:
            fresh.append((row, reason))

    for row, reason in fresh:
        print(f'  parked {row["path"]}: {reason}')
        ledger.append(tick=tick, disposition='retry-capped', path=row['path'],
                      uuid=row['uuid'], attempts=row['attempts'], reason=reason)
    if capped:
        print(f'  {len(capped)} dataset(s) at the retry cap '
              f'({len(fresh)} newly parked)')


def submit_one(kind, queue_pipeline, row, layout, dry_run, record, ledger, tick):
    """Queue one pipeline for one work-list row, logging before it submits.

    `queue_pipeline` is the submitter's own, so this stays a wrapper: it decides
    *what* to submit and hands the submitting to the layer that owns it.
    """
    tray = as_tray(row)
    pipeline_name, group_title, item_title = default_names(tray)
    config = {
        'pipeline_name': pipeline_name,
        'object_name': object_name(tray),
        # queue_pipeline reads only `path` off this, and sends it back to hercdb
        # unmodified -- the re-rooting for Globus happens inside. A work-list row
        # names one raw dataset, so this keys on the pipeline's single input; a
        # multi-input pipeline needs a wrapper that builds its own config.
        kind.inputs[0].key: {'path': row['path']},
        'group_title': group_title,
        'item_title': item_title,
        'artifact_uuid': row['uuid'],
    }

    # The id is minted here rather than inside queue_pipeline so the ledger entry
    # can be written *before* anything is queued. Order matters: a crash after
    # sbatch but before the log would leave jobs running that no later tick knows
    # about, and the dataset -- still `submitted` in hercdb, so still on the
    # work-list -- would be queued a second time. The reverse gap is harmless: a
    # record naming an id that never reached the scheduler matches nothing in
    # squeue, so the dataset is simply picked up again next tick.
    uber_job_id = 'uber-' + str(uuid.uuid4())[:8]
    ledger.append(tick=tick, disposition='queued', path=row['path'],
                  uuid=row['uuid'], pherc=row['pherc'], cornice=row['cornice'],
                  pezzo=row['pezzo'], uber_job_id=uber_job_id,
                  attempt=row['attempts'] + 1)

    return queue_pipeline(
        **config, uber_job_id=uber_job_id, dry_run=dry_run, record=record,
        layout=layout)


def report_ambiguous(kind, backend):
    """Print the scans the dispatcher will never queue, and why.

    Each spans several P.Herc. numbers, so its output has no single object
    directory to belong to and no rule here could pick one that wasn't
    arbitrary. Printing them is the whole mechanism that keeps them from being
    quietly dropped from a campaign that otherwise looks complete.
    """
    rows = backend.get_ambiguous_datasets(kind.proc_type)
    if not rows:
        print(f'No ambiguous {kind.processed_type} scans.')
        return
    print(f'{len(rows)} scan(s) excluded from the work-list:')
    print()
    for r in rows:
        print(f"  {r['path']}")
        print(f"    reason   : {r['reason']}")
        print(f"    uuid     : {r['uuid']}")
        objects = ', '.join(
            (a['pherc'] or '?')
            + (f" Cr {a['cornice']}" if a['cornice'] else '')
            + (f" Pz {a['pezzo']}" if a['pezzo'] else '')
            for a in r['artifacts'])
        print(f"    objects  : {objects}")
        print()
    print('Each needs a human to decide which object its output belongs under, '
          f'then a manual run of {kind.submitter}.')




def finish_tick(layout, ledger, tick, args, submitted, candidates, in_flight,
                heartbeat_name):
    """Close the tick: one summary record, and the heartbeat."""
    ledger.append(tick=tick, disposition='tick-summary',
                  work_list=len(candidates), in_flight_before=len(in_flight),
                  submitted=len(submitted), uber_job_ids=list(submitted),
                  limit=args.limit, max_in_flight=args.max_in_flight)
    if args.dry_run:
        return
    try:
        (layout.shared_dir / heartbeat_name).write_text(
            json.dumps({'tick': tick, 'work_list': len(candidates),
                        'submitted': len(submitted)}, sort_keys=True) + '\n')
    except OSError as e:
        print(f'WARNING: could not write heartbeat: {e}')
