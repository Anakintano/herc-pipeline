"""Tests for the unattended spectral dispatcher's decisions.

Everything an operator would decide at a prompt -- which dataset, in what order,
whether to submit at all -- this module decides from data. These pin those
decisions, because unattended they are invisible: a wrong order or a
double-submission shows up as wasted cluster time days later, not as an error.

The submission machinery itself (the job graph, dependencies, hercdb recording)
belongs to `queue_pipeline` and is covered by test_spectral_submitter.

Skipped when the pipeline extra isn't installed.
"""
import json

import pytest

pytestmark = pytest.mark.pipeline

try:
    import spectral_autoqueue as aq
except ImportError as e:  # pragma: no cover - depends on the installed extras
    pytest.skip(f'pipeline dependencies not installed: {e}',
                allow_module_level=True)


def row(pherc, cornice=None, pezzo=None, path=None, attempts=0,
        date_end='2025-01-01T00:00:00', last_notes=None, uuid='u-1'):
    """One work-list row, shaped exactly as hercdb returns it."""
    return {
        'uuid': uuid, 'pherc': pherc, 'cornice': cornice, 'pezzo': pezzo,
        'path': path or f'Dailies/Spectral/MVDaily_x/PHerc{pherc}',
        'date_end': date_end, 'attempts': attempts,
        'last_status': 'failed' if attempts else None,
        'last_notes': last_notes,
    }


# --- ordering ---------------------------------------------------------------

def test_pherc_order_is_natural_not_lexicographic():
    # The whole reason ordering is done here rather than in Cypher: displayName
    # is a string, so a plain sort puts 118 before 37 and works the backlog in
    # an order no operator would recognise.
    rows = [row('118'), row('37'), row('2'), row('1001')]
    assert [r['pherc'] for r in aq.order_candidates(rows)] == \
        ['2', '37', '118', '1001']


def test_a_non_numeric_pherc_still_sorts_somewhere():
    rows = [row('37'), row('Paris 2'), row('2')]
    ordered = [r['pherc'] for r in aq.order_candidates(rows)]
    assert set(ordered) == {'2', '37', 'Paris 2'}
    assert ordered.index('2') < ordered.index('37')


def test_cornici_are_ordered_within_a_pherc():
    rows = [row('37', cornice='10'), row('37', cornice='2'),
            row('37', cornice='1')]
    assert [r['cornice'] for r in aq.order_candidates(rows)] == ['1', '2', '10']


def test_date_order_is_oldest_first():
    rows = [row('37', date_end='2025-06-01'), row('2', date_end='2023-01-01'),
            row('99', date_end='2024-01-01')]
    ordered = aq.order_candidates(rows, by='date')
    assert [r['pherc'] for r in ordered] == ['2', '99', '37']


# --- selection --------------------------------------------------------------

def test_the_limit_caps_what_one_tick_submits():
    rows = [row(str(i)) for i in range(10)]
    selected, _ = aq.select(rows, limit=3, retry_cap=2, in_flight_ids=set(),
                            last_queued={})
    assert len(selected) == 3


def test_a_zero_limit_submits_nothing():
    # What a full in-flight pool produces; it must be a no-op, not an error.
    selected, excluded = aq.select([row('1')], limit=0, retry_cap=2,
                                   in_flight_ids=set(), last_queued={})
    assert selected == [] and excluded == []


def test_a_dataset_already_in_flight_is_not_queued_again():
    # hercdb still lists it -- its Process stays `submitted` until a job reports
    # -- so without the ledger cross-check every tick would re-queue it.
    r = row('37')
    selected, excluded = aq.select(
        [r], limit=4, retry_cap=2, in_flight_ids={'uber-aaaaaaaa'},
        last_queued={r['path']: 'uber-aaaaaaaa'})
    assert selected == []
    assert 'in flight' in excluded[0][1]


def test_a_finished_pipeline_does_not_block_a_retry():
    # Same ledger entry, but that job is no longer in squeue: the dataset failed
    # and is eligible again.
    r = row('37', attempts=1)
    selected, _ = aq.select([r], limit=4, retry_cap=2, in_flight_ids=set(),
                            last_queued={r['path']: 'uber-aaaaaaaa'})
    assert selected == [r]


def test_the_retry_cap_parks_a_repeatedly_failing_dataset():
    r = row('37', attempts=2, last_notes='spec: no RGB composite')
    selected, excluded = aq.select([r], limit=4, retry_cap=2,
                                   in_flight_ids=set(), last_queued={})
    assert selected == []
    # The reason carries the last note, so the log says why without a second lookup.
    assert 'retry cap' in excluded[0][1]
    assert 'no RGB composite' in excluded[0][1]


def test_an_explicit_retry_overrides_the_cap():
    r = row('37', attempts=5)
    selected, _ = aq.select([r], limit=4, retry_cap=2, in_flight_ids=set(),
                            last_queued={}, retry_paths={r['path']})
    assert selected == [r]


def test_a_capped_dataset_does_not_consume_a_slot():
    # It is skipped, not counted: a tick behind a few parked datasets must still
    # submit its full quota or the backlog stalls behind them.
    rows = [row('1', attempts=9), row('2', attempts=9), row('3'), row('4')]
    selected, _ = aq.select(rows, limit=2, retry_cap=2, in_flight_ids=set(),
                            last_queued={})
    assert [r['pherc'] for r in selected] == ['3', '4']


# --- squeue parsing ---------------------------------------------------------

def test_in_flight_counts_pipelines_not_jobs(monkeypatch):
    # One pipeline is four jobs; the throttle is about pipelines.
    class FakeRun:
        returncode = 0
        stdout = ('uber-aaaaaaaa-stage|None\nuber-aaaaaaaa-spec|Resources\n'
                  'uber-aaaaaaaa-archive|Dependency\n'
                  'uber-aaaaaaaa-spec-failed|Dependency\n'
                  'uber-bbbbbbbb-spec|Priority\nsomeone-elses-job|None\n')
        stderr = ''
    monkeypatch.setattr(aq.sp, 'run', lambda *a, **k: FakeRun())
    assert aq.in_flight_pipeline_ids() == {'uber-aaaaaaaa', 'uber-bbbbbbbb'}


def test_wreckage_from_a_failed_pipeline_does_not_hold_a_slot(monkeypatch):
    # A job pending on a dependency that can never be satisfied is left over
    # from a pipeline that already failed. Counting it would consume a slot
    # forever, and enough of them would stop the dispatcher submitting anything
    # while its logs still looked healthy.
    class FakeRun:
        returncode = 0
        stdout = ('uber-dead0001-archive|DependencyNeverSatisfied\n'
                  'uber-dead0002-archive|DependencyNeverSatisfied\n'
                  'uber-live0003-spec|Resources\n')
        stderr = ''
    monkeypatch.setattr(aq.sp, 'run', lambda *a, **k: FakeRun())
    assert aq.in_flight_pipeline_ids() == {'uber-live0003'}


def test_an_unreadable_squeue_is_reported_not_guessed(monkeypatch, capsys):
    # None, not an empty set: "I cannot tell" and "nothing is running" lead to
    # opposite decisions. A dataset mid-pipeline is still on the work-list, so
    # treating an unreadable queue as empty would re-submit live work.
    def boom(*a, **k):
        raise OSError('squeue: command not found')
    monkeypatch.setattr(aq.sp, 'run', boom)
    assert aq.in_flight_pipeline_ids() is None
    assert 'WARNING' in capsys.readouterr().out


def test_a_failing_squeue_is_also_reported_not_guessed(monkeypatch):
    class FakeRun:
        returncode = 1
        stdout = ''
        stderr = 'slurm_load_jobs error: Unable to contact slurm controller'
    monkeypatch.setattr(aq.sp, 'run', lambda *a, **k: FakeRun())
    assert aq.in_flight_pipeline_ids() is None


def test_an_empty_queue_is_still_an_empty_set(monkeypatch):
    # The distinction only means anything if the success path still reports zero.
    class FakeRun:
        returncode = 0
        stdout = ''
        stderr = ''
    monkeypatch.setattr(aq.sp, 'run', lambda *a, **k: FakeRun())
    assert aq.in_flight_pipeline_ids() == set()


# --- ledger -----------------------------------------------------------------

def test_the_ledger_round_trips_a_queued_record(tmp_path):
    led = aq.Ledger(tmp_path / 'l.jsonl')
    led.append(disposition='queued', path='a/b', uber_job_id='uber-12345678')
    assert led.last_queued_job() == {'a/b': 'uber-12345678'}


def test_the_ledger_keeps_the_most_recent_job_for_a_dataset(tmp_path):
    led = aq.Ledger(tmp_path / 'l.jsonl')
    led.append(disposition='queued', path='a/b', uber_job_id='uber-1')
    led.append(disposition='queued', path='a/b', uber_job_id='uber-2')
    assert led.last_queued_job()['a/b'] == 'uber-2'


def test_non_queued_records_do_not_mask_a_dataset(tmp_path):
    led = aq.Ledger(tmp_path / 'l.jsonl')
    led.append(disposition='retry-capped', path='a/b', reason='at the cap')
    assert led.last_queued_job() == {}


def test_a_corrupt_line_does_not_lose_the_rest(tmp_path):
    # A truncated write (killed mid-tick) must not make the whole ledger
    # unreadable and every dataset look un-queued.
    p = tmp_path / 'l.jsonl'
    led = aq.Ledger(p)
    led.append(disposition='queued', path='a/b', uber_job_id='uber-1')
    with p.open('a') as f:
        f.write('{"disposition": "queued", "path": "trunc\n')
    led.append(disposition='queued', path='c/d', uber_job_id='uber-2')
    assert led.last_queued_job() == {'a/b': 'uber-1', 'c/d': 'uber-2'}


def test_a_missing_ledger_reads_as_empty(tmp_path):
    assert aq.Ledger(tmp_path / 'nope.jsonl').last_queued_job() == {}


def test_a_dry_run_writes_no_ledger(tmp_path):
    p = tmp_path / 'l.jsonl'
    aq.Ledger(p, enabled=False).append(disposition='queued', path='a/b')
    assert not p.exists()


def test_every_record_is_timestamped(tmp_path):
    p = tmp_path / 'l.jsonl'
    aq.Ledger(p).append(disposition='queued', path='a/b')
    assert 'time' in json.loads(p.read_text())


# --- naming -----------------------------------------------------------------

def test_a_work_list_row_names_itself_without_an_operator():
    # The point of the row carrying the tray fields: the same two pure functions
    # the interactive path uses produce the names, so automated and manual runs
    # cannot name the same tray differently.
    from submit_uber_pipeline import default_names, object_name
    tray = aq.as_tray(row('37', cornice='2'))
    assert object_name(tray) == 'PHerc0037'
    assert default_names(tray)[0] == 'PHerc0037Cr02'
