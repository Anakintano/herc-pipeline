"""Tests for what the recon dispatcher decides that the spectral one does not.

The pipeline-agnostic half -- ordering, the throttle, the ledger -- is covered by
`test_spectral_autoqueue.py` against the same `autoqueue` code, so this module
only pins what is recon-specific: the retry cap's second job and
that `submit_one` builds a recon config rather than a spectral one.

Skipped when the pipeline extra isn't installed.
"""
import pytest

pytestmark = pytest.mark.pipeline

try:
    import autoqueue as aq
    import pipelines
    import recon_autoqueue as raq
except ImportError as e:  # pragma: no cover - depends on the installed extras
    pytest.skip(f'pipeline dependencies not installed: {e}',
                allow_module_level=True)


def row(path='Dailies/20230222/ds_x', attempts=0, pherc='10'):
    return {'path': path, 'uuid': f'uuid-{path}', 'pherc': pherc,
            'cornice': None, 'pezzo': None, 'date_end': '2023-02-22T00:00:00',
            'attempts': attempts, 'last_status': None, 'last_notes': None}


# --------------------------------------------------------------------------
# the retry cap
# --------------------------------------------------------------------------

def test_the_retry_cap_is_one():
    """Not a default. It parks systematically-failing datasets *and* is what
    stops a hand-run being duplicated -- `attempts` counts a `submitted`
    Process, so a reconstruction someone launched by hand reads 1 and is
    skipped. At 2 that dataset reads `1 < 2` and gets queued again, buying a
    duplicate ~90-core-hour run. Raising it means bringing back a hercdb field;
    see the module docstring.
    """
    assert raq.DEFAULT_RETRY_CAP == 1


def test_a_dataset_with_one_attempt_is_parked_at_the_default_cap():
    """The executable half of the above: one prior Process is enough."""
    selected, excluded = aq.select(
        [row(attempts=1)], limit=5, retry_cap=raq.DEFAULT_RETRY_CAP,
        in_flight_ids=set(), last_queued={})
    assert selected == []
    assert len(excluded) == 1
    assert 'retry cap' in excluded[0][1]


def test_an_untried_dataset_is_selected():
    selected, excluded = aq.select(
        [row(attempts=0)], limit=5, retry_cap=raq.DEFAULT_RETRY_CAP,
        in_flight_ids=set(), last_queued={})
    assert [r['path'] for r in selected] == ['Dailies/20230222/ds_x']
    assert excluded == []


def test_an_explicit_retry_overrides_the_cap():
    """The documented way back in for a dataset a human has looked at."""
    r = row(attempts=3)
    selected, _excluded = aq.select(
        [r], limit=5, retry_cap=raq.DEFAULT_RETRY_CAP, in_flight_ids=set(),
        last_queued={}, retry_paths={r['path']})
    assert selected == [r]


# --------------------------------------------------------------------------
# the throttle defaults
# --------------------------------------------------------------------------

def test_the_per_tick_cap_is_below_the_in_flight_cap():
    """Unlike spectral's 8/8. Filling the pool in one tick would march the
    pipelines through the chain in lockstep -- several refine jobs contending
    for a GPU and 224G apiece at the same moment. A low per-tick cap de-phases
    them.
    """
    assert raq.DEFAULT_PER_TICK < raq.DEFAULT_MAX_IN_FLIGHT


# --------------------------------------------------------------------------
# what it submits
# --------------------------------------------------------------------------

def test_submit_one_builds_a_pgs_config_and_calls_the_recon_submitter(tmp_path):
    """The descriptor decides the config key, so the same wrapper code serves
    both pipelines: recon gets `pgs`, spectral gets `spec`.
    """
    seen = {}

    def fake_queue_pipeline(**kwargs):
        seen.update(kwargs)
        return kwargs['uber_job_id'], {}

    ledger = aq.Ledger(tmp_path / 'ledger.jsonl', enabled=False)
    r = row()
    aq.submit_one(pipelines.PGS, fake_queue_pipeline, r, layout=None,
                  dry_run=True, record=False, ledger=ledger, tick='t')

    assert seen['pgs'] == {'path': r['path']}
    assert 'spec' not in seen
    assert seen['artifact_uuid'] == r['uuid']
    assert seen['uber_job_id'].startswith('uber-')


# --------------------------------------------------------------------------
# what a tick records about what it passed over
# --------------------------------------------------------------------------
#
# A parked dataset stays on the work-list and sorts to the front, so every later
# tick walks past it. Recording it per tick grows the ledger with the parked set
# times the tick rate -- ~47k records/day a month into a campaign.

def excluded_rows(n=1, reason='1 failed attempt(s), at the retry cap'):
    return [(row(path=f'Dailies/20230222/ds_{i}', attempts=1), reason)
            for i in range(n)]


def test_a_parked_dataset_is_recorded_once_not_once_per_tick(tmp_path):
    path = tmp_path / 'ledger.jsonl'
    ledger = aq.Ledger(path, enabled=True)
    rows = excluded_rows()
    for tick in ('t1', 't2', 't3'):
        aq.report_excluded(rows, ledger, tick)
    assert len(path.read_text().strip().splitlines()) == 1


def test_an_in_flight_exclusion_is_never_recorded(tmp_path):
    """Transient bookkeeping: it would repeat every tick and says nothing a
    later reader needs.
    """
    path = tmp_path / 'ledger.jsonl'
    aq.report_excluded(excluded_rows(reason='in flight as uber-abc123'),
                       aq.Ledger(path, enabled=True), 't')
    assert not path.exists()


def test_datasets_parked_on_an_earlier_tick_collapse_to_a_count(tmp_path,
                                                                capsys):
    ledger = aq.Ledger(tmp_path / 'ledger.jsonl', enabled=True)
    rows = excluded_rows(n=5)
    aq.report_excluded(rows, ledger, 't1')
    capsys.readouterr()

    aq.report_excluded(rows, ledger, 't2')
    out = capsys.readouterr().out
    assert '5 dataset(s) at the retry cap (0 newly parked)' in out
    # No per-dataset line for anything already parked.
    assert 'ds_0' not in out


def test_a_newly_parked_dataset_is_still_named(tmp_path, capsys):
    ledger = aq.Ledger(tmp_path / 'ledger.jsonl', enabled=True)
    aq.report_excluded(excluded_rows(n=1), ledger, 't1')
    out = capsys.readouterr().out
    assert 'ds_0' in out
    assert '(1 newly parked)' in out
