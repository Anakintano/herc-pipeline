"""Tests for what the recon dispatcher decides that the spectral one does not.

The pipeline-agnostic half -- ordering, the throttle, the ledger -- is covered by
`test_spectral_autoqueue.py` against the same `autoqueue` code, so this module
only pins what is recon-specific: the retry cap's second job, the reclaimer, and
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
# the reclaimer
# --------------------------------------------------------------------------
#
# The only thing in the campaign that deletes a published dataset, so these are
# mostly about what it refuses to do.

import json
from datetime import datetime as dt, timedelta, timezone as tz


class FakeBackend:
    """Reports `completed` for every pipeline except those named."""

    def __init__(self, not_completed=()):
        self.not_completed = set(not_completed)

    def get_pipeline_stages(self, pipeline_id):
        status = 'failed' if pipeline_id in self.not_completed else 'completed'
        return [{'proc_type': 'PGS', 'status': status}]


class FakeLayout:
    def __init__(self, root):
        self.shared_dir = root / 'shared'
        self.log_dir = root / 'logs'
        self.shared_dir.mkdir(parents=True, exist_ok=True)
        self.profile = type('P', (), {'scratch_dir': str(root)})()


def marker(layout, uber_job_id, out_path, age_days, proc_type='PGS'):
    when = dt.now(tz.utc) - timedelta(days=age_days)
    (layout.shared_dir / f'{uber_job_id}.archived').write_text(json.dumps({
        'uber_job_id': uber_job_id, 'proc_type': proc_type,
        'output_path': out_path, 'archived_at': when.isoformat()}))


@pytest.fixture
def reclaim_case(tmp_path, monkeypatch):
    """A layout with markers, and a recording stand-in for sbatch."""
    layout = FakeLayout(tmp_path)
    submitted = []

    def fake_sbatch(args):
        submitted.append(list(args))
        return '9001', None

    monkeypatch.setattr('educelab.hpc.slurm.sbatch', fake_sbatch)
    return layout, submitted


def run_reclaim(layout, backend, keep_days=3, dry_run=False):
    ledger = aq.Ledger(layout.shared_dir / 'ledger.jsonl', enabled=False)
    return aq.reclaim(pipelines.PGS, backend, layout, ledger, tick='t',
                      keep_days=keep_days, cpu_job_args=['-A', 'acct'],
                      dry_run=dry_run)


def test_a_young_marker_is_left_alone(reclaim_case):
    layout, submitted = reclaim_case
    marker(layout, 'uber-young', 'Processed/PHerc0002/PGS/out_1', age_days=1)
    assert run_reclaim(layout, FakeBackend()) == []
    assert submitted == []
    assert (layout.shared_dir / 'uber-young.archived').exists()


def test_an_old_marker_is_reclaimed(reclaim_case):
    layout, submitted = reclaim_case
    marker(layout, 'uber-old', 'Processed/PHerc0002/PGS/out_1', age_days=5)
    assert run_reclaim(layout, FakeBackend()) == [
        'Processed/PHerc0002/PGS/out_1']
    assert len(submitted) == 1
    assert not (layout.shared_dir / 'uber-old.archived').exists()


def test_a_dataset_no_longer_completed_is_never_reclaimed(reclaim_case):
    """Belt and braces over the marker: the marker says the archive job exited
    0, hercdb says nothing has since marked the process failed. If a human
    reopened it, the scratch copy is the thing they are looking at.
    """
    layout, submitted = reclaim_case
    marker(layout, 'uber-reopened', 'Processed/PHerc0002/PGS/out_1',
           age_days=99)
    assert run_reclaim(layout, FakeBackend(not_completed={'uber-reopened'})) == []
    assert submitted == []
    assert (layout.shared_dir / 'uber-reopened.archived').exists()


def test_it_submits_exactly_the_marker_path_and_nothing_above_it(reclaim_case):
    layout, submitted = reclaim_case
    marker(layout, 'uber-old', 'Processed/PHerc0002/PGS/out_1', age_days=5)
    run_reclaim(layout, FakeBackend())
    args = submitted[0]
    i = args.index('pipeline_cleanup.py')
    assert args[i + 1:] == ['Processed/PHerc0002/PGS/out_1']


def test_the_reclaim_job_is_not_counted_as_a_pipeline_in_flight(reclaim_case):
    """Its name must not start with `uber-`, or in_flight_pipeline_ids() reads
    it as a pipeline and the throttle shrinks by one every tick it runs.
    """
    layout, submitted = reclaim_case
    marker(layout, 'uber-old', 'Processed/PHerc0002/PGS/out_1', age_days=5)
    run_reclaim(layout, FakeBackend())
    name = next(a for a in submitted[0] if a.startswith('--job-name='))
    assert not name.removeprefix('--job-name=').startswith('uber-')


def test_dry_run_submits_nothing_and_removes_no_marker(reclaim_case):
    layout, submitted = reclaim_case
    marker(layout, 'uber-old', 'Processed/PHerc0002/PGS/out_1', age_days=5)
    assert run_reclaim(layout, FakeBackend(), dry_run=True) == [
        'Processed/PHerc0002/PGS/out_1']
    assert submitted == []
    assert (layout.shared_dir / 'uber-old.archived').exists()


def test_a_marker_whose_job_could_not_be_submitted_stays_on_disk(reclaim_case,
                                                                 monkeypatch):
    """Otherwise the dataset is orphaned: no marker, so no later tick reclaims
    it, and nothing else knows it is there.
    """
    layout, _submitted = reclaim_case

    def boom(_args):
        raise OSError('sbatch unavailable')

    monkeypatch.setattr('educelab.hpc.slurm.sbatch', boom)
    marker(layout, 'uber-old', 'Processed/PHerc0002/PGS/out_1', age_days=5)
    assert run_reclaim(layout, FakeBackend()) == []
    assert (layout.shared_dir / 'uber-old.archived').exists()


def test_markers_for_another_proc_type_are_ignored(reclaim_case):
    """Spectral's markers live in the same shared dir."""
    layout, submitted = reclaim_case
    marker(layout, 'uber-spec', 'Processed/PHerc0002/Spectral/out_1',
           age_days=99, proc_type='SPEC')
    assert run_reclaim(layout, FakeBackend()) == []
    assert submitted == []


def test_an_unreadable_marker_does_not_stop_the_others(reclaim_case):
    layout, submitted = reclaim_case
    (layout.shared_dir / 'uber-bad.archived').write_text('not json')
    marker(layout, 'uber-old', 'Processed/PHerc0002/PGS/out_1', age_days=5)
    assert run_reclaim(layout, FakeBackend()) == [
        'Processed/PHerc0002/PGS/out_1']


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
