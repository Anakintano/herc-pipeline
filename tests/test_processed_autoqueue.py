"""Tests for the REG and WEB dispatchers.

The pipeline-agnostic half -- ordering, the throttle, the ledger -- is covered by
`test_spectral_autoqueue.py` against the same `autoqueue` code, and what makes an
artifact a candidate by `test_worklist.py`. So this module pins the one thing
these two do that the recon and spectral dispatchers do not: build a config with
several inputs, without touching `autoqueue.submit_one()`.

Skipped when the pipeline extra isn't installed.
"""
import inspect
import json

import pytest

pytestmark = pytest.mark.pipeline

try:
    import autoqueue as aq
    import pipelines
    import processed_autoqueue as paq
    import reg_autoqueue as raq
    import web_autoqueue as waq
    import submit_registration_pipeline as reg_submitter
    import submit_webify_pipeline as web_submitter
except ImportError as e:  # pragma: no cover - depends on the installed extras
    pytest.skip(f'pipeline dependencies not installed: {e}',
                allow_module_level=True)


def row(paths, path=None, attempts=0, pherc='37'):
    return {'uuid': 'artifact-uuid', 'pherc': pherc, 'cornice': None,
            'pezzo': None, 'path': path or next(iter(paths.values())),
            'paths': paths, 'date_end': '2026-01-01T00:00:00',
            'attempts': attempts, 'last_status': None, 'last_notes': None}


REG_PATHS = {'pgs': 'Processed/PHerc0037/PGS/a_recon_1',
             'spec': 'Processed/PHerc0037/Spectral/a_spec_1'}
WEB_PATHS = {**REG_PATHS, 'reg': 'Processed/PHerc0037/Registration/a_reg_1'}


def capture(kind, r, tmp_path, enabled=False):
    """Run `submit_one` against a recording stand-in for queue_pipeline."""
    seen = {}

    def fake_queue_pipeline(**kwargs):
        seen.update(kwargs)
        return kwargs['uber_job_id'], {}

    ledger = aq.Ledger(tmp_path / 'ledger.jsonl', enabled=enabled)
    paq.submit_one(kind, fake_queue_pipeline, r, layout=None, dry_run=True,
                   record=False, ledger=ledger, tick='t')
    return seen


# --------------------------------------------------------------------------
# the config it builds
# --------------------------------------------------------------------------

def test_a_registration_config_carries_both_inputs(tmp_path):
    seen = capture(pipelines.REG, row(REG_PATHS), tmp_path)
    assert seen['pgs'] == {'path': REG_PATHS['pgs']}
    assert seen['spec'] == {'path': REG_PATHS['spec']}
    assert 'reg' not in seen


def test_a_webify_config_carries_all_three_inputs(tmp_path):
    """Webify's three mesh sources live in three published datasets, so a config
    with only the registration would be missing two.
    """
    seen = capture(pipelines.WEB, row(WEB_PATHS), tmp_path)
    for key, path in WEB_PATHS.items():
        assert seen[key] == {'path': path}


def test_the_config_names_the_artifact_and_a_fresh_uber_id(tmp_path):
    seen = capture(pipelines.REG, row(REG_PATHS), tmp_path)
    assert seen['artifact_uuid'] == 'artifact-uuid'
    assert seen['uber_job_id'].startswith('uber-')


def test_the_output_is_named_from_the_pherc_number_not_the_input_path(tmp_path):
    """`object_name()` decides where the result publishes, and it reads the tray
    fields -- so an operator-edited input path cannot move data.
    """
    seen = capture(pipelines.REG, row(REG_PATHS), tmp_path)
    assert seen['object_name'] == 'PHerc0037'
    assert seen['pipeline_name'].startswith('PHerc0037')


@pytest.mark.parametrize('kind,submitter', [
    (pipelines.REG, reg_submitter),
    (pipelines.WEB, web_submitter)])
def test_every_config_key_is_a_parameter_of_the_real_queue_pipeline(kind,
                                                                    submitter,
                                                                    tmp_path):
    """The check that matters most here: these dispatchers hand their config
    straight to Seth's `queue_pipeline` as keyword arguments, so a key it does
    not take is a TypeError at submit time on the cluster rather than in a test.
    """
    paths = REG_PATHS if kind is pipelines.REG else WEB_PATHS
    seen = capture(kind, row(paths), tmp_path)
    params = inspect.signature(submitter.queue_pipeline).parameters
    takes_kwargs = any(p.kind is inspect.Parameter.VAR_KEYWORD
                       for p in params.values())
    for key in seen:
        assert key in params or takes_kwargs, key


@pytest.mark.parametrize('kind,submitter', [
    (pipelines.REG, reg_submitter),
    (pipelines.WEB, web_submitter)])
def test_the_config_supplies_every_required_argument(kind, submitter, tmp_path):
    """The other direction: a parameter with no default has to be in the config
    or the call fails for the opposite reason.
    """
    paths = REG_PATHS if kind is pipelines.REG else WEB_PATHS
    seen = capture(kind, row(paths), tmp_path)
    for name, p in inspect.signature(submitter.queue_pipeline).parameters.items():
        if p.default is inspect.Parameter.empty and p.kind not in (
                inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            assert name in seen, name


# --------------------------------------------------------------------------
# the ledger
# --------------------------------------------------------------------------

def test_the_ledger_entry_is_written_before_anything_is_queued(tmp_path):
    """A crash after sbatch but before the log would leave jobs running that no
    later tick knows about, and the artifact -- still without a published output,
    so still a candidate -- would be queued again.
    """
    path = tmp_path / 'ledger.jsonl'
    ledger = aq.Ledger(path, enabled=True)
    written = {}

    def fake_queue_pipeline(**kwargs):
        written['at_submit'] = path.read_text()
        return kwargs['uber_job_id'], {}

    paq.submit_one(pipelines.REG, fake_queue_pipeline, row(REG_PATHS),
                   layout=None, dry_run=True, record=False, ledger=ledger,
                   tick='t')
    rec = json.loads(written['at_submit'].strip())
    assert rec['disposition'] == 'queued'
    assert rec['paths'] == REG_PATHS


def test_the_ledger_records_the_id_that_was_submitted(tmp_path):
    path = tmp_path / 'ledger.jsonl'
    seen = capture(pipelines.REG, row(REG_PATHS), tmp_path, enabled=True)
    rec = json.loads(path.read_text().strip())
    assert rec['uber_job_id'] == seen['uber_job_id']


# --------------------------------------------------------------------------
# the throttles
# --------------------------------------------------------------------------

@pytest.mark.parametrize('module', [raq, waq])
def test_the_retry_cap_is_one(module):
    """`attempts` counts every Process whatever its status, so a hand-run in
    flight reads 1 and parks the artifact. At 2 it would be queued alongside.
    """
    assert module.DEFAULT_RETRY_CAP == 1


@pytest.mark.parametrize('module', [raq, waq])
def test_a_ledger_and_heartbeat_name_of_its_own(module):
    """Both dispatchers write into the same shared dir as the other two."""
    for other in (raq, waq):
        if other is module:
            continue
        assert module.LEDGER_NAME != other.LEDGER_NAME
        assert module.HEARTBEAT_NAME != other.HEARTBEAT_NAME


@pytest.mark.parametrize('module', [raq, waq])
def test_the_per_tick_cap_does_not_exceed_the_in_flight_cap(module):
    assert module.DEFAULT_PER_TICK <= module.DEFAULT_MAX_IN_FLIGHT


# --------------------------------------------------------------------------
# what it does not touch
# --------------------------------------------------------------------------

# --------------------------------------------------------------------------
# a whole tick
# --------------------------------------------------------------------------
#
# The unit tests above each hold one seam still. This drives `main()` end to end
# on a dry run, which is what catches the wiring between them -- a misspelled
# import, an argument `main()` forwards wrongly, a row key the helpers read that
# `worklist` does not produce.

@pytest.fixture
def tick(monkeypatch):
    """Run a dispatcher's `main()` against a fake hercdb and an empty queue."""
    from test_worklist import FakeBackend, ds

    class FakeLedger:
        """A ledger whose history the test states, rather than one on disk.

        `main()` builds its own from `layout.shared_dir`, which on a dry run
        points at a real cluster's scratch path; this keeps the test off it.
        """

        def __init__(self, last_queued):
            self.last_queued = last_queued
            self.records = []

        def append(self, **record):
            self.records.append(record)

        def capped_paths(self):
            return set()

        def last_queued_job(self):
            return dict(self.last_queued)

    def run(module, kind, submitter, datasets, argv=(), on_cluster=frozenset(),
            last_queued=None):
        queued = []

        def fake_queue_pipeline(**kwargs):
            queued.append(kwargs)
            return kwargs['uber_job_id'], {}

        backend = FakeBackend(datasets=datasets)
        monkeypatch.setattr(paq, 'make_backend', lambda _args: backend)
        monkeypatch.setattr(paq, 'in_flight_pipeline_ids',
                            lambda: set(on_cluster))
        monkeypatch.setattr(paq, 'Ledger',
                            lambda *_a, **_k: FakeLedger(last_queued or {}))
        monkeypatch.setattr(submitter, 'queue_pipeline', fake_queue_pipeline)
        paq.main(kind, submitter.queue_pipeline,
                 description='test', ledger_name=module.LEDGER_NAME,
                 heartbeat_name=module.HEARTBEAT_NAME,
                 per_tick=module.DEFAULT_PER_TICK,
                 max_in_flight=module.DEFAULT_MAX_IN_FLIGHT,
                 retry_cap=module.DEFAULT_RETRY_CAP,
                 # direct, so no hercdb host has to be configured
                 argv=['--dry-run', '--cluster', 'lcc',
                       '--backend', 'direct', *argv])
        return queued

    run.ds = ds
    return run


def test_a_dry_run_tick_queues_a_ready_artifact(tick):
    from test_worklist import PGS_T, SPEC_T
    queued = tick(raq, pipelines.REG, reg_submitter, {
        ('a1', PGS_T): [tick.ds('Processed/PHerc0037/PGS/a_recon_1')],
        ('a1', SPEC_T): [tick.ds('Processed/PHerc0037/Spectral/a_spec_1')]})
    assert len(queued) == 1
    assert queued[0]['pgs'] == {'path': 'Processed/PHerc0037/PGS/a_recon_1'}
    assert queued[0]['spec'] == {'path': 'Processed/PHerc0037/Spectral/a_spec_1'}
    assert queued[0]['dry_run'] is True
    # A dry run must not record: hercdb would carry a pipeline nothing queued.
    assert queued[0]['record'] is False


def test_a_tick_with_nothing_ready_queues_nothing(tick):
    from test_worklist import PGS_T
    queued = tick(raq, pipelines.REG, reg_submitter, {
        ('a1', PGS_T): [tick.ds('Processed/PHerc0037/PGS/a_recon_1')]})
    assert queued == []


def test_a_webify_tick_queues_all_three_inputs(tick):
    from test_worklist import PGS_T, REG_T, SPEC_T
    queued = tick(waq, pipelines.WEB, web_submitter, {
        ('a1', PGS_T): [tick.ds('Processed/PHerc0037/PGS/a_recon_1')],
        ('a1', SPEC_T): [tick.ds('Processed/PHerc0037/Spectral/a_spec_1')],
        ('a1', REG_T): [tick.ds('Processed/PHerc0037/Registration/a_reg_1')]})
    assert len(queued) == 1
    assert {'pgs', 'spec', 'reg'} <= set(queued[0])


def test_another_pipelines_runs_do_not_consume_this_dispatchers_cap(tick):
    """The bug this was written for: every pipeline on the cluster is named
    `uber-<id>-<stage>`, so `in_flight_pipeline_ids()` cannot tell a recon run
    from a registration. Counting them all left REG reading `20/8` against a
    recon campaign and submitting nothing, every tick, forever.
    """
    from test_worklist import PGS_T, SPEC_T
    recon = {f'uber-recon{i}' for i in range(20)}
    queued = tick(raq, pipelines.REG, reg_submitter, {
        ('a1', PGS_T): [tick.ds('Processed/PHerc0037/PGS/a_recon_1')],
        ('a1', SPEC_T): [tick.ds('Processed/PHerc0037/Spectral/a_spec_1')]},
        on_cluster=recon)
    assert len(queued) == 1


def test_this_dispatchers_own_runs_do_count_against_its_cap(tick):
    """The other half: narrowing by the ledger must not narrow to nothing, or
    the cap would stop bounding anything and every tick would submit its limit.
    """
    from test_worklist import PGS_T, SPEC_T
    mine = {f'uber-reg{i}' for i in range(8)}
    queued = tick(raq, pipelines.REG, reg_submitter, {
        ('a1', PGS_T): [tick.ds('Processed/PHerc0037/PGS/a_recon_1')],
        ('a1', SPEC_T): [tick.ds('Processed/PHerc0037/Spectral/a_spec_1')]},
        on_cluster=mine,
        last_queued={f'path/{i}': f'uber-reg{i}' for i in range(8)})
    assert queued == []


def test_a_finished_run_in_the_ledger_frees_its_slot(tick):
    """Only ids still in squeue count -- the ledger is the filter, not the
    source. Otherwise the cap would fill permanently as the ledger grew.
    """
    from test_worklist import PGS_T, SPEC_T
    queued = tick(raq, pipelines.REG, reg_submitter, {
        ('a1', PGS_T): [tick.ds('Processed/PHerc0037/PGS/a_recon_1')],
        ('a1', SPEC_T): [tick.ds('Processed/PHerc0037/Spectral/a_spec_1')]},
        on_cluster=frozenset(),
        last_queued={f'path/{i}': f'uber-reg{i}' for i in range(8)})
    assert len(queued) == 1


def test_the_per_tick_limit_bounds_what_one_tick_queues(tick):
    from test_worklist import PGS_T, SPEC_T
    datasets = {}
    for i in range(5):
        datasets[(f'a{i}', PGS_T)] = [
            tick.ds(f'Processed/PHerc0037/PGS/a{i}_recon_1')]
        datasets[(f'a{i}', SPEC_T)] = [
            tick.ds(f'Processed/PHerc0037/Spectral/a{i}_spec_1')]
    queued = tick(raq, pipelines.REG, reg_submitter, datasets,
                  argv=['--limit', '2'])
    assert len(queued) == 2


def test_the_shared_single_input_submit_one_is_untouched(tmp_path):
    """`autoqueue.submit_one()` stays on the live recon path exactly as
    deployed: it still keys on the descriptor's first input and nothing else.
    """
    seen = {}

    def fake_queue_pipeline(**kwargs):
        seen.update(kwargs)
        return kwargs['uber_job_id'], {}

    r = {'path': 'Dailies/20230222/ds_x', 'uuid': 'u', 'pherc': '10',
         'cornice': None, 'pezzo': None, 'attempts': 0}
    aq.submit_one(pipelines.PGS, fake_queue_pipeline, r, layout=None,
                  dry_run=True, record=False,
                  ledger=aq.Ledger(tmp_path / 'l.jsonl', enabled=False),
                  tick='t')
    assert seen['pgs'] == {'path': r['path']}
    assert 'spec' not in seen
