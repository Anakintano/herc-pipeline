"""Tests for the catalog deploy dispatcher.

The reconciliation and the retraction hold are pure functions over plain dicts
and are tested that way; a few whole ticks run through `main()` with the
cluster, hercdb and Globus faked, to pin what reaches sbatch and the ledger.

Skipped when the pipeline extra isn't installed.
"""
import json

import pytest

pytestmark = pytest.mark.pipeline

try:
    import cluster
    import deploy_autoqueue as daq
    import submit_uber_pipeline as uber
except ImportError as e:  # pragma: no cover - depends on the installed extras
    pytest.skip(f'pipeline dependencies not installed: {e}',
                allow_module_level=True)

from conftest import FakeSbatch, make_layout


def web_path(oid, ts='20260901_000000'):
    return f'Processed/{oid[:9]}/Web/{oid}_webify_{ts}'


def want(uuid, oid, ts='20260901_000000'):
    return {'uuid': uuid, 'path': web_path(oid, ts), 'object_id': oid,
            'last_notes': None}


def deployed(oid, ts='20260901_000000', uuid=None):
    return {'output_path': web_path(oid, ts), 'uuid': uuid,
            'pipeline_id': None, 'group_title': oid, 'item_title': '',
            'sort': [0, 0, oid]}


def catalog(*rows):
    """`wanted()`'s pair from rows: the rows by artifact, and their owners."""
    return ({r['uuid']: r for r in rows},
            {r['path']: r['uuid'] for r in rows})


# --------------------------------------------------------------------------
# reconcile
# --------------------------------------------------------------------------

def test_an_undeployed_artifact_is_published():
    plan = daq.reconcile(*catalog(want('a1', 'PHerc0001Cr01')), {})
    assert [r['object_id'] for r in plan.publish] == ['PHerc0001Cr01']
    assert plan.publish[0]['replaces'] == []
    assert plan.retract == []


def test_an_artifact_already_live_from_its_dataset_is_left_alone():
    plan = daq.reconcile(*catalog(want('a1', 'PHerc0001Cr01')),
                         {'PHerc0001Cr01': deployed('PHerc0001Cr01')})
    assert plan.publish == [] and plan.retract == []


def test_a_newer_dataset_under_the_same_id_replaces_in_place():
    rows, owner = catalog(want('a1', 'PHerc0001Cr01', '20260902_000000'))
    owner[web_path('PHerc0001Cr01')] = 'a1'
    plan = daq.reconcile(rows, owner,
                         {'PHerc0001Cr01': deployed('PHerc0001Cr01')})
    assert [r['path'] for r in plan.publish] == [
        web_path('PHerc0001Cr01', '20260902_000000')]
    assert plan.publish[0]['replaces'] == []
    assert plan.retractions() == []


def test_a_new_object_id_for_a_live_artifact_retracts_the_old_one():
    """One artifact, one live object: `uuids.json` cannot name two."""
    rows, owner = catalog(want('a1', 'PHerc0001Cr01_Fackelmann'))
    owner[web_path('PHerc0001Cr01')] = 'a1'
    plan = daq.reconcile(rows, owner,
                         {'PHerc0001Cr01': deployed('PHerc0001Cr01')})
    assert plan.publish[0]['object_id'] == 'PHerc0001Cr01_Fackelmann'
    assert plan.publish[0]['replaces'] == ['PHerc0001Cr01']
    assert plan.retract == []


def test_a_record_hercdb_no_longer_knows_is_traced_by_its_uuid():
    rows, owner = catalog(want('a1', 'PHerc0001Cr01_Fackelmann'))
    state = {'PHerc0001Cr01': deployed('PHerc0001Cr01', uuid='a1')}
    plan = daq.reconcile(rows, owner, state)
    assert plan.publish[0]['replaces'] == ['PHerc0001Cr01']


def test_an_object_whose_artifact_has_no_dataset_is_retracted():
    rows, owner = catalog(want('a1', 'PHerc0001Cr01'))
    owner[web_path('PHerc0002Cr01')] = 'a2'
    state = {'PHerc0001Cr01': deployed('PHerc0001Cr01'),
             'PHerc0002Cr01': deployed('PHerc0002Cr01'),
             'PHerc0003Cr01': deployed('PHerc0003Cr01')}
    plan = daq.reconcile(rows, owner, state)
    assert plan.publish == []
    assert plan.retract == ['PHerc0002Cr01', 'PHerc0003Cr01']


def test_an_object_id_two_artifacts_claim_is_skipped():
    plan = daq.reconcile(*catalog(want('a1', 'PHerc0001Cr01'),
                                  want('a2', 'PHerc0001Cr01', '20260902_000000')),
                         {})
    assert plan.publish == []
    assert len(plan.skipped) == 2


def test_an_object_id_live_for_another_artifact_waits_for_its_retraction():
    """The job refuses publishing and retracting one id in a run."""
    rows, owner = catalog(want('a2', 'PHerc0001Cr01', '20260902_000000'))
    state = {'PHerc0001Cr01': deployed('PHerc0001Cr01', uuid='a1')}
    plan = daq.reconcile(rows, owner, state)
    assert plan.publish == []
    assert plan.retract == ['PHerc0001Cr01']
    assert 'another artifact' in plan.skipped[0][1]


# --------------------------------------------------------------------------
# hold
# --------------------------------------------------------------------------

def plan_with(n_retract=0, n_supersede=0, n_publish=0):
    plan = daq.Plan()
    plan.retract = [f'R{i}' for i in range(n_retract)]
    plan.publish = ([{'path': f'p{i}', 'replaces': []}
                     for i in range(n_publish)]
                    + [{'path': f's{i}', 'replaces': [f'S{i}']}
                       for i in range(n_supersede)])
    return plan


def test_a_few_retractions_from_a_large_catalog_go_ahead():
    plan = plan_with(n_retract=3)
    assert daq.hold(plan, n_live=100) == []
    assert plan.retract == ['R0', 'R1', 'R2']


def test_more_than_the_jobs_cap_is_held_however_large_the_catalog():
    plan = plan_with(n_retract=daq.DEFAULT_MAX_RETRACT + 1)
    assert len(daq.hold(plan, n_live=10_000)) == daq.DEFAULT_MAX_RETRACT + 1
    assert plan.retract == []


def test_a_large_share_of_a_small_catalog_is_held():
    plan = plan_with(n_retract=3)
    assert daq.hold(plan, n_live=10) == ['R0', 'R1', 'R2']


def test_a_hold_keeps_plain_publishes_and_drops_replacements():
    """A replacement published without its retraction would put two objects
    live for one artifact."""
    plan = plan_with(n_retract=20, n_supersede=2, n_publish=3)
    held = daq.hold(plan, n_live=100)
    assert set(held) >= {'S0', 'S1'}
    assert [r['path'] for r in plan.publish] == ['p0', 'p1', 'p2']


def test_the_hold_file_is_a_retract_file_and_clears_itself(tmp_path):
    path = tmp_path / daq.HELD_NAME
    daq.write_held(path, ['A', 'B'], 't', 5)
    import pipeline_deploy
    assert pipeline_deploy.read_retract_file(path) == ['A', 'B']
    daq.write_held(path, [], 't', 5)
    assert not path.exists()


# --------------------------------------------------------------------------
# wanted
# --------------------------------------------------------------------------

class FakeBackend:
    def __init__(self, datasets):
        self.datasets = datasets     # uuid -> [record]

    def check(self):
        return True

    def get_pipelines(self):
        return ([{'artifact_uuid': u} for u in self.datasets]
                + [{'artifact_uuid': ''}])

    def get_datasets_for_educelabid(self, uuid, ds_type):
        assert ds_type == 'WebProcessed'
        return self.datasets.get(uuid, [])


def ds(path, complete='True'):
    return {'path': path, 'type': 'WebProcessed', 'complete': complete}


def test_wanted_takes_the_newest_usable_dataset_and_names_its_object():
    old, new, broken = (web_path('PHerc0001Cr01', ts) for ts in
                        ('20260901_000000', '20260902_000000',
                         '20260903_000000'))
    rows, owner = daq.wanted(FakeBackend(
        {'a1': [ds(old), ds(new), ds(broken, complete='False')]}))
    assert rows == {'a1': want('a1', 'PHerc0001Cr01', '20260902_000000')}
    assert owner == {old: 'a1', new: 'a1', broken: 'a1'}


def test_wanted_skips_an_artifact_with_no_usable_dataset():
    rows, _ = daq.wanted(FakeBackend(
        {'a1': [ds(web_path('PHerc0001Cr01'), complete='False')]}))
    assert rows == {}


# --------------------------------------------------------------------------
# the jobs it queues
# --------------------------------------------------------------------------

@pytest.fixture
def jobs(tmp_path, monkeypatch):
    fake = FakeSbatch()
    monkeypatch.setattr(uber, 'sbatch', fake)
    layout = make_layout(tmp_path)
    return fake, layout


def job_args(fake, uber_job_id, name):
    for args in fake.calls:
        if f'--job-name={uber_job_id}-{name}' in args:
            return args
    raise AssertionError(f'no {name} job: {fake.calls}')


def test_a_publish_stages_then_deploys_after_it(jobs):
    fake, layout = jobs
    paths = [web_path('PHerc0001Cr01')]
    daq.queue_deploy('uber-t', paths, ['OLD'], layout.profile, layout, False)
    stage = job_args(fake, 'uber-t', 'deploy-stage')
    deploy = job_args(fake, 'uber-t', 'deploy')
    assert paths[0] in stage
    assert '--dependency=afterok:1001' in deploy
    tail = deploy[deploy.index('pipeline_deploy.py'):]
    assert tail == ['pipeline_deploy.py', '--skip-invalid', '--retract=OLD',
                    *paths]
    assert (layout.shared_dir / 'uber-t.id').read_text() == '1001\n1002\n'


def test_the_transfer_asks_for_one_core_a_little_memory_and_no_gpu(jobs):
    fake, layout = jobs
    daq.queue_deploy('uber-t', [web_path('PHerc0001Cr01')], [],
                     layout.profile, layout, False)
    gres = layout.profile.gpu_gres.rsplit(':', 1)[0]
    stage = job_args(fake, 'uber-t', 'deploy-stage')
    for arg in ('--cpus-per-task=1', f'--mem={uber.TRANSFER_MEM}',
                f'--gres={gres}:0'):
        assert arg in stage
    assert f'--gres={gres}:0' not in job_args(fake, 'uber-t', 'deploy')


@pytest.mark.parametrize('gpu_gres, expected', [
    ('h100:1', '--gres=h100:0'),
    ('gpu:1', '--gres=gpu:0'),
    ('gpu:a100:2', '--gres=gpu:a100:0'),
])
def test_the_zero_gpu_request_keeps_the_clusters_gres_name(gpu_gres, expected):
    queue = uber.StageQueue('uber-t', [], None, True, None, gpu_gres=gpu_gres)
    assert expected in queue.transfer_alloc()


def test_a_retraction_alone_stages_nothing(jobs):
    fake, layout = jobs
    daq.queue_deploy('uber-t', [], ['OLD'], layout.profile, layout, False)
    assert len(fake.calls) == 1
    assert not any(a.startswith('--dependency') for a in fake.calls[0])


# --------------------------------------------------------------------------
# whole ticks
# --------------------------------------------------------------------------

@pytest.fixture
def tick(tmp_path, monkeypatch):
    """Run one real (not dry-run) tick against fakes; return the sbatch fake."""
    layout = make_layout(tmp_path)
    state_dir = tmp_path / 'web-deploy'
    state_dir.mkdir()
    fake = FakeSbatch()

    monkeypatch.setattr(uber, 'sbatch', fake)
    monkeypatch.setattr(daq, 'Layout', lambda _profile: layout)
    monkeypatch.setattr(daq.cluster, 'load_deploy_profile',
                        lambda _p: cluster.DeployProfile(
                            data_host='h', data_root='/d',
                            state_dir=state_dir, ssh_identity=None))
    monkeypatch.setattr('educelab.globus.login', lambda *_a: None)
    monkeypatch.setattr('educelab.globus.config.endpoint_uuids', lambda: [])

    def run(datasets, state=None, on_cluster=frozenset(), argv=()):
        if state is not None:
            (state_dir / 'deployed.json').write_text(json.dumps(state))
        monkeypatch.setattr(daq, 'make_backend',
                            lambda _a: FakeBackend(datasets))
        monkeypatch.setattr(daq, 'in_flight_pipeline_ids',
                            lambda: set(on_cluster))
        daq.main(['--cluster', 'lcc', *argv])
        return fake

    run.layout = layout
    run.ledger = lambda: [json.loads(line) for line in
                          (layout.shared_dir / daq.LEDGER_NAME)
                          .read_text().splitlines()]
    return run


def test_a_tick_queues_one_chain_and_ledgers_it_first(tick):
    fake = tick({'a1': [ds(web_path('PHerc0001Cr01'))]})
    names = [a.split('=', 1)[1].split('-', 2)[2] for args in fake.calls for a in args
             if a.startswith('--job-name=')]
    assert names == ['deploy-stage', 'deploy']
    queued = [r for r in tick.ledger() if r['disposition'] == 'queued']
    assert queued[0]['publish'] == [web_path('PHerc0001Cr01')]
    assert (tick.layout.shared_dir / daq.HEARTBEAT_NAME).exists()


def test_a_tick_publishes_everything_that_changed_by_default(tick):
    datasets = {f'a{i}': [ds(web_path(f'PHerc{i:04d}Cr01'))]
                for i in range(1, 26)}
    tick(datasets)
    queued = [r for r in tick.ledger() if r['disposition'] == 'queued']
    assert len(queued[0]['publish']) == 25


def test_a_tick_does_nothing_while_its_last_chain_is_in_flight(tick):
    tick({'a1': [ds(web_path('PHerc0001Cr01'))]})
    first = [r for r in tick.ledger() if r['disposition'] == 'queued'][0]
    fake = tick({'a1': [ds(web_path('PHerc0001Cr01'))]},
                on_cluster={first['uber_job_id']})
    assert len(fake.calls) == 2  # only the first tick's two jobs


def test_a_dataset_is_parked_after_the_retry_cap(tick):
    datasets = {'a1': [ds(web_path('PHerc0001Cr01'))]}
    for _ in range(daq.DEFAULT_RETRY_CAP):
        tick(datasets)
    fake = tick(datasets)
    assert len(fake.calls) == 2 * daq.DEFAULT_RETRY_CAP
    assert any(r['disposition'] == 'retry-capped' for r in tick.ledger())


def test_an_empty_work_list_over_a_live_catalog_is_refused(tick):
    with pytest.raises(SystemExit):
        tick({}, state={'PHerc0001Cr01': deployed('PHerc0001Cr01')})
    assert tick.ledger()[-1]['disposition'] == 'tick-skipped'


def test_a_mass_retraction_is_held_and_written_down(tick):
    state = {f'PHerc{i:04d}Cr01': deployed(f'PHerc{i:04d}Cr01')
             for i in range(1, 13)}
    fake = tick({'a1': [ds(web_path('PHerc0001Cr01'))]}, state=state)
    assert fake.calls == []
    held = (tick.layout.shared_dir / daq.HELD_NAME).read_text()
    assert 'PHerc0012Cr01' in held
    assert any(r['disposition'] == 'retractions-held' for r in tick.ledger())


def test_a_dry_run_leaves_no_attempt_behind(tick):
    datasets = {'a1': [ds(web_path('PHerc0001Cr01'))]}
    for _ in range(daq.DEFAULT_RETRY_CAP + 1):
        tick(datasets, argv=['-n'])
    assert not (tick.layout.shared_dir / daq.LEDGER_NAME).exists()
    fake = tick(datasets)
    assert len(fake.calls) == 2


def test_retry_all_releases_every_parked_dataset_for_one_tick(tick):
    datasets = {f'a{i}': [ds(web_path(f'PHerc{i:04d}Cr01'))] for i in (1, 2)}
    for _ in range(daq.DEFAULT_RETRY_CAP):
        tick(datasets)
    tick(datasets, argv=['--retry-all'])
    queued = [r for r in tick.ledger() if r['disposition'] == 'queued']
    assert len(queued[-1]['publish']) == 2
    assert len(queued) == daq.DEFAULT_RETRY_CAP + 1
    tick(datasets)
    assert len([r for r in tick.ledger()
                if r['disposition'] == 'queued']) == len(queued)
