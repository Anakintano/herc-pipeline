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


def swapped_trays():
    """Two trays whose hercdb labels were swapped, each rebuilt under its
    corrected name: a1's old object is a2's new id and vice versa."""
    rows, owner = catalog(want('a1', 'PHerc0001Cr10', '20261201_000000'),
                          want('a2', 'PHerc0001Cr03', '20261201_000000'))
    owner[web_path('PHerc0001Cr03')] = 'a1'
    owner[web_path('PHerc0001Cr10')] = 'a2'
    state = {'PHerc0001Cr03': deployed('PHerc0001Cr03', uuid='a1'),
             'PHerc0001Cr10': deployed('PHerc0001Cr10', uuid='a2')}
    return rows, owner, state


def test_two_artifacts_trading_object_ids_publish_together():
    """Each overwrites the other's old object, so nothing is retracted."""
    plan = daq.reconcile(*swapped_trays())
    assert plan.skipped == []
    assert sorted((r['uuid'], r['object_id'], r['with'])
                  for r in [{**r, 'with': tuple(r['with'])}
                            for r in plan.publish]) == [
        ('a1', 'PHerc0001Cr10', ('a2',)), ('a2', 'PHerc0001Cr03', ('a1',))]
    assert plan.retractions() == []


def test_a_handover_waits_while_the_holder_cannot_move():
    """a1's move is skipped, so a2 cannot have a1's id this tick."""
    rows, owner, state = swapped_trays()
    rows['a2'] = want('a2', 'PHerc0001Cr03', '20261201_000000')
    rows['a3'] = want('a3', 'PHerc0001Cr10', '20261202_000000')
    owner[rows['a3']['path']] = 'a3'
    plan = daq.reconcile(rows, owner, state)
    assert plan.publish == []
    reasons = {r['uuid']: why for r, why in plan.skipped}
    assert 'another artifact' in reasons['a2']
    assert 'claimed by 2' in reasons['a1']


def test_a_handover_into_a_freed_id_retracts_only_what_nobody_takes():
    """a1 moves to a new id and a2 takes a1's old one; a2's own old id goes."""
    rows, owner = catalog(want('a1', 'PHerc0001Cr10', '20261201_000000'),
                          want('a2', 'PHerc0001Cr03', '20261201_000000'))
    owner[web_path('PHerc0001Cr03')] = 'a1'
    owner[web_path('PHerc0001Cr03_old')] = 'a2'
    state = {'PHerc0001Cr03': deployed('PHerc0001Cr03', uuid='a1'),
             'PHerc0001Cr03_old': deployed('PHerc0001Cr03_old', uuid='a2')}
    plan = daq.reconcile(rows, owner, state)
    assert plan.skipped == []
    assert {r['uuid']: r['replaces'] for r in plan.publish} == {
        'a1': [], 'a2': ['PHerc0001Cr03_old']}


def test_half_a_handover_is_not_published():
    plan = daq.reconcile(*swapped_trays())
    assert daq.whole(plan.publish[:1]) == []
    assert len(daq.whole(plan.publish)) == 2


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


def ds(path, complete='True', released=True):
    return {'path': path, 'type': 'WebProcessed', 'complete': complete,
            'released': released}


def test_wanted_takes_the_newest_usable_dataset_and_names_its_object():
    old, new, broken = (web_path('PHerc0001Cr01', ts) for ts in
                        ('20260901_000000', '20260902_000000',
                         '20260903_000000'))
    rows, owner, _ = daq.wanted(FakeBackend(
        {'a1': [ds(old), ds(new), ds(broken, complete='False')]}))
    assert rows == {'a1': want('a1', 'PHerc0001Cr01', '20260902_000000')}
    assert owner == {old: 'a1', new: 'a1', broken: 'a1'}


def test_wanted_skips_an_artifact_with_no_usable_dataset():
    rows, _, _ = daq.wanted(FakeBackend(
        {'a1': [ds(web_path('PHerc0001Cr01'), complete='False')]}))
    assert rows == {}


def test_wanted_takes_only_released_datasets_but_owns_them_all():
    old, new, hidden = (web_path('PHerc0001Cr01'),
                        web_path('PHerc0001Cr01', '20260902_000000'),
                        web_path('PHerc0002Cr01'))
    rows, owner, _ = daq.wanted(FakeBackend(
        {'a1': [ds(old), ds(new, released=False)],
         'a2': [ds(hidden, released=False)]}))
    assert rows == {'a1': want('a1', 'PHerc0001Cr01')}
    assert owner == {old: 'a1', new: 'a1', hidden: 'a2'}


def test_wanted_never_falls_back_to_a_dataset_built_under_another_label():
    """a1 was relabelled Cr03 -> Cr10; its old dataset names what is now a2."""
    theirs = web_path('PHerc0001Cr03', '20260903_000000')
    rows, owner, _ = daq.wanted(FakeBackend(
        {'a1': [ds(web_path('PHerc0001Cr03')),
                ds(web_path('PHerc0001Cr10', '20260902_000000'),
                   released=False)],
         'a2': [ds(theirs)]}))
    assert rows == {'a2': want('a2', 'PHerc0001Cr03', '20260903_000000')}
    state = {'PHerc0001Cr10': deployed('PHerc0001Cr10', '20260902_000000')}
    plan = daq.reconcile(rows, owner, state)
    assert [r['path'] for r in plan.publish] == [theirs]
    assert plan.retract == ['PHerc0001Cr10'] and plan.skipped == []


def test_a_dataset_with_no_released_flag_is_not_public():
    record = ds(web_path('PHerc0001Cr01'))
    del record['released']
    assert daq.wanted(FakeBackend({'a1': [record]}))[0] == {}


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


def test_a_tick_retracts_a_live_dataset_that_is_no_longer_released(tick):
    oids = [f'PHerc{i:04d}Cr01' for i in range(1, 7)]
    fake = tick({oid: [ds(web_path(oid), released=oid != oids[0])]
                 for oid in oids},
                state={oid: deployed(oid) for oid in oids})
    assert len(fake.calls) == 1
    assert f'--retract={oids[0]}' in fake.calls[0]
    queued = [r for r in tick.ledger() if r['disposition'] == 'queued'][0]
    assert (queued['publish'], queued['retract']) == ([], [oids[0]])


def test_unreleasing_the_whole_catalog_is_held_for_a_person(tick):
    path = web_path('PHerc0001Cr01')
    fake = tick({'a1': [ds(path, released=False)]},
                state={'PHerc0001Cr01': deployed('PHerc0001Cr01')})
    assert fake.calls == []
    held = (tick.layout.shared_dir / daq.HELD_NAME).read_text()
    assert held.endswith('\nPHerc0001Cr01\n')


OLD, NEW = '20260901_000000', '20260902_000000'


def others(n=9):
    """Settled artifacts, so one retraction is a small share of the catalog."""
    oids = [f'PHerc{i:04d}Cr01' for i in range(2, n + 2)]
    return ({oid: [ds(web_path(oid))] for oid in oids},
            {oid: deployed(oid) for oid in oids})


def test_an_unreleased_object_comes_down_when_its_replacement_is_parked(tick):
    oid = 'PHerc0001Cr01'
    datasets, state = others()
    datasets['a1'] = [ds(web_path(oid, OLD)),
                      ds(web_path(oid, NEW), released=False)]
    state[oid] = deployed(oid, NEW)
    for _ in range(daq.DEFAULT_RETRY_CAP + 1):
        tick(datasets, state=state)
    queued = [(r['publish'], r['retract']) for r in tick.ledger()
              if r['disposition'] == 'queued']
    assert queued == [([web_path(oid, OLD)], [])] * daq.DEFAULT_RETRY_CAP + [
        ([], [oid])]


def test_an_unreleased_object_comes_down_when_its_replacement_is_skipped(tick):
    """Both artifacts' datasets name one object id, so neither can go out."""
    oid = 'PHerc0001Cr01'
    datasets, state = others()
    datasets['a1'] = [ds(web_path(oid, OLD)),
                      ds(web_path(oid, NEW), released=False)]
    datasets['b1'] = [ds(web_path(oid, '20260801_000000'))]
    state[oid] = deployed(oid, NEW)
    tick(datasets, state=state)
    queued = [r for r in tick.ledger() if r['disposition'] == 'queued'][0]
    assert (queued['publish'], queued['retract']) == ([], [oid])


def test_a_dataset_parked_again_after_going_live_is_named_again(tick, capsys):
    path = web_path('PHerc0001Cr01')
    datasets = {'a1': [ds(path)]}
    for _ in range(2):
        for _ in range(daq.DEFAULT_RETRY_CAP + 1):
            tick(datasets, state={})
        assert f'parked {path}' in capsys.readouterr().out
        tick(datasets, state={'PHerc0001Cr01': deployed('PHerc0001Cr01')})
    assert sum(r['disposition'] == 'retry-capped' for r in tick.ledger()) == 2


def test_many_stranded_objects_are_held_like_any_mass_retraction(tick):
    datasets, state = others(100)
    oids = [f'PHerc{i:04d}Cr01' for i in range(500, 511)]
    for oid in oids:
        datasets[oid] = [ds(web_path(oid, OLD)),
                         ds(web_path(oid, NEW), released=False)]
        state[oid] = deployed(oid, NEW)
    fake = tick(datasets, state=state, argv=['--limit', '0'])
    assert fake.calls == []
    held = (tick.layout.shared_dir / daq.HELD_NAME).read_text()
    assert all(oid in held for oid in oids)


def test_going_live_clears_a_datasets_attempts(tick):
    """Switching the released dataset back and forth never parks either."""
    oid = 'PHerc0001Cr01'
    state = {}
    for i in range(2 * daq.DEFAULT_RETRY_CAP + 2):
        ts = OLD if i % 2 else NEW
        tick({'a1': [ds(web_path(oid, OLD)),
                     ds(web_path(oid, NEW), released=ts == NEW)]}, state=state)
        queued = [r for r in tick.ledger() if r['disposition'] == 'queued']
        assert len(queued) == i + 1
        assert queued[-1]['publish'] == [web_path(oid, ts)]
        state = {oid: deployed(oid, ts)}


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
