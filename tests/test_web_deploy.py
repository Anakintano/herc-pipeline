"""Tests for the web deployment job: what it publishes, and in what order.

`pipeline_deploy.py` is the one pipeline script whose correctness is mostly
*sequence*. Every upload it runs is individually harmless; what makes the
catalog consistent is that an index is never uploaded before the assets it
names, and that the deployed record is never written before the upload it
claims. Neither is visible in a diff, and neither fails loudly when it breaks --
the viewer just 404s an object -- so the ordering is pinned here.

The validation half is the other reason: this runs unattended over datasets
nobody looked at, so a malformed one has to stop the run rather than publish a
half-catalog.

Skipped when the pipeline extra isn't installed, like its sibling suites.
"""
import json
from pathlib import Path, PurePosixPath

import pytest

pytestmark = pytest.mark.pipeline

try:
    import pipeline_deploy
    from cluster import DeployProfile
except ImportError as e:  # pragma: no cover - depends on the installed extras
    pytest.skip(f'pipeline dependencies not installed: {e}',
                allow_module_level=True)


def make_dataset(data_root: Path, object_id: str, *, group: str, item: str,
                 papyrus: str, cornice: str, complete: bool = True,
                 jpgs: int = 2, stamp: str = '20260804_121458',
                 uuid: str = 'default') -> Path:
    """A published webify dataset, in the shape pipeline_webify leaves one.

    Only the parts the deploy reads: the record, preppy's single-object index,
    the object manifest and the JPEG ladder. `uuid` defaults to one per tray;
    pass None for a record that has none.
    """
    if uuid == 'default':
        uuid = f'uuid-{papyrus}-{cornice}'
    sample = {'Papyrus': papyrus, 'Cornice': cornice}
    if uuid is not None:
        sample['EduceLab UUID'] = uuid
    dataset = data_root / 'Processed' / f'PHerc{papyrus}' / 'Web' / \
        f'{object_id}_webify_{stamp}'
    voyager = dataset / 'voyager' / object_id
    voyager.mkdir(parents=True)
    (dataset / 'jpg').mkdir()

    (dataset / 'metadata.json').write_text(json.dumps({
        'dataset_type': 'web',
        'complete': complete,
        'sample': sample,
        'environment': {'uber_job_id': f'uber-{object_id}'},
        'parameters': {'processing': {'object_id': object_id,
                                      'group_title': group,
                                      'item_title': item}},
    }))
    (dataset / 'voyager' / 'index.json').write_text(json.dumps({
        'objects': [{'id': object_id, 'title': f'{group}, {item}',
                     'manifest': f'{object_id}/manifest.json',
                     'thumb': f'{object_id}/{object_id}_thumb.jpg'}]}))
    (voyager / 'manifest.json').write_text(json.dumps({
        'id': object_id,
        'title': f'{group}, {item}',
        'units': 'cm',
        'variants': [{'id': 'rgb', 'label': 'Spectral RGB',
                      'uri': f'{object_id}_rgb.abc123.glb', 'default': True},
                     {'id': 'ir1050_fe1', 'label': 'IR 1050 (FE1)',
                      'uri': f'{object_id}_ir1050_fe1.def456.glb'}]}))
    (voyager / f'{object_id}_rgb.abc123.glb').write_text('glb')
    for i in range(jpgs):
        (dataset / 'jpg' / f'{object_id}_{i}_2048x1536.jpg').write_text('jpg')
    return dataset


@pytest.fixture
def data_root(tmp_path):
    root = tmp_path / 'herculaneum'
    root.mkdir()
    return root


@pytest.fixture
def deploy(tmp_path):
    return DeployProfile(
        data_host='deploy@data.example.org',
        data_root=PurePosixPath('/srv/data/herculaneum'),
        state_dir=tmp_path / 'web-deploy',
        ssh_identity=None,
    )


@pytest.fixture
def recorder(monkeypatch):
    """Swap the command runner for one that records instead of running.

    Records each argv in order, which is what the ordering assertions read.
    """
    calls = []

    class Recording(pipeline_deploy.Runner):
        def __call__(self, cmd, *, step_name='command'):
            calls.append([str(c) for c in cmd])

    monkeypatch.setattr(pipeline_deploy, 'Runner', Recording)
    return calls


def run_main(monkeypatch, data_root, deploy, datasets, *extra):
    """Drive `main()` over these datasets, with the deploy profile stubbed."""
    monkeypatch.setattr(pipeline_deploy, 'load_deploy_profile',
                        lambda _profile: deploy)
    argv = ['pipeline_deploy.py', *[str(d) for d in datasets],
            '--data-root', str(data_root), *extra]
    monkeypatch.setattr('sys.argv', argv)
    pipeline_deploy.main()


def destinations(calls):
    """Where each recorded upload went, in order, relative to the catalog."""
    root = 'deploy@data.example.org:/srv/data/herculaneum/'
    return [cmd[-1].removeprefix(root) for cmd in calls]


# --- reading a dataset ------------------------------------------------------

def test_reads_what_publishing_needs(data_root):
    dataset = make_dataset(data_root, 'PHerc0010Cr01', group='P.Herc. 10',
                           item='Cr. 1', papyrus='0010', cornice='01')
    obj = pipeline_deploy.read_dataset(dataset, data_root)

    assert obj.object_id == 'PHerc0010Cr01'
    assert obj.group_title == 'P.Herc. 10'
    assert obj.item_title == 'Cr. 1'
    assert obj.sort == (10, 1, 'PHerc0010Cr01')
    assert obj.pipeline_id == 'uber-PHerc0010Cr01'
    assert obj.uuid == 'uuid-0010-01'
    assert len(obj.jpgs) == 2
    # Recorded the way hercdb records it: relative to the data root.
    assert obj.output_path == \
        'Processed/PHerc0010/Web/PHerc0010Cr01_webify_20260804_121458'


def test_refuses_an_incomplete_dataset(data_root):
    dataset = make_dataset(data_root, 'PHerc0010Cr01', group='P.Herc. 10',
                           item='Cr. 1', papyrus='0010', cornice='01',
                           complete=False)
    with pytest.raises(SystemExit, match='not marked complete'):
        pipeline_deploy.read_dataset(dataset, data_root)


def test_skip_invalid_publishes_the_rest_of_the_batch(
        monkeypatch, data_root, deploy, recorder):
    """The dispatcher's batches are whatever hercdb listed, so one bad dataset
    must not hold back the others queued with it."""
    good = make_dataset(data_root, 'PHerc0010Cr01', group='P.Herc. 10',
                        item='Cr. 1', papyrus='0010', cornice='01')
    bad = make_dataset(data_root, 'PHerc0010Cr02', group='P.Herc. 10',
                       item='Cr. 2', papyrus='0010', cornice='02',
                       complete=False)
    run_main(monkeypatch, data_root, deploy, [bad, good], '--skip-invalid')
    state = json.loads((deploy.state_dir / 'deployed.json').read_text())
    assert list(state) == ['PHerc0010Cr01']


def test_without_skip_invalid_one_bad_dataset_stops_the_run(
        monkeypatch, data_root, deploy, recorder):
    good = make_dataset(data_root, 'PHerc0010Cr01', group='P.Herc. 10',
                        item='Cr. 1', papyrus='0010', cornice='01')
    bad = make_dataset(data_root, 'PHerc0010Cr02', group='P.Herc. 10',
                       item='Cr. 2', papyrus='0010', cornice='02',
                       complete=False)
    with pytest.raises(SystemExit, match='not marked complete'):
        run_main(monkeypatch, data_root, deploy, [bad, good])
    assert recorder == []


def test_refuses_an_id_that_disagrees_with_its_manifest(data_root):
    dataset = make_dataset(data_root, 'PHerc0010Cr01', group='P.Herc. 10',
                           item='Cr. 1', papyrus='0010', cornice='01')
    manifest = dataset / 'voyager' / 'PHerc0010Cr01' / 'manifest.json'
    data = json.loads(manifest.read_text())
    data['id'] = 'PHerc10Cr1'
    manifest.write_text(json.dumps(data))
    with pytest.raises(SystemExit, match='does not match'):
        pipeline_deploy.read_dataset(dataset, data_root)


@pytest.mark.parametrize('index', [
    {'objects': [{'id': 'PHerc0010Cr01',
                  'manifest': 'PHerc0010Cr01/manifest.json'}]},
    [{'title': 'P.Herc. 10', 'subitems': [
        {'title': 'Cr. 1', 'object': 'PHerc0010Cr01',
         'manifest': 'PHerc0010Cr01/manifest.json'}]}],
], ids=['flat (preppy < 1.3)', 'tree (preppy 1.3)'])
def test_reads_a_dataset_with_either_preppy_index_layout(data_root, index):
    dataset = make_dataset(data_root, 'PHerc0010Cr01', group='P.Herc. 10',
                           item='Cr. 1', papyrus='0010', cornice='01')
    (dataset / 'voyager' / 'index.json').write_text(json.dumps(index))
    obj = pipeline_deploy.read_dataset(dataset, data_root)
    assert (obj.object_id, obj.group_title) == ('PHerc0010Cr01', 'P.Herc. 10')


def test_refuses_a_manifest_without_exactly_one_default(data_root):
    dataset = make_dataset(data_root, 'PHerc0010Cr01', group='P.Herc. 10',
                           item='Cr. 1', papyrus='0010', cornice='01')
    manifest = dataset / 'voyager' / 'PHerc0010Cr01' / 'manifest.json'
    data = json.loads(manifest.read_text())
    data['variants'][1]['default'] = True
    manifest.write_text(json.dumps(data))
    with pytest.raises(SystemExit, match='exactly one default variant'):
        pipeline_deploy.read_dataset(dataset, data_root)


def test_an_unsortable_tray_sorts_last_instead_of_raising(data_root):
    dataset = make_dataset(data_root, 'PHerc0021Scorze3', group='P.Herc. 21',
                           item='Scorze 3', papyrus='0021', cornice='Scorze 3')
    obj = pipeline_deploy.read_dataset(dataset, data_root)
    assert obj.sort == (21, pipeline_deploy._UNSORTABLE, 'PHerc0021Scorze3')


# --- selection --------------------------------------------------------------

def test_skips_an_object_already_deployed_from_this_dataset(data_root, caplog):
    dataset = make_dataset(data_root, 'PHerc0010Cr01', group='P.Herc. 10',
                           item='Cr. 1', papyrus='0010', cornice='01')
    obj = pipeline_deploy.read_dataset(dataset, data_root)
    state = {obj.object_id: {'output_path': obj.output_path}}

    logger = pipeline_deploy.logging.getLogger('test')
    assert pipeline_deploy.select([obj], state, False, logger) == []
    assert pipeline_deploy.select([obj], state, True, logger) == [obj]


def test_deploys_an_object_whose_dataset_has_moved_on(data_root):
    dataset = make_dataset(data_root, 'PHerc0010Cr01', group='P.Herc. 10',
                           item='Cr. 1', papyrus='0010', cornice='01')
    obj = pipeline_deploy.read_dataset(dataset, data_root)
    state = {obj.object_id: {'output_path': 'Processed/PHerc0010/Web/older'}}

    logger = pipeline_deploy.logging.getLogger('test')
    assert pipeline_deploy.select([obj], state, False, logger) == [obj]


def test_refuses_two_datasets_for_one_object(data_root):
    a = make_dataset(data_root, 'PHerc0010Cr01', group='P.Herc. 10',
                     item='Cr. 1', papyrus='0010', cornice='01')
    b = make_dataset(data_root, 'PHerc0010Cr01', group='P.Herc. 10',
                     item='Cr. 1', papyrus='0010', cornice='01',
                     stamp='20260905_000000')
    objects = [pipeline_deploy.read_dataset(d, data_root) for d in (a, b)]
    logger = pipeline_deploy.logging.getLogger('test')
    with pytest.raises(SystemExit, match='two datasets for PHerc0010Cr01'):
        pipeline_deploy.select(objects, {}, False, logger)


# --- the index --------------------------------------------------------------

def state_of(*objects):
    return {o.object_id: o.record('2026-09-19T00:00:00+00:00')
            for o in objects}


def test_index_groups_trays_under_their_papyrus_in_order(data_root):
    objects = [pipeline_deploy.read_dataset(d, data_root) for d in (
        make_dataset(data_root, 'PHerc0010Cr02', group='P.Herc. 10',
                     item='Cr. 2', papyrus='0010', cornice='02'),
        make_dataset(data_root, 'PHerc0010Cr01', group='P.Herc. 10',
                     item='Cr. 1', papyrus='0010', cornice='01'),
        make_dataset(data_root, 'PHerc0118Cr01', group='P.Herc. 118',
                     item='Cr. 1', papyrus='0118', cornice='01'))]

    index = pipeline_deploy.build_index(state_of(*objects))

    assert [g['title'] for g in index] == ['P.Herc. 10', 'P.Herc. 118']
    assert [leaf['title'] for leaf in index[0]['subitems']] == ['Cr. 1', 'Cr. 2']
    # Relative to the catalog root, which the viewer reaches as its own data/.
    assert index[0]['subitems'][0]['manifest'] == \
        'voyager/PHerc0010Cr01/manifest.json'


def test_index_natural_sorts_groups_and_trays_by_title():
    # Records deployed in different runs can carry stale or missing sort keys;
    # the titles alone decide the order.
    state = {
        'PHerc1065Cr01': {'group_title': 'P.Herc. 1065', 'item_title': 'Cr. 1',
                          'sort': [1065, 1, 'PHerc1065Cr01']},
        'PHerc0072Cr10': {'group_title': 'P.Herc. 72', 'item_title': 'Cr. 10'},
        'PHerc0072Cr02': {'group_title': 'P.Herc. 72', 'item_title': 'Cr. 2',
                          'sort': [10 ** 9, 2, 'PHerc0072Cr02']},
    }

    index = pipeline_deploy.build_index(state)

    assert [g['title'] for g in index] == ['P.Herc. 72', 'P.Herc. 1065']
    assert [leaf['title'] for leaf in index[0]['subitems']] == \
        ['Cr. 2', 'Cr. 10']


def test_uuid_map_names_one_object_per_artifact(data_root):
    objects = [pipeline_deploy.read_dataset(d, data_root) for d in (
        make_dataset(data_root, 'PHerc0118Cr02', group='P.Herc. 118',
                     item='Cr. 2', papyrus='0118', cornice='02'),
        make_dataset(data_root, 'PHerc0010Cr01', group='P.Herc. 10',
                     item='Cr. 1', papyrus='0010', cornice='01'))]

    assert pipeline_deploy.build_uuid_map(state_of(*objects)) == {
        'uuid-0010-01': {'object': 'PHerc0010Cr01',
                         'manifest': 'voyager/PHerc0010Cr01/manifest.json'},
        'uuid-0118-02': {'object': 'PHerc0118Cr02',
                         'manifest': 'voyager/PHerc0118Cr02/manifest.json'},
    }


def test_refuses_two_objects_claiming_one_uuid(monkeypatch, data_root, deploy,
                                               recorder):
    first = make_dataset(data_root, 'PHerc0010Cr01', group='P.Herc. 10',
                         item='Cr. 1', papyrus='0010', cornice='01',
                         uuid='uuid-shared')
    run_main(monkeypatch, data_root, deploy, [first])
    recorder.clear()

    # The same artifact republished under a new id, with the old one still live.
    second = make_dataset(data_root, 'PHerc0010Cr01_retake', group='P.Herc. 10',
                          item='Cr. 1', papyrus='0010', cornice='01',
                          uuid='uuid-shared')
    with pytest.raises(SystemExit, match='both claim EduceLab UUID uuid-shared'):
        run_main(monkeypatch, data_root, deploy, [second])
    # Refused before anything went up.
    assert recorder == []


def test_an_object_without_a_uuid_is_left_out_of_the_map(data_root):
    obj = pipeline_deploy.read_dataset(
        make_dataset(data_root, 'PHerc0010Cr01', group='P.Herc. 10',
                     item='Cr. 1', papyrus='0010', cornice='01', uuid=None),
        data_root)
    assert obj.uuid is None
    assert pipeline_deploy.build_uuid_map(state_of(obj)) == {}


# --- the order everything happens in ----------------------------------------

def deploy_one(monkeypatch, data_root, deploy, *extra):
    dataset = make_dataset(data_root, 'PHerc0010Cr01', group='P.Herc. 10',
                           item='Cr. 1', papyrus='0010', cornice='01')
    run_main(monkeypatch, data_root, deploy, [dataset], *extra)
    return dataset


def test_uploads_assets_before_the_index_that_names_them(
        monkeypatch, data_root, deploy, recorder):
    deploy_one(monkeypatch, data_root, deploy)
    assert destinations(recorder) == [
        'voyager/PHerc0010Cr01/',
        'jpg/PHerc0010Cr01/',
        'index.json',
        'uuids.json',
    ]


def test_records_the_deploy_only_after_the_uploads(
        monkeypatch, data_root, deploy, recorder):
    deploy_one(monkeypatch, data_root, deploy)

    state = json.loads((deploy.state_dir / 'deployed.json').read_text())
    assert set(state) == {'PHerc0010Cr01'}
    assert state['PHerc0010Cr01']['output_path'].endswith(
        'PHerc0010Cr01_webify_20260804_121458')
    assert state['PHerc0010Cr01']['pipeline_id'] == 'uber-PHerc0010Cr01'

    index = json.loads((deploy.state_dir / 'index.json').read_text())
    assert index[0]['subitems'][0]['object'] == 'PHerc0010Cr01'


def test_an_object_replaces_only_its_own_directory(
        monkeypatch, data_root, deploy, recorder):
    deploy_one(monkeypatch, data_root, deploy)
    for cmd in recorder:
        if '--delete' in cmd:
            assert cmd[-1].endswith('/PHerc0010Cr01/')


def test_a_second_run_over_the_same_dataset_publishes_nothing(
        monkeypatch, data_root, deploy, recorder):
    dataset = deploy_one(monkeypatch, data_root, deploy)
    recorder.clear()
    run_main(monkeypatch, data_root, deploy, [dataset])
    assert recorder == []


def test_a_later_object_keeps_the_earlier_ones_in_the_index(
        monkeypatch, data_root, deploy, recorder):
    deploy_one(monkeypatch, data_root, deploy)
    other = make_dataset(data_root, 'PHerc0118Cr02', group='P.Herc. 118',
                         item='Cr. 2', papyrus='0118', cornice='02')
    run_main(monkeypatch, data_root, deploy, [other])

    index = json.loads((deploy.state_dir / 'index.json').read_text())
    assert [g['subitems'][0]['object'] for g in index] == ['PHerc0010Cr01',
                                                           'PHerc0118Cr02']


def test_dry_run_touches_nothing(monkeypatch, data_root, deploy, recorder):
    deploy_one(monkeypatch, data_root, deploy, '--dry-run')
    assert not deploy.state_dir.exists()


def test_refuses_to_run_beside_another_deploy(monkeypatch, data_root, deploy,
                                              recorder):
    import fcntl
    deploy.state_dir.mkdir(parents=True)
    with (deploy.state_dir / '.lock').open('w') as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        with pytest.raises(SystemExit, match='another deploy'):
            deploy_one(monkeypatch, data_root, deploy)
    assert recorder == []


# --- retraction -------------------------------------------------------------

def deploy_two(monkeypatch, data_root, deploy):
    datasets = [
        make_dataset(data_root, 'PHerc0010Cr01', group='P.Herc. 10',
                     item='Cr. 1', papyrus='0010', cornice='01'),
        make_dataset(data_root, 'PHerc0118Cr02', group='P.Herc. 118',
                     item='Cr. 2', papyrus='0118', cornice='02')]
    run_main(monkeypatch, data_root, deploy, datasets)
    return datasets


def step_targets(calls):
    """Each recorded command as (kind, what it touches), catalog-relative."""
    root = '/srv/data/herculaneum/'
    out = []
    for cmd in calls:
        if cmd[0] == 'ssh':
            out.append(('rm', tuple(p.removeprefix(root) for p in
                                    cmd[cmd.index('--') + 1:])))
        else:
            out.append(('rsync', destinations([cmd])[0]))
    return out


def test_retract_drops_the_index_entry_before_deleting_assets(
        monkeypatch, data_root, deploy, recorder):
    deploy_two(monkeypatch, data_root, deploy)
    recorder.clear()

    run_main(monkeypatch, data_root, deploy, [], '--retract', 'PHerc0010Cr01')

    assert step_targets(recorder) == [
        ('rsync', 'index.json'),
        ('rsync', 'uuids.json'),
        ('rm', ('voyager/PHerc0010Cr01', 'jpg/PHerc0010Cr01')),
    ]
    state = json.loads((deploy.state_dir / 'deployed.json').read_text())
    assert set(state) == {'PHerc0118Cr02'}
    index = json.loads((deploy.state_dir / 'index.json').read_text())
    assert [g['subitems'][0]['object'] for g in index] == ['PHerc0118Cr02']
    uuids = json.loads((deploy.state_dir / 'uuids.json').read_text())
    assert set(uuids) == {'uuid-0118-02'}


def test_publish_and_retract_share_one_index_rewrite(
        monkeypatch, data_root, deploy, recorder):
    deploy_two(monkeypatch, data_root, deploy)
    recorder.clear()
    new = make_dataset(data_root, 'PHerc0200Cr01', group='P.Herc. 200',
                       item='Cr. 1', papyrus='0200', cornice='01')

    run_main(monkeypatch, data_root, deploy, [new], '--retract', 'PHerc0010Cr01')

    # New assets, then the index naming them, then the retracted assets go.
    assert step_targets(recorder) == [
        ('rsync', 'voyager/PHerc0200Cr01/'),
        ('rsync', 'jpg/PHerc0200Cr01/'),
        ('rsync', 'index.json'),
        ('rsync', 'uuids.json'),
        ('rm', ('voyager/PHerc0010Cr01', 'jpg/PHerc0010Cr01')),
    ]
    state = json.loads((deploy.state_dir / 'deployed.json').read_text())
    assert set(state) == {'PHerc0118Cr02', 'PHerc0200Cr01'}


def test_retracting_an_undeployed_object_is_a_no_op(
        monkeypatch, data_root, deploy, recorder):
    deploy_two(monkeypatch, data_root, deploy)
    before = (deploy.state_dir / 'deployed.json').read_text()
    recorder.clear()

    run_main(monkeypatch, data_root, deploy, [], '--retract', 'PHerc9999Cr01')

    assert recorder == []
    assert (deploy.state_dir / 'deployed.json').read_text() == before


def test_refuses_to_publish_and_retract_one_object(
        monkeypatch, data_root, deploy, recorder):
    first, _ = deploy_two(monkeypatch, data_root, deploy)
    recorder.clear()
    with pytest.raises(SystemExit, match='both published and retracted'):
        run_main(monkeypatch, data_root, deploy, [first],
                 '--retract', 'PHerc0010Cr01')
    assert recorder == []


@pytest.mark.parametrize('bad', ['', '.', '..', 'a/b', '../voyager', '-rf'])
def test_refuses_an_object_id_that_is_not_one_path_component(
        monkeypatch, data_root, deploy, recorder, bad):
    deploy_two(monkeypatch, data_root, deploy)
    recorder.clear()
    with pytest.raises(SystemExit, match='not a valid object id'):
        run_main(monkeypatch, data_root, deploy, [], f'--retract={bad}')
    assert recorder == []


def test_retract_dry_run_touches_nothing(monkeypatch, data_root, deploy,
                                         recorder):
    deploy_two(monkeypatch, data_root, deploy)
    before = (deploy.state_dir / 'deployed.json').read_text()
    run_main(monkeypatch, data_root, deploy, [], '-n',
             '--retract', 'PHerc0010Cr01')
    assert (deploy.state_dir / 'deployed.json').read_text() == before


def deploy_many(monkeypatch, data_root, deploy, n):
    datasets = [make_dataset(data_root, f'PHerc0{i:03d}Cr01',
                             group=f'P.Herc. {i}', item='Cr. 1',
                             papyrus=f'0{i:03d}', cornice='01')
                for i in range(1, n + 1)]
    run_main(monkeypatch, data_root, deploy, datasets)
    return [f'PHerc0{i:03d}Cr01' for i in range(1, n + 1)]


def retract_args(ids):
    return [arg for oid in ids for arg in ('--retract', oid)]


def test_refuses_more_retractions_than_the_cap(monkeypatch, data_root, deploy,
                                               recorder):
    ids = deploy_many(monkeypatch, data_root, deploy, 4)
    recorder.clear()
    with pytest.raises(SystemExit, match='would retract 4 objects'):
        run_main(monkeypatch, data_root, deploy, [], '--max-retract', '3',
                 *retract_args(ids))
    assert recorder == []


def test_the_cap_counts_only_what_is_deployed(monkeypatch, data_root, deploy,
                                              recorder):
    ids = deploy_many(monkeypatch, data_root, deploy, 2)
    recorder.clear()
    run_main(monkeypatch, data_root, deploy, [], '--max-retract', '2',
             *retract_args([*ids, 'PHerc9998Cr01', 'PHerc9999Cr01']))
    assert json.loads((deploy.state_dir / 'deployed.json').read_text()) == {}


def test_the_default_cap_holds_back_a_mass_retraction(
        monkeypatch, data_root, deploy, recorder):
    n = pipeline_deploy.DEFAULT_MAX_RETRACT + 1
    ids = deploy_many(monkeypatch, data_root, deploy, n)
    recorder.clear()
    with pytest.raises(SystemExit, match=f'would retract {n} objects'):
        run_main(monkeypatch, data_root, deploy, [], *retract_args(ids))
    assert recorder == []


def test_removes_a_batch_in_one_ssh_call(monkeypatch, data_root, deploy,
                                         recorder):
    ids = deploy_many(monkeypatch, data_root, deploy, 3)
    recorder.clear()
    run_main(monkeypatch, data_root, deploy, [], *retract_args(ids))
    removals = [t for t in step_targets(recorder) if t[0] == 'rm']
    assert removals == [('rm', tuple(p for oid in ids for p in
                                     (f'voyager/{oid}', f'jpg/{oid}')))]


def test_a_large_batch_is_split_across_ssh_calls(monkeypatch, data_root,
                                                 deploy, recorder):
    ids = deploy_many(monkeypatch, data_root, deploy, 3)
    monkeypatch.setattr(pipeline_deploy, '_REMOVE_BATCH', 2)
    recorder.clear()
    run_main(monkeypatch, data_root, deploy, [], *retract_args(ids))
    removals = [t[1] for t in step_targets(recorder) if t[0] == 'rm']
    assert [len(paths) for paths in removals] == [4, 2]


def test_reads_retractions_from_a_file(monkeypatch, data_root, deploy,
                                       recorder, tmp_path):
    ids = deploy_many(monkeypatch, data_root, deploy, 3)
    listing = tmp_path / 'retract.txt'
    listing.write_text(f'# approved 2026-09-23\n{ids[0]}\n\n  {ids[1]}  \n')
    run_main(monkeypatch, data_root, deploy, [], '--retract-file', str(listing),
             '--retract', ids[2])
    assert json.loads((deploy.state_dir / 'deployed.json').read_text()) == {}


def test_needs_something_to_do(monkeypatch, data_root, deploy, recorder):
    with pytest.raises(SystemExit):
        run_main(monkeypatch, data_root, deploy, [])


# --- the runner -------------------------------------------------------------

def test_a_failed_command_stops_the_job(caplog):
    run = pipeline_deploy.Runner(pipeline_deploy.logging.getLogger('test'))
    with pytest.raises(SystemExit, match='website upload failed'):
        run(['false'], step_name='website upload')


def exits(*codes):
    """A stand-in for `sp.run` that fails with each code in turn, then passes."""
    calls = []

    def run(cmd, check):
        calls.append(cmd)
        if len(calls) <= len(codes):
            raise pipeline_deploy.sp.CalledProcessError(codes[len(calls) - 1],
                                                        cmd)
    run.calls = calls
    return run


@pytest.fixture
def waits(monkeypatch):
    slept = []
    monkeypatch.setattr(pipeline_deploy.time, 'sleep', slept.append)
    return slept


def test_a_dropped_connection_is_retried_with_backoff(monkeypatch, waits):
    fake = exits(12, 255)
    monkeypatch.setattr(pipeline_deploy.sp, 'run', fake)
    run = pipeline_deploy.Runner(pipeline_deploy.logging.getLogger('test'))
    run(['rsync'], step_name='upload')
    assert len(fake.calls) == 3
    assert waits == list(pipeline_deploy.RETRY_WAITS[:2])


def test_a_connection_that_keeps_failing_stops_the_job(monkeypatch, waits):
    fake = exits(*[30] * 10)
    monkeypatch.setattr(pipeline_deploy.sp, 'run', fake)
    run = pipeline_deploy.Runner(pipeline_deploy.logging.getLogger('test'))
    with pytest.raises(SystemExit, match='upload failed \\(exit 30\\)'):
        run(['rsync'], step_name='upload')
    assert len(fake.calls) == len(pipeline_deploy.RETRY_WAITS) + 1


def test_a_failure_that_is_not_the_connection_is_not_retried(monkeypatch,
                                                             waits):
    fake = exits(23)
    monkeypatch.setattr(pipeline_deploy.sp, 'run', fake)
    run = pipeline_deploy.Runner(pipeline_deploy.logging.getLogger('test'))
    with pytest.raises(SystemExit):
        run(['rsync'], step_name='upload')
    assert len(fake.calls) == 1 and waits == []


# --- the shared ssh connection ----------------------------------------------

def ssh_of(cmd):
    """The ssh command a recorded rsync or removal runs through."""
    if cmd[0] == 'ssh':
        return cmd[:cmd.index('deploy@data.example.org')]
    return pipeline_deploy.shlex.split(cmd[cmd.index('-e') + 1])


def test_every_command_in_a_run_shares_one_connection(monkeypatch, data_root,
                                                      deploy, recorder):
    """The data host resets connections that arrive too fast, so the uploads
    and removals must ride one master rather than open one each."""
    ids = deploy_many(monkeypatch, data_root, deploy, 2)
    recorder.clear()
    dataset = make_dataset(data_root, 'PHerc0099Cr01', group='P.Herc. 99',
                           item='Cr. 1', papyrus='0099', cornice='01')
    run_main(monkeypatch, data_root, deploy, [dataset], '--retract', ids[0])
    sshes = {tuple(ssh_of(cmd)) for cmd in recorder}
    assert len(sshes) == 1
    (ssh,) = sshes
    assert 'ControlMaster=auto' in ssh
    control = next(o for o in ssh if o.startswith('ControlPath='))
    assert 'rm' in [c for cmd in recorder for c in cmd]
    # Cleaned up with the run.
    assert not Path(control.removeprefix('ControlPath=')).parent.exists()


def test_the_ssh_identity_rides_the_shared_connection(tmp_path):
    deploy = DeployProfile(data_host='h', data_root=PurePosixPath('/d'),
                           state_dir=tmp_path, ssh_identity=Path('/k/id'))
    with pipeline_deploy.shared_ssh(deploy) as ssh:
        assert ssh[:3] == ['ssh', '-i', '/k/id']
