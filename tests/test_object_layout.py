"""Tests for the object-scoped output layout.

A pipeline publishes to `Processed/<OBJECT>/<TYPE>/<dataset>`, where OBJECT is the
P.Herc. number, so everything for one papyrus sits in one directory instead of
being scattered across four sibling type directories.

Three things about that are worth pinning:

- **The submitter is authoritative.** It passes `--processed-root` to every stage
  job. Previously the submitter and the stage script each composed the published
  path from the same constant and agreed only by coincidence; a wrong answer there
  is invisible until a downstream stage reads a directory that was never written.
- **Nothing derives a location from a bare dataset name.** That is the only reason
  the existing flat datasets need no migration: a saved config carries the path
  its run actually produced, so an old config resolves to the old location and a
  new one to the object-scoped location, with no probing and no cutover.
- **A blank object name fails before any pipeline is queued.** Both submitters
  queue one pipeline at a time, so a validation failure inside `queue_pipeline()`
  would leave pipelines 1..N-1 in the scheduler.

`pipeline_transfer.py`'s destination-directory creation is here too: Globus makes
the leaf of a recursive transfer but nothing above it, so the object directory is
ours to create.
"""
from pathlib import Path, PurePosixPath

import pytest

pytestmark = pytest.mark.pipeline

try:
    import metadata as pipeline_meta
    import pipeline_transfer
    import submit_uber_pipeline as uber
except ImportError as e:  # pragma: no cover - depends on the installed extras
    pytest.skip(f'pipeline dependencies not installed: {e}',
                allow_module_level=True)

import globus_sdk

from conftest import FakeSbatch, make_layout

PGS_RAW_PATH = '20240612_PHerc37_Cr2_PGS'
SPEC_RAW_PATH = 'MVDaily_20221213/PHerc0037Cr02'
FAKE_CONTAINER = Path('/containers/fake-9.9.9.sif')

OBJECT_DIR = Path('Processed/PHerc0037')


def stages(**enabled):
    """The six stage entries, all enabled unless named otherwise."""
    keys = ('staging', 'pgs', 'spec', 'reg', 'prep', 'archive')
    return {k: {'enabled': enabled.get(k, True), 'flags': []} for k in keys}


@pytest.fixture
def queue(tmp_path, monkeypatch):
    """Queue an uber pipeline against a stubbed scheduler, container dir and hercdb."""
    fake = FakeSbatch()
    layout = make_layout(tmp_path)
    monkeypatch.setattr(uber, 'sbatch', fake)
    monkeypatch.setattr(uber, 'resolve_container',
                        lambda name, containers_dir: FAKE_CONTAINER)
    recorded = []
    monkeypatch.setattr(uber, '_record_pipeline',
                        lambda *args: recorded.append(args))

    def run(**overrides):
        kwargs = dict(
            layout=layout,
            pipeline_name='PHerc0037Cr02',
            object_name='PHerc0037',
            pgs={'path': PGS_RAW_PATH, 'complete': 'True'},
            spec={'path': SPEC_RAW_PATH, 'complete': 'True'},
            group_title='P.Herc. 37',
            item_title='Cr. 2',
            uber_job_id='uber-test',
            cpu_partition='cpu-part',
            gpu_partition='gpu-part',
            artifact_uuid='artifact-uuid',
            dry_run=False,
            record=True,
        )
        kwargs.update(overrides)
        _pid, config = uber.queue_pipeline(**kwargs)
        return fake, config, recorded

    run.layout = layout
    return run


def flag(args, name):
    return args[args.index(name) + 1]


# --- where a dataset is published ------------------------------------------


def test_all_four_types_are_published_under_one_object_directory(queue):
    _fake, config, _recorded = queue()
    assert [Path(config[k]).parent for k in ('pgs_out_path', 'spec_out_path',
                                             'reg_out_path', 'prep_out_path')] \
        == [OBJECT_DIR / 'PGS', OBJECT_DIR / 'Spectral',
            OBJECT_DIR / 'Registration', OBJECT_DIR / 'Web']


def test_the_dataset_name_still_carries_the_tray_designation(queue):
    # The object directory is the P.Herc. number alone; the cornice designation
    # stays where it always was, in the dataset name.
    _fake, config, _recorded = queue()
    assert Path(config['pgs_out_path']).name.startswith('PHerc0037Cr02_recon_')


def test_every_stage_job_is_told_its_processed_root(queue):
    # The submitter is authoritative about the published location -- previously it
    # and the stage script composed it independently from the same constant.
    fake, config, _recorded = queue()
    for suffix, key in (('recon-finish', 'pgs_out_path'),
                        ('spec', 'spec_out_path'),
                        ('reg', 'reg_out_path'),
                        ('webify', 'prep_out_path')):
        args = fake.by_job_name(suffix)
        expected = queue.layout.data_dir / Path(config[key]).parent
        assert flag(args, '--processed-root') == str(expected), suffix


def test_the_stage_name_flag_is_the_dataset_name_not_a_path(queue):
    # `-n`/`--name` is also the working directory's name and the stem of every
    # file inside the dataset, so it cannot become a path.
    fake, config, _recorded = queue()
    assert flag(fake.by_job_name('recon-finish'), '-n') == \
        Path(config['pgs_out_path']).name
    assert flag(fake.by_job_name('reg'), '--name') == \
        Path(config['reg_out_path']).name


def test_every_recon_stage_job_shares_one_processed_root(queue):
    # All five differ only in --stage; a root that varied would publish the
    # dataset somewhere the chain's own later jobs don't look.
    fake, _config, _recorded = queue()
    roots = {flag(args, '--processed-root') for args in fake.calls
             if '--processed-root' in args and 'pipeline_recon.py' in args}
    assert len(roots) == 1


def test_downstream_stages_read_the_absolute_upstream_dataset(queue):
    fake, config, _recorded = queue()
    reg = fake.by_job_name('reg')
    assert flag(reg, '--pgs-dir') == str(queue.layout.data_dir /
                                         config['pgs_out_path'])
    assert flag(reg, '--spec-dir') == str(queue.layout.data_dir /
                                          config['spec_out_path'])


def test_the_object_directory_follows_the_object_name(queue):
    _fake, config, _recorded = queue(object_name='PHerc9999')
    assert Path(config['pgs_out_path']).parent == \
        Path('Processed/PHerc9999/PGS')


# --- transfers and hercdb: one data-root-relative string --------------------


def test_the_archive_transfers_send_the_saved_paths_verbatim(queue):
    # The cluster and archive trees mirror each other, so a dataset's path is one
    # string on both endpoints -- which is what keeps the archive job at four
    # arguments and the transfer script relative-path-only.
    fake, config, _recorded = queue()
    archived = [args[-1] for args in fake.calls
                if '--job-name=uber-test-archive' in args]
    assert archived == [config['pgs_out_path'], config['spec_out_path'],
                        config['reg_out_path'], config['prep_out_path']]


def test_a_reused_dataset_is_staged_by_its_saved_path(queue):
    reused = 'Processed/PHerc0037/PGS/PHerc0037Cr02_recon_20250101_000000'
    fake, _config, _recorded = queue(stages=stages(pgs=False),
                                     pgs_out_path=reused)
    staged = fake.by_job_name('stage')
    assert reused in staged
    # The raw inputs are still staged, re-rooted by the Dailies shim.
    assert f'Dailies/{PGS_RAW_PATH}' in staged


def test_processed_output_paths_are_recorded_data_root_relative(queue):
    _fake, config, recorded = queue()
    (_uber_job_id, _artifact_uuid, _start_iso, stages_to_record), = recorded
    by_type = {t: (inputs, out) for t, inputs, out, _id, _uuid in stages_to_record}
    assert by_type['PGS'][1] == config['pgs_out_path']
    # REG's inputs are lookup keys into the output paths PGS/SPEC recorded, so
    # they have to be spelled the same way.
    assert by_type['REG'][0] == [config['pgs_out_path'],
                                 config['spec_out_path']]
    # Raw input paths stay exactly as hercdb recorded them.
    assert by_type['PGS'][0] == [PGS_RAW_PATH]


def test_each_stage_job_carries_its_own_recorded_dataset_uuid(queue):
    fake, _config, recorded = queue()
    (_id, _artifact, _start, stages_to_record), = recorded
    uuids = {t: u for t, _inputs, _out, _job, u in stages_to_record}
    assert len(set(uuids.values())) == 4
    for proc_type, job in (('SPEC', 'spec'), ('REG', 'reg'), ('WEB', 'webify')):
        assert flag(fake.by_job_name(job), '--dataset-uuid') == uuids[proc_type]
    recon_jobs = [a for a in fake.calls
                  if any(x.startswith('--job-name=uber-test-recon-') for x in a)
                  and '--dataset-uuid' in a]
    assert recon_jobs
    assert {flag(a, '--dataset-uuid') for a in recon_jobs} == {uuids['PGS']}


# --- no migration: a saved path is read verbatim ----------------------------


def test_a_saved_out_path_is_reused_verbatim(queue):
    # The whole no-migration argument rests on this: nothing rebuilds a location
    # from a name, so an old config resolves to the old location.
    reused = 'Processed/Registration/PHerc0037Cr02_reg_20250101_000000'
    _fake, config, _recorded = queue(stages=stages(reg=False),
                                     reg_out_path=reused)
    assert config['reg_out_path'] == reused


def test_a_legacy_out_name_resolves_to_the_flat_tree_it_was_written_under(queue):
    # `*_out_name` is the pre-object-layout spelling: a bare dataset name, which
    # could only ever have been published to Processed/<TYPE>/.
    _fake, config, _recorded = queue(stages=stages(spec=False),
                                     spec_out_name='PHerc0037Cr02_spec_old')
    assert config['spec_out_path'] == \
        'Processed/Spectral/PHerc0037Cr02_spec_old'


def test_a_new_out_path_wins_over_a_legacy_out_name(queue):
    reused = 'Processed/PHerc0037/Web/PHerc0037Cr02_webify_20250101_000000'
    _fake, config, _recorded = queue(stages=stages(prep=False),
                                     prep_out_path=reused,
                                     prep_out_name='stale')
    assert config['prep_out_path'] == reused


def test_a_disabled_stage_with_no_dataset_at_all_is_refused(queue, capsys):
    with pytest.raises(SystemExit):
        queue(stages=stages(reg=False))
    assert 'Registration stage disabled' in capsys.readouterr().out


# --- the object-name gates -------------------------------------------------


def test_object_name_is_the_pherc_number_alone():
    # It spans cornici on purpose: the question asked of the archive is
    # "everything for P.Herc. 37".
    assert uber.object_name({'pherc': '37', 'cornice': '2', 'pezzo': None}) == \
        'PHerc0037'
    assert uber.object_name({'pherc': '118', 'cornice': None,
                             'pezzo': None}) == 'PHerc0118'
    # A non-numeric displayName passes through pad_int_str unchanged.
    assert uber.object_name({'pherc': 'Paris 2', 'cornice': None,
                             'pezzo': None}) == 'PHercParis_2'


def test_a_dataset_always_sits_under_a_directory_its_name_starts_with():
    # default_names() builds the pipeline name from the object name, so the
    # padding rule cannot drift between the two.
    tray = {'pherc': '37', 'cornice': '2', 'pezzo': None}
    pname, _group, _item = uber.default_names(tray)
    assert pname.startswith(uber.object_name(tray))


def test_the_batch_preflight_derives_a_missing_object_name(capsys):
    cfg = {'pipeline_name': 'PHerc0037Cr02', 'pgs': {}, 'spec': {},
           'group_title': 'P.Herc. 37', 'item_title': 'Cr. 2'}
    assert uber.pipeline_from_config(cfg)['object_name'] == 'PHerc0037'
    assert 'no object_name' in capsys.readouterr().out


def test_the_batch_preflight_refuses_a_blank_object_name():
    # Refused over the whole list before the queueing loop starts, so a bad entry
    # N does not leave pipelines 1..N-1 in the scheduler.
    cfg = {'pipeline_name': 'PHerc0037Cr02', 'pgs': {}, 'spec': {},
           'group_title': 'P.Herc. 37', 'item_title': 'Cr. 2',
           'object_name': ''}
    with pytest.raises(ValueError, match='blank object_name'):
        uber.pipeline_from_config(cfg)


def test_the_queue_backstop_refuses_a_blank_object_name(queue):
    # For a direct or programmatic caller that reached neither preflight. Nothing
    # has been queued at that point and no id log is open.
    with pytest.raises(ValueError, match='blank object_name'):
        queue(object_name=' ')


@pytest.mark.parametrize('bad', ['PHerc0037/PGS', '../PHerc0037', '..', '.'])
def test_an_object_name_that_is_not_one_directory_is_refused(queue, bad):
    # It is editable and lands in a filesystem path and a Globus path.
    with pytest.raises(ValueError, match='single directory name'):
        queue(object_name=bad)


def test_the_queue_backstop_derives_a_missing_object_name(queue):
    _fake, config, _recorded = queue(object_name=None)
    assert config['object_name'] == 'PHerc0037'


def test_the_legacy_derivation_matches_the_structured_one():
    # An unedited group_title produces exactly what the tray record would have.
    assert uber._object_name_from_group_title('P.Herc. 37') == \
        uber.object_name({'pherc': '37'})


def test_a_hand_edited_group_title_derives_something_deterministic():
    assert uber._object_name_from_group_title('Scroll 5') == 'PHercScroll_5'


# --- metadata parents ------------------------------------------------------


def make_parent(tmp_path, rel):
    d = tmp_path / rel
    d.mkdir(parents=True)
    (d / 'metadata.json').write_text('{"uuid": "parent-uuid"}')
    return d


def test_a_parent_path_is_recorded_data_root_relative(tmp_path):
    rel = 'Processed/PHerc0037/PGS/PHerc0037Cr02_recon_20260804_121458'
    entry = pipeline_meta.build_parent_entry(
        'pgs', make_parent(tmp_path, rel),
        pipeline_meta.DATASET_TYPE_PGS_PROCESSED, data_root=tmp_path)
    assert entry['path'] == rel
    assert entry['uuid'] == 'parent-uuid'


def test_a_parent_outside_the_data_root_falls_back_to_two_components(tmp_path):
    # A standalone run with a custom --processed-root; relative_to would raise.
    parent = make_parent(tmp_path, 'elsewhere/some_dataset')
    entry = pipeline_meta.build_parent_entry(
        'pgs', parent, pipeline_meta.DATASET_TYPE_PGS_PROCESSED,
        data_root=tmp_path / 'not-the-root')
    assert entry['path'] == 'elsewhere/some_dataset'


# --- transfer destination directories --------------------------------------


class FakeTransferAPIError(globus_sdk.TransferAPIError):
    """A TransferAPIError with no HTTP response behind it.

    `_mkdir` reads only `code` and `message`, but the `except` clauses match on
    the real class, so a plain stand-in exception would not be caught.
    """

    def __init__(self, code, message):
        Exception.__init__(self, message)
        self.code = code
        self.messages = [message] if message else []


ROOT = PurePosixPath('/mnt/herculaneum')
REL_DIR = PurePosixPath('Processed/PHerc0037/PGS')


class FakeTransferClient:
    """A minimal single-level `operation_mkdir`, recording every call.

    Models what makes the walk necessary: one level at a time, an existing
    directory is an error, and so is one whose parent is missing.
    """

    def __init__(self, existing=()):
        self.existing = {str(ROOT)} | {str(ROOT / p) for p in existing}
        self.calls = []

    def operation_mkdir(self, _endpoint, path):
        self.calls.append(path)
        if path in self.existing:
            raise FakeTransferAPIError(
                'ExternalError.MkdirFailed.Exists',
                f'Path already exists, Error Path {path}')
        if str(PurePosixPath(path).parent) not in self.existing:
            raise FakeTransferAPIError(
                'ExternalError.MkdirFailed.NoSuchFile',
                f'No such file or directory, Error Path {path}')
        self.existing.add(path)
        return {'code': 'DirectoryCreated'}


def ensure(tc, rel_dir=REL_DIR):
    import logging
    pipeline_transfer.ensure_dst_dir(tc, 'dst-uuid', ROOT, rel_dir,
                                    logging.getLogger('test'))


def test_the_steady_state_costs_one_api_call():
    # The object directory exists for every run after a P.Herc.'s first.
    tc = FakeTransferClient(existing=['Processed', 'Processed/PHerc0037',
                                      REL_DIR])
    ensure(tc)
    assert tc.calls == [str(ROOT / REL_DIR)]


def test_a_new_object_gets_its_ancestors_created_shallowest_first():
    # Globus makes the leaf dataset dir of a recursive transfer itself, but
    # nothing above it, and operation_mkdir has no `parents` flag.
    tc = FakeTransferClient()
    ensure(tc)
    assert tc.calls == [
        str(ROOT / REL_DIR),                          # optimistic attempt
        str(ROOT / 'Processed'),
        str(ROOT / 'Processed/PHerc0037'),
        str(ROOT / REL_DIR),                          # retry
    ]
    # The endpoint's own root is never a mkdir target.
    assert str(ROOT) not in tc.calls
    assert str(ROOT / REL_DIR) in tc.existing


def test_an_ancestor_that_already_exists_is_not_an_error():
    # Two archive jobs finishing together race on the shared object directory;
    # swallowing "Exists" is what makes that benign.
    tc = FakeTransferClient(existing=['Processed'])
    ensure(tc)
    assert tc.calls[-1] == str(ROOT / REL_DIR)
    assert str(ROOT / REL_DIR) in tc.existing


def test_a_permission_error_propagates_rather_than_being_swallowed():
    # The transfer would have failed anyway; failing here says why, with the
    # API's own message.
    class Denied(FakeTransferClient):
        def operation_mkdir(self, _endpoint, path):
            self.calls.append(path)
            raise FakeTransferAPIError('PermissionDenied',
                                       f'Permission denied, Error Path {path}')

    tc = Denied()
    with pytest.raises(globus_sdk.TransferAPIError, match='Permission denied'):
        ensure(tc)


def test_an_exists_error_is_recognised_from_the_code_or_the_message():
    assert pipeline_transfer._is_exists_error(
        FakeTransferAPIError('ExternalError.MkdirFailed.Exists', 'boom'))
    assert pipeline_transfer._is_exists_error(
        FakeTransferAPIError('ExternalError.MkdirFailed.Other',
                             'Path already exists'))
    assert not pipeline_transfer._is_exists_error(
        FakeTransferAPIError('ExternalError.MkdirFailed.NoSuchFile',
                             'No such file or directory'))


class TestFindNHiddenFiles:
    """`find_n` must not count hidden siblings.

    `Path.glob` matches leading-dot names where `glob.glob` and the shell do not,
    so a macOS-staged copy -- which carries an AppleDouble `._x.tif` beside every
    `x.tif` -- made `require_n(spec_dir, '*_PSC.tif')` find two files and exit 1.
    """

    def test_appledouble_sibling_is_ignored(self, tmp_path):
        from common import find_n
        (tmp_path / 'scan_PSC.tif').touch()
        (tmp_path / '._scan_PSC.tif').touch()
        found, msg = find_n(tmp_path, '*_PSC.tif')
        assert msg is None
        assert found.name == 'scan_PSC.tif'

    def test_hidden_only_still_misses(self, tmp_path):
        from common import find_n
        (tmp_path / '._scan_PSC.tif').touch()
        found, msg = find_n(tmp_path, '*_PSC.tif')
        assert found is None
        assert 'Found 0' in msg

    def test_real_multiples_still_caught(self, tmp_path):
        from common import find_n
        (tmp_path / 'a_PSC.tif').touch()
        (tmp_path / 'b_PSC.tif').touch()
        found, msg = find_n(tmp_path, '*_PSC.tif')
        assert found is None
        assert 'Found 2' in msg
