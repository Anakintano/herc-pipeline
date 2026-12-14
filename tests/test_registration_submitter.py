"""Tests for the registration-only submitter's job graph and headless contract.

`submit_registration_pipeline.queue_pipeline()` is pure logic that decides which
SLURM jobs a registration-only run consists of, what each is pointed at, and what
it waits on -- worth testing for the same reason the spectral submitter is: a
wrong dependency or a mis-rooted dataset path is invisible at submission time and
only shows up as a job that ran on nothing.

What this suite covers that its siblings cannot is the consequence of consuming
*processed* datasets rather than raw scans. Two rules follow from that and
nothing else in the repo enforces them:

* A processed dataset's path is data-root-relative as hercdb holds it, so the
  `Dailies/` shim every other submitter applies to its inputs must not be applied
  here. `test_the_processed_datasets_are_staged_and_read_verbatim` is the pin.
* Both config keys (`pgs`, `spec`) are this submitter's own, so the uber-config
  tell used by the other two -- spotting a foreign dataset *key* -- cannot work.
  The tell is the record's `type` instead, and the tests below pin that a raw
  scan is refused wherever it is presented: interactively, on reload, and in the
  whole-file preflight.

Skipped when the pipeline extra isn't installed, since the modules under test
import educelab-hpc and friends.
"""
import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.pipeline

from conftest import FakeSbatch, make_layout, requests_gpu

try:
    import pipeline_registration
    import submit_registration_pipeline as registration
    import submit_uber_pipeline
except ImportError as e:  # pragma: no cover - depends on the installed extras
    pytest.skip(f'pipeline dependencies not installed: {e}',
                allow_module_level=True)

# The two published datasets a registration pipeline consumes, as hercdb records
# them from 0.3.4 on: a path relative to the *data* root (not to Dailies/, the
# way a raw scan is recorded), plus the label the picker asked for and the
# `complete` flag common.dataset_is_usable() gates on.
PGS_PATH = 'Processed/PHerc0037/PGS/PHerc0037Cr02_recon_20240101_000000'
SPEC_PATH = 'Processed/PHerc0037/Spectral/PHerc0037Cr02_spec_20240102_000000'
PGS_DS = {'path': PGS_PATH, 'type': 'PGSProcessed', 'complete': 'True',
          'pipeline_id': 'uber-upstream', 'status': 'completed'}
SPEC_DS = {'path': SPEC_PATH, 'type': 'SpectralProcessed', 'complete': 'True',
           'pipeline_id': 'uber-upstream', 'status': 'completed'}

# Resolved per name by _resolve_stage_container; the stub below returns one path
# for both, so the tests assert the flag is passed rather than which image it got.
FAKE_CONTAINER = Path('/containers/pgs-recon-9.9.9.sif')


def stages(staging=True, reg=True, archive=True, reg_flags=()):
    return {'staging': {'enabled': staging, 'flags': []},
            'reg': {'enabled': reg, 'flags': list(reg_flags)},
            'archive': {'enabled': archive, 'flags': []}}


def deploy_camera(layout, present=True):
    """`layout` with a configs dir of its own, holding a camera file or not.

    A real cluster has `spectral_camera.txt` deployed beside pgs-recon's config
    (see pipeline_registration.SPECTRAL_CAMERA_FILE); the shipped profile's
    configs dir is a path on that cluster, so the tests point it at tmp_path and
    put one there. `present=False` is the cluster nobody copied it to.
    """
    from dataclasses import replace

    configs = layout.profile.scratch_dir / 'herc-configs'
    configs.mkdir(parents=True, exist_ok=True)
    camera = configs / pipeline_registration.SPECTRAL_CAMERA_NAME
    if present:
        camera.write_text('fx 21700.2\n')
    elif camera.exists():
        camera.unlink()
    return replace(layout, profile=replace(layout.profile, configs_dir=configs))


@pytest.fixture
def queue(tmp_path, monkeypatch):
    """Queue a pipeline against a stubbed scheduler, container dir and hercdb.

    Yields a callable taking the same overrides `queue_pipeline` does and
    returning `(fake_sbatch, config, recorded_stages)`.
    """
    fake = FakeSbatch()
    layout = deploy_camera(make_layout(tmp_path))
    # Every submitter queues through uber.StageQueue, so sbatch and
    # resolve_container are reached in the uber module's namespace, not this
    # one's. There is no containers dir under test.
    monkeypatch.setattr(submit_uber_pipeline, 'sbatch', fake)
    monkeypatch.setattr(submit_uber_pipeline, 'resolve_container',
                        lambda name, containers_dir: FAKE_CONTAINER)
    recorded = []
    monkeypatch.setattr(submit_uber_pipeline, '_record_pipeline',
                        lambda *args: recorded.append(args))

    def run(**overrides):
        kwargs = dict(
            layout=layout,
            pipeline_name='PHerc0037Cr02',
            object_name='PHerc0037',
            pgs=PGS_DS,
            spec=SPEC_DS,
            group_title='P.Herc. 37',
            item_title='Cr. 2',
            uber_job_id='uber-test',
            cpu_partition='cpu-part',
            artifact_uuid='artifact-uuid',
            dry_run=False,
        )
        kwargs.update(overrides)
        _pid, config = registration.queue_pipeline(**kwargs)
        return fake, config, recorded

    run.layout = layout
    return run


# --------------------------------------------------------------------------
# The job graph
# --------------------------------------------------------------------------

def test_a_full_run_queues_exactly_stage_reg_and_archive(queue):
    fake, _config, _recorded = queue()
    assert fake.job_names() == ['stage', 'reg', 'archive']


def test_the_jobs_are_chained_stage_then_reg_then_archive(queue):
    # Each waits on exactly its predecessor: registration on the staging
    # transfer, the archive transfer on registration.
    fake, _config, _recorded = queue()
    assert '--dependency=afterok:1001' in fake.by_job_name('reg')
    assert '--dependency=afterok:1002' in fake.by_job_name('archive')


def test_the_registration_job_waits_on_nothing_when_staging_is_off(queue):
    # Both inputs are already published, so a run over data already on the
    # cluster is a legitimate thing to ask for -- and then there is no transfer
    # to depend on.
    fake, _config, _recorded = queue(stages=stages(staging=False))
    assert fake.job_names() == ['reg', 'archive']
    assert not any(a.startswith('--dependency')
                   for a in fake.by_job_name('reg'))


def test_no_archive_job_is_queued_when_archiving_is_off(queue):
    fake, _config, _recorded = queue(stages=stages(archive=False))
    assert fake.job_names() == ['stage', 'reg']


def test_a_disabled_registration_stage_is_refused(queue, capsys):
    # It is the only stage that produces a dataset: staging would copy two
    # datasets no job reads, and the archive transfer depends on the job that
    # isn't running. Only a hand-edited batch file can ask for this.
    with pytest.raises(SystemExit):
        queue(stages=stages(reg=False))
    assert 'only stage' in capsys.readouterr().out


def test_every_job_is_cpu_only(queue):
    # pgs-localize and the retexturing are both CPU work; the recon stages that
    # need a GPU are not in this pipeline, so there is no --gpu to get wrong.
    fake, _config, _recorded = queue()
    for name in fake.job_names():
        args = fake.by_job_name(name)
        assert '-p' in args and args[args.index('-p') + 1] == 'cpu-part'
        assert not requests_gpu(args)


def test_the_processed_datasets_are_staged_and_read_verbatim(queue):
    """No Dailies shim: a processed path is already data-root-relative.

    The pin for this submitter's central difference. Every other submitter runs
    its inputs through common.raw_dataset_path(); doing that here would ask
    Globus for `Dailies/Processed/...`, which exists on neither endpoint.
    """
    fake, _config, _recorded = queue()
    stage_args = fake.by_job_name('stage')
    assert stage_args[-2:] == [PGS_PATH, SPEC_PATH]

    data_dir = queue.layout.data_dir
    reg_args = fake.by_job_name('reg')
    assert reg_args[reg_args.index('--pgs-dir') + 1] == str(data_dir / PGS_PATH)
    assert reg_args[reg_args.index('--spec-dir') + 1] == str(data_dir / SPEC_PATH)


def test_the_registration_job_gets_both_containers_and_the_output_name(queue):
    fake, config, _recorded = queue()
    args = fake.by_job_name('reg')
    assert args[args.index('--pgs-container') + 1] == str(FAKE_CONTAINER)
    assert args[args.index('--rt-container') + 1] == str(FAKE_CONTAINER)
    assert args[args.index('--name') + 1] == Path(config['reg_out_path']).name


def test_the_output_stem_is_the_pipeline_name(queue):
    # --output-stem names every file inside the dataset, which is why the
    # pipeline name is more than a label in this submitter.
    fake, _config, _recorded = queue()
    args = fake.by_job_name('reg')
    assert args[args.index('--output-stem') + 1] == 'PHerc0037Cr02'


def test_the_dataset_is_published_under_its_object_directory(queue):
    fake, config, _recorded = queue()
    out = Path(config['reg_out_path'])
    assert out.parent == Path('Processed/PHerc0037/Registration')
    assert out.name.startswith('PHerc0037Cr02_reg_')
    args = fake.by_job_name('reg')
    assert args[args.index('--processed-root') + 1] == \
        str(queue.layout.data_dir / out.parent)


def test_the_object_directory_follows_the_object_name(queue):
    _fake, config, _recorded = queue(object_name='PHerc0118')
    assert Path(config['reg_out_path']).parent == \
        Path('Processed/PHerc0118/Registration')


def test_a_blank_object_name_is_refused_before_anything_is_queued(queue):
    # queue_pipeline() runs one pipeline at a time, so failing later would leave
    # the earlier pipelines of a batch already in the scheduler.
    with pytest.raises(ValueError):
        queue(object_name='   ')


def test_a_missing_object_name_is_derived_from_the_group_title(queue, capsys):
    _fake, config, _recorded = queue(object_name=None)
    assert config['object_name'] == 'PHerc0037'
    assert 'deriving' in capsys.readouterr().out


def test_stage_flags_are_appended_to_the_registration_job(queue):
    fake, _config, _recorded = queue(
        stages=stages(reg_flags=['--allow-gate-failure']))
    assert fake.by_job_name('reg')[-1] == '--allow-gate-failure'


def test_the_archive_transfer_sends_the_processed_dataset_back(queue):
    fake, config, _recorded = queue()
    args = fake.by_job_name('archive')
    assert args[-1] == config['reg_out_path']
    # Out of the cluster, into the archive -- the reverse of staging.
    assert args.index('-s') < args.index('-d')
    assert args[args.index('-s') + 1] == 'herc-cluster'
    assert args[args.index('-d') + 1] == 'herc-archive'


def test_every_queued_job_lands_in_the_id_log(queue):
    _fake, _config, _recorded = queue()
    log = (queue.layout.shared_dir / 'uber-test.id').read_text().split()
    assert log == ['1001', '1002', '1003']


def test_a_dry_run_queues_nothing_and_writes_no_id_log(queue):
    fake, _config, _recorded = queue(dry_run=True)
    assert fake.job_names() == []
    assert not (queue.layout.shared_dir / 'uber-test.id').exists()


# --------------------------------------------------------------------------
# hercdb recording
# --------------------------------------------------------------------------

def test_one_reg_process_is_recorded_with_the_paths_hercdb_gave_us(queue):
    _fake, config, recorded = queue()
    (_job_id, artifact_uuid, _start, stages_recorded), = recorded
    assert artifact_uuid == 'artifact-uuid'
    (proc_type, inputs, output, slurm_id, dataset_uuid), = stages_recorded
    assert proc_type == 'REG'
    # Both inputs go back exactly as hercdb recorded them, unshimmed: they are
    # the keys the REG process is matched on.
    assert inputs == [PGS_PATH, SPEC_PATH]
    assert output == config['reg_out_path']
    assert slurm_id == '1002'


def test_the_reg_job_writes_the_dataset_uuid_hercdb_was_given(queue):
    fake, _config, recorded = queue()
    (_id, _artifact, _start, ((*_, dataset_uuid),)), = recorded
    args = fake.by_job_name('reg')
    assert args[args.index('--dataset-uuid') + 1] == dataset_uuid


def test_nothing_is_recorded_when_recording_is_off(queue):
    _fake, _config, recorded = queue(record=False)
    assert recorded == []


def test_a_reloaded_no_publish_config_is_not_recorded(queue):
    # --no-publish lives on in the saved config's stage flags, where
    # args.publish no longer sees it. Recording the run would name an
    # output_path the job never writes, which hercdb reports as complete.
    _fake, _config, recorded = queue(
        stages={'reg': {'enabled': True, 'flags': ['--no-publish']},
                'archive': {'enabled': False, 'flags': []}})
    assert recorded == []


def test_record_pipeline_still_forces_a_no_publish_run(queue):
    _fake, _config, recorded = queue(
        record=True,
        stages={'reg': {'enabled': True, 'flags': ['--no-publish']},
                'archive': {'enabled': False, 'flags': []}})
    assert len(recorded) == 1


# --------------------------------------------------------------------------
# What counts as a processed dataset
# --------------------------------------------------------------------------

def cfg(**overrides):
    """One saved config, as this submitter writes and reloads it."""
    out = {'pipeline_name': 'PHerc0037Cr02', 'object_name': 'PHerc0037',
           'pgs': PGS_DS, 'spec': SPEC_DS, 'group_title': 'P.Herc. 37',
           'item_title': 'Cr. 2', 'artifact_uuid': 'artifact-uuid'}
    out.update(overrides)
    return out


def test_a_config_round_trip_keeps_the_stages_it_was_run_with(queue):
    _fake, config, _recorded = queue(stages=stages(archive=False))
    reloaded = registration.pipeline_from_config(config)
    assert reloaded['stages'] == config['stages']
    assert reloaded['pgs'] == PGS_DS
    # The output path is recorded by the run, never fed back into the next one.
    assert 'reg_out_path' not in reloaded


@pytest.mark.parametrize('key, raw_type', [('pgs', 'PGSRaw'),
                                           ('spec', 'SpectralRaw')])
def test_a_raw_scan_is_refused_on_reload(key, raw_type):
    # The tell that replaces the foreign-key check the other submitters use.
    # Registering against raw dailies would find no mesh and no enhanced bands,
    # so an uber or recon config is turned away here rather than part-run.
    bad = {'path': 'Processed/PHerc0037/PGS/x', 'type': raw_type}
    with pytest.raises(ValueError) as e:
        registration.pipeline_from_config(cfg(**{key: bad}))
    assert f'{raw_type} record' in str(e.value)


def test_a_dataset_recorded_the_raw_way_is_refused_on_reload():
    # A path under Dailies/ is a raw record however it is labelled -- and
    # nothing here would re-root it, so the job would read a directory that
    # isn't there two hours after it was queued.
    bad = {'path': 'Dailies/MVDaily_20221213/PHerc0037Cr02',
           'type': 'PGSProcessed'}
    with pytest.raises(ValueError) as e:
        registration.pipeline_from_config(cfg(pgs=bad))
    assert 'not under Processed/' in str(e.value)


def test_a_record_that_does_not_say_what_it_is_passes():
    # Absent means the record predates the type; the picker asked hercdb for the
    # type anyway. Only a record claiming to be something else is refused.
    reloaded = registration.pipeline_from_config(cfg(pgs={'path': PGS_PATH}))
    assert reloaded['pgs'] == {'path': PGS_PATH}


def test_a_dataset_in_the_old_flat_tree_passes():
    # Pre-object-layout datasets sit in Processed/<TYPE>/ rather than
    # Processed/<OBJECT>/<TYPE>/. Both are under Processed/, which is the rule.
    old = {'path': 'Processed/PGS/PHerc0037Cr02_recon', 'type': 'PGSProcessed'}
    assert registration.pipeline_from_config(cfg(pgs=old))['pgs'] == old


def test_a_dataset_given_as_a_bare_path_string_is_refused_on_reload():
    with pytest.raises(ValueError) as e:
        registration.pipeline_from_config(cfg(pgs=PGS_PATH))
    assert 'object with a path' in str(e.value)


# --------------------------------------------------------------------------
# Headless operation (--non-interactive)
# --------------------------------------------------------------------------

# An uber config, which carries raw datasets under the same two keys this
# submitter uses plus stages it has no job for.
UBER_CONFIG = cfg(pgs={'path': 'MVDaily_20221213/PHerc0037Cr02',
                       'type': 'PGSRaw', 'complete': 'True'},
                  spec={'path': 'MVDaily_20221213/PHerc0037Cr02',
                        'type': 'SpectralRaw', 'complete': 'True'},
                  stages=submit_uber_pipeline.default_stages())


@pytest.fixture
def preflight(tmp_path, monkeypatch):
    """Run the whole-file checks exactly as the submitter's `main()` does.

    Both halves: the shared `preflight_batch()` and this module's
    `_processed_problems()`, which adds the rules only it can state. Called
    together because that is the pair a headless run is rejected by, and because
    the two must not report the same complaint twice.
    """
    layout = deploy_camera(make_layout(tmp_path))
    monkeypatch.setattr(submit_uber_pipeline, 'resolve_container',
                        lambda name, containers_dir: FAKE_CONTAINER)

    def run(cfgs, **overrides):
        problems = submit_uber_pipeline.preflight_batch(
            cfgs, layout=layout,
            required_keys=registration._HEADLESS_REQUIRED_KEYS,
            dataset_keys=registration._HEADLESS_DATASET_KEYS,
            foreign_dataset_keys=registration._HEADLESS_FOREIGN_KEYS,
            stage_keys=registration.STAGE_KEYS,
            containers=registration._CONTAINERS,
            **overrides)
        problems.extend(registration._processed_problems(cfgs))
        return problems

    run.layout = layout
    return run


def test_a_generated_batch_passes_the_preflight(preflight):
    assert preflight([cfg(), cfg(pipeline_name='PHerc0118')]) == []


def test_an_empty_batch_file_is_rejected(preflight):
    assert len(preflight([])) == 1


@pytest.mark.parametrize('key', ['pipeline_name', 'group_title', 'item_title',
                                 'artifact_uuid'])
def test_a_missing_required_key_is_rejected_by_name(preflight, key):
    entry = cfg()
    del entry[key]
    problems = preflight([entry])
    assert len(problems) == 1
    assert key in problems[0]


@pytest.mark.parametrize('key', ['pgs', 'spec'])
def test_a_missing_dataset_is_rejected_by_name(preflight, key):
    entry = cfg()
    del entry[key]
    problems = preflight([entry])
    assert len(problems) == 1
    assert key in problems[0]


def test_a_dataset_given_as_a_bare_path_string_is_rejected(preflight):
    problems = preflight([cfg(pgs=PGS_PATH)])
    assert len(problems) == 1
    assert 'pgs' in problems[0] and 'object with a path' in problems[0]


def test_a_dataset_object_with_no_path_is_rejected(preflight):
    problems = preflight([cfg(pgs={'type': 'PGSProcessed'})])
    assert problems == ["entry 1 (P.Herc. 37, Cr. 2): 'pgs' has no path"]


@pytest.mark.parametrize('path', ['/data/Processed/PHerc0037/PGS/x',
                                  'Processed/../../etc/passwd'])
def test_a_dataset_path_that_leaves_the_data_root_is_rejected(preflight, path):
    problems = preflight([cfg(pgs={'path': path, 'type': 'PGSProcessed'})])
    assert len(problems) == 1


def test_a_raw_scan_is_rejected_and_says_which_record_it_is(preflight):
    problems = preflight([cfg(pgs={'path': 'Processed/PHerc0037/PGS/x',
                                   'type': 'PGSRaw'})])
    assert len(problems) == 1
    assert 'PGSRaw record' in problems[0] and 'entry 1' in problems[0]


def test_a_dataset_recorded_the_raw_way_is_rejected(preflight):
    problems = preflight([cfg(pgs={'path': 'Dailies/MVDaily/PHerc0037Cr02',
                                   'type': 'PGSProcessed'})])
    assert len(problems) == 1
    assert 'not under Processed/' in problems[0]


def test_one_bad_dataset_is_reported_once(preflight):
    """The two halves of the preflight must not both complain about a path.

    `preflight_batch()` owns the shape rules and `_processed_problems()` the
    processed ones; an absolute path fails the first and would also fail the
    "under Processed/" test, so the second half stays quiet about anything the
    first has already reported.
    """
    problems = preflight([cfg(pgs={'path': '/abs/path',
                                   'type': 'PGSProcessed'})])
    assert len(problems) == 1
    assert problems == sorted(set(problems))


def test_an_uber_config_is_rejected_and_names_the_stages_it_would_drop(
        preflight):
    problems = preflight([UBER_CONFIG])
    # Both tells fire: the stages it cannot run, and the raw records it carries.
    assert any('cannot run here' in p for p in problems)
    assert any('PGSRaw record' in p for p in problems)
    assert any('interactively' in p for p in problems)


def test_an_uber_config_is_refused_even_when_uber_configs_are_allowed(
        preflight):
    # The escape hatch only silences the stage/key tell. A raw dataset is
    # refused whatever the caller allows, because no amount of permission makes
    # a raw scan registerable.
    problems = preflight([UBER_CONFIG], allow_uber=True)
    assert len(problems) == 2
    assert all('record' in p for p in problems)


def test_a_blank_object_name_is_rejected(preflight):
    problems = preflight([cfg(object_name='   ')])
    assert len(problems) == 1
    assert 'blank object_name' in problems[0]


def test_an_absent_object_name_is_derived_rather_than_rejected(preflight):
    entry = cfg()
    del entry['object_name']
    assert preflight([entry]) == []


@pytest.mark.parametrize('name', ['PHerc0037/v2', 'PHerc0037\\v2', '..'])
def test_a_pipeline_name_that_is_a_path_is_rejected(preflight, name):
    # It becomes `{pipeline_name}_reg_{ts}` under Processed/<object>/, and it is
    # also the --output-stem, so a separator doesn't fail -- it publishes,
    # archives and records somewhere nobody asked for.
    problems = preflight([cfg(pipeline_name=name)])
    assert len(problems) == 1


def test_a_batch_file_of_the_wrong_shape_is_rejected(preflight):
    assert len(preflight({'pipeline_name': 'not-a-list'})) == 1


def test_the_stages_a_config_carries_are_projected_onto_this_pipeline(queue):
    # A partial stages dict must not KeyError on the stages it left out.
    _fake, config, _recorded = queue(stages={'reg': {'enabled': True,
                                                     'flags': ['-v']}})
    assert set(config['stages']) == {'staging', 'reg', 'archive'}
    assert config['stages']['staging'] == {'enabled': True, 'flags': []}


# --------------------------------------------------------------------------
# --archive / --publish
# --------------------------------------------------------------------------

def test_no_archive_drops_the_closing_transfer(queue):
    fake, config, _recorded = queue(archive=False)
    assert fake.job_names() == ['stage', 'reg']
    # Recorded in the config, so a run that did not archive cannot save one
    # claiming it did.
    assert config['stages']['archive']['enabled'] is False


def test_archive_turns_a_configs_disabled_stage_back_on(queue):
    fake, config, _recorded = queue(stages=stages(archive=False), archive=True)
    assert fake.job_names() == ['stage', 'reg', 'archive']
    assert config['stages']['archive']['enabled'] is True


def test_an_unpassed_archive_flag_leaves_the_config_alone(queue):
    # The whole reason it is tri-state: reloading a batch that had archiving off
    # must not silently start archiving.
    fake, _config, _recorded = queue(stages=stages(archive=False), archive=None)
    assert fake.job_names() == ['stage', 'reg']


def test_no_publish_reaches_the_registration_job_and_the_config(queue):
    fake, config, _recorded = queue(publish=False, archive=False)
    assert fake.by_job_name('reg')[-1] == '--no-publish'
    # In the stage's flags, not a stage of its own -- which is what carries it
    # into the saved config and so into a resubmission.
    assert config['stages']['reg']['flags'] == ['--no-publish']


def test_publish_on_the_command_line_beats_a_configs_token(queue):
    # argparse takes the last of a repeated option, so appending is how the
    # command line wins.
    _fake, config, _recorded = queue(
        stages=stages(reg_flags=['--no-publish'], archive=False), publish=True)
    assert config['stages']['reg']['flags'] == ['--no-publish', '--publish']
    assert pipeline_registration.publishes(config['stages']['reg']['flags'])


def test_an_unpassed_publish_flag_leaves_the_config_alone(queue):
    _fake, config, _recorded = queue(
        stages=stages(reg_flags=['--allow-gate-failure']), publish=None)
    assert config['stages']['reg']['flags'] == ['--allow-gate-failure']


def test_a_no_publish_run_that_still_archives_is_refused(queue, capsys):
    # An archive transfer of a dataset that was never published would ask Globus
    # for a path that does not exist. main() turns the archive off for a
    # --no-publish run, so only a batch file can ask for both.
    with pytest.raises(SystemExit):
        queue(stages=stages(reg_flags=['--no-publish'], archive=True))
    assert '--no-publish' in capsys.readouterr().out


def test_no_publish_with_no_archive_is_fine(queue):
    fake, _config, _recorded = queue(publish=False, archive=False)
    assert fake.job_names() == ['stage', 'reg']


def test_a_no_publish_config_round_trips(queue):
    _fake, config, _recorded = queue(publish=False, archive=False)
    reloaded = registration.pipeline_from_config(config)
    # Both halves survive: the flag in the reg stage, the disabled archive stage.
    assert reloaded['stages']['reg']['flags'] == ['--no-publish']
    assert reloaded['stages']['archive']['enabled'] is False


# _reg_stage_problems() is pure -- it queues nothing and returns its problems as
# strings -- so the tests below call it directly, with no fixture in the way.

def test_an_entry_asking_for_no_publish_and_archive_is_rejected():
    entry = cfg(stages={'staging': {'enabled': True, 'flags': []},
                        'reg': {'enabled': True, 'flags': ['--no-publish']},
                        'archive': {'enabled': True, 'flags': []}})
    problems = registration._reg_stage_problems([entry])
    assert len(problems) == 1
    assert '--no-publish' in problems[0] and 'entry 1' in problems[0]


def test_an_entry_that_disables_both_passes():
    entry = cfg(stages={'staging': {'enabled': True, 'flags': []},
                        'reg': {'enabled': True, 'flags': ['--no-publish']},
                        'archive': {'enabled': False, 'flags': []}})
    assert registration._reg_stage_problems([entry]) == []


def test_the_command_line_no_archive_rescues_an_entry():
    # The preflight applies the overrides exactly as queue_pipeline does, so the
    # two cannot read one entry differently.
    entry = cfg(stages={'staging': {'enabled': True, 'flags': []},
                        'reg': {'enabled': True, 'flags': ['--no-publish']},
                        'archive': {'enabled': True, 'flags': []}})
    assert registration._reg_stage_problems([entry], archive=False) == []


def test_the_command_line_no_publish_condemns_an_otherwise_fine_entry():
    # An entry with no flags at all still publishes by default, so --no-publish
    # from the command line is what creates the contradiction.
    assert len(registration._reg_stage_problems([cfg()], publish=False)) == 1
    # ...and the implication main() applies clears it again.
    assert registration._reg_stage_problems([cfg()], publish=False, archive=False) == []


def test_an_entry_with_no_stages_block_is_read_as_publishing():
    assert registration._reg_stage_problems([cfg()]) == []


# --------------------------------------------------------------------------
# The deployed camera file
# --------------------------------------------------------------------------

def test_the_camera_file_is_read_from_the_clusters_configs_dir():
    """Not from beside the script.

    `sbatch` is given the script path, so SLURM runs a copy out of its spool
    directory: a `__file__`-relative default would resolve under /var/spool,
    where there is no `configs/`. The master copy stays in the repo, but nothing
    in a queued job reads it.
    """
    from dataclasses import replace
    import cluster

    profile = replace(cluster.load_profile('lcc'), configs_dir=Path('/cfg'))
    assert (profile.configs_dir /
            pipeline_registration.SPECTRAL_CAMERA_NAME) == \
        Path('/cfg/spectral_camera.txt')
    assert pipeline_registration.BUNDLED_SPECTRAL_CAMERA_FILE.exists()
    assert pipeline_registration.BUNDLED_SPECTRAL_CAMERA_FILE.name == \
        pipeline_registration.SPECTRAL_CAMERA_NAME


def test_a_cluster_with_no_camera_file_is_refused_before_queueing(
        tmp_path, monkeypatch):
    # Without this the miss surfaces in the job, after its turn in the queue --
    # the same reason the containers are resolved on the login node.
    fake = FakeSbatch()
    layout = deploy_camera(make_layout(tmp_path), present=False)
    monkeypatch.setattr(submit_uber_pipeline, 'sbatch', fake)
    monkeypatch.setattr(submit_uber_pipeline, 'resolve_container',
                        lambda name, containers_dir: FAKE_CONTAINER)
    monkeypatch.setattr(submit_uber_pipeline, '_record_pipeline',
                        lambda *args: None)
    with pytest.raises(SystemExit):
        registration.queue_pipeline(
            layout=layout, pipeline_name='PHerc0037Cr02',
            object_name='PHerc0037', pgs=PGS_DS, spec=SPEC_DS,
            group_title='P.Herc. 37', item_title='Cr. 2',
            uber_job_id='uber-test', artifact_uuid='u')
    # Refused before the registration job was queued, not after.
    assert 'reg' not in fake.job_names()


def test_a_dry_run_reports_a_missing_camera_but_keeps_going(
        tmp_path, monkeypatch, capsys):
    layout = deploy_camera(make_layout(tmp_path), present=False)
    monkeypatch.setattr(submit_uber_pipeline, 'resolve_container',
                        lambda name, containers_dir: FAKE_CONTAINER)
    registration.queue_pipeline(
        layout=layout, pipeline_name='PHerc0037Cr02', object_name='PHerc0037',
        pgs=PGS_DS, spec=SPEC_DS, group_title='P.Herc. 37', item_title='Cr. 2',
        uber_job_id='uber-test', artifact_uuid='u', dry_run=True, record=False)
    out = capsys.readouterr().out
    assert 'spectral camera file not found' in out and 'dry run' in out


def test_the_headless_preflight_reports_a_missing_camera_once(
        tmp_path, monkeypatch):
    # Per run, not per entry: every registration on this cluster reads the same
    # camera, so a two-entry batch must not say so twice.
    layout = deploy_camera(make_layout(tmp_path), present=False)
    problem = registration._camera_file_problem(layout.profile)
    assert problem is not None
    assert 'NEW_CLUSTER_SETUP.md' in problem
    assert registration._camera_file_problem(
        deploy_camera(make_layout(tmp_path)).profile) is None


# --------------------------------------------------------------------------
# the archive gate
# --------------------------------------------------------------------------

def test_the_archive_job_deletes_the_output_and_both_staged_inputs(queue):
    fake, config, _recorded = queue()
    args = fake.by_job_name('archive')
    assert args[args.index('--report-proc-type') + 1] == 'REG'
    assert '--report-archived' in args
    deleted = [args[i + 1] for i, a in enumerate(args) if a == '--delete-after']
    assert deleted == [config['reg_out_path'], PGS_PATH, SPEC_PATH]
