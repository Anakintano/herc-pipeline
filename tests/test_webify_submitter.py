"""Tests for the webify-only submitter's job graph and headless contract.

`submit_webify_pipeline.queue_pipeline()` decides which SLURM jobs a web-prep
run consists of, what each is pointed at, and what it waits on -- worth testing
for the same reason its siblings are: a wrong dependency or a mis-rooted dataset
path is invisible at submission time and only shows up as a job that ran on
nothing.

What is this submitter's own is the *three* published inputs. The registration
suite pins the processed-dataset rules for two keys; here the third (`reg`,
recorded by hercdb as `Registered`) has to be staged, passed and recorded
alongside them, and a trio is what the picker, the preflight and the hercdb
record all have to agree on.

Skipped when the pipeline extra isn't installed, since the modules under test
import educelab-hpc and friends.
"""
import logging
from pathlib import Path

import pytest

pytestmark = pytest.mark.pipeline

from conftest import FakeSbatch, make_layout, requests_gpu

try:
    import pipeline_webify
    import submit_webify_pipeline as webify
    import submit_uber_pipeline
except ImportError as e:  # pragma: no cover - depends on the installed extras
    pytest.skip(f'pipeline dependencies not installed: {e}',
                allow_module_level=True)

# The three published datasets a webify pipeline consumes, as hercdb records
# them from 0.3.4 on: a path relative to the *data* root (not to Dailies/, the
# way a raw scan is recorded), plus the label the picker asked for and the
# `complete` flag common.dataset_is_usable() gates on.
PGS_PATH = 'Processed/PHerc0037/PGS/PHerc0037Cr02_recon_20240101_000000'
SPEC_PATH = 'Processed/PHerc0037/Spectral/PHerc0037Cr02_spec_20240102_000000'
REG_PATH = 'Processed/PHerc0037/Registration/PHerc0037Cr02_reg_20240103_000000'
PGS_DS = {'path': PGS_PATH, 'type': 'PGSProcessed', 'complete': 'True'}
SPEC_DS = {'path': SPEC_PATH, 'type': 'SpectralProcessed', 'complete': 'True'}
REG_DS = {'path': REG_PATH, 'type': 'Registered', 'complete': 'True'}

FAKE_CONTAINER = Path('/containers/preppy-1.2.3.sif')


def stages(staging=True, webify=True, archive=True, webify_flags=()):
    return {'staging': {'enabled': staging, 'flags': []},
            'webify': {'enabled': webify, 'flags': list(webify_flags)},
            'archive': {'enabled': archive, 'flags': []}}


@pytest.fixture
def queue(tmp_path, monkeypatch):
    """Queue a pipeline against a stubbed scheduler, container dir and hercdb.

    Yields a callable taking the same overrides `queue_pipeline` does and
    returning `(fake_sbatch, config, recorded_stages)`.
    """
    fake = FakeSbatch()
    layout = make_layout(tmp_path)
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
            reg=REG_DS,
            group_title='P.Herc. 37',
            item_title='Cr. 2',
            uber_job_id='uber-test',
            cpu_partition='cpu-part',
            artifact_uuid='artifact-uuid',
            dry_run=False,
        )
        kwargs.update(overrides)
        _pid, config = webify.queue_pipeline(**kwargs)
        return fake, config, recorded

    run.layout = layout
    return run


# --------------------------------------------------------------------------
# The job graph
# --------------------------------------------------------------------------

def test_a_full_run_queues_exactly_stage_webify_and_archive(queue):
    fake, _config, _recorded = queue()
    assert fake.job_names() == ['stage', 'webify', 'archive']


def test_the_jobs_are_chained_stage_then_webify_then_archive(queue):
    fake, _config, _recorded = queue()
    assert '--dependency=afterok:1001' in fake.by_job_name('webify')
    assert '--dependency=afterok:1002' in fake.by_job_name('archive')


def test_the_webify_job_waits_on_nothing_when_staging_is_off(queue):
    # All three inputs are already published, so a run over data already on the
    # cluster is a legitimate thing to ask for -- and then there is no transfer
    # to depend on.
    fake, _config, _recorded = queue(stages=stages(staging=False))
    assert fake.job_names() == ['webify', 'archive']
    assert not any(a.startswith('--dependency')
                   for a in fake.by_job_name('webify'))


def test_no_archive_job_is_queued_when_archiving_is_off(queue):
    fake, _config, _recorded = queue(stages=stages(archive=False))
    assert fake.job_names() == ['stage', 'webify']


def test_a_disabled_webify_stage_is_refused(queue, capsys):
    # It is the only stage that produces a dataset: staging would copy three
    # datasets no job reads, and the archive transfer depends on the job that
    # isn't running.
    with pytest.raises(SystemExit):
        queue(stages=stages(webify=False))
    assert 'only stage' in capsys.readouterr().out


def test_every_job_is_cpu_only(queue):
    # ImageMagick and preppy's glTF/KTX2 encode are both CPU work, so there is
    # no --gpu to get wrong.
    fake, _config, _recorded = queue()
    for name in fake.job_names():
        args = fake.by_job_name(name)
        assert '-p' in args and args[args.index('-p') + 1] == 'cpu-part'
        assert not requests_gpu(args)


def test_all_three_datasets_are_staged_and_read_verbatim(queue):
    """No Dailies shim: a processed path is already data-root-relative.

    Doing what the raw submitters do here would ask Globus for
    `Dailies/Processed/...`, which exists on neither endpoint.
    """
    fake, _config, _recorded = queue()
    stage_args = fake.by_job_name('stage')
    assert stage_args[-3:] == [PGS_PATH, SPEC_PATH, REG_PATH]

    data_dir = queue.layout.data_dir
    args = fake.by_job_name('webify')
    assert args[args.index('--pgs-dir') + 1] == str(data_dir / PGS_PATH)
    assert args[args.index('--spec-dir') + 1] == str(data_dir / SPEC_PATH)
    assert args[args.index('--reg-dir') + 1] == str(data_dir / REG_PATH)


def test_the_webify_job_gets_the_container_and_the_output_name(queue):
    fake, config, _recorded = queue()
    args = fake.by_job_name('webify')
    assert args[args.index('--prep-container') + 1] == str(FAKE_CONTAINER)
    assert args[args.index('--name') + 1] == Path(config['prep_out_path']).name


def test_the_titles_are_passed_to_the_stage_job(queue):
    # Unlike the registration submitter's, these are published: preppy stamps
    # them into the object manifest as the viewer's title and inventory line.
    fake, _config, _recorded = queue()
    args = fake.by_job_name('webify')
    assert args[args.index('--group-title') + 1] == 'P.Herc. 37'
    assert args[args.index('--item-title') + 1] == 'Cr. 2'


def test_the_dataset_is_published_under_its_object_directory(queue):
    fake, config, _recorded = queue()
    out = Path(config['prep_out_path'])
    assert out.parent == Path('Processed/PHerc0037/Web')
    assert out.name.startswith('PHerc0037Cr02_webify_')
    args = fake.by_job_name('webify')
    assert args[args.index('--processed-root') + 1] == \
        str(queue.layout.data_dir / out.parent)


def test_the_object_directory_follows_the_object_name(queue):
    _fake, config, _recorded = queue(object_name='PHerc0118')
    assert Path(config['prep_out_path']).parent == \
        Path('Processed/PHerc0118/Web')


def test_a_blank_object_name_is_refused_before_anything_is_queued(queue):
    with pytest.raises(ValueError):
        queue(object_name='   ')


def test_a_missing_object_name_is_derived_from_the_group_title(queue, capsys):
    _fake, config, _recorded = queue(object_name=None)
    assert config['object_name'] == 'PHerc0037'
    assert 'deriving' in capsys.readouterr().out


def test_stage_flags_are_appended_to_the_webify_job(queue):
    fake, _config, _recorded = queue(
        stages=stages(webify_flags=['--skip-uuid-mismatch']))
    assert fake.by_job_name('webify')[-1] == '--skip-uuid-mismatch'


def test_the_archive_transfer_sends_the_processed_dataset_back(queue):
    fake, config, _recorded = queue()
    args = fake.by_job_name('archive')
    assert args[-1] == config['prep_out_path']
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

def test_one_web_process_is_recorded_against_the_registration_dataset(queue):
    # A WEB process takes exactly one input path and matches it as a `Registered`
    # node, so the job's other two inputs have nowhere to go -- a list naming
    # them first would match nothing and record nothing. It goes back exactly as
    # hercdb recorded it, unshimmed, since that is what the match is on.
    _fake, config, recorded = queue()
    (_job_id, artifact_uuid, _start, stages_recorded), = recorded
    assert artifact_uuid == 'artifact-uuid'
    (proc_type, inputs, output, slurm_id, dataset_uuid), = stages_recorded
    assert proc_type == 'WEB'
    assert inputs == [REG_PATH]
    assert output == config['prep_out_path']
    assert slurm_id == '1002'


def test_the_webify_job_writes_the_dataset_uuid_hercdb_was_given(queue):
    fake, _config, recorded = queue()
    (_id, _artifact, _start, ((*_, dataset_uuid),)), = recorded
    args = fake.by_job_name('webify')
    assert args[args.index('--dataset-uuid') + 1] == dataset_uuid


def test_nothing_is_recorded_when_recording_is_off(queue):
    _fake, _config, recorded = queue(record=False)
    assert recorded == []


def test_a_reloaded_no_publish_config_is_not_recorded(queue):
    # --no-publish lives on in the saved config's stage flags, where
    # args.publish no longer sees it. Recording the run would name an
    # output_path the job never writes, which hercdb reports as complete.
    _fake, _config, recorded = queue(
        stages={'webify': {'enabled': True, 'flags': ['--no-publish']},
                'archive': {'enabled': False, 'flags': []}})
    assert recorded == []


def test_record_pipeline_still_forces_a_no_publish_run(queue):
    _fake, _config, recorded = queue(
        record=True,
        stages={'webify': {'enabled': True, 'flags': ['--no-publish']},
                'archive': {'enabled': False, 'flags': []}})
    assert len(recorded) == 1


# --------------------------------------------------------------------------
# What counts as a processed dataset
# --------------------------------------------------------------------------

def cfg(**overrides):
    """One saved config, as this submitter writes and reloads it."""
    out = {'pipeline_name': 'PHerc0037Cr02', 'object_name': 'PHerc0037',
           'pgs': PGS_DS, 'spec': SPEC_DS, 'reg': REG_DS,
           'group_title': 'P.Herc. 37', 'item_title': 'Cr. 2',
           'artifact_uuid': 'artifact-uuid'}
    out.update(overrides)
    return out


def test_a_config_round_trip_keeps_the_stages_it_was_run_with(queue):
    _fake, config, _recorded = queue(stages=stages(archive=False))
    reloaded = webify.pipeline_from_config(config)
    assert reloaded['stages'] == config['stages']
    assert reloaded['reg'] == REG_DS
    # The output path is recorded by the run, never fed back into the next one.
    assert 'prep_out_path' not in reloaded


@pytest.mark.parametrize('key, wrong_type', [('pgs', 'PGSRaw'),
                                             ('spec', 'SpectralRaw'),
                                             ('reg', 'PGSProcessed')])
def test_a_record_of_the_wrong_type_is_refused_on_reload(key, wrong_type):
    # The tell that replaces the foreign-key check the raw submitters use: every
    # key here is this submitter's own, so a stale or hand-edited config is
    # spotted by what its records claim to be.
    bad = {'path': 'Processed/PHerc0037/PGS/x', 'type': wrong_type}
    with pytest.raises(ValueError) as e:
        webify.pipeline_from_config(cfg(**{key: bad}))
    assert f'{wrong_type} record' in str(e.value)


def test_a_dataset_recorded_the_raw_way_is_refused_on_reload():
    # A path under Dailies/ is a raw record however it is labelled -- and
    # nothing here would re-root it, so the job would read a directory that
    # isn't there.
    bad = {'path': 'Dailies/MVDaily_20221213/PHerc0037Cr02',
           'type': 'PGSProcessed'}
    with pytest.raises(ValueError) as e:
        webify.pipeline_from_config(cfg(pgs=bad))
    assert 'not under Processed/' in str(e.value)


def test_a_record_that_does_not_say_what_it_is_passes():
    # Absent means the record predates the type; the picker asked hercdb for the
    # type anyway. Only a record claiming to be something else is refused.
    reloaded = webify.pipeline_from_config(cfg(reg={'path': REG_PATH}))
    assert reloaded['reg'] == {'path': REG_PATH}


def test_a_dataset_in_the_old_flat_tree_passes():
    # Pre-object-layout datasets sit in Processed/<TYPE>/ rather than
    # Processed/<OBJECT>/<TYPE>/. Both are under Processed/, which is the rule.
    old = {'path': 'Processed/Registration/PHerc0037Cr02_reg', 'type': 'Registered'}
    assert webify.pipeline_from_config(cfg(reg=old))['reg'] == old


def test_a_dataset_given_as_a_bare_path_string_is_refused_on_reload():
    with pytest.raises(ValueError) as e:
        webify.pipeline_from_config(cfg(reg=REG_PATH))
    assert 'object with a path' in str(e.value)


# --------------------------------------------------------------------------
# Headless operation (--non-interactive)
# --------------------------------------------------------------------------

# An uber config: raw datasets under two of this submitter's three keys, no
# `reg` dataset at all, and stages it has no job for.
UBER_CONFIG = cfg(pgs={'path': 'MVDaily_20221213/PHerc0037Cr02',
                       'type': 'PGSRaw', 'complete': 'True'},
                  spec={'path': 'MVDaily_20221213/PHerc0037Cr02',
                        'type': 'SpectralRaw', 'complete': 'True'},
                  stages=submit_uber_pipeline.default_stages())
del UBER_CONFIG['reg']


@pytest.fixture
def preflight(tmp_path, monkeypatch):
    """Run the whole-file checks exactly as the submitter's `main()` does.

    Both halves: the shared `preflight_batch()` and this module's
    `_processed_problems()`. Called together because that is the pair a headless
    run is rejected by, and because the two must not report the same complaint
    twice.
    """
    layout = make_layout(tmp_path)
    monkeypatch.setattr(submit_uber_pipeline, 'resolve_container',
                        lambda name, containers_dir: FAKE_CONTAINER)

    def run(cfgs, **overrides):
        problems = submit_uber_pipeline.preflight_batch(
            cfgs, layout=layout,
            required_keys=webify._HEADLESS_REQUIRED_KEYS,
            dataset_keys=webify._HEADLESS_DATASET_KEYS,
            foreign_dataset_keys=webify._HEADLESS_FOREIGN_KEYS,
            stage_keys=webify.STAGE_KEYS,
            containers=webify._CONTAINERS,
            **overrides)
        problems.extend(webify._processed_problems(cfgs))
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


@pytest.mark.parametrize('key', ['pgs', 'spec', 'reg'])
def test_a_missing_dataset_is_rejected_by_name(preflight, key):
    entry = cfg()
    del entry[key]
    problems = preflight([entry])
    assert len(problems) == 1
    assert key in problems[0]


def test_a_dataset_given_as_a_bare_path_string_is_rejected(preflight):
    problems = preflight([cfg(reg=REG_PATH)])
    assert len(problems) == 1
    assert 'reg' in problems[0] and 'object with a path' in problems[0]


def test_a_dataset_object_with_no_path_is_rejected(preflight):
    problems = preflight([cfg(reg={'type': 'Registered'})])
    assert problems == ["entry 1 (P.Herc. 37, Cr. 2): 'reg' has no path"]


@pytest.mark.parametrize('path', ['/data/Processed/PHerc0037/Registration/x',
                                  'Processed/../../etc/passwd'])
def test_a_dataset_path_that_leaves_the_data_root_is_rejected(preflight, path):
    problems = preflight([cfg(reg={'path': path, 'type': 'Registered'})])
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
    problems = preflight([cfg(reg={'path': '/abs/path', 'type': 'Registered'})])
    assert len(problems) == 1
    assert problems == sorted(set(problems))


def test_an_uber_config_is_rejected_and_names_what_it_would_drop(preflight):
    problems = preflight([UBER_CONFIG])
    assert any('cannot run here' in p for p in problems)
    assert any('PGSRaw record' in p for p in problems)
    assert any("missing required key 'reg'" in p for p in problems)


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
    # It becomes `{pipeline_name}_webify_{ts}` under Processed/<object>/, so a
    # separator doesn't fail -- it publishes, archives and records somewhere
    # nobody asked for.
    problems = preflight([cfg(pipeline_name=name)])
    assert len(problems) == 1


def test_a_batch_file_of_the_wrong_shape_is_rejected(preflight):
    assert len(preflight({'pipeline_name': 'not-a-list'})) == 1


def test_the_stages_a_config_carries_are_projected_onto_this_pipeline(queue):
    # A partial stages dict must not KeyError on the stages it left out.
    _fake, config, _recorded = queue(stages={'webify': {'enabled': True,
                                                        'flags': ['-v']}})
    assert set(config['stages']) == {'staging', 'webify', 'archive'}
    assert config['stages']['staging'] == {'enabled': True, 'flags': []}


# --------------------------------------------------------------------------
# --archive / --publish
# --------------------------------------------------------------------------

def test_no_archive_drops_the_closing_transfer(queue):
    fake, config, _recorded = queue(archive=False)
    assert fake.job_names() == ['stage', 'webify']
    # Recorded in the config, so a run that did not archive cannot save one
    # claiming it did.
    assert config['stages']['archive']['enabled'] is False


def test_archive_turns_a_configs_disabled_stage_back_on(queue):
    fake, config, _recorded = queue(stages=stages(archive=False), archive=True)
    assert fake.job_names() == ['stage', 'webify', 'archive']
    assert config['stages']['archive']['enabled'] is True


def test_an_unpassed_archive_flag_leaves_the_config_alone(queue):
    # The whole reason it is tri-state: reloading a batch that had archiving off
    # must not silently start archiving.
    fake, _config, _recorded = queue(stages=stages(archive=False), archive=None)
    assert fake.job_names() == ['stage', 'webify']


def test_no_publish_reaches_the_webify_job_and_the_config(queue):
    fake, config, _recorded = queue(publish=False, archive=False)
    assert fake.by_job_name('webify')[-1] == '--no-publish'
    # In the stage's flags, not a stage of its own -- which is what carries it
    # into the saved config and so into a resubmission.
    assert config['stages']['webify']['flags'] == ['--no-publish']


def test_publish_on_the_command_line_beats_a_configs_token(queue):
    # argparse takes the last of a repeated option, so appending is how the
    # command line wins.
    _fake, config, _recorded = queue(
        stages=stages(webify_flags=['--no-publish'], archive=False),
        publish=True)
    assert config['stages']['webify']['flags'] == ['--no-publish', '--publish']
    assert pipeline_webify.publishes(config['stages']['webify']['flags'])


def test_an_unpassed_publish_flag_leaves_the_config_alone(queue):
    _fake, config, _recorded = queue(
        stages=stages(webify_flags=['--skip-uuid-mismatch']), publish=None)
    assert config['stages']['webify']['flags'] == ['--skip-uuid-mismatch']


def test_a_no_publish_run_that_still_archives_is_refused(queue, capsys):
    # An archive transfer of a dataset that was never published would ask Globus
    # for a path that does not exist. main() turns the archive off for a
    # --no-publish run, so only a batch file can ask for both.
    with pytest.raises(SystemExit):
        queue(stages=stages(webify_flags=['--no-publish'], archive=True))
    assert '--no-publish' in capsys.readouterr().out


def test_a_no_publish_config_round_trips(queue):
    _fake, config, _recorded = queue(publish=False, archive=False)
    reloaded = webify.pipeline_from_config(config)
    # Both halves survive: the flag in the webify stage, the disabled archive.
    assert reloaded['stages']['webify']['flags'] == ['--no-publish']
    assert reloaded['stages']['archive']['enabled'] is False


# _webify_stage_problems() is pure -- it queues nothing and returns its problems
# as strings -- so the tests below call it directly, with no fixture in the way.

def test_an_entry_asking_for_no_publish_and_archive_is_rejected():
    entry = cfg(stages=stages(webify_flags=['--no-publish']))
    problems = webify._webify_stage_problems([entry])
    assert len(problems) == 1
    assert '--no-publish' in problems[0] and 'entry 1' in problems[0]


def test_an_entry_that_disables_both_passes():
    entry = cfg(stages=stages(webify_flags=['--no-publish'], archive=False))
    assert webify._webify_stage_problems([entry]) == []


def test_the_command_line_no_archive_rescues_an_entry():
    # The preflight applies the overrides exactly as queue_pipeline does, so the
    # two cannot read one entry differently.
    entry = cfg(stages=stages(webify_flags=['--no-publish']))
    assert webify._webify_stage_problems([entry], archive=False) == []


def test_the_command_line_no_publish_condemns_an_otherwise_fine_entry():
    # An entry with no flags at all still publishes by default, so --no-publish
    # from the command line is what creates the contradiction.
    assert len(webify._webify_stage_problems([cfg()], publish=False)) == 1
    # ...and the implication main() applies clears it again.
    assert webify._webify_stage_problems([cfg()], publish=False,
                                         archive=False) == []


def test_an_entry_with_no_stages_block_is_read_as_publishing():
    assert webify._webify_stage_problems([cfg()]) == []


# --- the preppy object id ---------------------------------------------------
#
# The id/prefix handed to preppy names every published web asset. It used to be
# the display titles with punctuation stripped, which dropped the submitter's
# zero padding: 'P.Herc. 10' + 'Cr. 1' -> 'PHerc10Cr1' under a dataset named
# PHerc0010Cr01. These pin it to the dataset name instead.

def test_the_object_id_keeps_the_dataset_names_zero_padding():
    assert pipeline_webify.object_id_from_job_name(
        'PHerc0010Cr01_webify_20260918_180544') == 'PHerc0010Cr01'


def test_the_object_id_keeps_an_underscore_from_a_named_pherc():
    # 'Paris 2' and 'Cr. 1, Fackelmann.' both survive sanitize_name() with an
    # underscore, so the id must not treat one as punctuation to strip.
    assert pipeline_webify.object_id_from_job_name(
        'PHercParis_2Cr01_webify_20260918_180544') == 'PHercParis_2Cr01'
    assert pipeline_webify.object_id_from_job_name(
        'PHerc0021Cr1_Fackelmann_webify_20260918_180544'
    ) == 'PHerc0021Cr1_Fackelmann'


def test_the_object_id_strips_only_the_jobs_own_suffix():
    # A '_webify_' earlier in the name isn't the suffix; only a trailing one
    # followed by the timestamp the submitter stamps is.
    assert pipeline_webify.object_id_from_job_name(
        'PHerc0037_webify_test_webify_20260918_180544'
    ) == 'PHerc0037_webify_test'
    # No timestamp to strip: a freeform --name serves as the id itself.
    assert pipeline_webify.object_id_from_job_name('scratch run!') == 'scratchrun'


def test_the_object_id_matches_the_name_the_submitter_passes(queue):
    # The two must agree: queue_pipeline() builds the --name the stage job runs
    # under, and the id the web assets are published under is read back out of
    # it. The display titles this run also carries ('P.Herc. 37', 'Cr. 2') would
    # have given 'PHerc37Cr2'.
    fake, _config, _recorded = queue(stages=stages(archive=False))
    args = fake.by_job_name('webify')
    job_name = args[args.index('--name') + 1]
    assert pipeline_webify.object_id_from_job_name(job_name) == 'PHerc0037Cr02'


# --- the standalone fallback name -------------------------------------------
#
# With no --name (a hand-run stage job, not a submitted one), the job name comes
# off the registration parent's directory. Splitting on the first underscore
# truncated the pipeline names that carry one, which sent the run to a different
# object than its parent.

def test_the_fallback_name_drops_the_parents_stage_and_timestamp():
    assert pipeline_webify.pipeline_name_from_dataset(
        'PHerc0010Cr01_reg_20240103_000000') == 'PHerc0010Cr01'


def test_the_fallback_name_keeps_an_underscore_from_a_named_pherc():
    assert pipeline_webify.pipeline_name_from_dataset(
        'PHercParis_2Cr01_reg_20240103_000000') == 'PHercParis_2Cr01'
    assert pipeline_webify.pipeline_name_from_dataset(
        'PHerc0021Cr1_Fackelmann_reg_20240103_000000'
    ) == 'PHerc0021Cr1_Fackelmann'


def test_the_fallback_name_keeps_a_directory_it_cant_parse_whole():
    # No stage/timestamp suffix to be sure of dropping, so nothing is dropped --
    # better a long job name than one silently cut at the first underscore.
    assert pipeline_webify.pipeline_name_from_dataset(
        'PHerc0037Cr02_reg_copy') == 'PHerc0037Cr02_reg_copy'


def test_the_fallback_name_survives_the_round_trip_to_an_object_id():
    # The two halves of a standalone run: parent directory -> job name -> id.
    # The padding has to reach the published assets by this path too.
    name = pipeline_webify.pipeline_name_from_dataset(
        'PHerc0010Cr01_reg_20240103_000000')
    job_name = f'{name}_webify_20260918_180544'
    assert pipeline_webify.object_id_from_job_name(job_name) == 'PHerc0010Cr01'


# --- the reordered IR940 texture, the one optional input ---------------------
#
# The recon stage only began writing '*_IR940_reordered.tif' at pipeline 2.2.0.
# Every other input here is require_n'd and fatal when missing; this one has to
# degrade, or a web run against any earlier reconstruction would need the whole
# recon re-run to produce an image the mesh variants never needed.

def test_the_ir940_ortho_texture_is_found_when_the_pgs_parent_has_one(tmp_path):
    (tmp_path / 'PHerc0037Cr02_IR940_reordered.tif').touch()
    logger = logging.getLogger('test-webify')
    found = pipeline_webify.find_ir940_ortho(tmp_path, logger)
    assert found == tmp_path / 'PHerc0037Cr02_IR940_reordered.tif'


def test_a_pgs_parent_without_one_webifies_anyway(caplog, tmp_path):
    # A pre-2.2.0 reconstruction: the mesh deliverables are all there, the flat
    # 940 image is not. The run continues with a shorter image ladder.
    (tmp_path / 'PHerc0037Cr02_IR940.obj').touch()
    (tmp_path / 'PHerc0037Cr02_final.obj').touch()
    logger = logging.getLogger('test-webify')
    with caplog.at_level(logging.WARNING):
        assert pipeline_webify.find_ir940_ortho(tmp_path, logger) is None
    assert 'IR940' in caplog.text


def test_two_ir940_ortho_textures_deploy_neither(caplog, tmp_path):
    # Not a pick: a second one means the PGS dataset is not the shape this
    # stage thinks it is, and shipping whichever sorted first would bury that.
    (tmp_path / 'a_IR940_reordered.tif').touch()
    (tmp_path / 'b_IR940_reordered.tif').touch()
    logger = logging.getLogger('test-webify')
    with caplog.at_level(logging.WARNING):
        assert pipeline_webify.find_ir940_ortho(tmp_path, logger) is None


def test_the_ir940_ortho_glob_does_not_match_the_mesh_or_its_atlas(tmp_path):
    # '*_IR940.obj' and its multi-chart atlas pages sit in the same directory.
    for name in ('PHerc0037Cr02_IR940.obj', 'PHerc0037Cr02_IR940.jpg',
                 'PHerc0037Cr02_IR9401.jpg', 'PHerc0037Cr02_final.tif'):
        (tmp_path / name).touch()
    logger = logging.getLogger('test-webify')
    assert pipeline_webify.find_ir940_ortho(tmp_path, logger) is None
