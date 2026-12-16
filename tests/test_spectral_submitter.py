"""Tests for the spectral-only submitter's job graph and headless contract.

`submit_spectral_pipeline.queue_pipeline()` is pure logic that decides which
SLURM jobs a spectral-only run consists of, what each is pointed at, and what it
waits on. It is worth testing for the same reason the recon planner is: a wrong
dependency or a mis-rooted dataset path is invisible at submission time and only
shows up as a job that ran on nothing, or one that started before its input
existed.

It also pins the division of labour with `submit_uber_pipeline`, which owns the
shared selection/naming/recording helpers -- a refactor there that changed what
those return would otherwise break this submitter silently.

The second half covers `--non-interactive`, where nobody is watching the output:
the whole-file preflight, and the exit codes a caller has to read to know whether
a retry is safe. The uber-config tests sit deliberately next to the ones the
preflight's uber rejection must not break -- that rejection lives in the loader
layer precisely so `queue_pipeline()` keeps running the spectral third of an uber
config the way the tests below say it does.

Skipped when the pipeline extra isn't installed, since the modules under test
import educelab-hpc and friends.
"""
import json
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.pipeline

from conftest import (FakeBackend, FakeGlobusConfig, FakeSbatch, make_layout,
                      requests_gpu)

try:
    import pipeline_spectral
    import submit_spectral_pipeline as spectral
    import submit_uber_pipeline
except ImportError as e:  # pragma: no cover - depends on the installed extras
    pytest.skip(f'pipeline dependencies not installed: {e}',
                allow_module_level=True)

# The one raw dataset a spectral pipeline consumes, as hercdb records it: a path
# relative to Dailies/Spectral/ rather than to the data root (see
# submit_uber_pipeline.REL_RAW_DIR_SPEC).
RAW_PATH = 'MVDaily_20221213/PHerc0037Cr02'
FAKE_CONTAINER = Path('/containers/spectral-analysis-9.9.9.sif')


def stages(staging=True, spec=True, archive=True, spec_flags=()):
    return {'staging': {'enabled': staging, 'flags': []},
            'spec': {'enabled': spec, 'flags': list(spec_flags)},
            'archive': {'enabled': archive, 'flags': []}}


@pytest.fixture
def queue(tmp_path, monkeypatch):
    """Queue a pipeline against a stubbed scheduler, container dir and hercdb.

    Yields a callable taking the same overrides `queue_pipeline` does and
    returning `(fake_sbatch, config, recorded_stages)`.
    """
    fake = FakeSbatch()
    layout = make_layout(tmp_path)
    # Both submitters queue through uber.StageQueue, so sbatch and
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
            spec={'path': RAW_PATH, 'complete': 'True'},
            group_title='P.Herc. 37',
            item_title='Cr. 2',
            uber_job_id='uber-test',
            cpu_partition='cpu-part',
            artifact_uuid='artifact-uuid',
            dry_run=False,
        )
        kwargs.update(overrides)
        _pid, config = spectral.queue_pipeline(**kwargs)
        return fake, config, recorded

    run.layout = layout
    return run


def test_a_full_run_queues_exactly_stage_spec_and_archive(queue):
    fake, _config, _recorded = queue()
    assert fake.job_names() == ['stage', 'spec', 'archive']


def test_the_jobs_are_chained_stage_then_spec_then_archive(queue):
    fake, _config, _recorded = queue()
    stage_id, spec_id = '1001', '1002'
    assert f'--dependency=afterok:{stage_id}' in fake.by_job_name('spec')
    assert f'--dependency=afterok:{spec_id}' in fake.by_job_name('archive')


def test_the_spectral_job_waits_on_nothing_when_staging_is_off(queue):
    fake, _config, _recorded = queue(stages=stages(staging=False))
    assert fake.job_names() == ['spec', 'archive']
    # An empty --dependency= would hold the job forever, so the flag must be
    # absent rather than present and blank.
    assert not [a for a in fake.by_job_name('spec')
                if a.startswith('--dependency')]


def test_no_archive_job_is_queued_when_archiving_is_off(queue):
    fake, _config, _recorded = queue(stages=stages(archive=False))
    assert fake.job_names() == ['stage', 'spec']


def test_a_disabled_spectral_stage_is_refused(queue, capsys):
    # Nothing else in this pipeline produces or consumes a dataset, so there is
    # no meaningful run left -- and only a hand-edited batch file can ask for
    # one. Bail rather than queue a transfer no job reads.
    with pytest.raises(SystemExit):
        queue(stages=stages(spec=False))
    assert 'Spectral stage disabled' in capsys.readouterr().out


def test_every_job_is_cpu_only(queue):
    fake, _config, _recorded = queue()
    for args in fake.calls:
        assert args[:4] == ['-A', queue.layout.profile.cpu_account,
                            '-p', 'cpu-part']
        assert not requests_gpu(args)


def test_the_raw_dataset_is_staged_and_read_from_under_dailies_spectral(queue):
    fake, _config, _recorded = queue()
    rel = f'Dailies/Spectral/{RAW_PATH}'
    # The transfer takes the path relative to the endpoint's data root...
    assert fake.by_job_name('stage')[-1] == rel
    # ...and the stage job the absolute path on the cluster filesystem.
    args = fake.by_job_name('spec')
    assert args[args.index('-i') + 1] == str(queue.layout.data_dir / rel)


def test_the_spectral_job_gets_the_resolved_container_and_output_name(queue):
    fake, config, _recorded = queue()
    args = fake.by_job_name('spec')
    out_path = Path(config['spec_out_path'])
    assert args[args.index('--spec-an-container') + 1] == str(FAKE_CONTAINER)
    assert args[args.index('-n') + 1] == out_path.name
    assert out_path.name.startswith('PHerc0037Cr02_spec_')
    # sbatch options first, then the script and its own arguments
    assert args.index('pipeline_spectral.py') < args.index('-i')


def test_the_dataset_is_published_under_its_object_directory(queue):
    # The submitter is authoritative about where a dataset lands: it passes
    # --processed-root rather than letting the stage script compose the path from
    # its own default and agree by coincidence.
    fake, config, _recorded = queue()
    out_path = Path(config['spec_out_path'])
    assert out_path.parent == Path('Processed/PHerc0037/Spectral')
    args = fake.by_job_name('spec')
    assert (args[args.index('--processed-root') + 1] ==
            str(queue.layout.data_dir / 'Processed/PHerc0037/Spectral'))


def test_the_object_directory_follows_the_object_name(queue):
    # Editing it in resubmit's [M]etadata menu is how a misfiled run gets fixed.
    _fake, config, _recorded = queue(object_name='PHerc9999')
    assert Path(config['spec_out_path']).parent == \
        Path('Processed/PHerc9999/Spectral')


def test_a_blank_object_name_is_refused_before_anything_is_queued(queue):
    # Absent means "old config, derive it"; blank means someone edited it and
    # meant something, and guessing where to publish is worse than stopping.
    with pytest.raises(ValueError, match='blank object_name'):
        queue(object_name='   ')


def test_a_missing_object_name_is_derived_from_the_group_title(queue, capsys):
    # Only reachable from a config saved before the object layout existed. It has
    # no structured tray record left, and group_title is the one field still
    # carrying the P.Herc. number.
    _fake, config, _recorded = queue(object_name=None)
    assert config['object_name'] == 'PHerc0037'
    assert Path(config['spec_out_path']).parent == \
        Path('Processed/PHerc0037/Spectral')
    # A replayed old batch has to say where it is putting things.
    assert 'no object_name' in capsys.readouterr().out


def test_a_hand_edited_group_title_derives_a_deterministic_object(queue):
    # Ugly but never wrong-by-surprise, and it warns. Only pre-change configs get
    # here; a current one carries object_name explicitly.
    _fake, config, _recorded = queue(object_name=None, group_title='Scroll 5')
    assert config['object_name'] == 'PHercScroll_5'


def test_stage_flags_are_appended_to_the_spectral_job(queue):
    fake, _config, _recorded = queue(
        stages=stages(spec_flags=['--log-level', 'debug']))
    assert fake.by_job_name('spec')[-2:] == ['--log-level', 'debug']


def test_the_archive_transfer_sends_the_processed_dataset_back(queue):
    fake, config, _recorded = queue()
    # The saved path is already data-root-relative, which is what a transfer item
    # is on either endpoint -- the cluster and archive trees mirror each other.
    args = fake.by_job_name('archive')
    assert args[-1] == config['spec_out_path']
    assert args[args.index('-s') + 1] == 'herc-cluster'
    assert args[args.index('-d') + 1] == 'herc-archive'


def test_every_queued_job_lands_in_the_id_log(queue):
    fake, _config, _recorded = queue()
    logged = (queue.layout.shared_dir / 'uber-test.id').read_text().split()
    assert logged == ['1001', '1002', '1003']
    assert len(logged) == len(fake.calls)


def test_a_dry_run_queues_nothing_and_writes_no_id_log(queue):
    fake, _config, _recorded = queue(dry_run=True)
    assert fake.calls == []
    assert not list(queue.layout.shared_dir.iterdir())


def test_one_spec_process_is_recorded_with_the_path_hercdb_gave_us(queue):
    _fake, config, recorded = queue()
    (uber_job_id, artifact_uuid, _start_iso, stages_to_record), = recorded
    assert uber_job_id == 'uber-test'
    assert artifact_uuid == 'artifact-uuid'
    # The output path is data-root-relative, matching the config and
    # metadata.json's parents[].path. The input path goes back to hercdb exactly
    # as recorded -- unlike the transfer/stage paths above, which the
    # Dailies/Spectral shim re-roots -- or the dataset lookup misses.
    (*fields, _dataset_uuid), = stages_to_record
    assert fields == ['SPEC', [RAW_PATH], config['spec_out_path'], '1002']


def test_the_spec_job_writes_the_dataset_uuid_hercdb_was_given(queue):
    # Minted at submit so hercdb has it before the job runs; the job must put
    # the same one in metadata.json or the two records name different datasets.
    fake, _config, recorded = queue()
    (_id, _artifact, _start, ((*_, dataset_uuid),)), = recorded
    args = fake.by_job_name('spec')
    assert args[args.index('--dataset-uuid') + 1] == dataset_uuid


def test_nothing_is_recorded_when_recording_is_off(queue):
    _fake, _config, recorded = queue(record=False)
    assert recorded == []


def test_a_reloaded_no_publish_config_is_not_recorded(queue):
    # --no-publish lives on in the saved config's stage flags, where
    # args.publish no longer sees it. Recording the run would name an
    # output_path the job never writes, which hercdb reports as complete.
    _fake, _config, recorded = queue(
        stages={'spec': {'enabled': True, 'flags': ['--no-publish']},
                'archive': {'enabled': False, 'flags': []}})
    assert recorded == []


def test_record_pipeline_still_forces_a_no_publish_run(queue):
    _fake, _config, recorded = queue(
        record=True,
        stages={'spec': {'enabled': True, 'flags': ['--no-publish']},
                'archive': {'enabled': False, 'flags': []}})
    assert len(recorded) == 1


def test_a_config_round_trip_keeps_the_stages_it_was_run_with(queue):
    _fake, config, _recorded = queue(
        stages=stages(archive=False, spec_flags=['--log-level', 'debug']))
    reloaded = spectral.pipeline_from_config(config)
    assert reloaded['stages'] == config['stages']
    assert reloaded['spec']['path'] == RAW_PATH
    # The object name is carried over: it decides where a resubmission publishes.
    assert reloaded['object_name'] == 'PHerc0037'
    # A resubmission must get a fresh id and a fresh output path, and take the
    # run-specific flags from the new command line rather than the saved config.
    for dropped in ('uber_job_id', 'dry_run', 'cpu_partition', 'spec_out_path'):
        assert dropped not in reloaded
    # queue_pipeline() accepts exactly what a round trip produces.
    assert spectral.queue_pipeline(**reloaded, dry_run=True, record=False)


def test_a_config_missing_a_required_key_says_which(queue):
    _fake, config, _recorded = queue()
    del config['spec']
    with pytest.raises(ValueError, match='spec'):
        spectral.pipeline_from_config(config)


def test_the_uber_submitter_refuses_a_spectral_config(queue):
    # Configs load in one direction only. Loading a spectral batch into
    # submit_uber_pipeline.py must fail by name, not submit a pipeline with no
    # reconstruction input.
    _fake, config, _recorded = queue()
    with pytest.raises(ValueError, match='pgs'):
        submit_uber_pipeline.pipeline_from_config(config)


# An uber config as submit_uber_pipeline.queue_pipeline() saves one, minus the
# keys neither submitter carries over. Its `stages` is the point: six entries,
# only three of which mean anything here.
UBER_CONFIG = {
    'pipeline_name': 'PHerc0037Cr02',
    'object_name': 'PHerc0037',
    'pgs': {'path': 'MVDaily_20221213/PHerc0037Cr02', 'complete': 'True'},
    'spec': {'path': RAW_PATH, 'complete': 'True'},
    'group_title': 'P.Herc. 37',
    'item_title': 'Cr. 2',
    'artifact_uuid': 'artifact-uuid',
    'stages': {k: {'enabled': True, 'flags': []}
               for k in ('staging', 'pgs', 'spec', 'reg', 'prep', 'archive')},
}


def test_an_uber_config_runs_its_spectral_third(queue):
    # The other direction is allowed on purpose: it is how you reprocess the
    # spectral data of a batch that was submitted as full pipelines.
    reloaded = spectral.pipeline_from_config(UBER_CONFIG)
    assert 'pgs' not in reloaded
    fake, _config, _recorded = queue(**reloaded)
    assert fake.job_names() == ['stage', 'spec', 'archive']


def test_stages_an_uber_config_carries_that_we_cannot_run_are_dropped(queue):
    # Keeping pgs/reg/prep here would write stages that never ran into the
    # config we save, and a later reload would claim the batch did more than it
    # did.
    _fake, config, _recorded = queue(
        **spectral.pipeline_from_config(UBER_CONFIG))
    assert sorted(config['stages']) == sorted(spectral.STAGE_KEYS)


def test_a_partial_stages_dict_defaults_the_rest_to_enabled(queue):
    # A hand-written config naming only the stage it wants to tweak must not
    # KeyError on the ones it left out.
    fake, config, _recorded = queue(
        stages={'spec': {'enabled': True, 'flags': ['--log-level', 'debug']}})
    assert fake.job_names() == ['stage', 'spec', 'archive']
    assert config['stages']['staging'] == {'enabled': True, 'flags': []}
    assert fake.by_job_name('spec')[-2:] == ['--log-level', 'debug']


@pytest.mark.parametrize('tray, expected', [
    ({'pherc': '37', 'cornice': '2', 'pezzo': None},
     ('PHerc0037Cr02', 'P.Herc. 37', 'Cr. 2')),
    ({'pherc': '118', 'cornice': None, 'pezzo': None},
     ('PHerc0118', 'P.Herc. 118', 'P.Herc. 118')),
    ({'pherc': '21', 'cornice': '1, Fackelmann.', 'pezzo': None},
     ('PHerc0021Cr1_Fackelmann', 'P.Herc. 21', 'Cr. 1, Fackelmann.')),
])
def test_both_submitters_name_a_tray_the_same_way(tray, expected):
    # The pipeline name is what every output dataset directory is built from, so
    # the shared helper is the reason the two tools can't drift apart.
    assert submit_uber_pipeline.default_names(tray) == expected


# --------------------------------------------------------------------------
# Headless operation (--non-interactive)
# --------------------------------------------------------------------------

def entry(**overrides):
    """One batch entry as the generator is expected to write it.

    Byte-identical in shape to what a run of the submitter saves, which is the
    whole point of decision 1: a batch file is a config file.
    """
    cfg = {
        'pipeline_name': 'PHerc0037Cr02',
        'object_name': 'PHerc0037',
        'spec': {'path': RAW_PATH, 'complete': 'True'},
        'group_title': 'P.Herc. 37',
        'item_title': 'Cr. 2',
        'artifact_uuid': 'artifact-uuid',
    }
    cfg.update(overrides)
    return cfg


@pytest.fixture
def preflight(tmp_path, monkeypatch):
    """Call `preflight_batch()` the way the spectral submitter does.

    The function is pure -- it queues nothing, exits on nothing, and returns its
    problems as strings -- so these tests need no argparse, no `main()` and no
    fake terminal. Only the container lookup is stubbed, since there is no
    containers dir under test.
    """
    layout = make_layout(tmp_path)
    monkeypatch.setattr(submit_uber_pipeline, 'resolve_container',
                        lambda name, containers_dir: FAKE_CONTAINER)

    def run(cfgs, **overrides):
        return submit_uber_pipeline.preflight_batch(
            cfgs, layout=layout,
            required_keys=spectral._HEADLESS_REQUIRED_KEYS,
            dataset_keys=spectral._HEADLESS_DATASET_KEYS,
            stage_keys=spectral.STAGE_KEYS,
            containers=spectral._CONTAINERS,
            **overrides)

    run.layout = layout
    return run


def test_a_generated_batch_passes_the_preflight(preflight):
    assert preflight([entry(), entry(pipeline_name='PHerc0118')]) == []


def test_an_empty_batch_file_is_rejected(preflight):
    # Otherwise a batch of nothing queues nothing and reports success, which is
    # indistinguishable from a batch that worked.
    assert len(preflight([])) == 1


def test_a_spec_given_as_a_bare_path_string_is_rejected(preflight):
    # queue_pipeline() reads spec['path']; a bare string would TypeError halfway
    # through the batch. Not normalized on purpose -- a second accepted spelling
    # would make a generator bug look like a working run.
    problems = preflight([entry(spec=RAW_PATH)])
    assert len(problems) == 1
    assert 'spec' in problems[0] and 'object with a path' in problems[0]


def test_a_spec_object_with_no_path_is_rejected(preflight):
    problems = preflight([entry(spec={'complete': 'True'})])
    assert problems == ["entry 1 (P.Herc. 37, Cr. 2): 'spec' has no path"]


@pytest.mark.parametrize('key', ['pipeline_name', 'group_title', 'item_title',
                                 'artifact_uuid'])
def test_a_missing_required_key_is_rejected_by_name(preflight, key):
    # artifact_uuid is the one that is optional interactively: without it
    # _record_pipeline() prints a warning and records nothing, and unattended
    # that leaves a live pipeline hercdb has never heard of.
    cfg = entry()
    del cfg[key]
    problems = preflight([cfg])
    assert len(problems) == 1
    assert key in problems[0]


def test_a_required_key_present_but_blank_is_rejected(preflight):
    problems = preflight([entry(artifact_uuid='  ')])
    assert len(problems) == 1
    assert 'artifact_uuid' in problems[0]


def test_a_blank_object_name_is_rejected(preflight):
    problems = preflight([entry(object_name='   ')])
    assert len(problems) == 1
    assert 'blank object_name' in problems[0]


def test_an_absent_object_name_is_derived_rather_than_rejected(preflight):
    # Absent means "config predates the object layout": derive it and say so,
    # exactly as an interactive run does.
    cfg = entry()
    del cfg['object_name']
    assert preflight([cfg]) == []


def test_an_uber_config_is_rejected_and_names_the_stages_it_would_drop(
        preflight):
    problems = preflight([UBER_CONFIG])
    assert len(problems) == 1
    # Silently running the spectral third of a full pipeline is a fine thing to
    # ask for at a terminal and a terrible thing to do unwatched, so the message
    # has to say what is being left out.
    for stage in ('pgs', 'reg', 'prep'):
        assert stage in problems[0]
    assert 'interactively' in problems[0]


def test_an_uber_config_still_loads_when_uber_configs_are_allowed(preflight):
    # The escape hatch is for a future caller, not for the CLI: there is no flag.
    assert preflight([UBER_CONFIG], allow_uber=True) == []


@pytest.mark.parametrize('name', ['PHerc0037/v2', 'PHerc0037\\v2', '..'])
def test_a_pipeline_name_that_is_a_path_is_rejected(preflight, name):
    # It becomes `{pipeline_name}_spec_{ts}` under Processed/<object>/, and the
    # stage job is handed that path's .parent and .name separately -- so a
    # separator doesn't fail, it publishes, archives and records somewhere
    # nobody asked for. Same rule as object_name, for the same reason.
    problems = preflight([entry(pipeline_name=name)])
    assert len(problems) == 1
    assert 'pipeline_name' in problems[0]
    assert 'single directory name' in problems[0]


def test_a_pipeline_name_that_is_a_path_is_refused_on_reload_too(preflight):
    # The preflight is headless-only; a config that would publish outside its
    # object directory has to be refused wherever it is replayed.
    with pytest.raises(ValueError, match='single directory name'):
        spectral.pipeline_from_config(entry(pipeline_name='PHerc0037/v2'))


@pytest.mark.parametrize('path, wanted', [
    (f'/data/raw/{RAW_PATH}', 'absolute path'),
    (f'../../{RAW_PATH}', "'..'"),
])
def test_a_spec_path_that_escapes_the_data_root_is_rejected(preflight, path,
                                                            wanted):
    # raw_dataset_path() joins with `rel_raw_dir / p`, which is p itself when p
    # is absolute -- pathlib drops the left side -- so the run reads the wrong
    # tree and says nothing about it.
    problems = preflight([entry(spec={'path': path, 'complete': 'True'})])
    assert len(problems) == 1
    assert wanted in problems[0]
    assert 'raw data root' in problems[0]


def test_a_stages_block_naming_only_the_stage_it_changes_passes(preflight):
    # queue_pipeline() defaults the stages an entry leaves out, so a config that
    # touches one stage is a legitimate batch entry, not a half-written one.
    assert preflight([entry(stages={'spec': {'enabled': True,
                                             'flags': ['--log-level', 'debug']}})
                      ]) == []


@pytest.mark.parametrize('stages, wanted', [
    # Given stages are read straight through -- only whole *absent* stages are
    # defaulted -- so each of these reaches ['enabled']/['flags'] as written.
    ({'spec': {'flags': ['--fast']}}, "boolean 'enabled'"),
    ({'spec': {'enabled': True}}, "'flags' list"),
    ({'spec': {'enabled': 'true', 'flags': []}}, "boolean 'enabled'"),
    ({'spec': {'enabled': True, 'flags': '--fast'}}, "'flags' list"),
    ({'spec': {'enabled': True, 'flags': [None]}}, "'flags' list"),
    ({'spec': ['--fast']}, "must be an object"),
    (['spec'], "must be an object keyed by stage name"),
])
def test_a_malformed_stage_is_rejected_before_anything_is_queued(
        preflight, stages, wanted):
    # Without this the entry passes the stage-*name* check and raises
    # KeyError/AttributeError from inside the batch loop, with the entries ahead
    # of it already in the scheduler -- the partial batch the preflight exists
    # to prevent.
    problems = preflight([entry(), entry(stages=stages)])
    assert len(problems) == 1
    assert problems[0].startswith('entry 2 ')
    assert wanted in problems[0]


def test_an_empty_stages_block_is_absent_rather_than_malformed(preflight):
    # `given = kwargs.get('stages') or {}` is how every submitter spells "no
    # stages given"; the preflight must not disagree with the code it guards.
    assert preflight([entry(stages={}), entry(stages=None)]) == []


def test_an_existing_save_configs_destination_is_rejected(preflight, tmp_path):
    # run_batch() writes that file from its finally block, once the jobs are
    # live, and it is the only record tying an uber job id to what it published.
    dest = tmp_path / 'already-there.json'
    dest.write_text('[]')
    problems = preflight([entry()], save_path=dest)
    assert len(problems) == 1
    assert 'already exists' in problems[0]


def test_a_save_configs_destination_in_a_missing_directory_is_rejected(
        preflight, tmp_path):
    problems = preflight([entry()], save_path=tmp_path / 'nope' / 'out.json')
    assert len(problems) == 1
    assert 'does not exist' in problems[0]


def test_a_fresh_save_configs_destination_passes(preflight, tmp_path):
    assert preflight([entry()], save_path=tmp_path / 'out.json') == []


def test_a_missing_container_is_reported_rather_than_exited_on(preflight,
                                                               monkeypatch):
    # resolve_container() exits the process; in a preflight that would skip every
    # problem after it, and the point of one pass is seeing all of them.
    def missing(name, containers_dir):
        raise SystemExit(f'ERROR: no {name} container in {containers_dir}')

    monkeypatch.setattr(submit_uber_pipeline, 'resolve_container', missing)
    problems = preflight([entry(spec=RAW_PATH)])
    assert len(problems) == 2
    assert any('spectral-analysis' in p for p in problems)


def test_every_problem_in_a_multi_entry_file_is_reported(preflight):
    # Not just the first: an unattended caller fixes the file once and retries,
    # so a preflight that reported one problem per run would take four runs.
    problems = preflight([entry(), entry(spec=RAW_PATH), {'nope': True},
                          entry(object_name='  ')])
    # entry 3 is missing all five required keys; the other two are one each. Its
    # unknown `nope` key is ignored -- older saved configs carry keys we drop.
    assert [p.split(':')[0] for p in problems] == [
        'entry 2 (P.Herc. 37, Cr. 2)',
        *['entry 3'] * 5,
        'entry 4 (P.Herc. 37, Cr. 2)',
    ]


def test_globus_authorization_is_skipped_unless_asked_for(preflight,
                                                          monkeypatch):
    # It is the one check with a side effect (a login writes tokens to disk),
    # which is why --dry-run leaves it off and why the default is off here.
    def boom(uuids):
        raise AssertionError('logged in')

    monkeypatch.setattr(submit_uber_pipeline, 'globus_login', boom)
    assert preflight([entry()]) == []


def test_a_globus_login_that_would_have_to_prompt_is_a_rejection(preflight,
                                                                monkeypatch):
    # EOFError is what the SDK's command-line flow raises with no terminal, and
    # it comes from inside the login, where no guard on our own prompts sees it.
    monkeypatch.setattr(submit_uber_pipeline, 'globus_config',
                        FakeGlobusConfig())
    monkeypatch.setattr(submit_uber_pipeline, 'globus_login',
                        lambda uuids: (_ for _ in ()).throw(EOFError()))
    problems = preflight([entry()], globus=True)
    assert len(problems) == 1
    assert 'el-globus-login' in problems[0]


class _FakeStdin:
    def __init__(self, tty):
        self._tty = tty

    def isatty(self):
        return self._tty


@pytest.mark.parametrize('flag, tty, expected', [
    # An operator at a terminal: Ctrl-D at a prompt means "stop", and exits 0.
    (False, True, False),
    # stdin redirected or closed, no flag: the silent-success landmine. The first
    # prompt raises EOFError, which the top-level handler used to report as a
    # clean cancel and exit 0 -- a wrapper saw a successful run that queued
    # nothing. Nonzero regardless of whether --non-interactive was passed.
    (False, False, True),
    (True, True, True),
])
def test_what_counts_as_a_run_that_must_not_exit_zero(monkeypatch, flag, tty,
                                                      expected):
    monkeypatch.setattr(submit_uber_pipeline, '_headless', flag)
    monkeypatch.setattr(sys, 'stdin', _FakeStdin(tty))
    assert submit_uber_pipeline.headless() is expected


class FailingSbatch(FakeSbatch):
    """`sbatch` as educelab-hpc's really behaves: it exits on a failed call.

    Which is why a partial batch is a reachable state no preflight can rule out,
    and why the headless path has to own the exit code rather than inherit the
    one sbatch chose.
    """

    def __init__(self, fail_on):
        super().__init__()
        self.fail_on = fail_on

    def __call__(self, args):
        if len(self.calls) + 1 == self.fail_on:
            raise SystemExit(1)
        return super().__call__(args)


@pytest.fixture
def run_main(tmp_path, monkeypatch):
    """Run `submit_spectral_pipeline.main()` headlessly and return its exit code.

    Everything stubbed here is a boundary the submitter owns no logic behind:
    the scheduler, the container dir, the cluster profile (pointed at tmp_path),
    the hercdb backend and the Globus login. `prompt` is replaced with a landmine
    -- every prompt in either submitter goes through prompt_toolkit's in the uber
    module's namespace -- so any test that gets through this fixture has proved
    the run reached no prompt at all.
    """
    layout = make_layout(tmp_path)
    backend = FakeBackend()
    state = {'sbatch': FakeSbatch()}

    monkeypatch.setattr(submit_uber_pipeline, 'sbatch',
                        lambda args: state['sbatch'](args))
    # Restored by monkeypatch, so a headless run can't leave the flag (or the
    # recording tally) set for whatever test comes next.
    monkeypatch.setattr(submit_uber_pipeline, '_headless', False)
    monkeypatch.setattr(submit_uber_pipeline, '_n_recorded', 0)
    # The inter-submission pause is wall time these tests don't need.
    monkeypatch.setattr(submit_uber_pipeline, 'sleep', lambda s: None)
    monkeypatch.setenv('EL_CLUSTER', layout.profile.name)
    monkeypatch.setattr(submit_uber_pipeline, 'resolve_container',
                        lambda name, containers_dir: FAKE_CONTAINER)
    monkeypatch.setattr(submit_uber_pipeline, 'prompt',
                        lambda *a, **k: pytest.fail(
                            'a headless run reached a prompt'))
    monkeypatch.setattr(submit_uber_pipeline, 'globus_config',
                        FakeGlobusConfig())
    monkeypatch.setattr(submit_uber_pipeline, 'globus_login', lambda uuids: None)
    monkeypatch.setattr(spectral, 'globus_login', lambda uuids: None)
    monkeypatch.setattr(spectral.cluster, 'load_profile',
                        lambda *a, **k: layout.profile)
    monkeypatch.setattr(spectral, 'check_hercdb_version', lambda: '0.0.0-test')
    monkeypatch.setattr(spectral, 'make_backend', lambda args: backend)

    def run(*argv, cfgs=None, batch_file='batch.json', sbatch=None):
        if sbatch is not None:
            state['sbatch'] = sbatch
        path = tmp_path / batch_file
        if cfgs is not None:
            path.write_text(json.dumps(cfgs))
        # --backend direct so export_client_env() has nothing to mirror; the
        # backend itself is stubbed either way.
        monkeypatch.setattr(sys, 'argv', [
            'submit_spectral_pipeline.py', '--non-interactive',
            '--backend', 'direct', '--load-config', str(path), *argv])
        with pytest.raises(SystemExit) as excinfo:
            spectral.main()
        return excinfo.value.code

    run.tmp_path = tmp_path
    run.layout = layout
    run.backend = backend
    run.sbatch = lambda: state['sbatch']
    return run


def test_a_headless_run_queues_the_batch_and_exits_zero(run_main):
    code = run_main(cfgs=[entry(), entry(pipeline_name='PHerc0118')])
    assert code == submit_uber_pipeline.EXIT_OK
    # Two full pipelines. Not FakeSbatch.job_names(), which knows only the
    # fixture's fixed uber job id: main() mints a fresh one per pipeline.
    names = [a.rsplit('-', 1)[-1] for args in run_main.sbatch().calls
             for a in args if a.startswith('--job-name=')]
    assert names == ['stage', 'spec', 'archive'] * 2
    assert len(run_main.backend.pipelines) == 2
    assert [p[1] for p in run_main.backend.processes] == ['SPEC', 'SPEC']


def test_a_headless_run_reaches_no_prompt_at_all(run_main, monkeypatch):
    # Belt and braces over the fixture's `prompt` landmine. These are the two
    # calls --non-interactive has to skip, and they are looked up in the spectral
    # submitter's namespace rather than uber's, so they are their own seam.
    monkeypatch.setattr(spectral, 'prompt_add_item',
                        lambda: pytest.fail('prompt_add_item was called'))
    monkeypatch.setattr(spectral, 'prompt_save_configs',
                        lambda: pytest.fail('prompt_save_configs was called'))
    assert run_main(cfgs=[entry()]) == submit_uber_pipeline.EXIT_OK


def test_a_rejected_batch_queues_nothing(run_main):
    code = run_main(cfgs=[entry(), entry(spec=RAW_PATH)])
    assert code == submit_uber_pipeline.EXIT_REJECTED
    # Including the good entry that came before the bad one: the preflight runs
    # over the whole file before the first job is submitted.
    assert run_main.sbatch().calls == []
    assert run_main.backend.pipelines == []


def test_a_missing_batch_file_is_rejected_rather_than_ignored(run_main):
    # Interactively this warns and drops into the prompt loop. Unattended there
    # is no loop, and a typo'd path must not read as a batch with nothing in it.
    code = run_main(batch_file='not-there.json')
    assert code == submit_uber_pipeline.EXIT_REJECTED
    assert run_main.sbatch().calls == []


def test_an_empty_batch_file_exits_two(run_main):
    assert run_main(cfgs=[]) == submit_uber_pipeline.EXIT_REJECTED


def test_a_malformed_batch_file_is_rejected(run_main):
    (run_main.tmp_path / 'batch.json').write_text('{not json')
    assert run_main() == submit_uber_pipeline.EXIT_REJECTED


def test_an_uber_config_is_refused_headlessly(run_main):
    # The interactive path still accepts it (see the queue_pipeline() tests
    # above); it is being unwatched that makes a silent stage-drop unacceptable.
    assert run_main(cfgs=[UBER_CONFIG]) == submit_uber_pipeline.EXIT_REJECTED
    assert run_main.sbatch().calls == []


def test_a_partial_batch_exits_one(run_main):
    # sbatch exits the process mid-batch, so pipeline 1 is live and pipeline 2 is
    # part-queued. Exit 1 is the caller's signal to reconcile rather than retry:
    # a verbatim retry would double-submit pipeline 1.
    code = run_main(cfgs=[entry(), entry(pipeline_name='PHerc0118')],
                    sbatch=FailingSbatch(fail_on=5))
    assert code == submit_uber_pipeline.EXIT_PARTIAL
    assert len(run_main.backend.pipelines) == 1


def test_a_pipeline_that_queued_but_did_not_record_exits_one(run_main,
                                                             monkeypatch):
    # _record_pipeline() swallows every recording failure as a yellow warning
    # nobody is there to read, and a pipeline hercdb has never heard of is
    # invisible to whatever decides the next batch.
    monkeypatch.setattr(spectral, 'make_backend', lambda args: FakeBackend(
        ok=False))
    code = run_main(cfgs=[entry()])
    assert code == submit_uber_pipeline.EXIT_PARTIAL
    assert len(run_main.sbatch().calls) == 3


def test_a_headless_dry_run_validates_without_queueing_or_recording(run_main):
    code = run_main('--dry-run', cfgs=[entry()])
    assert code == submit_uber_pipeline.EXIT_OK
    assert run_main.sbatch().calls == []
    assert run_main.backend.pipelines == []


def test_save_configs_writes_a_file_that_loads_back_in_as_a_valid_batch(
        run_main, preflight):
    out = run_main.tmp_path / 'submitted.json'
    assert run_main('--save-configs', str(out),
                    cfgs=[entry()]) == submit_uber_pipeline.EXIT_OK
    saved = json.loads(out.read_text())
    # The saved config is the durable record of the run (it carries the
    # uber_job_id and the dataset path), and it has to be resubmittable as-is.
    assert saved[0]['uber_job_id'] == run_main.backend.pipelines[0]
    assert saved[0]['spec_out_path'].startswith('Processed/PHerc0037/Spectral/')
    assert preflight(saved) == []


def test_save_configs_refuses_to_overwrite_before_anything_is_queued(run_main):
    out = run_main.tmp_path / 'submitted.json'
    out.write_text('[]')
    assert run_main('--save-configs', str(out), cfgs=[entry()]) == \
        submit_uber_pipeline.EXIT_REJECTED
    assert run_main.sbatch().calls == []
    assert out.read_text() == '[]'


def test_non_interactive_without_a_batch_file_is_an_argparse_error(monkeypatch):
    monkeypatch.setattr(sys, 'argv',
                        ['submit_spectral_pipeline.py', '--non-interactive'])
    with pytest.raises(SystemExit) as excinfo:
        spectral.main()
    assert excinfo.value.code == 2


def test_save_configs_without_non_interactive_is_an_argparse_error(monkeypatch):
    # It would otherwise be a silent no-op: the interactive path prompts.
    monkeypatch.setattr(sys, 'argv', ['submit_spectral_pipeline.py',
                                      '--save-configs', 'out.json'])
    with pytest.raises(SystemExit) as excinfo:
        spectral.main()
    assert excinfo.value.code == 2


# --------------------------------------------------------------------------
# --archive / --publish
# --------------------------------------------------------------------------

def test_no_archive_drops_the_closing_transfer(queue):
    fake, config, _recorded = queue(archive=False)
    assert fake.job_names() == ['stage', 'spec']
    # Recorded in the config, so a run that did not archive cannot save one
    # claiming it did.
    assert config['stages']['archive']['enabled'] is False


def test_archive_turns_a_configs_disabled_stage_back_on(queue):
    fake, config, _recorded = queue(stages=stages(archive=False), archive=True)
    assert fake.job_names() == ['stage', 'spec', 'archive']
    assert config['stages']['archive']['enabled'] is True


def test_an_unpassed_archive_flag_leaves_the_config_alone(queue):
    # The whole reason it is tri-state: reloading a batch that had archiving off
    # must not silently start archiving.
    fake, _config, _recorded = queue(stages=stages(archive=False), archive=None)
    assert fake.job_names() == ['stage', 'spec']


def test_no_publish_reaches_the_spectral_job_and_the_config(queue):
    fake, config, _recorded = queue(publish=False, archive=False)
    assert fake.by_job_name('spec')[-1] == '--no-publish'
    # In the stage's flags, not a stage of its own -- which is what carries it
    # into the saved config and so into a resubmission.
    assert config['stages']['spec']['flags'] == ['--no-publish']


def test_publish_on_the_command_line_beats_a_configs_token(queue):
    # argparse takes the last of a repeated option, so appending is how the
    # command line wins.
    _fake, config, _recorded = queue(
        stages=stages(spec_flags=['--no-publish'], archive=False), publish=True)
    assert config['stages']['spec']['flags'] == ['--no-publish', '--publish']
    assert pipeline_spectral.publishes(config['stages']['spec']['flags'])


def test_an_unpassed_publish_flag_leaves_the_config_alone(queue):
    _fake, config, _recorded = queue(
        stages=stages(spec_flags=['--log-level', 'DEBUG']), publish=None)
    assert config['stages']['spec']['flags'] == ['--log-level', 'DEBUG']


def test_a_no_publish_run_that_still_archives_is_refused(queue, capsys):
    # An archive transfer of a dataset that was never published would ask Globus
    # for a path that does not exist. main() turns the archive off for a
    # --no-publish run, so only a batch file can ask for both.
    with pytest.raises(SystemExit):
        queue(stages=stages(spec_flags=['--no-publish'], archive=True))
    assert '--no-publish' in capsys.readouterr().out


def test_a_no_publish_config_round_trips(queue):
    _fake, config, _recorded = queue(publish=False, archive=False)
    reloaded = spectral.pipeline_from_config(config)
    # Both halves survive: the flag in the spec stage, the disabled archive.
    assert reloaded['stages']['spec']['flags'] == ['--no-publish']
    assert reloaded['stages']['archive']['enabled'] is False


# _spec_stage_problems() is pure -- it queues nothing and returns its problems
# as strings -- so the tests below call it directly, with no fixture in the way.

def test_an_entry_asking_for_no_publish_and_archive_is_rejected():
    bad = entry(stages=stages(spec_flags=['--no-publish']))
    problems = spectral._spec_stage_problems([bad])
    assert len(problems) == 1
    assert '--no-publish' in problems[0] and 'entry 1' in problems[0]


def test_an_entry_that_disables_both_passes():
    bad = entry(stages=stages(spec_flags=['--no-publish'], archive=False))
    assert spectral._spec_stage_problems([bad]) == []


def test_the_command_line_no_archive_rescues_an_entry():
    # The preflight applies the overrides exactly as queue_pipeline does, so the
    # two cannot read one entry differently.
    bad = entry(stages=stages(spec_flags=['--no-publish']))
    assert spectral._spec_stage_problems([bad], archive=False) == []


def test_the_command_line_no_publish_condemns_an_otherwise_fine_entry():
    # An entry with no flags at all still publishes by default, so --no-publish
    # from the command line is what creates the contradiction.
    assert len(spectral._spec_stage_problems([entry()], publish=False)) == 1
    # ...and the implication main() applies clears it again.
    assert spectral._spec_stage_problems([entry()], publish=False,
                                         archive=False) == []


def test_an_entry_with_no_stages_block_is_read_as_publishing():
    assert spectral._spec_stage_problems([entry()]) == []


def test_no_publish_with_archive_is_an_argparse_error(monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['submit_spectral_pipeline.py',
                                      '--no-publish', '--archive'])
    with pytest.raises(SystemExit) as excinfo:
        spectral.main()
    assert excinfo.value.code == 2


def test_a_headless_no_publish_run_queues_no_archive_transfer(run_main):
    code = run_main('--no-publish', cfgs=[entry()])
    assert code == submit_uber_pipeline.EXIT_OK
    names = [a.rsplit('-', 1)[-1] for args in run_main.sbatch().calls
             for a in args if a.startswith('--job-name=')]
    assert names == ['stage', 'spec']
