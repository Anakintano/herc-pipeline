"""Tests for the recon-only submitter's job graph and headless contract.

`submit_recon_pipeline.queue_pipeline()` is pure logic that decides which SLURM
jobs a recon-only run consists of, what each is pointed at, and what it waits on
-- the same contract test_spectral_submitter.py pins for the spectral-only one,
and worth testing for the same reason: a wrong dependency or a mis-rooted
dataset path is invisible at submission time and only shows up as a job that ran
on nothing, or one that started before its input existed.

What is different here, and is most of what these tests are about, is that the
`pgs` stage is not one job but a chain of five plus a failure sentinel, whose
*shape* the operator's own flags decide. So this submitter has two failure modes
the spectral one cannot have: a stage job asking pgs-recon for a range that is
not part of the pipeline, and a shape flag that cannot be read until the batch
loop is already running. The chain itself belongs to
`submit_uber_pipeline.submit_recon_chain()` and is covered by
test_recon_planner.py; these tests cover this submitter's wiring into it.

The shared selection/naming/recording/headless machinery is uber's, and
test_spectral_submitter.py already pins it; what is re-tested here is only what
this submitter passes into it -- the key sets, the uber-config tell (`spec`
rather than `pgs`), and the recon-specific preflight.

Skipped when the pipeline extra isn't installed, since the modules under test
import educelab-hpc and friends.
"""
import argparse
import json
import sys
import uuid
from pathlib import Path

import pytest

pytestmark = pytest.mark.pipeline

from conftest import (FakeBackend, FakeGlobusConfig, FakeSbatch, make_layout,
                      requests_gpu)

try:
    import metadata as pipeline_meta
    import pipeline_recon
    import submit_recon_pipeline as recon
    import submit_uber_pipeline
except ImportError as e:  # pragma: no cover - depends on the installed extras
    pytest.skip(f'pipeline dependencies not installed: {e}',
                allow_module_level=True)

# The one raw dataset a recon pipeline consumes, as hercdb records it: a path
# relative to Dailies/ rather than to the data root (see
# submit_uber_pipeline.REL_RAW_DIR_PGS). Note the missing `Spectral/` level --
# the two raw types are recorded against different roots.
RAW_PATH = 'MVDaily_20221213/PHerc0037Cr02'

# Both containers the chain needs, distinguishable so a test can prove each job
# is handed the right one rather than whatever the stub returns.
FAKE_CONTAINERS = {
    'pgs-recon': Path('/containers/pgs-recon-9.9.9.sif'),
    'registration-toolkit': Path('/containers/registration-toolkit-9.9.9.sif'),
}

# Job-name suffixes a default-shaped run queues, in submission order.
RECON_JOBS = [f'recon-{s}' for s in pipeline_recon.RECON_STAGE_NAMES]
ALL_JOBS = ['stage', *RECON_JOBS, 'recon-failed', 'archive']


def stages(staging=True, pgs=True, archive=True, pgs_flags=()):
    return {'staging': {'enabled': staging, 'flags': []},
            'pgs': {'enabled': pgs, 'flags': list(pgs_flags)},
            'archive': {'enabled': archive, 'flags': []}}


@pytest.fixture
def queue(tmp_path, monkeypatch):
    """Queue a pipeline against a stubbed scheduler, container dir and hercdb.

    Yields a callable taking the same overrides `queue_pipeline` does and
    returning `(fake_sbatch, config, recorded_stages)`.
    """
    fake = FakeSbatch()
    layout = make_layout(tmp_path)
    # Every submitter queues through uber.StageQueue and uber's recon chain, so
    # sbatch and resolve_container are reached in the uber module's namespace,
    # not this one's. There is no containers dir under test.
    monkeypatch.setattr(submit_uber_pipeline, 'sbatch', fake)
    monkeypatch.setattr(submit_uber_pipeline, 'resolve_container',
                        lambda name, containers_dir: FAKE_CONTAINERS[name])
    recorded = []
    monkeypatch.setattr(submit_uber_pipeline, '_record_pipeline',
                        lambda *args: recorded.append(args))

    def run(**overrides):
        kwargs = dict(
            layout=layout,
            pipeline_name='PHerc0037Cr02',
            object_name='PHerc0037',
            pgs={'path': RAW_PATH, 'complete': 'True'},
            group_title='P.Herc. 37',
            item_title='Cr. 2',
            uber_job_id='uber-test',
            cpu_partition='cpu-part',
            gpu_partition='gpu-part',
            artifact_uuid='artifact-uuid',
            dry_run=False,
        )
        kwargs.update(overrides)
        _pid, config = recon.queue_pipeline(**kwargs)
        return fake, config, recorded

    run.layout = layout
    return run


def test_a_full_run_queues_staging_the_chain_and_the_archive(queue):
    fake, _config, _recorded = queue()
    assert fake.job_names() == ALL_JOBS


def test_the_chain_is_chained_behind_staging_and_the_archive_behind_it(queue):
    fake, _config, _recorded = queue()
    ids = {name: fake.by_job_name(name) for name in ALL_JOBS}
    previous = 'stage'
    for name in RECON_JOBS:
        # 1000 + submission index, in the order the fixture queued them.
        upstream = f'{1000 + ALL_JOBS.index(previous) + 1}'
        assert f'--dependency=afterok:{upstream}' in ids[name]
        previous = name
    # The archive waits on the last stage job -- the one that publishes -- and
    # not on the sentinel, which by then has deleted itself.
    final = f'{1000 + ALL_JOBS.index(RECON_JOBS[-1]) + 1}'
    assert f'--dependency=afterok:{final}' in ids['archive']


def test_the_first_recon_job_waits_on_nothing_when_staging_is_off(queue):
    fake, _config, _recorded = queue(stages=stages(staging=False))
    assert fake.job_names() == ALL_JOBS[1:]
    assert not [a for a in fake.by_job_name(RECON_JOBS[0])
                if a.startswith('--dependency')]


def test_no_archive_job_is_queued_when_archiving_is_off(queue):
    fake, _config, _recorded = queue(stages=stages(archive=False))
    assert fake.job_names() == ALL_JOBS[:-1]


def test_no_archive_queues_everything_but_the_archive(queue):
    # The debugging flag: reconstruct and publish to the cluster, upload nothing.
    fake, _config, _recorded = queue(archive=False)
    assert fake.job_names() == ALL_JOBS[:-1]


def test_the_archive_flag_turns_off_a_config_that_asked_for_archiving(queue):
    fake, config, _recorded = queue(archive=False, stages=stages(archive=True))
    assert fake.job_names() == ALL_JOBS[:-1]
    # The saved config records what ran, not what it was asked for.
    assert config['stages']['archive']['enabled'] is False


def test_the_archive_flag_turns_a_disabled_stage_back_on(queue):
    # The other direction matters as much: it is how a batch saved from a
    # --no-archive debugging run is resubmitted for real.
    fake, config, _recorded = queue(archive=True, stages=stages(archive=False))
    assert fake.job_names() == ALL_JOBS
    assert config['stages']['archive']['enabled'] is True


def test_an_unpassed_archive_flag_leaves_the_config_to_decide(queue):
    # None is "not passed", which is why the flag cannot be a default=True bool:
    # reloading a batch that had archiving off must not silently re-enable it.
    fake, _config, _recorded = queue(archive=None,
                                     stages=stages(archive=False))
    assert fake.job_names() == ALL_JOBS[:-1]


def test_no_publish_reaches_every_recon_job_as_a_flag(queue):
    # It is a pipeline_recon.py flag, not a stage, so it travels in the pgs
    # stage's flags -- which is also what gets it into the saved config.
    fake, config, _recorded = queue(publish=False, archive=False)
    for name in RECON_JOBS:
        assert '--no-publish' in fake.by_job_name(name)
    assert config['stages']['pgs']['flags'] == ['--no-publish']


def test_the_publish_flag_goes_before_the_pgs_recon_passthrough(queue):
    # Everything after `--` is pgs-recon's, and it does not know this flag: a
    # token appended to the end of the list would be handed to pgs-recon, which
    # would exit on it in the first stage job.
    fake, config, _recorded = queue(
        publish=False, archive=False,
        stages=stages(pgs_flags=['--', '-some-pgs-recon-arg']))
    assert config['stages']['pgs']['flags'] == \
        ['--no-publish', '--', '-some-pgs-recon-arg']
    args = fake.by_job_name(RECON_JOBS[0])
    assert args.index('--no-publish') < args.index('--')


def test_the_publish_flag_beats_a_token_the_config_already_carried(queue):
    # argparse takes the last of a repeated option, so "last in our half of the
    # list" is what makes the command line win.
    fake, config, _recorded = queue(publish=True,
                                    stages=stages(pgs_flags=['--no-publish']))
    assert config['stages']['pgs']['flags'] == ['--no-publish', '--publish']
    assert pipeline_recon.publishes(config['stages']['pgs']['flags']) is True
    assert fake.job_names() == ALL_JOBS


def test_an_unpassed_publish_flag_leaves_the_config_s_flags_alone(queue):
    fake, config, _recorded = queue(publish=None, archive=False,
                                    stages=stages(pgs_flags=['--no-publish']))
    assert config['stages']['pgs']['flags'] == ['--no-publish']


def test_the_smooth_flag_reaches_every_stage_job(queue):
    # It is pgs-recon's flag, so it travels in the pgs stage's flags after the
    # `--`. Every stage job gets the same command line, since pgs-recon re-runs a
    # stage whose own arguments changed.
    fake, config, _recorded = queue(smooth=0)
    for name in RECON_JOBS:
        args = fake.by_job_name(name)
        assert args[args.index('--mvs-smooth') + 1] == '0'
    assert config['stages']['pgs']['flags'] == ['--', '--mvs-smooth', '0']


def test_the_smooth_flag_goes_after_the_pgs_recon_passthrough_marker(queue):
    # The mirror of the --publish case: pipeline_recon.py does not know this flag
    # and would exit on it, so it has to land on pgs-recon's side of the `--`.
    fake, config, _recorded = queue(
        smooth=0, archive=False, stages=stages(pgs_flags=['--no-publish']))
    assert config['stages']['pgs']['flags'] == \
        ['--no-publish', '--', '--mvs-smooth', '0']
    args = fake.by_job_name(RECON_JOBS[0])
    assert args.index('--') < args.index('--mvs-smooth')


def test_the_smooth_flag_joins_an_existing_passthrough(queue):
    # Exactly one `--`, whether or not the config's flags already had one --
    # a second would be handed to pgs-recon as a positional.
    _fake, config, _recorded = queue(
        smooth=0, stages=stages(pgs_flags=['--', '-some-pgs-recon-arg']))
    assert config['stages']['pgs']['flags'] == \
        ['--', '-some-pgs-recon-arg', '--mvs-smooth', '0']


def test_the_smooth_flag_beats_a_value_the_config_already_carried(queue):
    # Same precedence as --publish, one level down: pgs-recon takes the last of
    # a repeated option.
    _fake, config, _recorded = queue(
        smooth=0, stages=stages(pgs_flags=['--', '--mvs-smooth', '2']))
    assert config['stages']['pgs']['flags'] == \
        ['--', '--mvs-smooth', '2', '--mvs-smooth', '0']


def test_an_unpassed_smooth_flag_leaves_the_config_s_flags_alone(queue):
    _fake, config, _recorded = queue(
        smooth=None, stages=stages(pgs_flags=['--', '--mvs-smooth', '2']))
    assert config['stages']['pgs']['flags'] == ['--', '--mvs-smooth', '2']


def test_the_smooth_flag_does_not_change_the_chain(queue):
    # Unlike --mvs-densify/--mvs-refine it removes no stage, so the job list is
    # untouched -- which is why it stays out of the shape machinery.
    fake, _config, _recorded = queue(smooth=0)
    assert fake.job_names() == ALL_JOBS


def test_pipeline_recon_takes_the_smooth_flag_as_passthrough(queue):
    # The contract between the two scripts, and the reason no change was needed
    # in pipeline_recon.py: whatever this submitter puts in the pgs flags has to
    # parse there, and land in the list forwarded to pgs-recon rather than being
    # rejected as an unrecognized option.
    _fake, config, _recorded = queue(
        smooth=0, archive=False, stages=stages(pgs_flags=['--no-publish']))
    parsed = pipeline_recon.build_parser().parse_args(
        ['-i', '/data/raw', '-n', 'out_name',
         *config['stages']['pgs']['flags']])
    assert parsed.args == ['--mvs-smooth', '0']
    assert parsed.publish is False


def test_a_negative_smooth_count_is_refused_on_the_login_node():
    # pgs-recon would take it as far as the reconstruct job before objecting.
    assert recon._non_negative_int('0') == 0
    assert recon._non_negative_int('3') == 3
    for bad in ('-1', 'two', ''):
        with pytest.raises(argparse.ArgumentTypeError):
            recon._non_negative_int(bad)

def test_archiving_a_dataset_nobody_publishes_is_refused(queue, capsys):
    # The transfer would ask Globus for a path that does not exist. main()
    # prevents this pairing from the command line, so reaching it means a batch
    # file asked for both -- which is named rather than silently reconciled.
    with pytest.raises(SystemExit):
        queue(stages=stages(archive=True, pgs_flags=['--no-publish']))
    out = capsys.readouterr().out
    assert '--no-publish' in out and 'archive stage is enabled' in out


def test_a_no_publish_run_that_does_not_archive_is_fine(queue):
    fake, _config, _recorded = queue(
        stages=stages(archive=False, pgs_flags=['--no-publish']))
    assert fake.job_names() == ALL_JOBS[:-1]


def test_a_disabled_pgs_stage_is_refused(queue, capsys):
    # The only stage that produces a dataset, so disabling it leaves staging
    # copying a scan nothing reads and the archive with nothing to send. Only a
    # hand-edited batch file can ask for it.
    with pytest.raises(SystemExit):
        queue(stages=stages(pgs=False))
    assert 'only stage of this pipeline that produces a dataset' in \
        capsys.readouterr().out


# --------------------------------------------------------------------------
# allocations
# --------------------------------------------------------------------------

def test_only_densify_and_refine_get_the_gpu_allocation(queue):
    fake, _config, _recorded = queue()
    profile = queue.layout.profile
    for name in ALL_JOBS:
        args = fake.by_job_name(name)
        gpu = name in ('recon-densify', 'recon-refine')
        assert args[args.index('-A') + 1] == (profile.gpu_account if gpu
                                              else profile.cpu_account)
        assert args[args.index('-p') + 1] == ('gpu-part' if gpu
                                              else 'cpu-part')
        assert (f'--gres={profile.gpu_gres}' in args) is gpu


def test_no_gpu_moves_only_those_two_onto_the_cpu_allocation(queue):
    # --no-gpu is for a cluster whose GPU partition is full or broken, not a
    # different pipeline: the same five jobs run, on the CPU account.
    fake, _config, _recorded = queue(use_gpu=False)
    assert fake.job_names() == ALL_JOBS
    profile = queue.layout.profile
    for name in ALL_JOBS:
        args = fake.by_job_name(name)
        assert args[args.index('-A') + 1] == profile.cpu_account
        assert args[args.index('-p') + 1] == 'cpu-part'
        assert not requests_gpu(args)


def test_each_recon_job_asks_for_its_own_resources(queue):
    fake, _config, _recorded = queue()
    for stage in pipeline_recon.RECON_STAGES:
        args = fake.by_job_name(f'recon-{stage.name}')
        assert f'--cpus-per-task={stage.cpus}' in args
        assert f'--mem={stage.mem}' in args
        assert f'--time={stage.time}' in args


def test_the_stage_jobs_send_no_mail_and_the_sentinel_sends_one(queue):
    # An OOM-killed stage job never runs Python again, so the sentinel is the
    # one failure mail a broken reconstruction sends. See submit_recon_chain().
    fake, _config, _recorded = queue()
    for name in RECON_JOBS:
        assert not [a for a in fake.by_job_name(name)
                    if a.startswith('--mail-type')]
    assert '--mail-type=FAIL,REQUEUE' in fake.by_job_name('recon-failed')
    assert '--mail-type=FAIL,REQUEUE' in fake.by_job_name('stage')


# --------------------------------------------------------------------------
# what the jobs are pointed at
# --------------------------------------------------------------------------

def test_the_raw_scan_is_staged_and_read_from_under_dailies(queue):
    fake, _config, _recorded = queue()
    # The transfer item is data-root-relative; the stage job gets the absolute
    # path under this cluster's data dir. Both carry the Dailies/ root hercdb
    # leaves off (see common.raw_dataset_path).
    assert f'Dailies/{RAW_PATH}' in fake.by_job_name('stage')
    args = fake.by_job_name(RECON_JOBS[0])
    assert args[args.index('-i') + 1] == \
        str(queue.layout.data_dir / 'Dailies' / RAW_PATH)


def test_every_recon_job_gets_both_containers_and_the_same_command_line(queue):
    fake, config, _recorded = queue()
    out_path = Path(config['pgs_out_path'])
    for name in RECON_JOBS:
        args = fake.by_job_name(name)
        assert args[args.index('--pgs-container') + 1] == \
            str(FAKE_CONTAINERS['pgs-recon'])
        assert args[args.index('--rt-container') + 1] == \
            str(FAKE_CONTAINERS['registration-toolkit'])
        # --processed-root and -n rather than one path: the name is also the
        # working directory's and the stem of every file in the dataset.
        assert args[args.index('--processed-root') + 1] == \
            str(queue.layout.data_dir / out_path.parent)
        assert args[args.index('-n') + 1] == out_path.name


def test_every_recon_job_shares_one_command_line_apart_from_the_stage(queue):
    # A stage job that resolved a different working directory would start the
    # reconstruction over instead of resuming it, and pgs-recon treats a stage's
    # own arguments changing as a reason to re-run that stage.
    fake, _config, _recorded = queue()

    def tail(name):
        args = fake.by_job_name(name)
        script = args.index('pipeline_recon.py')
        # Everything after the script and its --stage pair.
        return args[script + 3:]

    assert {name: tail(name) for name in RECON_JOBS} == \
        {name: tail(RECON_JOBS[0]) for name in RECON_JOBS}


def test_each_recon_job_runs_its_own_stage(queue):
    fake, _config, _recorded = queue()
    for stage in pipeline_recon.RECON_STAGES:
        args = fake.by_job_name(f'recon-{stage.name}')
        assert args[args.index('--stage') + 1] == stage.name


def test_the_dataset_is_published_under_its_object_directory(queue):
    fake, config, _recorded = queue()
    out_path = Path(config['pgs_out_path'])
    assert out_path.parent == Path('Processed/PHerc0037/PGS')
    assert out_path.name.startswith('PHerc0037Cr02_recon_')
    assert str(out_path) in fake.by_job_name('archive')


def test_the_archive_transfer_sends_the_processed_dataset_back(queue):
    fake, config, _recorded = queue()
    args = fake.by_job_name('archive')
    profile = queue.layout.profile
    assert args[args.index('-s') + 1] == profile.cluster_endpoint
    assert args[args.index('-d') + 1] == profile.archive_endpoint
    assert args[-1] == config['pgs_out_path']


def test_a_missing_object_name_is_derived_from_the_group_title(queue, capsys):
    fake, config, _recorded = queue(object_name=None)
    assert config['object_name'] == 'PHerc0037'
    assert 'deriving PHerc0037' in capsys.readouterr().out
    assert Path(config['pgs_out_path']).parent == Path('Processed/PHerc0037/PGS')


def test_a_blank_object_name_is_refused_before_anything_is_queued(queue):
    # Absent means "derive it"; blank means someone edited it and meant
    # something, and guessing where to publish is worse than stopping.
    with pytest.raises(ValueError, match='blank object_name'):
        queue(object_name='  ')


# --------------------------------------------------------------------------
# pipeline shape
# --------------------------------------------------------------------------

def test_stage_flags_reach_every_recon_job(queue):
    fake, _config, _recorded = queue(
        stages=stages(pgs_flags=['--no-ground-plane-removal']))
    for name in RECON_JOBS:
        assert '--no-ground-plane-removal' in fake.by_job_name(name)


@pytest.mark.parametrize('flag, dropped', [
    ('--no-mvs-densify', {'recon-densify'}),
    # `coarsen` shares refine's job, so switching it off takes a stage off the
    # front of that job's range and removes nothing from the chain.
    ('--no-mvs-coarsen', set()),
    # Switching refine off empties that range instead, both stages of it, so
    # the job goes: pgs-recon leaves `coarsen` out of the pipeline whenever
    # refine is out of it too.
    ('--no-mvs-refine', {'recon-refine'}),
])
def test_a_shape_flag_removes_the_job_it_switches_off(queue, flag, dropped):
    # pgs-recon hard-errors on a --from/--to naming a stage that is not part of
    # the pipeline, so a queued job for a switched-off stage would die on
    # startup -- with the hours of chain behind it already paid for.
    fake, _config, _recorded = queue(stages=stages(pgs_flags=[flag]))
    assert not dropped & set(fake.job_names())
    assert fake.job_names() == [j for j in ALL_JOBS if j not in dropped]


def test_a_shape_flag_in_the_pgs_recon_passthrough_queues_nothing(queue,
                                                                  capsys):
    # After `--` it would change the shape without this submitter seeing it, so
    # the chain would be queued for stages pgs-recon is not running.
    with pytest.raises(SystemExit):
        queue(stages=stages(pgs_flags=['--', '--no-mvs-refine']))
    out = capsys.readouterr().out
    assert 'PGS stage flags' in out
    assert 'must be passed to pipeline_recon.py directly' in out


def test_a_dry_run_reports_a_bad_shape_flag_without_exiting(queue, capsys):
    # A dry run queues nothing, so it reports the miss and shows the default
    # shape rather than stopping -- seeing the whole plan is the point.
    fake, _config, _recorded = queue(
        dry_run=True, record=False,
        stages=stages(pgs_flags=['--', '--no-mvs-refine']))
    assert 'PGS stage flags' in capsys.readouterr().out
    assert fake.calls == []


# --------------------------------------------------------------------------
# the record of a run
# --------------------------------------------------------------------------

def test_every_queued_job_lands_in_the_id_log(queue):
    fake, _config, _recorded = queue()
    log = (queue.layout.shared_dir / 'uber-test.id').read_text().split()
    assert log == [f'{1000 + i + 1}' for i in range(len(fake.calls))]


def test_a_dry_run_queues_nothing_and_writes_no_id_log(queue):
    fake, _config, _recorded = queue(dry_run=True, record=False)
    assert fake.calls == []
    assert not (queue.layout.shared_dir / 'uber-test.id').exists()


def test_one_pgs_process_is_recorded_against_the_publishing_job(queue):
    fake, config, recorded = queue()
    (uber_job_id, artifact_uuid, _start, stages_recorded), = recorded
    assert uber_job_id == 'uber-test'
    assert artifact_uuid == 'artifact-uuid'
    proc_type, inputs, output, slurm_id, dataset_uuid = stages_recorded[0]
    assert len(stages_recorded) == 1
    assert proc_type == 'PGS'
    # The input path stays exactly as hercdb recorded it (no Dailies/ root) or
    # the lookup misses; the output is data-root-relative, like the config.
    assert inputs == [RAW_PATH]
    assert output == config['pgs_out_path']
    # The last stage job -- the one that publishes -- not the sentinel, and not
    # the first link of the chain.
    assert slurm_id == f'{1000 + ALL_JOBS.index(RECON_JOBS[-1]) + 1}'


def test_every_recon_job_carries_the_dataset_uuid_hercdb_was_given(queue):
    # Whichever stage job finds no record builds it, so each needs the UUID.
    fake, _config, recorded = queue()
    (_id, _artifact, _start, ((*_, dataset_uuid),)), = recorded
    for job in RECON_JOBS:
        args = fake.by_job_name(job)
        assert args[args.index('--dataset-uuid') + 1] == dataset_uuid


def test_nothing_is_recorded_when_recording_is_off(queue):
    _fake, _config, recorded = queue(record=False)
    assert recorded == []


def test_a_reloaded_no_publish_config_is_not_recorded(queue):
    # --no-publish lives on in the saved config's stage flags, where
    # args.publish no longer sees it. Recording the run would name an
    # output_path the job never writes, which hercdb reports as complete.
    _fake, _config, recorded = queue(
        stages={'pgs': {'enabled': True, 'flags': ['--no-publish']},
                'archive': {'enabled': False, 'flags': []}})
    assert recorded == []


def test_record_pipeline_still_forces_a_no_publish_run(queue):
    _fake, _config, recorded = queue(
        record=True,
        stages={'pgs': {'enabled': True, 'flags': ['--no-publish']},
                'archive': {'enabled': False, 'flags': []}})
    assert len(recorded) == 1


def test_a_config_round_trip_keeps_the_stages_it_was_run_with(queue):
    _fake, config, _recorded = queue(
        stages=stages(archive=False, pgs_flags=['--no-mvs-refine']))
    reloaded = recon.pipeline_from_config(config)
    assert reloaded['stages'] == config['stages']
    assert reloaded['pgs'] == config['pgs']
    # The output path a run published to is recorded but is not an input: the
    # pgs stage can never be disabled here, so a resubmission always produces a
    # fresh timestamped dataset.
    assert 'pgs_out_path' in config
    assert 'pgs_out_path' not in reloaded


def test_a_config_missing_a_required_key_says_which(queue):
    _fake, config, _recorded = queue()
    del config['pgs']
    with pytest.raises(ValueError, match='missing required key'):
        recon.pipeline_from_config(config)


def test_the_uber_submitter_refuses_a_recon_config(queue):
    # One direction only: a recon config has no `spec`, so it cannot be
    # submitted as an uber pipeline that would have nothing to enhance.
    _fake, config, _recorded = queue()
    with pytest.raises(ValueError, match='spec'):
        submit_uber_pipeline.pipeline_from_config(config)


UBER_CONFIG = {
    'pipeline_name': 'PHerc0037Cr02',
    'object_name': 'PHerc0037',
    'pgs': {'path': RAW_PATH, 'complete': 'True'},
    'spec': {'path': f'Spectral/{RAW_PATH}', 'complete': 'True'},
    'group_title': 'P.Herc. 37',
    'item_title': 'Cr. 2',
    'artifact_uuid': 'artifact-uuid',
    'stages': {k: {'enabled': True, 'flags': []}
               for k in ('staging', 'pgs', 'spec', 'reg', 'prep', 'archive')},
}


def test_an_uber_config_runs_its_recon_third(queue):
    fake, _config, _recorded = queue(**recon.pipeline_from_config(UBER_CONFIG))
    assert fake.job_names() == ALL_JOBS


def test_stages_an_uber_config_carries_that_we_cannot_run_are_dropped(queue):
    # Keeping them would write stages that never ran into the config we save.
    _fake, config, _recorded = queue(**recon.pipeline_from_config(UBER_CONFIG))
    assert list(config['stages']) == list(recon.STAGE_KEYS)


def test_a_partial_stages_dict_defaults_the_rest_to_enabled(queue):
    # A config naming only the stage it wants to change must not KeyError on the
    # ones it left out.
    fake, config, _recorded = queue(stages={'archive': {'enabled': False,
                                                        'flags': []}})
    assert fake.job_names() == ALL_JOBS[:-1]
    assert config['stages']['pgs'] == {'enabled': True, 'flags': []}


# --------------------------------------------------------------------------
# Headless operation (--non-interactive)
# --------------------------------------------------------------------------

def entry(**overrides):
    """One batch entry as the generator is expected to write it.

    The same shape a run of this submitter saves: a batch file is a config file.
    """
    cfg = {
        'pipeline_name': 'PHerc0037Cr02',
        'object_name': 'PHerc0037',
        'pgs': {'path': RAW_PATH, 'complete': 'True'},
        'group_title': 'P.Herc. 37',
        'item_title': 'Cr. 2',
        'artifact_uuid': 'artifact-uuid',
    }
    cfg.update(overrides)
    return cfg


@pytest.fixture
def preflight(tmp_path, monkeypatch):
    """Call the headless preflight the way this submitter's main() does.

    Both halves of it: uber's shared whole-file check and the recon-specific
    shape check, in that order, since a caller that ran only one of them would
    pass tests the submitter would fail on.
    """
    layout = make_layout(tmp_path)
    monkeypatch.setattr(submit_uber_pipeline, 'resolve_container',
                        lambda name, containers_dir: FAKE_CONTAINERS[name])

    def run(cfgs, **overrides):
        # `archive`/`publish` are this submitter's command-line overrides, which
        # only the recon-specific half reads; the rest go to uber's.
        recon_overrides = {k: overrides.pop(k) for k in ('archive', 'publish')
                           if k in overrides}
        problems = submit_uber_pipeline.preflight_batch(
            cfgs, layout=layout,
            required_keys=recon._HEADLESS_REQUIRED_KEYS,
            dataset_keys=recon._HEADLESS_DATASET_KEYS,
            stage_keys=recon.STAGE_KEYS,
            foreign_dataset_keys=recon._HEADLESS_FOREIGN_KEYS,
            containers=recon._CONTAINERS,
            **overrides)
        problems.extend(recon._pgs_stage_problems(cfgs, **recon_overrides))
        return problems

    run.layout = layout
    return run


def test_a_generated_batch_passes_the_preflight(preflight):
    assert preflight([entry(), entry(pipeline_name='PHerc0118')]) == []


def test_a_pgs_given_as_a_bare_path_string_is_rejected(preflight):
    # queue_pipeline() reads pgs['path']; a bare string would TypeError halfway
    # through the batch. A second accepted spelling would make a generator bug
    # look like a working run, so it is refused rather than normalised.
    problems = preflight([entry(pgs=RAW_PATH)])
    assert len(problems) == 1
    assert "'pgs' must be an object with a path" in problems[0]


@pytest.mark.parametrize('key', ['pipeline_name', 'group_title', 'item_title',
                                 'artifact_uuid', 'pgs'])
def test_a_missing_required_key_is_rejected_by_name(preflight, key):
    cfg = entry()
    del cfg[key]
    problems = preflight([cfg])
    assert len(problems) == 1
    assert f'missing required key {key!r}' in problems[0]


def test_a_spectral_dataset_makes_an_entry_somebody_else_s_config(preflight):
    # The uber-config tell is inverted here: `pgs` is this submitter's own
    # input, so the key that cannot belong to a recon config is `spec`.
    problems = preflight([entry(spec={'path': RAW_PATH})])
    assert len(problems) == 1
    assert 'this is an uber config' in problems[0]
    assert 'it names a spec dataset' in problems[0]


def test_an_uber_config_is_rejected_and_names_the_stages_it_would_drop(
        preflight):
    problems = preflight([UBER_CONFIG])
    assert len(problems) == 1
    assert 'spec, reg, prep stage(s) cannot run here' in problems[0]


def test_an_uber_config_still_loads_when_uber_configs_are_allowed(preflight):
    # Interactively that is the supported reading of "redo this batch's
    # reconstructions"; the rejection lives in the loader, not in the queueing.
    assert preflight([UBER_CONFIG], allow_uber=True) == []


def test_a_shape_flag_in_the_passthrough_is_rejected_before_anything_queues(
        preflight):
    # The recon-specific half. Left to queue_pipeline() this is a mid-batch
    # sys.exit(1), with the entries before it already in the scheduler.
    problems = preflight([entry(stages=stages(pgs_flags=['--',
                                                         '--no-mvs-refine']))])
    assert len(problems) == 1
    assert 'entry 1 (P.Herc. 37, Cr. 2): pgs stage flags' in problems[0]
    assert '--no-mvs-refine must be passed to pipeline_recon.py' in problems[0]


def test_an_entry_that_archives_what_it_will_not_publish_is_rejected(preflight):
    problems = preflight([entry(stages=stages(pgs_flags=['--no-publish']))])
    assert len(problems) == 1
    assert 'nothing will reach the processed tree' in problems[0]


def test_no_publish_is_fine_once_the_entry_stops_archiving(preflight):
    assert preflight([entry(stages=stages(archive=False,
                                          pgs_flags=['--no-publish']))]) == []


def test_the_command_line_settles_the_publish_archive_pairing(preflight):
    # Both overrides are applied here exactly as queue_pipeline() applies them,
    # or the preflight would pass a batch the submission then refuses (or the
    # reverse, which is worse: a rejection nothing can act on).
    cfgs = [entry(stages=stages(pgs_flags=['--no-publish']))]
    assert preflight(cfgs, archive=False) == []
    assert len(preflight(cfgs, archive=True)) == 1
    # --publish overrides the entry's own flag, so archiving is fine again.
    assert preflight(cfgs, publish=True) == []
    # ...and --no-publish makes an otherwise-fine entry contradict its archive.
    assert len(preflight([entry()], publish=False)) == 1
    assert preflight([entry()], publish=False, archive=False) == []


def test_a_shape_flag_passed_properly_is_not_a_problem(preflight):
    assert preflight([entry(stages=stages(pgs_flags=['--no-mvs-refine']))]) == []


def test_a_malformed_stage_is_reported_once_rather_than_twice(preflight):
    # _pgs_stage_problems() skips flags that aren't a list of strings: they are
    # already a rejection, and naming the entry twice for one mistake reads as
    # two mistakes.
    problems = preflight([entry(stages={'pgs': {'enabled': True,
                                                'flags': 'no-mvs-refine'}})])
    assert len(problems) == 1
    assert "needs a 'flags' list of strings" in problems[0]


def test_a_missing_container_is_reported_rather_than_exited_on(preflight,
                                                              monkeypatch):
    # Both of them, in one pass: one missing .sif must not hide the rest of the
    # file, which is the whole point of a preflight.
    def missing(name, containers_dir):
        raise SystemExit(f'ERROR: no {name} container in {containers_dir}')

    monkeypatch.setattr(submit_uber_pipeline, 'resolve_container', missing)
    problems = preflight([entry()])
    assert problems == [f'no {name} container in '
                        f'{preflight.layout.profile.containers_dir}'
                        for name in recon._CONTAINERS]


# --------------------------------------------------------------------------
# Headless main()
# --------------------------------------------------------------------------

@pytest.fixture
def run_main(tmp_path, monkeypatch):
    """Run `submit_recon_pipeline.main()` headlessly and return its exit code.

    Proves the wiring the preflight fixture above has to assume: that main()
    hands uber's preflight *this* submitter's key sets and foreign key, and runs
    the shape check too. Everything stubbed is a boundary the submitter owns no
    logic behind -- the scheduler, the container dir, the cluster profile
    (pointed at tmp_path), the hercdb backend and the Globus login. `prompt` is a
    landmine, so a test that gets through here has proved the run reached no
    prompt at all.
    """
    layout = make_layout(tmp_path)
    backend = FakeBackend()
    fake = FakeSbatch()

    monkeypatch.setattr(submit_uber_pipeline, 'sbatch', fake)
    # Restored by monkeypatch, so a headless run can't leave the flag (or the
    # recording tally) set for whatever test comes next.
    monkeypatch.setattr(submit_uber_pipeline, '_headless', False)
    monkeypatch.setattr(submit_uber_pipeline, '_n_recorded', 0)
    # The inter-submission pause is wall time these tests don't need.
    monkeypatch.setattr(submit_uber_pipeline, 'sleep', lambda s: None)
    monkeypatch.setenv('EL_CLUSTER', layout.profile.name)
    monkeypatch.setattr(submit_uber_pipeline, 'resolve_container',
                        lambda name, containers_dir: FAKE_CONTAINERS[name])
    monkeypatch.setattr(submit_uber_pipeline, 'prompt',
                        lambda *a, **k: pytest.fail(
                            'a headless run reached a prompt'))
    monkeypatch.setattr(submit_uber_pipeline, 'globus_config',
                        FakeGlobusConfig())
    monkeypatch.setattr(submit_uber_pipeline, 'globus_login', lambda uuids: None)
    monkeypatch.setattr(recon, 'globus_login', lambda uuids: None)
    monkeypatch.setattr(recon.cluster, 'load_profile',
                        lambda *a, **k: layout.profile)
    monkeypatch.setattr(recon, 'check_hercdb_version', lambda: '0.0.0-test')
    monkeypatch.setattr(recon, 'make_backend', lambda args: backend)

    def run(*argv, cfgs=None, batch_file='batch.json'):
        path = tmp_path / batch_file
        if cfgs is not None:
            path.write_text(json.dumps(cfgs))
        # --backend direct so export_client_env() has nothing to mirror; the
        # backend itself is stubbed either way.
        monkeypatch.setattr(sys, 'argv', [
            'submit_recon_pipeline.py', '--non-interactive',
            '--backend', 'direct', '--load-config', str(path), *argv])
        with pytest.raises(SystemExit) as excinfo:
            recon.main()
        return excinfo.value.code

    run.tmp_path = tmp_path
    run.layout = layout
    run.backend = backend
    run.sbatch = fake
    return run


def test_a_headless_run_queues_the_batch_and_exits_zero(run_main):
    code = run_main(cfgs=[entry(), entry(pipeline_name='PHerc0118')])
    assert code == submit_uber_pipeline.EXIT_OK
    # Two full pipelines. Not FakeSbatch.job_names(), which knows only the
    # fixture's fixed uber job id: main() mints a fresh one per pipeline.
    names = [a.split('=', 1)[1].split('-', 2)[2]
             for args in run_main.sbatch.calls for a in args
             if a.startswith('--job-name=')]
    assert names == ALL_JOBS * 2
    assert len(run_main.backend.pipelines) == 2
    assert [p[1] for p in run_main.backend.processes] == ['PGS', 'PGS']


def test_a_recorded_pipeline_carries_the_shared_pipeline_version(run_main):
    # hercdb>=0.3.8 stores this on the Pipeline node, which is the only record a
    # submission that never finished a stage leaves behind. It has to be the same
    # semver the stages write into the datasets, not a second answer.
    code = run_main(cfgs=[entry()])
    assert code == submit_uber_pipeline.EXIT_OK
    assert run_main.backend.pipeline_versions == [pipeline_meta.PIPELINE_VERSION]


def test_each_recorded_process_carries_its_output_dataset_uuid(run_main):
    # hercdb>=0.3.9 stores it on the output dataset node, which is how the
    # portal addresses a dataset before (or without) its job ever reporting.
    code = run_main(cfgs=[entry(), entry()])
    assert code == submit_uber_pipeline.EXIT_OK
    uuids = run_main.backend.process_uuids
    assert len(uuids) == 2 and len(set(uuids)) == 2
    assert all(uuid.UUID(u) for u in uuids)


def test_a_headless_run_reaches_no_prompt_at_all(run_main, monkeypatch):
    # Belt and braces over the fixture's `prompt` landmine. These are the two
    # calls --non-interactive has to skip, and they are looked up in this
    # submitter's namespace rather than uber's, so they are their own seam.
    monkeypatch.setattr(recon, 'prompt_add_item',
                        lambda: pytest.fail('prompt_add_item was called'))
    monkeypatch.setattr(recon, 'prompt_save_configs',
                        lambda: pytest.fail('prompt_save_configs was called'))
    assert run_main(cfgs=[entry()]) == submit_uber_pipeline.EXIT_OK


def test_an_uber_config_is_refused_headlessly(run_main):
    # Interactively it runs the recon third and says nothing about the stages it
    # drops; unwatched, that silence is not acceptable.
    code = run_main(cfgs=[UBER_CONFIG])
    assert code == submit_uber_pipeline.EXIT_REJECTED
    assert run_main.sbatch.calls == []


def test_a_smuggled_shape_flag_is_refused_headlessly(run_main):
    code = run_main(cfgs=[entry(stages=stages(pgs_flags=['--',
                                                         '--no-mvs-densify']))])
    assert code == submit_uber_pipeline.EXIT_REJECTED
    assert run_main.sbatch.calls == []


def test_a_missing_batch_file_is_rejected_rather_than_ignored(run_main):
    # Interactively this warns and falls through to the prompt loop; unattended
    # it must not look like a batch that had nothing in it.
    assert run_main(batch_file='nope.json') == \
        submit_uber_pipeline.EXIT_REJECTED


def test_save_configs_writes_a_file_that_loads_back_in_as_a_valid_batch(
        run_main):
    out = run_main.tmp_path / 'submitted.json'
    code = run_main('--save-configs', str(out), cfgs=[entry()])
    assert code == submit_uber_pipeline.EXIT_OK
    saved = json.loads(out.read_text())
    assert recon._pgs_stage_problems(saved) == []
    reloaded = recon.pipeline_from_config(saved[0])
    assert reloaded['pgs'] == entry()['pgs']
    # The record the exit code is about: which dataset each job id published.
    assert Path(saved[0]['pgs_out_path']).parent == \
        Path('Processed/PHerc0037/PGS')


def test_no_archive_on_the_command_line_reaches_the_batch(run_main):
    code = run_main('--no-archive', cfgs=[entry()])
    assert code == submit_uber_pipeline.EXIT_OK
    names = [a.split('=', 1)[1].split('-', 2)[2]
             for args in run_main.sbatch.calls for a in args
             if a.startswith('--job-name=')]
    assert names == ALL_JOBS[:-1]


def test_a_no_archive_run_saves_a_config_that_says_so(run_main):
    # The record has to match the run: this config reloads as a batch that
    # still doesn't archive, which is the point -- a debug batch stays a debug
    # batch until someone says otherwise.
    out = run_main.tmp_path / 'submitted.json'
    run_main('--no-archive', '--save-configs', str(out), cfgs=[entry()])
    saved = json.loads(out.read_text())
    assert saved[0]['stages']['archive']['enabled'] is False
    assert recon.pipeline_from_config(saved[0])['stages'] == \
        saved[0]['stages']


def test_no_publish_on_the_command_line_turns_the_archive_off_with_it(run_main,
                                                                     capsys):
    # One flag, not two: --no-publish leaves nothing at the published path, so
    # requiring --no-archive alongside it would only be a way to get it wrong.
    code = run_main('--no-publish', cfgs=[entry()])
    assert code == submit_uber_pipeline.EXIT_OK
    names = [a.split('=', 1)[1].split('-', 2)[2]
             for args in run_main.sbatch.calls for a in args
             if a.startswith('--job-name=')]
    assert names == ALL_JOBS[:-1]
    # ...and it says so, since a run that uploads nothing is worth being sure of.
    assert 'the archive transfer is off too' in capsys.readouterr().out
    for args in run_main.sbatch.calls:
        if 'pipeline_recon.py' in args:
            assert '--no-publish' in args


def test_publish_and_archive_together_are_an_argparse_error(monkeypatch,
                                                            tmp_path):
    # Not a reconcilable preference: the transfer would have nothing to send.
    monkeypatch.setattr(sys, 'argv', [
        'submit_recon_pipeline.py', '--no-publish', '--archive',
        '--load-config', str(tmp_path / 'batch.json')])
    with pytest.raises(SystemExit) as excinfo:
        recon.main()
    assert excinfo.value.code == 2


def test_a_headless_dry_run_validates_without_queueing_or_recording(run_main):
    code = run_main('--dry-run', cfgs=[entry()])
    assert code == submit_uber_pipeline.EXIT_OK
    assert run_main.sbatch.calls == []
    assert run_main.backend.pipelines == []


# --------------------------------------------------------------------------
# the archive gate
# --------------------------------------------------------------------------
#
# PGS reads `completed` only once its archive copy is verified: the last recon
# job reports `archiving`, and the archive job reports `completed` after it has
# deleted the scratch copies, so nothing can stage into a path being deleted.

def queued_success_statuses(queue, monkeypatch, **overrides):
    """{job-name suffix: $HERCDB_SUCCESS_STATUS when it was queued}."""
    import os
    from hercdb_status import SUCCESS_STATUS_ENV
    seen = []
    inner = submit_uber_pipeline.sbatch

    def spy(args):
        seen.append(os.environ.get(SUCCESS_STATUS_ENV))
        return inner(args)

    monkeypatch.setattr(submit_uber_pipeline, 'sbatch', spy)
    fake, config, _recorded = queue(**overrides)
    assert SUCCESS_STATUS_ENV not in os.environ
    return dict(zip(fake.job_names(), seen)), fake, config


def test_the_recon_jobs_report_archiving_when_an_archive_follows(queue,
                                                                 monkeypatch):
    statuses, _fake, _config = queued_success_statuses(queue, monkeypatch)
    assert {statuses[name] for name in RECON_JOBS} == {'archiving'}
    assert statuses['stage'] is None
    assert statuses['archive'] is None


def test_without_an_archive_the_recon_jobs_report_completed(queue, monkeypatch):
    statuses, _fake, _config = queued_success_statuses(
        queue, monkeypatch, archive=False)
    assert set(statuses.values()) == {None}


def test_the_archive_job_is_the_gate_and_deletes_both_scratch_copies(queue):
    fake, config, _recorded = queue()
    args = fake.by_job_name('archive')
    assert args[args.index('--report-proc-type') + 1] == 'PGS'
    assert '--report-archived' in args
    deleted = [args[i + 1] for i, a in enumerate(args) if a == '--delete-after']
    assert deleted == [config['pgs_out_path'], f'Dailies/{RAW_PATH}']


def test_without_staging_the_input_is_not_deleted(queue):
    fake, config, _recorded = queue(stages=stages(staging=False))
    args = fake.by_job_name('archive')
    deleted = [args[i + 1] for i, a in enumerate(args) if a == '--delete-after']
    assert deleted == [config['pgs_out_path']]


def test_the_archive_command_is_saved_for_the_sweep(queue):
    fake, config, _recorded = queue()
    record = json.loads(
        (queue.layout.shared_dir / 'uber-test.archive.json').read_text())
    assert record['proc_type'] == 'PGS'
    assert record['out_path'] == config['pgs_out_path']
    assert record['cmd'][0] == 'pipeline_transfer.py'
    assert fake.by_job_name('archive')[-len(record['cmd']):] == record['cmd']


def test_the_sentinel_does_not_watch_the_archive(queue):
    fake, _config, _recorded = queue()
    archive_id = f'{1000 + ALL_JOBS.index("archive") + 1}'
    assert not any(archive_id in a for a in fake.by_job_name('recon-failed'))
