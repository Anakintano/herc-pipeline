"""Tests for the staged-recon job planner.

The recon chain is pure logic that decides how a reconstruction is split across
SLURM jobs: which jobs exist, what each one is sized for, and what it waits on.
It is worth testing precisely because its failure mode is invisible until a
chain dies hours in -- a stage job asking pgs-recon for a range that isn't part
of the pipeline, or a dependency that lets a stage start before its inputs
exist.

Skipped when the pipeline extra isn't installed, since the modules under test
import educelab-hpc and friends.
"""
import argparse
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.pipeline

try:
    import common
    import pipeline_recon
    import submit_uber_pipeline
except ImportError as e:  # pragma: no cover - depends on the installed extras
    pytest.skip(f'pipeline dependencies not installed: {e}',
                allow_module_level=True)


def stage_names(plan):
    return [stage.name for stage, _first, _last in plan]


def ranges(plan):
    return {stage.name: (first, last) for stage, first, last in plan}


# --------------------------------------------------------------------------
# the stage table and pipeline shape
# --------------------------------------------------------------------------

def test_default_plan_covers_every_pgs_recon_stage_once():
    plan = pipeline_recon.recon_stage_plan()
    assert stage_names(plan) == ['calibrate', 'densify', 'reconstruct',
                                 'refine', 'finish']
    assert ranges(plan) == {
        'calibrate': ('import', 'convert'),
        'densify': ('densify', 'densify'),
        'reconstruct': ('reconstruct', 'reconstruct'),
        'refine': ('coarsen', 'refine'),
        'finish': ('decimate', 'texture'),
    }

    # The ranges must tile the pipeline: contiguous, in order, no stage owned
    # twice and none left out, or a job silently never runs.
    owned = [s for stage, _f, _l in plan for s in stage.pgs_stages]
    assert owned == list(PGS_RECON_STAGES)


# pgs-recon's stage order (pgs_recon.stages.STAGES). Duplicated here on purpose:
# if the two ever disagree, the ranges this repo hands pgs-recon are wrong, and
# this is the test that says so.
PGS_RECON_STAGES = (
    'import', 'features', 'matches', 'filter', 'sfm', 'robust', 'autoscale',
    'colorize', 'convert', 'densify', 'reconstruct', 'coarsen', 'refine',
    'decimate', 'texture',
)


def test_no_densify_drops_the_densify_job():
    plan = pipeline_recon.recon_stage_plan(mvs_densify=False)
    assert stage_names(plan) == ['calibrate', 'reconstruct', 'refine',
                                 'finish']


def test_no_refine_drops_the_refine_job():
    # The refine job owns both pgs stages of its range, so switching refine off
    # empties the range and removes the whole job rather than shortening it.
    # `coarsen` goes with it either way: that stage exists to prepare refine's
    # input, so with no refine there is nothing for it to prepare and pgs-recon
    # does not put it in the pipeline either.
    plan = pipeline_recon.recon_stage_plan(mvs_refine=False)
    assert stage_names(plan) == ['calibrate', 'densify', 'reconstruct',
                                 'finish']
    assert 'refine' not in ranges(plan)
    # And `finish` keeps both of its own stages: refine is upstream of the
    # mesh this decimates, not part of what decimates it.
    assert ranges(plan)['finish'] == ('decimate', 'texture')


def test_no_refine_drops_coarsen_however_coarsen_was_asked_for():
    # The gate is pgs-recon's: `pipeline_shape` reads --mvs-coarsen inside
    # `if args.mvs_refine`. Naming coarsen in a range here anyway would put
    # `--from coarsen` in front of a pipeline that has no such stage, which
    # pgs-recon rejects at startup.
    plan = pipeline_recon.recon_stage_plan(mvs_refine=False, mvs_coarsen=True)
    assert 'coarsen' not in [s for stage, _f, _l in plan
                             for s in stage.pgs_stages]
    assert 'coarsen' not in [b for r in ranges(plan).values() for b in r]


def test_no_coarsen_shortens_the_refine_job_rather_than_dropping_one():
    # `coarsen` shares refine's job, so switching it off leaves the same jobs
    # and takes a stage off the front of one range. Everything else stays:
    # refine does its own CGAL reduction again, which is the arrangement this
    # stage replaced.
    plan = pipeline_recon.recon_stage_plan(mvs_coarsen=False)
    assert stage_names(plan) == stage_names(pipeline_recon.recon_stage_plan())
    assert ranges(plan)['refine'] == ('refine', 'refine')


def test_no_decimate_shortens_the_finish_job():
    # pgs-recon 2.0.0-alpha.9 gave the stage a real --mvs-decimate; before it
    # the budget was the enable flag and a zero had to stand in for one.
    plan = pipeline_recon.recon_stage_plan(mvs_decimate=False)
    assert stage_names(plan) == ['calibrate', 'densify', 'reconstruct',
                                 'refine', 'finish']
    assert 'decimate' not in ranges(plan)
    # And `finish` is back to texturing whatever refine produced, rather than
    # asking pgs-recon for a range that starts at a stage it is not running.
    assert ranges(plan)['finish'] == ('texture', 'texture')


def test_coarsen_runs_between_reconstruct_and_refine():
    # It is RefineMesh's own mesh preparation, lifted out of the binary, so it
    # sits immediately before the stage it prepares for and immediately after
    # the one whose mesh it cuts.
    order = list(PGS_RECON_STAGES)
    assert order[order.index('reconstruct') + 1] == 'coarsen'
    assert order[order.index('coarsen') + 1] == 'refine'


def test_coarsen_shares_the_refine_job():
    # It had a job of its own for one batch, which is how it came to be
    # measured, and the measurement closed the job: 8m39s-20m44s and 7.8-16.5
    # GiB over 12 runs on 2026-09-09, both of which vanish inside refine's own
    # request. What a separate job costs is a queue wait per reconstruction
    # against a fair-share limit that is already what decides when the long
    # jobs start.
    by_name = {s.name: s for s in pipeline_recon.RECON_STAGES}
    assert by_name['refine'].pgs_stages == ('coarsen', 'refine')
    assert 'coarsen' not in by_name
    # Forward, not backward: `reconstruct` holds 96G coarsen does not need, and
    # its mesh is the input rather than the thing being prepared for.
    assert by_name['reconstruct'].pgs_stages == ('reconstruct',)


def test_refine_covers_the_mesh_coarsen_hands_it_as_well_as_its_own():
    # The two stages run one after the other, so what the job has to hold is
    # the larger peak rather than the sum -- and coarsen's is smaller by an
    # order of magnitude. It costs 0.515-0.536 GiB per M *input* face over 12
    # runs, against the 0.54 GiB/M this table measures for `decimate` and the
    # 0.52 upstream saw, and reconstruct's meshes have run 14.9-34.5M faces, so
    # the worst coarsen this rig can hand refine is ~18.6 GiB against refine's
    # own 152.4. Merging the two changed no memory request, and this is the
    # test that says so if reconstruct ever starts producing much larger
    # meshes.
    by_name = {s.name: s for s in pipeline_recon.RECON_STAGES}
    request = int(by_name['refine'].mem.rstrip('G'))
    assert request >= 152, "must clear refine's own peak"
    assert 0.54 * 34.5 < request / 2, 'coarsen must not be what sizes this'
    # The wall does have to cover both, because time adds where memory does
    # not. 24 min is the 34.5M-face ceiling at the slowest rate measured
    # (23,718 faces/s), and refine's own request is unchanged at 04:00:00.
    assert (hms_seconds(by_name['refine'].time)
            >= hms_seconds('04:00:00') + 24 * 60)


def test_decimate_runs_between_refine_and_texture():
    # Before texture, so the deliverable is textured once at its final
    # resolution rather than textured and then coarsened. After refine, because
    # it consumes the mesh refine produces. This is pgs-recon's stage order and
    # holds whichever of our jobs ends up owning it.
    order = list(PGS_RECON_STAGES)
    assert order[order.index('refine') + 1] == 'decimate'
    assert order[order.index('decimate') + 1] == 'texture'


def test_decimate_shares_the_finish_job():
    # It had a job of its own so that its cost could be measured at all --
    # pgs-recon reports a shared peak RSS for two stages in one call -- and
    # folding it into `finish` was named as the end state once that was known.
    # What unblocked it was the face target: an unbounded search under the same
    # wall as packaging could take publication down with it, and one round
    # cannot.
    by_name = {s.name: s for s in pipeline_recon.RECON_STAGES}
    assert by_name['finish'].pgs_stages == ('decimate', 'texture')
    assert 'decimate' not in by_name
    # The two are adjacent in pgs-recon's order, which is what lets one job
    # own both without any new machinery.
    order = list(PGS_RECON_STAGES)
    assert order[order.index('decimate') + 1] == 'texture'


def test_densify_and_refine_need_a_gpu():
    # Both run OpenMVS binaries linked against libcuda; nothing else does. The
    # refine job holds one through its `coarsen` stage too, which is CPU and
    # single-threaded -- 9-21 minutes of a four-and-a-half-hour allocation, and
    # the price of not queueing coarsen as a job of its own.
    gpu = {stage.name for stage in pipeline_recon.RECON_STAGES if stage.gpu}
    assert gpu == {'densify', 'refine'}


def test_refine_carries_the_largest_memory_request():
    # 161 GiB observed peak -- the reason it is not grouped with reconstruct.
    by_name = {s.name: s for s in pipeline_recon.RECON_STAGES}
    assert by_name['refine'].mem == '168G'
    assert max(pipeline_recon.RECON_STAGES,
               key=lambda s: int(s.mem.rstrip('G'))).name == 'refine'


def hms_seconds(value):
    hours, minutes, seconds = (int(p) for p in value.split(':'))
    return hours * 3600 + minutes * 60 + seconds


# The slowest run of each stage measured so far, in seconds, over every batch
# in the comment above RECON_STAGES. Here so that trimming a time request
# against a faster dataset has to argue with the slowest one we have actually
# seen: the 2026-09-09 batch of twelve is tighter than 2026-07-31..09-01 on
# every stage, so all but one of these still come off the older batch.
# The slowest `finish` tail on record, and the slowest single decimate *round*
# anyone has timed here (40.2 min, on the 2026-09-08 node that was running five
# of these at once). They are named rather than inlined because the merged
# `finish` row is sized on their sum and two tests check that independently.
WORST_FINISH_TAIL = 1 * 3600 + 28 * 60 + 21
DECIMATE_WORST_ROUND = int(40.2 * 60)

OBSERVED_WORST = {
    'calibrate': 34 * 60 + 35,
    # The one exception: densify's slowest run is 2026-09-09's, not the older
    # batch's 17m44s.
    'densify': 19 * 60 + 27,
    'reconstruct': 45 * 60 + 38,
    # refine's own worst plus the slowest `coarsen` of the 12 runs on
    # 2026-09-09, because the two share a job and so share a wall. refine's
    # half is still 2026-07-31's: the batch that was meant to re-measure it hung
    # in OpenMVS's scale loop on all ten jobs and was cancelled by hand.
    'refine': 2 * 3600 + 10 * 60 + 52 + 20 * 60 + 44,
    # The slowest single *round* measured on this cluster (40.2 min, on the
    # node that was running five of these at once), not the slowest run. This
    # is the one row whose unit changed: the stage states a face target and
    # takes one round (DECIMATE_FACE_RATIO), so a whole-run worst case off the
    # searching batches -- 2h40m55s finished, and the 12 runs that never did --
    # would be sizing this against a shape it no longer has.
    # finish's own worst plus one decimate round, because the two now share a
    # job and so share a wall. Decimate's half is a *round*, not a run: the
    # stage states a face target and takes one (DECIMATE_FACE_RATIO).
    'finish': WORST_FINISH_TAIL + DECIMATE_WORST_ROUND,
}


@pytest.mark.parametrize('stage', pipeline_recon.RECON_STAGES,
                         ids=lambda s: s.name)
def test_time_requests_leave_headroom_over_the_measured_runs(stage):
    # A stage that times out costs its whole span and strands the jobs chained
    # behind it, so 1.5x the slowest measured run is the floor -- image count
    # alone moves matches, sfm, densify and refine superlinearly.
    observed = OBSERVED_WORST[stage.name]
    assert hms_seconds(stage.time) >= 1.5 * observed


# The slowest `sfm` measured, in seconds (2026-09-09, 12 runs: 4m25s-9m28s).
# The cheirality gate's re-solve is `--from sfm --to sfm --rerun`, so this is
# what one retry adds to the calibrate job.
WORST_SFM = 9 * 60 + 28


def test_calibrate_can_spend_its_whole_retry_budget():
    # The two numbers were sized independently and interact: the cheirality
    # gate re-solves an inverted scene up to CHEIRALITY_SOLVE_RETRIES times,
    # inside the calibrate job and against calibrate's wall. Four retries off
    # the slowest calibrate on record is 1h12m, which the 02:00:00 this request
    # started at hid and an 01:00:00 would not survive -- a scene that inverts
    # is exactly the one that can least afford to lose the SfM behind it.
    calibrate = next(s for s in pipeline_recon.RECON_STAGES
                     if s.name == 'calibrate')
    worst = (OBSERVED_WORST['calibrate']
             + pipeline_recon.CHEIRALITY_SOLVE_RETRIES * WORST_SFM)
    assert hms_seconds(calibrate.time) >= worst


def test_refine_carries_the_longest_time_request():
    # Decimate held this title while it was an unbounded search, at 08:00:00.
    # A face target makes it one round, so the longest request goes back to the
    # stage whose cost is a mesh rather than a stopping rule.
    longest = max(pipeline_recon.RECON_STAGES, key=lambda s: hms_seconds(s.time))
    assert longest.name == 'refine'
    # refine's own four hours plus half an hour for the `coarsen` stage that
    # now shares its job.
    assert longest.time == '04:30:00'


def test_decimate_is_sized_for_one_round_and_says_why():
    # Three constants have to agree for this row to be right, and they live in
    # different places, so this is the test that ties them together.
    #
    # A face target is only one round because `--decimate-prefer faces` makes
    # it the binding budget. Flip that back to `error` and pgs-decimate
    # searches the deviation budget again -- which over two batches took one to
    # three hours and failed to finish on 12 of 29 runs -- underneath a wall
    # sized for a single round. That combination loses the mesh, so it must not
    # be reachable by changing one constant.
    finish = next(s for s in pipeline_recon.RECON_STAGES
                  if s.name == 'finish')
    assert pipeline_recon.DECIMATE_PREFER == 'faces'
    assert 0 < pipeline_recon.DECIMATE_RATIO_DEFAULT < 1
    # The merged wall has to carry the slowest `finish` on record *plus* one
    # decimate round, at the 1.5x floor the rest of the table is held to.
    # 03:00:00 clears that sum by only 1.40x, which is why the merge moved it.
    assert (hms_seconds(finish.time)
            >= 1.5 * (WORST_FINISH_TAIL + DECIMATE_WORST_ROUND))


@pytest.mark.parametrize('flag', ['--decimate-max-error', '--decimate-ratio',
                                  '--decimate-max-faces', '--decimate-prefer'])
def test_no_decimate_argument_may_hide_in_the_passthrough(flag):
    # None of them moves the shape any more -- `--mvs-decimate` does that since
    # alpha.9 -- but this script records what it asked for in
    # `processing_params`, and one of these after `--` would land after ours,
    # win, and leave the dataset record describing a run that did not happen.
    assert flag in pipeline_recon.DECIMATE_VALUE_FLAGS
    assert pipeline_recon.shape_flags_in_passthrough([flag, 'x']) == [flag]
    with pytest.raises(ValueError):
        pipeline_recon.recon_shape(['--', flag, 'x'])


def test_the_merged_finish_job_is_sized_by_its_texture_half():
    # Sequential stages in one call share the *max* peak, not the sum, so
    # merging decimation in does not raise this request. Decimate's own peaks
    # are 5.9-9.8 GiB -- linear in the *input* face count at 0.54 GiB per M
    # over 19 runs, and near-blind to the target, because the pristine input
    # copy dominates -- against `finish`'s 22.7-30.6 GiB. The texture half is
    # the binding one by 3x and the request is unchanged by the merge.
    finish = next(s for s in pipeline_recon.RECON_STAGES
                  if s.name == 'finish')
    request = int(finish.mem.rstrip('G'))
    assert request >= 1.5 * 30.6, "must clear finish's own measured peak"
    assert request >= 0.54 * 18.19 * 2, 'and decimate at the largest mesh seen'
    # Still the smallest request in the table below calibrate's: it holds
    # meshes, not a dense cloud or a Delaunay tetrahedralization.
    assert request < int(next(s.mem.rstrip('G')
                              for s in pipeline_recon.RECON_STAGES
                              if s.name == 'reconstruct'))


# --------------------------------------------------------------------------
# what a run costs
# --------------------------------------------------------------------------

def test_peak_rss_reports_each_scope_separately():
    peak = common.PeakRSS()
    peak.record(1000)
    peak.record(3000)
    assert peak.take_step_peak() == 3000
    # Taken, so the next step starts from nothing while the stage keeps the mark.
    peak.record(2000)
    assert peak.take_step_peak() == 2000
    assert peak.stage_kb == 3000
    assert peak.job_kb == 3000


def test_peak_rss_stage_reset_keeps_the_job_high_water():
    peak = common.PeakRSS()
    peak.record(9000)
    peak.start_stage()
    peak.record(500)
    assert peak.stage_kb == 500
    assert peak.job_kb == 9000


def test_peak_rss_ignores_an_unmeasured_run():
    # run_container returns None where the platform has no wait4.
    peak = common.PeakRSS()
    peak.record(None)
    peak.record(0)
    assert (peak.job_kb, peak.stage_kb, peak.take_step_peak()) == (0, 0, 0)


def test_step_logs_the_peak_of_the_containers_it_ran(caplog):
    logger = logging.getLogger('test-step')
    common.PEAK_RSS.start_stage()
    with caplog.at_level(logging.INFO):
        with common.step(logger, 'doing a thing'):
            common.PEAK_RSS.record(2 * 1024 ** 2)
        with common.step(logger, 'doing a cheaper thing'):
            pass
    messages = [r.message for r in caplog.records]
    assert 'peak RSS 2.0 GiB' in messages[1]
    # The second step ran no container, so it reports time only rather than
    # re-reporting the first step's peak.
    assert 'peak RSS' not in messages[3]


def test_stage_costs_are_logged_for_this_job_s_stages_only(tmp_path, caplog):
    # pgs-recon's manifest accumulates every stage of the reconstruction, so a
    # later job must not re-report an earlier one's records as its own.
    manifest = {'stages': {
        'features': {'status': 'complete', 'elapsed_s': 93.0,
                     'max_rss': 4 * 1024 ** 2, 'max_rss_units': 'kb',
                     'max_rss_exact': True},
        'refine': {'status': 'complete', 'elapsed_s': 7849.4,
                   'max_rss': 160 * 1024 ** 3, 'max_rss_units': 'bytes',
                   'max_rss_exact': False},
    }}
    (tmp_path / 'pgs-recon.json').write_text(json.dumps(manifest))
    job = SimpleNamespace(working_dir=tmp_path)
    stage = next(s for s in pipeline_recon.RECON_STAGES if s.name == 'refine')
    with caplog.at_level(logging.INFO):
        pipeline_recon.log_recon_stage_costs(job, stage,
                                            logging.getLogger('test-costs'))
    logged = '\n'.join(r.message for r in caplog.records)
    assert 'features' not in logged
    # Recorded in bytes, reported in the units --mem is written in, and flagged
    # because pgs-recon says the peak is shared with another stage.
    assert 'refine' in logged
    assert '160.0 GiB' in logged
    assert 'shared peak' in logged


def test_stage_costs_stay_quiet_when_there_is_no_manifest(tmp_path, caplog):
    job = SimpleNamespace(working_dir=tmp_path)
    with caplog.at_level(logging.INFO):
        pipeline_recon.log_recon_stage_costs(
            job, pipeline_recon.RECON_STAGES[0],
            logging.getLogger('test-costs'))
    assert caplog.records == []


def _matches_dir(root, putative_bytes, filtered_bytes):
    matches = root / 'mvg' / 'matches_dir'
    matches.mkdir(parents=True)
    (matches / 'matches.bin').write_bytes(b'\0' * putative_bytes)
    (matches / 'matches_filtered.bin').write_bytes(b'\0' * filtered_bytes)
    return matches


def test_match_retention_reports_the_filtered_fraction(tmp_path, caplog):
    # openMVG logs the counts only above the verbosity we run at, so the two
    # match files' sizes stand in: this is the number that says whether a scan's
    # features matched at all.
    _matches_dir(tmp_path, 4 * 1048576, 1048576)
    job = SimpleNamespace(working_dir=tmp_path)
    with caplog.at_level(logging.INFO):
        pipeline_recon.measure_match_retention(
            job, logging.getLogger('test-matches'))
    logged = '\n'.join(r.message for r in caplog.records)
    assert '4.0 MiB putative' in logged
    assert '1.0 MiB filtered' in logged
    assert '25.0% retained' in logged


def test_match_retention_records_the_ratio_and_its_evidence(tmp_path):
    # The byte counts go in beside the fraction: a bare ratio cannot be
    # re-derived later, and the putative volume is its own signal -- a scene of
    # repeated background structure matches copiously *and* filters well.
    _matches_dir(tmp_path, 4 * 1048576, 1048576)
    job = SimpleNamespace(working_dir=tmp_path)
    measured = pipeline_recon.measure_match_retention(
        job, logging.getLogger('test-matches'))
    assert measured == {'match_putative_bytes': 4 * 1048576,
                        'match_filtered_bytes': 1048576,
                        'match_retention': 0.25}


def test_match_retention_stays_quiet_without_the_match_files(tmp_path, caplog):
    # A stage range that skipped `filter` has nothing to report, and this is a
    # diagnostic rather than a gate.
    job = SimpleNamespace(working_dir=tmp_path)
    with caplog.at_level(logging.INFO):
        assert pipeline_recon.measure_match_retention(
            job, logging.getLogger('test-matches')) == {}
    assert caplog.records == []


def _landmark_ply(path, points):
    header = ['ply', 'format ascii 1.0', f'element vertex {len(points)}',
              'property float x', 'property float y', 'property float z',
              'property uchar red', 'property uchar green',
              'property uchar blue', 'end_header']
    rows = [f'{x} {y} {z} 255 255 0' for x, y, z in points]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(header + rows) + '\n')


def _autoscale_manifest(root, *, scale=None, names=('landmarks.ply',
                                                    'landmarks_scaled.ply')):
    """A pgs-recon manifest whose autoscale stage saved landmark dumps.

    Mirrors the real record: the scene is declared in `outputs`, the landmark
    dumps appear only as flags inside the recorded command, and their paths
    there are absolute ones from the machine the stage ran on.
    """
    recon_dir = root / 'mvg' / 'recon_dir'
    unscaled, scaled = names
    command = (f'/usr/local/bin/pgs-global-scaler -i /elsewhere/sfm_data.bin '
               f'-o /elsewhere/autoscale_sfm.bin -s 0.4666666666666666 '
               f'-m sample-square --save-landmarks /elsewhere/{unscaled} '
               f'--save-scaled-landmarks /elsewhere/{scaled}')
    (root / 'pgs-recon.json').write_text(json.dumps({
        'stages': {'autoscale': {
            'status': 'complete',
            'inputs': {'sfm': 'mvg/recon_dir/sfm_data.bin'},
            'outputs': {'sfm': 'mvg/recon_dir/autoscale_sfm.bin'},
            'commands': [command],
        }},
    }))
    if scale is not None:
        points = [(0.03, -0.08, 1.15), (0.05, -0.06, 1.14),
                  (0.03, -0.04, 1.13), (0.01, -0.06, 1.14)]
        _landmark_ply(recon_dir / unscaled, points)
        _landmark_ply(recon_dir / scaled, [(x * scale, y * scale, z * scale)
                                          for x, y, z in points])
    return recon_dir


def test_autoscale_factor_is_measured_from_the_landmark_dumps(tmp_path,
                                                              caplog):
    # pgs-recon records neither the factor nor, at the pinned revision, prints
    # it -- but pgs-global-scaler dumps the marker landmarks before and after
    # scaling, so the ratio between the two point sets *is* the factor.
    _autoscale_manifest(tmp_path, scale=13.755696)
    job = SimpleNamespace(working_dir=tmp_path)
    with caplog.at_level(logging.INFO):
        measured = pipeline_recon.measure_autoscale(
            job, logging.getLogger('test-autoscale'))
    assert measured['autoscale_factor'] == pytest.approx(13.755696)
    # A uniform scaling gives every pairwise ratio identically, so the cv is
    # the measurement's validity check rather than noise to be tolerated.
    assert measured['autoscale_factor_cv'] == pytest.approx(0.0, abs=1e-12)
    assert measured['autoscale_landmarks'] == 4
    assert '13.755696' in '\n'.join(r.message for r in caplog.records)


def test_autoscale_landmark_names_come_from_the_recorded_command(tmp_path):
    # The dumps are not in the manifest's `outputs`, so their names have to
    # come from the command's flags; hardcoding pgs-recon's names would stop
    # measuring, silently, the day it renamed them.
    _autoscale_manifest(tmp_path, scale=2.0,
                        names=('marks_a.ply', 'marks_b.ply'))
    job = SimpleNamespace(working_dir=tmp_path)
    measured = pipeline_recon.measure_autoscale(
        job, logging.getLogger('test-autoscale'))
    assert measured['autoscale_factor'] == pytest.approx(2.0)


def test_autoscale_is_unmeasured_without_the_landmark_dumps(tmp_path, caplog):
    # A range that never ran `autoscale`, or a run with --no-mvg-autoscale. Not
    # a gate: an unverifiable scale is still a reconstruction.
    _autoscale_manifest(tmp_path, scale=None)
    job = SimpleNamespace(working_dir=tmp_path)
    with caplog.at_level(logging.INFO):
        assert pipeline_recon.measure_autoscale(
            job, logging.getLogger('test-autoscale')) == {}
    assert pipeline_recon.measure_autoscale(
        SimpleNamespace(working_dir=tmp_path / 'nothing-here'),
        logging.getLogger('test-autoscale')) == {}


def _decimate_manifest(root, report=None,
                       name='mvs/decimate_report.json'):
    """A pgs-recon manifest whose decimate stage declared a report.

    Mirrors the real record: the report is an output under the `deviation`
    role, at a path relative to the output directory, so a reader finds it
    without knowing pgs-recon's own file names.
    """
    (root / 'pgs-recon.json').write_text(json.dumps({
        'stages': {'decimate': {
            'status': 'complete',
            'inputs': {'mesh': 'mvs/refine_mesh.ply'},
            'outputs': {'mesh': 'mvs/decimate_mesh.ply', 'deviation': name},
        }},
    }))
    if report is not None:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report))


# One of pgs-recon!81's six runs, trimmed to the keys this reads: PHerc0002 at a
# 0.1 cm budget. Distances are in the solved scene's centimetres.
DECIMATE_REPORT = {
    'targets': {'max_error': 0.1, 'max_faces': None, 'prefer': 'error'},
    'input_mesh': {'vertices': 5_600_000, 'faces': 11_192_611},
    'output_mesh': {'vertices': 3_050_000, 'faces': 6_098_623},
    'faces_removed': 5_093_988,
    'search': {'rounds': 3, 'max_rounds': 10, 'quadric_error': 1.4e-05,
               'quadric_seed': None, 'min_gain': 0.1, 'bound': 'max_error',
               'stop': 'a feasible result within five percent of the budget'},
    'deviation': {
        'max': 0.09879,
        'directions': {
            'original_to_decimated': {'max': 0.09879, 'mean': 8.5e-05,
                                      'rms': 1.36e-04},
            'decimated_to_original': {'max': 0.0121, 'mean': 6.0e-05,
                                      'rms': 9.0e-05},
        },
    },
    'budget_exceeded': False,
    'face_budget_met': True,
    'pass_through': False,
    'reason': 'reached the deviation budget',
    'elapsed_s': 2160.0,
}


def test_decimation_is_measured_from_the_report_the_manifest_names(tmp_path,
                                                                   caplog):
    # The report is what makes the budget answerable from a published dataset:
    # it goes into intermediate.tar.gz with the rest of mvs/, and the manifest
    # that names it does not survive `finish` at all.
    _decimate_manifest(tmp_path, DECIMATE_REPORT)
    job = SimpleNamespace(working_dir=tmp_path)
    with caplog.at_level(logging.INFO):
        measured = pipeline_recon.measure_decimation(
            job, logging.getLogger('test-decimate'))
    assert measured['decimate_faces_in'] == 11_192_611
    assert measured['decimate_faces_out'] == 6_098_623
    assert measured['decimate_face_ratio'] == pytest.approx(1.8353, abs=1e-4)
    # Off the report, which is the budget pgs-decimate was handed and acted on,
    # not the one this run asked for -- those are in `processing_params`, and
    # the two disagreeing is a fact worth being able to see.
    assert measured['decimate_max_error'] == 0.1
    assert measured['decimate_deviation_max'] == pytest.approx(0.09879)
    # The direction that can see an erased ridge, and the reason both go in: on
    # this data the max runs two orders above the RMS, so a record carrying only
    # the max reads as a far coarser mesh than the budget actually produced.
    assert measured['decimate_deviation_rms'] == pytest.approx(1.36e-04)
    assert measured['decimate_rounds'] == 3
    assert measured['decimate_bound'] == 'max_error'
    logged = '\n'.join(r.message for r in caplog.records)
    assert '0.988 mm against a 1.000 mm budget' in logged
    # On its own line: read as one number with the gate above it, the two say
    # the surface moved a millimetre, which is not what happened.
    assert 'delivered surface within 0.121 mm of the original' in logged


def test_the_converged_threshold_is_recorded_for_the_next_run(tmp_path,
                                                              caplog):
    # The one number a later run of the same object wants: the threshold this
    # search landed on is what to seed the next one with, and the seed is the
    # only lever that predicts anything (the derived one is orders high, and no
    # formula tracks it across objects). It has always been in the report -- but
    # the report goes into intermediate.tar.gz and the manifest naming it does
    # not survive `finish`, so reading it back off a published dataset meant
    # untarring the archive.
    _decimate_manifest(tmp_path, DECIMATE_REPORT)
    job = SimpleNamespace(working_dir=tmp_path)
    with caplog.at_level(logging.INFO):
        measured = pipeline_recon.measure_decimation(
            job, logging.getLogger('test-decimate'))
    assert measured['decimate_quadric_error'] == pytest.approx(1.4e-05)
    logged = '\n'.join(r.message for r in caplog.records)
    assert '--decimate-quadric-seed 1.4e-05' in logged
    # Per-object, and the log line has to say so: another object's converged
    # threshold is a worse seed than the formula, which is at least wrong in a
    # direction the refit crosses cheaply.
    assert 'this object' in logged


def test_the_round_count_is_recorded_with_what_ended_the_search(tmp_path,
                                                                caplog):
    # `rounds` alone does not say what it means. Six rounds is a search that
    # converged or one that --decimate-min-gain stopped early, and those want
    # opposite adjustments; ten is the cap only if the cap is ten. So the stop
    # reason, the cap and both search settings go in beside it, which is what
    # makes a batch of these groupable by what it was handed.
    _decimate_manifest(tmp_path, DECIMATE_REPORT)
    job = SimpleNamespace(working_dir=tmp_path)
    with caplog.at_level(logging.INFO):
        measured = pipeline_recon.measure_decimation(
            job, logging.getLogger('test-decimate'))
    assert measured['decimate_search_stop'] == \
        'a feasible result within five percent of the budget'
    assert measured['decimate_max_rounds'] == 10
    assert measured['decimate_min_gain'] == 0.1
    # Null on a run that derived its own, which is how a seeded run is told
    # apart from an unseeded one across a batch.
    assert measured['decimate_quadric_seed'] is None
    assert 'search ended, a feasible result' in '\n'.join(
        r.message for r in caplog.records)


def test_an_older_report_still_measures_what_it_carries(tmp_path, caplog):
    # pgs-recon before 2.0.0-alpha.7 wrote no `stop`, `min_gain`, `max_rounds`
    # or `quadric_seed`. The container pin makes that unreachable now, but a
    # report re-read out of an older `intermediate.tar.gz` is not, and a missing
    # key is "not recorded" rather than a reason to measure nothing.
    report = dict(DECIMATE_REPORT,
                  search={'rounds': 3, 'quadric_error': 1.4e-05,
                          'bound': 'max_error'})
    _decimate_manifest(tmp_path, report)
    job = SimpleNamespace(working_dir=tmp_path)
    with caplog.at_level(logging.INFO):
        measured = pipeline_recon.measure_decimation(
            job, logging.getLogger('test-decimate'))
    assert measured['decimate_faces_out'] == 6_098_623
    assert measured['decimate_quadric_error'] == pytest.approx(1.4e-05)
    assert measured['decimate_search_stop'] is None
    assert measured['decimate_min_gain'] is None
    logged = '\n'.join(r.message for r in caplog.records)
    assert 'search ended' not in logged


def test_decimation_report_path_comes_from_the_manifest(tmp_path):
    # Not a name hardcoded here: pgs-recon's layout is pgs-recon's to change,
    # and a reader that guessed would stop measuring silently the day it did.
    _decimate_manifest(tmp_path, DECIMATE_REPORT, name='mvs/elsewhere.json')
    job = SimpleNamespace(working_dir=tmp_path)
    measured = pipeline_recon.measure_decimation(
        job, logging.getLogger('test-decimate'))
    assert measured['decimate_faces_out'] == 6_098_623


def test_decimation_warns_when_it_removed_nothing(tmp_path, caplog):
    # pgs-decimate exits 0 on a mesh whose cheapest collapse already exceeds the
    # budget -- that is an answer, not a failure. It is also what a budget set
    # too tight looks like, and this pipeline pays a whole stage job either way.
    report = {**DECIMATE_REPORT,
              'output_mesh': {'vertices': 5_600_000, 'faces': 11_192_611},
              'faces_removed': 0, 'pass_through': True,
              'reason': 'the cheapest collapse exceeds the budget'}
    _decimate_manifest(tmp_path, report)
    job = SimpleNamespace(working_dir=tmp_path)
    with caplog.at_level(logging.WARNING):
        measured = pipeline_recon.measure_decimation(
            job, logging.getLogger('test-decimate'))
    assert measured['decimate_pass_through'] is True
    assert 'removed no faces' in '\n'.join(r.message for r in caplog.records)


def test_decimation_is_unmeasured_when_the_stage_did_not_run(tmp_path, caplog):
    # A zero budget, or a job whose range never reached it. A diagnostic, never
    # a gate.
    (tmp_path / 'pgs-recon.json').write_text(json.dumps({'stages': {}}))
    job = SimpleNamespace(working_dir=tmp_path)
    assert pipeline_recon.measure_decimation(
        job, logging.getLogger('test-decimate')) == {}
    # And a record naming a report that is not there warns rather than raising.
    _decimate_manifest(tmp_path, report=None)
    with caplog.at_level(logging.WARNING):
        assert pipeline_recon.measure_decimation(
            job, logging.getLogger('test-decimate')) == {}
    assert 'could not read' in '\n'.join(r.message for r in caplog.records)


def test_autoscale_warns_when_the_landmark_sets_disagree(tmp_path, caplog):
    # Corresponding point sets of different sizes mean the dumps are not a
    # before/after pair, so no ratio between them means anything.
    recon_dir = _autoscale_manifest(tmp_path, scale=2.0)
    _landmark_ply(recon_dir / 'landmarks_scaled.ply', [(1.0, 1.0, 1.0)])
    job = SimpleNamespace(working_dir=tmp_path)
    with caplog.at_level(logging.WARNING):
        assert pipeline_recon.measure_autoscale(
            job, logging.getLogger('test-autoscale')) == {}
    assert 'do not correspond' in '\n'.join(r.message for r in caplog.records)


def test_measurements_are_recorded_separately_from_parameters():
    # `parameters` is what was requested and `outputs` is a name -> file_entry
    # map downstream pipelines resolve deliverables through; a measured scalar
    # belongs in neither.
    import metadata as pipeline_meta
    metadata = {'measurements': {}}
    pipeline_meta.record_measurements(metadata, {'autoscale_factor': 13.75,
                                                 'match_retention': None})
    assert metadata['measurements'] == {'autoscale_factor': 13.75}
    # A None is "not measured", which is not the same as a measured zero.
    pipeline_meta.record_measurements(metadata, {'match_retention': 0.0})
    assert metadata['measurements']['match_retention'] == 0.0


def test_record_measurements_tolerates_a_record_without_the_key():
    # A working directory whose record predates `measurements` is still
    # appendable by a later stage job.
    import metadata as pipeline_meta
    metadata = {}
    pipeline_meta.record_measurements(metadata, {'autoscale_landmarks': 32})
    assert metadata['measurements'] == {'autoscale_landmarks': 32}


def test_mvs_smooth_defaults_to_zero():
    # pgs-recon's own default is 2, which selects the `PMP::smooth_shape` pass
    # that OOM'd ~16% of reconstruct jobs and slowed refine's decimation 2-37x.
    # Stated explicitly so the pipeline's choice is in the args, not inherited.
    assert pipeline_recon.MVS_SMOOTH_DEFAULT == 0


def test_texture_max_size_is_stated_in_the_recon_args(built_job):
    # pgs-recon defaults `--texture-max-size` and `pgs-retexture
    # --max-texture-size` to 0 (unbounded). Both atlases are of the same mesh,
    # so the cap is one constant and the recon side states it in every job's
    # args -- an omitted argument is inherited from the manifest instead.
    assert pipeline_recon.TEXTURE_MAX_SIZE == 8192
    args = built_job().recon_args
    assert args[args.index('--texture-max-size') + 1] == '8192'


@pytest.fixture
def built_job(tmp_path, monkeypatch):
    """`build_job()` with container resolution stubbed out.

    The only parts of it that touch the filesystem; everything else this asks
    about is the command line the stage jobs share.
    """
    monkeypatch.setattr(pipeline_recon, 'resolve_container',
                        lambda name, _dir: tmp_path / f'{name}-9.9.9.sif')
    monkeypatch.setattr(pipeline_recon, 'resolve_overlay',
                        lambda _container, _root: None)

    def build(*flags):
        args = pipeline_recon.build_parser().parse_args(
            ['-i', str(tmp_path / 'raw'), '-n', 'out_name',
             '--working-root', str(tmp_path / 'work'),
             '--processed-root', str(tmp_path / 'processed'), *flags])
        return pipeline_recon.build_job(args)

    return build


def test_the_budget_is_stated_to_every_stage_job(built_job):
    # Not left to the manifest: pgs-recon inherits an omitted argument from
    # `effective_args`, so the first job that ever ran would fix the budget for
    # every resume after it -- including one deliberately re-run at a new one.
    args = built_job().recon_args
    i = args.index('--decimate-max-error')
    assert args[i + 1] == str(pipeline_recon.DECIMATE_MAX_ERROR_CM)


def test_every_decimate_argument_is_stated_to_every_stage_job(built_job):
    # pgs-recon inherits an omitted argument from the manifest's
    # `effective_args`, so whichever job ran first would fix it for every
    # resume after it. That is four arguments now: the switch, the target, the
    # check, and the precedence that keeps the target binding.
    args = built_job().recon_args
    assert '--mvs-decimate' in args
    assert args[args.index('--decimate-ratio') + 1] == str(
        pipeline_recon.DECIMATE_RATIO_DEFAULT)
    assert args[args.index('--decimate-max-error') + 1] == str(
        pipeline_recon.DECIMATE_MAX_ERROR_CM)
    assert args[args.index('--decimate-max-faces') + 1] == '0'
    i = args.index(pipeline_recon.DECIMATE_PREFER_FLAG)
    assert args[i + 1] == pipeline_recon.DECIMATE_PREFER == 'faces'
    # The ratio is an operator's to change, and what is stated is theirs.
    assert '0.45' in built_job('--decimate-ratio', '0.45').recon_args


def test_a_zero_budget_is_stated_as_one(built_job):
    # pgs-recon's own off switch, and it has to be *said*: dropping the flag
    # would inherit whatever budget the manifest recorded and decimate anyway.
    args = built_job('--decimate-max-error', '0').recon_args
    assert args[args.index('--decimate-max-error') + 1] == '0.0'


def test_an_unscaled_run_does_not_inherit_the_default_budget(built_job,
                                                             caplog):
    # The default is a distance only because --mvg-autoscale put the scene in
    # cm. Unscaled, 0.1 could be a hair or the whole object, so it is withheld
    # rather than applied to a bound nobody chose -- and the run says so, since
    # every autoscaled run decimates and this one silently would not.
    with caplog.at_level(logging.INFO):
        job = built_job('--no-mvg-autoscale')
    assert (job.decimate_max_error, job.decimate_max_faces) == (0.0, 0)
    assert 'decimation off' in '\n'.join(r.message for r in caplog.records)
    # Withheld, not refused: the run itself is perfectly fine.
    assert '--mvg-autoscale' not in job.recon_args


def test_an_unscaled_run_may_still_state_its_own_budget(built_job, caplog):
    # Not autoscaling does not mean not knowing your scale. A stated distance
    # is passed through and warned about rather than second-guessed.
    with caplog.at_level(logging.WARNING):
        job = built_job('--no-mvg-autoscale', '--decimate-max-error', '0.05')
    assert job.decimate_max_error == 0.05
    assert 'arbitrary' in '\n'.join(r.message for r in caplog.records)


def test_an_unscaled_run_can_budget_faces_without_a_warning(built_job, caplog):
    # A face count needs no scale to mean something, so nothing here is a
    # surprise worth warning about.
    with caplog.at_level(logging.WARNING):
        job = built_job('--no-mvg-autoscale', '--decimate-max-faces', '2000000')
    assert (job.decimate_max_error, job.decimate_max_faces) == (0.0, 2000000)
    assert caplog.records == []


def test_both_budgets_are_stated_to_every_stage_job(built_job):
    # They are caps on each other, not alternatives, so pgs-recon has to be
    # told both -- and naming both explicitly is also what stops a zero here
    # clearing the budget beside it, which is what a lone zero means there.
    args = built_job('--decimate-max-faces', '2000000').recon_args
    assert args[args.index('--decimate-max-error') + 1] == '0.1'
    assert args[args.index('--decimate-max-faces') + 1] == '2000000'


def test_a_zero_distance_is_no_check_rather_than_no_decimation(built_job):
    # It used to be the off switch, because the budget was the enable flag.
    # Since alpha.9 the stage has --mvs-decimate and a zero here means only
    # that nothing measures the result -- the ratio is still the target.
    job = built_job('--decimate-max-error', '0')
    assert job.mvs_decimate
    assert job.decimate_max_error == 0.0
    args = job.recon_args
    assert '--mvs-decimate' in args
    assert args[args.index('--decimate-ratio') + 1] == str(
        pipeline_recon.DECIMATE_RATIO_DEFAULT)
    # And the real off switch takes the stage out of the shape.
    assert not built_job('--no-mvs-decimate').mvs_decimate


def test_coarsen_is_stated_to_every_stage_job(built_job):
    # Same reason as the budgets: pgs-recon inherits an omitted argument from
    # the manifest's `effective_args`, so whichever job ran first would fix the
    # shape for every resume after it.
    assert '--mvs-coarsen' in built_job().recon_args
    assert '--no-mvs-coarsen' in built_job('--no-mvs-coarsen').recon_args


def test_coarsen_is_not_stated_when_there_is_no_refine(built_job):
    # pgs-recon reads --mvs-coarsen inside `if args.mvs_refine`, so here it
    # cannot reach the shape -- but stating it would be *explicit*, and
    # pgs-recon warns about an explicit --mvs-coarsen it is going to ignore.
    # --no-mvs-refine is itself stated on every job, so no job can disagree
    # about whether this one was needed.
    args = built_job('--no-mvs-refine').recon_args
    assert '--mvs-coarsen' not in args
    assert '--no-mvs-coarsen' not in args
    assert '--no-mvs-refine' in args


def test_effective_int_arg_reads_the_last_occurrence():
    # The passthrough goes last and pgs-recon takes the last of a repeated
    # option, so `-- --mvs-smooth 2` overrides the default. What a dataset was
    # reconstructed with is therefore the last value, not ours.
    assert pipeline_recon.effective_int_arg(
        ['--mvs-smooth', '0', '--threads', '16'], '--mvs-smooth') == 0
    assert pipeline_recon.effective_int_arg(
        ['--mvs-smooth', '0', '--threads', '16', '--mvs-smooth', '2'],
        '--mvs-smooth') == 2
    assert pipeline_recon.effective_int_arg(
        ['--texture-max-size', '8192', '--texture-max-size', '0'],
        '--texture-max-size') == 0


def test_effective_int_arg_is_none_when_unstated_or_unparseable():
    # None means "whatever pgs-recon defaults to"; this records intent rather
    # than validating, so a malformed value is reported as unknown, not raised.
    assert pipeline_recon.effective_int_arg(
        ['--threads', '16'], '--mvs-smooth') is None
    assert pipeline_recon.effective_int_arg(
        ['--mvs-smooth'], '--mvs-smooth') is None
    assert pipeline_recon.effective_int_arg(
        ['--mvs-smooth', 'lots'], '--mvs-smooth') is None

def test_enhancements_drop_the_passthrough_separator():
    # `--` hands the rest to pgs-convert's enhancement parser; it is not itself
    # an enhancement, and logging it would misreport the recipe.
    assert pipeline_recon._enhancements(
        ['--', '-gamma=0.4545', '-brightness-contrast=.05']
    ) == '-gamma=0.4545 -brightness-contrast=.05'


def test_enhancements_name_the_empty_case():
    # Distinguishable from "we applied nothing and did not say so".
    assert pipeline_recon._enhancements([]) == 'no enhancements'
    assert pipeline_recon._enhancements(['--']) == 'no enhancements'


def test_component_area_threshold_clears_speckle_and_a_small_fragment():
    # Measured on the Fackelmann tray's 16.7M-face recon mesh: one 3315 cm2
    # component, and seven others of 4-28 faces each under 0.001 cm2. The
    # threshold has to sit above that speckle and below a plausible 1x1 cm
    # fragment, which the filter reads at >=1 cm2 (it measures true surface
    # area, not projected).
    assert 0.001 < pipeline_recon.COMPONENT_AREA_CM2 < 1.0


@pytest.mark.parametrize('value, expected', [
    ('0.5', 0.5),
    ('2', 2.0),
    # 0 is the no-filter case: every component is kept, however small.
    ('0', 0.0),
])
def test_filter_cc_area_takes_a_non_negative_area(value, expected):
    assert pipeline_recon._filter_cc_area(value) == expected


@pytest.mark.parametrize('value', ['frog', '-1', ''])
def test_filter_cc_area_refuses_what_the_filters_could_not_apply(value):
    # Refused where the submitter parses these flags, on the login node: the
    # filters themselves are reached an hour into the `finish` job, after the
    # texture stage has been paid for.
    with pytest.raises(argparse.ArgumentTypeError):
        pipeline_recon._filter_cc_area(value)


def test_filter_cc_area_defaults_to_the_pipeline_constant():
    # Sent on every run rather than left to the filters' own `largest`
    # default, which would ship one component of a multi-item ground plane.
    assert pipeline_recon.build_parser().parse_args(
        ['-i', 'scan']).filter_cc_area == pipeline_recon.COMPONENT_AREA_CM2


@pytest.mark.parametrize('value, expected', [
    ('0.1', 0.1),
    ('0.05', 0.05),
    # 0 is the off switch, not a budget: pgs-recon has no --mvs-decimate, so a
    # zero is how `decimate` leaves the shape and its job leaves the chain.
    ('0', 0.0),
])
def test_decimate_max_error_takes_a_non_negative_distance(value, expected):
    assert pipeline_recon._decimate_max_error(value) == expected


@pytest.mark.parametrize('value, expected', [
    ('2000000', 2000000),
    # 0 is no cap, which is the reading pgs-decimate gives it too.
    ('0', 0),
])
def test_decimate_max_faces_takes_a_non_negative_count(value, expected):
    assert pipeline_recon._decimate_max_faces(value) == expected


@pytest.mark.parametrize('value', ['frog', '-1', '2.5', ''])
def test_decimate_max_faces_refuses_what_pgs_recon_would_not_read(value):
    # Negative for the same reason a negative distance is refused, plus one of
    # its own: the count was a std::size_t before alpha.5, where -1 became
    # 2^64-1 and would have collapsed the mesh to nothing.
    with pytest.raises(argparse.ArgumentTypeError):
        pipeline_recon._decimate_max_faces(value)


@pytest.mark.parametrize('value', ['frog', '-1', '-0.05', ''])
def test_decimate_max_error_refuses_what_pgs_recon_would_not_read(value):
    # pgs-recon reads a non-positive budget as *no* budget, so -1 is not a
    # tighter bound: it is a stage this script has queued a job for and
    # pgs-recon has dropped from its shape, which dies on `--from decimate`
    # with densify, reconstruct and refine already paid for.
    with pytest.raises(argparse.ArgumentTypeError):
        pipeline_recon._decimate_max_error(value)


def test_an_unstated_budget_parses_as_unstated():
    # None rather than the constant, because what an unstated budget resolves
    # to depends on --mvg-autoscale and so cannot be an argparse default.
    parsed = pipeline_recon.build_parser().parse_args(['-i', 'scan'])
    assert parsed.decimate_max_error is None
    assert parsed.decimate_max_faces is None


@pytest.mark.parametrize('on, max_error, max_faces, autoscale, expected', [
    # The distance default applies to an autoscaled run, which is what puts the
    # scene in the centimetres the default is written in.
    (True, None, None, True, (True, 0.1, 0)),
    # And is withheld from one with no scale to read a distance in -- which
    # here also takes the stage with it, the one place this pipeline is
    # stricter than pgs-recon, which would decimate to the ratio unchecked.
    (True, None, None, False, (False, 0.0, 0)),
    # A stated budget is passed through either way, and keeps the stage: not
    # autoscaling does not mean not knowing your scale.
    (True, 0.05, None, False, (True, 0.05, 0)),
    (True, 0.05, None, True, (True, 0.05, 0)),
    # A face count needs no scale at all, and does not replace the distance --
    # the two ride together with --decimate-prefer between them.
    (True, None, 2000000, False, (True, 0.0, 2000000)),
    (True, 0.1, 2000000, True, (True, 0.1, 2000000)),
    # A stated zero is "no check" rather than a bound, so it does not rescue
    # an unscaled run the way a real budget does.
    (True, 0, 2000000, True, (True, 0.0, 2000000)),
    (True, 0, 0, True, (True, 0.0, 0)),
    (True, 0, None, False, (False, 0.0, 0)),
    # And --no-mvs-decimate wins over all of it.
    (False, 0.1, None, True, (False, 0.1, 0)),
    (False, None, 2000000, True, (False, 0.1, 2000000)),
])
def test_the_decimate_shape_resolves_the_same_way_everywhere(
        on, max_error, max_faces, autoscale, expected):
    # One resolver behind both submitters and every stage job, so the plan the
    # chain is queued for and the pipeline the jobs run cannot disagree about
    # whether `decimate` is in it.
    assert pipeline_recon.resolve_decimate_shape(
        on, max_error, max_faces, autoscale) == expected


def test_the_budget_is_in_the_units_autoscale_solves_in():
    # cm, because --mvg-autoscale fits the sample square -- a budget in the
    # wrong units is not a flag error but a deliverable coarsened to a bound
    # nobody meant, which is why an unscaled run does not get this one.
    #
    # 0.1 rather than the 0.15 pgs-recon also measured: both were inspected by
    # eye and 0.1 is noticeably better. The open question is 0.1 down to ~0.07,
    # below which nothing is bought, so this stays inside that range.
    assert pipeline_recon.DECIMATE_MAX_ERROR_CM == 0.1
    assert 0.07 <= pipeline_recon.DECIMATE_MAX_ERROR_CM <= 0.1


def test_reconstruct_covers_the_measured_delaunay_ceiling():
    # Peak is set by the Delaunay tetrahedralization, not the output mesh: the
    # largest cloud measured (222.8M cells) peaked at 73.3 GiB. The request has
    # to clear that with margin -- and stay well under the 240G the cluster once
    # ran, which was chasing an unbounded `--mvs-smooth` allocation that no
    # request could have covered.
    reconstruct = next(s for s in pipeline_recon.RECON_STAGES
                       if s.name == 'reconstruct')
    request = int(reconstruct.mem.rstrip('G'))
    assert request >= 88, 'must clear the 73.3 GiB ceiling with margin'
    assert request <= 128, 'sized for the peak, not for a runaway'


@pytest.mark.parametrize('kb, expected', [
    (None, 'unknown'),
    (0, 'unknown'),
    (512, '512 kiB'),
    (2048, '2 MiB'),
    (168 * 1024 ** 2, '168.0 GiB'),
])
def test_rss_is_reported_in_the_units_mem_is_requested_in(kb, expected):
    assert common.rss_str(kb) == expected


# --------------------------------------------------------------------------
# reading the shape back out of a flag list
# --------------------------------------------------------------------------

# (mvs_densify, mvs_coarsen, mvs_refine, decimate), which is ReconShape's own
# field order.
@pytest.mark.parametrize('flags, expected', [
    ([], (True, True, True, True)),
    (['--no-mvs-densify'], (False, True, True, True)),
    (['--no-mvs-refine'], (True, True, False, True)),
    (['--no-mvs-densify', '--no-mvs-refine'], (False, True, False, True)),
    (['--mvs-densify', '--mvs-refine'], (True, True, True, True)),
    (['--no-mvs-refine', '--mvs-refine'], (True, True, True, True)),
    (['--gp-scale', '20', '--', '-gamma=0.4545'], (True, True, True, True)),
    # `coarsen` is reported as it was asked for, and it is `recon_stage_plan`
    # that drops the job when there is no refine to prepare for -- the shape a
    # submitter saves has to survive a later `--mvs-refine` on the same flags.
    (['--no-mvs-coarsen'], (True, False, True, True)),
    (['--no-mvs-coarsen', '--no-mvs-refine'], (True, False, False, True)),
    (['--no-mvs-coarsen', '--mvs-coarsen'], (True, True, True, True)),
    # The stage has its own switch since alpha.9, so a budget no longer decides
    # the shape -- a zero distance is "no deviation check" and the ratio still
    # sets the target.
    (['--no-mvs-decimate'], (True, True, True, False)),
    (['--no-mvs-decimate', '--mvs-decimate'], (True, True, True, True)),
    (['--decimate-max-error', '0'], (True, True, True, True)),
    (['--decimate-max-error=0'], (True, True, True, True)),
    (['--decimate-max-error', '0.05'], (True, True, True, True)),
    (['--decimate-max-error', '0', '--decimate-max-faces', '0'],
     (True, True, True, True)),
    # An unscaled run does not inherit the default distance, and here that
    # takes the stage with it -- the one place this pipeline is stricter than
    # pgs-recon. The submitter has to read that off the flags exactly as the
    # stage job will.
    (['--no-mvg-autoscale'], (True, True, True, False)),
    (['--no-mvg-autoscale', '--mvg-autoscale'], (True, True, True, True)),
    (['--no-mvg-autoscale', '--decimate-max-error', '0.05'],
     (True, True, True, True)),
    (['--no-mvg-autoscale', '--decimate-max-faces', '2000000'],
     (True, True, True, True)),
    # A stated zero is not a budget, so it does not rescue an unscaled run.
    (['--no-mvg-autoscale', '--decimate-max-error', '0'],
     (True, True, True, False)),
    # Last wins, as argparse would have it -- which is what lets a submitted run
    # override a token a saved config already carried.
    (['--no-mvg-autoscale', '--decimate-max-error', '0',
      '--decimate-max-error', '0.1'], (True, True, True, True)),
    (['--no-mvg-autoscale', '--decimate-max-error', '0.1',
      '--decimate-max-error', '0'], (True, True, True, False)),
    (['--no-mvs-refine', '--no-mvs-decimate'],
     (True, True, False, False)),
])
def test_recon_shape_reads_the_flags_the_parser_would(flags, expected):
    assert pipeline_recon.recon_shape(flags) == expected


def test_recon_shape_names_its_fields():
    # Splatted into recon_stage_plan() by both submitters, so the order is part
    # of the contract, not just the names.
    shape = pipeline_recon.recon_shape(['--no-mvs-densify'])
    assert (shape.mvs_densify, shape.mvs_coarsen, shape.mvs_refine,
            shape.mvs_decimate) == tuple(shape)
    assert shape.mvs_densify is False


def test_recon_shape_defaults_agree_with_the_parser_s_own():
    # Two spellings of one default, as with `publishes()`: a drift between them
    # would have the submitter queue a chain for a shape the stage jobs do not
    # run.
    args = pipeline_recon.build_parser().parse_args(['-i', '/data/raw'])
    shape = pipeline_recon.recon_shape([])
    assert (shape.mvs_densify, shape.mvs_coarsen, shape.mvs_refine) == (
        args.mvs_densify, args.mvs_coarsen, args.mvs_refine)


@pytest.mark.parametrize('flag', ['--no-mvs-refine', '--no-mvs-coarsen',
                                  '--decimate-max-error',
                                  '--decimate-max-faces'])
def test_recon_shape_rejects_a_shape_flag_in_the_passthrough(flag):
    # A budget after `--` reads the other way round from a boolean shape flag:
    # it *adds* `decimate` to pgs-recon's shape while no stage job's range
    # covers it, so the stage silently never runs.
    with pytest.raises(ValueError, match=flag):
        pipeline_recon.recon_shape(['--', flag, '1'])


@pytest.mark.parametrize('flags, expected', [
    ([], True),
    (['--no-publish'], False),
    (['--publish'], True),
    # Last wins, as argparse would have it -- which is what lets the submitter
    # override a token a saved config already carried by appending its own.
    (['--no-publish', '--publish'], True),
    (['--publish', '--no-publish'], False),
    (['--gp-scale', '20', '--no-publish'], False),
    # Everything after `--` is pgs-recon's. A token there cannot take effect
    # unseen the way a shape flag would: pgs-recon does not know it and exits
    # on it in the first stage job, so it needs no guard, but this must not
    # read it as ours either.
    (['--', '--no-publish'], True),
])
def test_publishes_reads_the_flags_the_parser_would(flags, expected):
    assert pipeline_recon.publishes(flags) is expected


def test_publishes_agrees_with_the_parser_s_own_default():
    # Two spellings of the same default; a drift between them would make the
    # submitter reason about a run the script wouldn't perform.
    assert pipeline_recon.publishes() is pipeline_recon.PUBLISH_DEFAULT
    assert pipeline_recon.build_parser().parse_args(
        ['-i', '/data/raw']).publish is pipeline_recon.PUBLISH_DEFAULT


@pytest.mark.parametrize('flags, head, tail', [
    ([], [], []),
    (['--no-publish'], ['--no-publish'], []),
    (['--', '-gamma=0.4545'], [], ['-gamma=0.4545']),
    (['-n', 'x', '--', '-a', '--', '-b'], ['-n', 'x'], ['-a', '--', '-b']),
])
def test_split_passthrough_splits_at_the_first_separator(flags, head, tail):
    assert pipeline_recon.split_passthrough(flags) == (head, tail)


# --------------------------------------------------------------------------
# container resolution
# --------------------------------------------------------------------------

def containers(tmp_path, *names):
    for name in names:
        (tmp_path / name).touch()
    return tmp_path


def test_pgs_recon_is_pinned_to_the_version_the_chain_needs():
    # `--from`/`--to` and the `pgs-recon.json` manifest are both 2.0 features.
    # The floor was `alpha.9` for `--mvs-decimate` and `--decimate-ratio`, which
    # every stage job states. `alpha.8` exits 2 on them in `calibrate`, at
    # argument parsing -- cheap as these go, but a whole chain queued to die at
    # link one. It also read a zero `--decimate-max-error` as "drop the stage",
    # which this pipeline now states to mean "no deviation check", so an older
    # image would silently ship an undecimated mesh rather than fail.
    #
    # `alpha.10` raises it: that build deletes `pgs-calibrate` and replaces it
    # with `pgs-localize`, which `pipeline_registration` now calls. This is the
    # one bump where an older container does NOT fail at argument parsing --
    # `alpha.9` still carries a working `pgs-calibrate`, so a chain resolving it
    # would register every dataset down the old sparse path, which produced a
    # pose and passed its own validation on all twelve measured datasets while
    # being wrong on six. A feature during the transition and a trap afterwards,
    # which is why the floor moves rather than the call being made conditional.
    assert common.CONTAINER_MIN_VERSIONS['pgs-recon'] == '>=2.0.0-alpha.10'


def test_registration_toolkit_is_pinned_for_canonical_orientation():
    # `rt_reorder_texture --orientation canonical`, which stage_finish passes
    # unconditionally, lands in 2.0.0-alpha.3. An older image exits at argument
    # parsing, deep into `finish`.
    assert common.CONTAINER_MIN_VERSIONS['registration-toolkit'] == \
        '>=2.0.0-alpha.3'


@pytest.mark.parametrize('name', [
    'pgs-recon-2.0.0-alpha.10.sif',  # the build pgs-localize lands in; also
                                     # prerelease ordering is numeric, not
                                     # lexical, so this sorts above alpha.9
    'pgs-recon-2.0.0-rc1.sif',
    'pgs-recon-2.0.0.sif',           # the release, whenever it lands
    'pgs-recon-2.1.0.sif',
])
def test_every_build_from_alpha_10_on_qualifies(tmp_path, name):
    # The pin still has to name a prerelease: 2.0.0 is unreleased, and semver
    # sorts all of them below it, so a plain `>=2.0.0` would refuse every
    # container that can run this pipeline.
    root = containers(tmp_path, name)
    assert common.resolve_container('pgs-recon', root).name == name


@pytest.mark.parametrize('name', ['pgs-recon-2.0.0-alpha.1.sif',
                                  'pgs-recon-2.0.0-alpha.2.sif',
                                  'pgs-recon-2.0.0-alpha.3.sif',
                                  'pgs-recon-2.0.0-alpha.4.sif',
                                  'pgs-recon-2.0.0-alpha.5.sif',
                                  'pgs-recon-2.0.0-alpha.6.sif',
                                  'pgs-recon-2.0.0-alpha.7.sif',
                                  'pgs-recon-2.0.0-alpha.8.sif',
                                  'pgs-recon-2.0.0-alpha.9.sif'])
def test_an_earlier_2_0_0_alpha_no_longer_qualifies(tmp_path, name):
    # Each was admitted by the pin that stood here in its day, and each is
    # refused now because the recon chain calls what landed later:
    # `pgs-retexture --capture` against a scan directory for the first two,
    # `--filter-cc-area` for alpha.3, `--decimate-max-error` for alpha.4,
    # `--drop-below-ground` for alpha.5 and `--mvs-coarsen` for alpha.6. Only
    # alpha.4 and alpha.6 fail cheaply -- `calibrate` rejects an unknown flag at
    # argument parsing -- and the rest cost an hour of `finish` first.
    #
    # `alpha.9` joins them for a different reason, and the only one on this list
    # that is not a missing flag: it predates `pgs-localize`, so registration
    # would fall back to nothing -- there is no fallback, the call simply is not
    # there. It is also the only entry whose failure would otherwise be silent,
    # since `pgs-calibrate` still exists in it and still produces a pose.
    root = containers(tmp_path, name)
    with pytest.raises(SystemExit, match='2.0.0'):
        common.resolve_container('pgs-recon', root)


@pytest.mark.parametrize('name', ['pgs-recon-1.9.3.sif',
                                  'pgs-recon-1.8.0-alpha.1.sif'])
def test_no_1_x_build_qualifies(tmp_path, name):
    root = containers(tmp_path, name)
    with pytest.raises(SystemExit, match='2.0.0'):
        common.resolve_container('pgs-recon', root)


def test_the_newest_qualifying_container_wins(tmp_path):
    root = containers(tmp_path, 'pgs-recon-2.0.0-alpha.1.sif',
                      'pgs-recon-2.0.0.sif', 'pgs-recon-2.1.0.sif',
                      'pgs-recon-1.9.3.sif')
    assert common.resolve_container('pgs-recon', root).name == \
        'pgs-recon-2.1.0.sif'


def test_a_too_old_container_is_refused_by_name(tmp_path):
    # The failure an operator actually hits: the .sif copied over from the old
    # cluster. It must be named, or the message sends them looking for a
    # missing file that is right there.
    root = containers(tmp_path, 'pgs-recon-1.9.3.sif')
    with pytest.raises(SystemExit, match='pgs-recon-1.9.3.sif'):
        common.resolve_container('pgs-recon', root)


def test_an_unversioned_container_cannot_satisfy_the_requirement(tmp_path):
    # find_container parses the version out of the filename, so this one is
    # unusable however new it is. Worth its own message: it is a rename, not an
    # upgrade.
    root = containers(tmp_path, 'pgs-recon.sif')
    with pytest.raises(SystemExit, match='no version in its filename'):
        common.resolve_container('pgs-recon', root)


def test_an_absent_container_still_reports_the_glob(tmp_path):
    # submit_uber_pipeline._resolve_stage_container reuses this message as its
    # dry-run warning.
    with pytest.raises(SystemExit, match=r"matching 'pgs-recon\*\.sif'"):
        common.resolve_container('pgs-recon', tmp_path)


def test_containers_with_no_minimum_are_unfiltered(tmp_path):
    root = containers(tmp_path, 'spectral-analysis-0.1.0.sif')
    assert 'spectral-analysis' not in common.CONTAINER_MIN_VERSIONS
    assert common.resolve_container('spectral-analysis', root).name == \
        'spectral-analysis-0.1.0.sif'


# --------------------------------------------------------------------------
# dependencies
# --------------------------------------------------------------------------

def test_dependency_and_or_and_empty():
    assert submit_uber_pipeline._dependency('afterok', ['1', '2']) == [
        '--dependency=afterok:1:2']
    assert submit_uber_pipeline._dependency(
        'afternotok', ['1', '2'], separator='?') == [
        '--dependency=afternotok:1?afternotok:2']
    # Nothing to wait on must produce no flag at all: an empty --dependency=
    # holds the job forever.
    assert submit_uber_pipeline._dependency('afterok', []) == []
    assert submit_uber_pipeline._dependency('afterok', [None]) == []


# --------------------------------------------------------------------------
# the submitted chain
# --------------------------------------------------------------------------

class FakeSubmit:
    """Stands in for the `submit` callable submit_recon_chain() is handed.

    Not sbatch: `submit` owns the dry-run/id-log concern and returns a bare job
    id, where sbatch returns a `(job_id, _)` pair (see conftest.FakeSbatch).
    """

    def __init__(self):
        self.calls = []

    def __call__(self, args):
        self.calls.append(list(args))
        return f'{1000 + len(self.calls)}'

    def by_job_name(self, suffix):
        for args in self.calls:
            if f'--job-name=uber-test-{suffix}' in args:
                return args
        raise AssertionError(f'no job submitted for {suffix}: {self.calls}')


def submit_chain(**overrides):
    fake = FakeSubmit()
    kwargs = dict(
        uber_job_id='uber-test',
        plan=pipeline_recon.recon_stage_plan(),
        recon_args=['-i', '/data/raw', '-n', 'out_name'],
        upstream_deps=['999'],
        cpu_job_args=['-A', 'cpu-acct', '-p', 'cpu-part'],
        gpu_job_args=['-A', 'gpu-acct', '-p', 'gpu-part', '--gres=gpu:1'],
        log_dir=Path('/scratch/herculaneum-processing/logs'),
    )
    kwargs.update(overrides)
    stage_ids, sentinel_id = submit_uber_pipeline.submit_recon_chain(
        fake, **kwargs)
    return fake, stage_ids, sentinel_id


def test_chain_queues_one_job_per_stage_plus_a_sentinel():
    fake, stage_ids, sentinel_id = submit_chain()
    assert list(stage_ids) == list(pipeline_recon.RECON_STAGE_NAMES)
    assert len(fake.calls) == len(pipeline_recon.RECON_STAGES) + 1
    assert sentinel_id == f'{1000 + len(fake.calls)}'


def test_each_stage_job_runs_its_own_stage():
    fake, _ids, _sentinel = submit_chain()
    for name in pipeline_recon.RECON_STAGE_NAMES:
        args = fake.by_job_name(f'recon-{name}')
        assert args[args.index('--stage') + 1] == name
        # sbatch options first, then the script and its own arguments
        assert args.index('pipeline_recon.py') < args.index('--stage')
        # every stage gets the same command line apart from --stage
        assert args[-4:] == ['-i', '/data/raw', '-n', 'out_name']


def test_stages_are_chained_in_order_behind_the_upstream_dependency():
    fake, stage_ids, _sentinel = submit_chain()
    assert ('--dependency=afterok:999'
            in fake.by_job_name('recon-calibrate'))
    previous = None
    for name in pipeline_recon.RECON_STAGE_NAMES:
        if previous is not None:
            assert (f'--dependency=afterok:{stage_ids[previous]}'
                    in fake.by_job_name(f'recon-{name}'))
        previous = name


def test_first_stage_has_no_dependency_when_nothing_is_upstream():
    fake, _ids, _sentinel = submit_chain(upstream_deps=[])
    assert not [a for a in fake.by_job_name('recon-calibrate')
                if a.startswith('--dependency')]


def test_each_stage_asks_for_its_own_resources():
    fake, _ids, _sentinel = submit_chain()
    for stage in pipeline_recon.RECON_STAGES:
        args = fake.by_job_name(f'recon-{stage.name}')
        assert f'--cpus-per-task={stage.cpus}' in args
        assert f'--mem={stage.mem}' in args
        assert f'--time={stage.time}' in args


def test_only_the_gpu_stages_get_the_gpu_allocation():
    fake, _ids, _sentinel = submit_chain()
    for stage in pipeline_recon.RECON_STAGES:
        args = fake.by_job_name(f'recon-{stage.name}')
        if stage.gpu:
            assert '--gres=gpu:1' in args and 'gpu-acct' in args
        else:
            assert '--gres=gpu:1' not in args and 'cpu-acct' in args


def test_no_densify_job_is_queued_when_densify_is_off():
    fake, stage_ids, _sentinel = submit_chain(
        plan=pipeline_recon.recon_stage_plan(mvs_densify=False))
    assert list(stage_ids) == ['calibrate', 'reconstruct', 'refine',
                               'finish']
    # Four stage jobs plus the failure sentinel.
    assert len(fake.calls) == 5
    # The stage after the hole waits on the one before it, not on nothing.
    assert ('--dependency=afterok:' + stage_ids['calibrate']
            in fake.by_job_name('recon-reconstruct'))


def test_stage_jobs_send_no_mail_and_the_sentinel_sends_one():
    fake, _ids, _sentinel = submit_chain()
    for stage in pipeline_recon.RECON_STAGES:
        args = fake.by_job_name(f'recon-{stage.name}')
        assert not [a for a in args if a.startswith('--mail-type')]
    assert '--mail-type=FAIL,REQUEUE' in fake.by_job_name('recon-failed')


def test_sentinel_fires_if_any_stage_fails_and_deletes_itself_otherwise():
    fake, stage_ids, _sentinel = submit_chain()
    args = fake.by_job_name('recon-failed')
    expected = '?'.join(f'afternotok:{i}' for i in stage_ids.values())
    assert f'--dependency={expected}' in args
    assert '--kill-on-invalid-dep=yes' in args
    # It exists to post the failure nothing else survived to post.
    i = args.index('hercdb_status.py')
    assert args[i:i + 3] == ['hercdb_status.py', 'PGS', 'failed']
    # ...but not to overwrite one a stage did survive to post. Now that the
    # recon stages record which of them failed (pipeline_recon's `label=`),
    # there is a specific note here worth protecting.
    assert '--if-unreported' in args
    assert 'hard kill' in args[args.index('--notes') + 1]


def test_the_chain_can_leave_the_sentinel_to_its_caller():
    # A recon-only submitter's staging and archive transfers report PGS too, so
    # its stage is wider than this chain and its sentinel has to cover jobs that
    # do not exist yet when this returns.
    fake, stage_ids, sentinel = submit_chain(sentinel=False)
    assert sentinel is None
    assert list(stage_ids) == list(pipeline_recon.RECON_STAGE_NAMES)
    assert len(fake.calls) == len(pipeline_recon.RECON_STAGES)
    assert not [a for args in fake.calls for a in args
                if a.startswith('--job-name=uber-test-recon-failed')]


def test_every_job_carries_the_uber_job_id():
    fake, _ids, _sentinel = submit_chain()
    for args in fake.calls:
        assert '--export=ALL,UBER_JOB_ID=uber-test' in args


def test_the_interrupted_batch_message_cancels_by_job_id_log(capsys):
    # Not `scancel --name=<uber job id>`: --name matches exactly, every job is
    # named `<uber job id>-<something>`, and scancel exits 0 saying nothing when
    # it matches nothing -- so that advice reads as success and cancels no part
    # of the batch it was printed about.
    submit_uber_pipeline.report_interrupted_batch(
        1, 3, Path('/scratch/herculaneum-processing/shared'))
    out = capsys.readouterr().out
    assert 'Stopped after 1 of 3' in out
    assert '--name' not in out
    assert 'scancel $(cat' in out
    assert '.id)' in out


# --------------------------------------------------------------------------
# step guards
# --------------------------------------------------------------------------

class FakeJob:
    """The fields the step guards and publish() read off a ReconJob.

    `args.publish` is what --no-publish sets; it defaults to a publishing run,
    which is what every test but the --no-publish one wants.
    """

    def __init__(self, working_dir, publish=True):
        self.working_dir = working_dir
        self.args = SimpleNamespace(publish=publish)


def test_a_step_is_skipped_only_once_it_records_finishing(tmp_path, caplog):
    # The whole point: a directory left half-written by a killed job is present
    # and non-empty, so an existence check alone would skip the conversion and
    # reconstruct from whatever subset of the images landed.
    job = FakeJob(tmp_path)
    jpg = tmp_path / 'jpg'
    jpg.mkdir()
    (jpg / 'partial.jpg').touch()
    logger = logging.getLogger('test-recon-guards')

    assert not pipeline_recon._done(logger, job, 'raw image conversion', jpg)
    pipeline_recon._mark_done(job, jpg)
    assert pipeline_recon._done(logger, job, 'raw image conversion', jpg)


def test_a_marked_step_still_re_runs_when_its_output_is_gone(tmp_path):
    # Deleting an artifact by hand must re-run its step, not be assumed intact.
    job = FakeJob(tmp_path)
    mesh = tmp_path / 'run_final.obj'
    mesh.touch()
    pipeline_recon._mark_done(job, mesh)
    assert pipeline_recon._done(logging.getLogger('t'), job, 'reorder', mesh)
    mesh.unlink()
    assert not pipeline_recon._done(logging.getLogger('t'), job, 'reorder', mesh)


def test_markers_are_named_per_step_and_do_not_collide(tmp_path):
    job = FakeJob(tmp_path)
    a, b = tmp_path / 'jpg', tmp_path / 'jpg_ir940'
    for d in (a, b):
        d.mkdir()
        (d / 'x.jpg').touch()
    pipeline_recon._mark_done(job, a)
    logger = logging.getLogger('t')
    assert pipeline_recon._done(logger, job, 'primary', a)
    assert not pipeline_recon._done(logger, job, 'ir940', b)


def test_clear_removes_a_stale_directory_or_file(tmp_path):
    d = tmp_path / 'jpg'
    d.mkdir()
    (d / 'partial.jpg').touch()
    pipeline_recon._clear(d)
    assert not d.exists()

    f = tmp_path / 'mesh.obj'
    f.touch()
    pipeline_recon._clear(f)
    assert not f.exists()
    # Absent is the state it is aiming for, so it is not an error to be there.
    pipeline_recon._clear(tmp_path / 'never-existed')


def test_the_markers_are_kept_out_of_the_published_dataset(tmp_path,
                                                           monkeypatch):
    # publish() rsyncs the working dir wholesale; the markers are scaffolding.
    working, processed = tmp_path / 'work', tmp_path / 'processed'
    working.mkdir()

    calls = []
    monkeypatch.setattr(common, 'local_run', lambda cmd: calls.append(cmd))

    job = FakeJob(working)
    job.processed_dir = processed
    pipeline_recon.publish(job, logging.getLogger('t'))

    assert len(calls) == 1
    rsync = calls[0]
    assert rsync[:3] == ['rsync', '-a', '--remove-source-files']
    assert '--exclude' in rsync
    assert rsync[rsync.index('--exclude') + 1] == f'/{pipeline_recon.STEPS_DIR}/'
    # ...and the destination is created, so the rsync has somewhere to land.
    assert processed.is_dir()


def test_no_publish_leaves_the_whole_working_directory_where_it_is(tmp_path,
                                                                   monkeypatch,
                                                                   caplog):
    # The debugging path: the dataset is finished (its record is already
    # `complete` by the time publish() is called), it just doesn't go anywhere.
    # Nothing is copied, nothing is deleted, and the processed dir is not even
    # created -- an empty directory there would read as a half-published run.
    working, processed = tmp_path / 'work', tmp_path / 'processed'
    working.mkdir()
    (working / 'mesh.obj').touch()

    calls = []
    monkeypatch.setattr(common, 'local_run', lambda cmd: calls.append(cmd))

    job = FakeJob(working, publish=False)
    job.processed_dir = processed
    with caplog.at_level(logging.INFO):
        pipeline_recon.publish(job, logging.getLogger('t'))

    assert calls == []
    assert (working / 'mesh.obj').exists()
    assert not processed.exists()
    assert '--no-publish' in caplog.text


# --------------------------------------------------------------------------
# the dataset record's stage list
# --------------------------------------------------------------------------

def test_re_running_the_first_stage_appends_rather_than_starting_over(tmp_path):
    # A resubmitted calibrate must not rebuild the record: the stage list is how
    # an operator sees why the attempt before it died, and rebuilding deletes
    # exactly that. Every other stage already appended.
    import metadata as pipeline_meta

    existing = pipeline_meta.initial_metadata(
        dataset_type='pgs_processed', pipeline_name='pipeline_recon',
        parents=[], sample={}, containers=[], processing_params={},
        invocation_argv=['pipeline_recon.py', '--stage', 'calibrate'],
        invocation_explicit=[], overrides=[], slurm_job_id='1',
        slurm_node='node1', uber_job_id='uber-test',
        stage=pipeline_recon.FIRST_STAGE)
    # The first attempt died without running Python again: entry left open.
    assert existing['environment']['stages'][0]['finished'] is None
    pipeline_meta.write_metadata(tmp_path, existing)

    first = pipeline_recon.RECON_STAGES[0]
    got = pipeline_recon.begin_stage(FakeJob(tmp_path), first,
                                     logging.getLogger('t'))

    assert got['uuid'] == existing['uuid']
    stages = got['environment']['stages']
    assert len(stages) == 2
    assert [e['stage'] for e in stages] == [first.name, first.name]
    assert stages[0]['finished'] is None      # the failed attempt, preserved
    assert stages[1]['finished'] is None      # this one, still open


def test_a_later_stage_with_no_record_says_its_predecessor_never_wrote_one(
        tmp_path):
    densify = pipeline_recon.RECON_STAGES[1]
    with pytest.raises(FileNotFoundError, match='previous stage'):
        pipeline_recon.begin_stage(FakeJob(tmp_path), densify,
                                  logging.getLogger('t'))
