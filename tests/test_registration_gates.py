"""Tests for how `pipeline_registration` reads pgs-localize's QA report.

The report is the gate surface, and that is the whole point of these tests. A
failing gate **warns and still exits 0** -- deliberately, matching pgs-decimate's
`budget_exceeded` -- so a run that solved a wrong camera is indistinguishable
from a good one by exit status alone. If this pipeline ever stops reading the
report, it silently regains exactly the failure mode the change was made to
remove: the old sparse path produced a pose on all twelve measured datasets,
passed its own validation on all twelve, and was wrong on six.

Two rows carry most of the weight:

- **`unset` is not a pass.** The standoff row reads `unset` whenever no expected
  distance was supplied, which is a mistake in *this* file rather than a fact
  about the sample -- so it is distinguished from a data failure and reported as
  a configuration error.
- **standoff is the only gate independent of the correspondence set.** A frame
  error and a degenerate focal both leave a bit-identical clean residual (a 180
  degree frame error in the source work posted the same 1.741 px held-out rms
  either way), so every other row passes while the camera is wrong.

`pipeline_registration` imports `educelab.hpc` at module scope, hence the
`pipeline` marker -- and the module-level skip below, which the marker does not
replace: `-m "not pipeline"` deselects *after* collection, and collection has
already run this import. Without the guard the copytool CI job, which installs
no pipeline extra, fails collection instead of deselecting.
"""
import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.pipeline

try:
    import pipeline_registration as reg
except ImportError as e:  # pragma: no cover - depends on the installed extras
    pytest.skip(f'pipeline dependencies not installed: {e}',
                allow_module_level=True)


def report(gates=None, **overrides) -> dict:
    """A report shaped like a passing solve, with `gates` swapped in."""
    data = {
        'backend': 'render-and-match',
        'k_source': 'camera-file',
        'prior_source': 'camera',
        'matches': {'similarity_inliers': 4427, 'similarity_scale': 1.0059},
        'solve': {'n_inliers': 4384, 'passes': 1,
                  'inlier_spread_px_x': 5617.8, 'inlier_spread_px_y': 3696.6},
        'heldout': {'rms_px': 1.601, 'p99_px': 4.140, 'bias_px': 0.295},
        'pose': {'standoff_cm': 153.225},
        'gates': gates if gates is not None else {
            'rms': 'pass', 'p99': 'pass', 'bias': 'pass',
            'inliers': 'pass', 'standoff': 'pass', 'worst': 'pass'},
    }
    data.update(overrides)
    return data


class TestGates:
    def test_all_pass_continues(self, caplog):
        reg.check_localize_gates(report(), _logger(caplog), False)

    def test_review_warns_but_continues(self, caplog):
        """A review row is a dataset worth looking at, not one known to be bad.

        The thresholds sit at roughly 1.5x the worst of twelve measured datasets,
        so stopping on review would stop on datasets that are merely unusual.
        """
        gates = {'rms': 'review', 'p99': 'pass', 'bias': 'pass',
                 'inliers': 'pass', 'standoff': 'pass', 'worst': 'review'}
        reg.check_localize_gates(report(gates), _logger(caplog), False)
        assert 'rms' in caplog.text

    def test_failed_gate_exits(self, caplog):
        gates = {'rms': 'fail', 'p99': 'pass', 'bias': 'fail',
                 'inliers': 'pass', 'standoff': 'pass', 'worst': 'fail'}
        with pytest.raises(SystemExit) as e:
            reg.check_localize_gates(report(gates), _logger(caplog), False)
        assert e.value.code == 1
        # Both failed rows named: which gate failed is what says whether to look
        # at the sample, the rig, or this file.
        assert 'rms' in caplog.text and 'bias' in caplog.text

    def test_allow_gate_failure_continues(self, caplog):
        gates = {'rms': 'fail', 'p99': 'pass', 'bias': 'pass',
                 'inliers': 'pass', 'standoff': 'pass', 'worst': 'fail'}
        reg.check_localize_gates(report(gates), _logger(caplog), True)
        assert 'Continuing anyway' in caplog.text

    def test_unset_standoff_is_a_configuration_error(self, caplog):
        """Every other row passing is exactly the state this catches.

        An unset standoff means the pipeline supplied no expected distance. The
        residual gates cannot see a frame error, so this combination is what a
        silently wrong camera looks like.
        """
        gates = {'rms': 'pass', 'p99': 'pass', 'bias': 'pass',
                 'inliers': 'pass', 'standoff': 'unset', 'worst': 'pass'}
        with pytest.raises(SystemExit) as e:
            reg.check_localize_gates(report(gates), _logger(caplog), False)
        assert e.value.code == 1
        assert 'configuration error' in caplog.text

    def test_unset_standoff_ignores_allow_gate_failure(self, caplog):
        """--allow-gate-failure waives a *result*, not a mistake in this file.

        It exists to let someone inspect a known-bad solve. An unset standoff is
        not a solve anyone judged, so there is nothing to waive.
        """
        gates = {'rms': 'pass', 'p99': 'pass', 'bias': 'pass',
                 'inliers': 'pass', 'standoff': 'unset', 'worst': 'pass'}
        with pytest.raises(SystemExit):
            reg.check_localize_gates(report(gates), _logger(caplog), True)

    def test_missing_gates_block_exits(self, caplog):
        """An unjudged solve is not a passing one."""
        with pytest.raises(SystemExit):
            reg.check_localize_gates(report(gates={}), _logger(caplog), False)

    def test_worst_alone_does_not_fail(self, caplog):
        """`worst` is a summary of the other rows, not a row of its own.

        Reading it as one would report a gate named `worst` that nobody can act
        on, and would double-count the row that actually failed.
        """
        gates = {'rms': 'pass', 'p99': 'pass', 'bias': 'pass',
                 'inliers': 'pass', 'standoff': 'pass', 'worst': 'pass'}
        reg.check_localize_gates(report(gates), _logger(caplog), False)


class TestReport:
    def test_missing_report_exits(self, tmp_path, caplog):
        with pytest.raises(SystemExit) as e:
            reg.read_localize_report(tmp_path / 'absent.json', _logger(caplog))
        assert e.value.code == 1

    def test_malformed_report_exits(self, tmp_path, caplog):
        path = tmp_path / 'report.json'
        path.write_text('{not json')
        with pytest.raises(SystemExit):
            reg.read_localize_report(path, _logger(caplog))

    def test_roundtrip(self, tmp_path, caplog):
        path = tmp_path / 'report.json'
        path.write_text(json.dumps(report()))
        assert reg.read_localize_report(path, _logger(caplog)) == report()


class TestMeasurements:
    def test_lifts_the_fit_statistics(self):
        m = reg.measure_localization(report())
        assert m['localize_heldout_rms_px'] == 1.601
        assert m['localize_n_inliers'] == 4384
        assert m['object_standoff_cm'] == 153.225
        assert m['localize_backend'] == 'render-and-match'
        assert m['localize_gate_worst'] == 'pass'

    def test_survives_a_truncated_report(self):
        """A solve that stopped early still writes a report.

        `measure_localization` runs before `check_localize_gates` gets to explain
        what went wrong, so it must not be what raises first.
        """
        m = reg.measure_localization({'gates': {'worst': 'fail'}})
        assert m['localize_gate_worst'] == 'fail'
        assert m['localize_heldout_rms_px'] is None

    def test_nones_are_dropped_by_record_measurements(self):
        """A missing measurement is not a measured zero.

        `record_measurements` drops Nones, so a truncated report leaves the keys
        out of the dataset record rather than recording a 0 px rms -- which would
        aggregate over a batch as the best registration in the corpus.
        """
        import metadata as pipeline_meta
        metadata = {'measurements': {}}
        pipeline_meta.record_measurements(
            metadata, reg.measure_localization({'gates': {'worst': 'fail'}}))
        assert 'localize_heldout_rms_px' not in metadata['measurements']
        assert metadata['measurements']['localize_gate_worst'] == 'fail'


class TestCameraAsset:
    """The bundled camera file is the intrinsic every registration rests on.

    All three read the *master* copy in this repo, which is what gets deployed to
    a cluster's configs dir and what a change to the measured rig edits. The path
    a queued job actually reads (`SPECTRAL_CAMERA_FILE`) is under that cluster's
    configs dir and does not exist here.
    """

    def test_bundled_camera_file_exists(self):
        assert reg.BUNDLED_SPECTRAL_CAMERA_FILE.exists()

    def test_camera_file_carries_k_and_a_prior_pose(self):
        """Mesh-only mode has no sparse resection to fall back on for a prior.

        With neither K nor a prior, DLT estimated a focal of 35954 against a true
        21700 and put the camera at 239.5 cm against a true 153.2 -- while posting
        a 1.768 px held-out rms that passed the rms, p99 and bias gates.
        """
        keys = {}
        for line in reg.BUNDLED_SPECTRAL_CAMERA_FILE.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            name, _, value = line.partition(' ')
            keys[name] = value.strip()
        assert {'fx', 'fy', 'cx', 'cy', 'width', 'height', 'pose'} <= keys.keys()
        assert len(keys['pose'].split()) == 16

    def test_expected_standoff_matches_the_prior_pose(self):
        """The gate's expected standoff restates the prior pose's t_z.

        pgs-localize takes the two separately, so nothing upstream stops them
        drifting apart. The pose line is world-to-camera, so its translation is
        `t` and not the camera centre -- t_z is the standoff directly.
        """
        pose = None
        for line in reg.BUNDLED_SPECTRAL_CAMERA_FILE.read_text().splitlines():
            if line.strip().startswith('pose '):
                pose = [float(v) for v in line.split()[1:]]
        assert pose is not None
        t_z = pose[11]
        assert abs(t_z - reg.DEFAULT_EXPECTED_STANDOFF) < \
            reg.DEFAULT_STANDOFF_TOLERANCE


class TestUntestedGeometry:
    """A failed standoff row outside the validated mesh geometry is a review.

    The expectation is a fixed 154.2 cm while the scene origin is the mesh's own
    OBB centre, so a sample much taller than the twelve it was validated on moves
    the solved standoff for a reason that is not a fault. Nothing in the corpus
    bounds that regime -- mesh Z extent spans only 1.59-3.80 cm there -- so the
    row is reported rather than used to kill the job.
    """

    GATES = {'rms': 'pass', 'p99': 'pass', 'bias': 'pass',
             'inliers': 'pass', 'standoff': 'fail', 'worst': 'fail'}

    def test_tall_mesh_downgrades_standoff_to_review(self, caplog):
        reg.check_localize_gates(report(self.GATES), _logger(caplog), False,
                                 z_extent=9.0)
        assert 'downgraded to review' in caplog.text

    def test_in_range_mesh_still_fails(self, caplog):
        with pytest.raises(SystemExit):
            reg.check_localize_gates(report(self.GATES), _logger(caplog), False,
                                     z_extent=2.6)

    def test_unmeasured_extent_still_fails(self, caplog):
        """A mesh we could not measure must not become a free pass."""
        with pytest.raises(SystemExit):
            reg.check_localize_gates(report(self.GATES), _logger(caplog), False,
                                     z_extent=None)

    def test_other_rows_are_not_downgraded(self, caplog):
        """Only standoff depends on the scene origin; the residual rows do not."""
        gates = dict(self.GATES, standoff='pass', rms='fail')
        with pytest.raises(SystemExit):
            reg.check_localize_gates(report(gates), _logger(caplog), False,
                                     z_extent=9.0)

    def test_extent_is_recorded(self):
        assert reg.measure_localization(report(), 2.293)['mesh_z_extent_cm'] \
            == 2.293

    def test_corpus_range_is_inside_the_validated_window(self):
        lo, hi = reg.VALIDATED_MESH_Z_EXTENT_CM
        assert lo <= 1.5885 and hi >= 3.8009


class TestMeshZExtent:
    def test_measures_the_z_range(self, tmp_path, caplog):
        obj = tmp_path / 'm.obj'
        obj.write_text('v 0 0 -1.5\nvn 0 0 1\nv 1 1 2.3\nf 1 2 3\n')
        assert reg.mesh_z_extent(obj, _logger(caplog)) == pytest.approx(3.8)

    def test_missing_file_is_none(self, tmp_path, caplog):
        assert reg.mesh_z_extent(tmp_path / 'nope.obj', _logger(caplog)) is None

    def test_no_vertices_is_none(self, tmp_path, caplog):
        obj = tmp_path / 'm.obj'
        obj.write_text('# empty\n')
        assert reg.mesh_z_extent(obj, _logger(caplog)) is None


def _logger(caplog):
    """A real logger with caplog capturing at WARNING and above."""
    import logging
    caplog.set_level(logging.INFO)
    return logging.getLogger('pipeline-register-test')
