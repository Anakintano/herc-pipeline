"""Tests for the raw spectral dataset pre-flight.

`common.spectral_input_problem()` is what stops `pipeline_spectral.py` paying for
a normalize pass and four enhancement passes before discovering, at its very last
step, that the dataset has no RGB composite. The value of the check is entirely
in *when* it fires, so these pin the cases it must catch -- and, just as
important, the one it must not.

Skipped when the pipeline extra isn't installed, since `common` imports
educelab-hpc.
"""
import pytest

pytestmark = pytest.mark.pipeline

try:
    from common import (METADATA_FILENAME, REL_SPEC_FLATTENED_DIR,
                        REL_SPEC_RGB_DIR, spectral_input_problem)
except ImportError as e:  # pragma: no cover - depends on the installed extras
    pytest.skip(f'pipeline dependencies not installed: {e}',
                allow_module_level=True)

# The wavelengths pipeline_spectral.py globs for (its IR_INPUT_GLOBS). Restated
# rather than imported: importing the stage script would drag in a cluster
# profile and educelab.hpc.lmod at collection time, and the helper takes the
# globs as a parameter precisely so it never depends on that module.
IR_GLOBS = ['*MB940IR_015_F.tif', '*M1050IR_016_F.tif']


def make_dataset(root, ir_files=('x_MB940IR_015_F.tif',), rgb_files=('y_PSC.tif',),
                 other_flattened=(), flattened=True, processed=True,
                 metadata=True):
    """A raw spectral dataset directory, valid unless a knob says otherwise."""
    root.mkdir(parents=True, exist_ok=True)
    if flattened:
        d = root / REL_SPEC_FLATTENED_DIR
        d.mkdir(parents=True)
        for name in (*ir_files, *other_flattened):
            (d / name).touch()
    if processed:
        d = root / REL_SPEC_RGB_DIR
        d.mkdir(parents=True)
        for name in rgb_files:
            (d / name).touch()
    if metadata:
        (root / METADATA_FILENAME).touch()
    return root


def test_valid_dataset_has_no_problem(tmp_path):
    assert spectral_input_problem(make_dataset(tmp_path), IR_GLOBS) is None


def test_accepts_either_ir_wavelength(tmp_path):
    """Both globs are inputs to every pass; one match is enough to proceed."""
    ds = make_dataset(tmp_path, ir_files=('scan_M1050IR_016_F.tif',))
    assert spectral_input_problem(ds, IR_GLOBS) is None


def test_two_rgb_composites_is_not_a_problem(tmp_path):
    """Behaviour preservation, not an oversight.

    pipeline_spectral.py logs an error and proceeds with the first match
    (`:220-222`). Turning that into a hard failure is a separate decision, and
    making it here would silently reject datasets that process fine today.
    """
    ds = make_dataset(tmp_path, rgb_files=('a_PSC.tif', 'b_PSC.tif'))
    assert spectral_input_problem(ds, IR_GLOBS) is None


def test_missing_flattened_dir(tmp_path):
    ds = make_dataset(tmp_path, flattened=False)
    problem = spectral_input_problem(ds, IR_GLOBS)
    assert problem is not None
    assert 'Flattened' in problem


def test_empty_flattened_dir(tmp_path):
    ds = make_dataset(tmp_path, ir_files=())
    problem = spectral_input_problem(ds, IR_GLOBS)
    assert problem is not None
    assert 'empty' in problem


def test_flattened_without_ir_wavelengths(tmp_path):
    """Populated, but with nothing the enhancement passes can consume.

    Distinct from the empty case: the normalize pass would succeed and E1-E4
    would then run on an empty input list, which is the failure this check is
    furthest ahead of.
    """
    ds = make_dataset(tmp_path, ir_files=(), other_flattened=('visible_R_001.tif',))
    problem = spectral_input_problem(ds, IR_GLOBS)
    assert problem is not None
    assert 'IR wavelength' in problem


def test_missing_processed_dir(tmp_path):
    ds = make_dataset(tmp_path, processed=False)
    problem = spectral_input_problem(ds, IR_GLOBS)
    assert problem is not None
    assert str(REL_SPEC_RGB_DIR) in problem


def test_no_rgb_composite(tmp_path):
    """The case that motivates the whole check: everything else is fine."""
    ds = make_dataset(tmp_path, rgb_files=('thumbnail.png',))
    problem = spectral_input_problem(ds, IR_GLOBS)
    assert problem is not None
    assert '_PSC.tif' in problem


def test_missing_metadata_json(tmp_path):
    """`metadata.read_parent_metadata()` raises rather than degrading.

    It is called one line after the working directory is created, so without
    this check the failure is an unhandled traceback plus a stray working dir --
    which reads like a pipeline bug rather than the data-repair job it is.
    """
    ds = make_dataset(tmp_path, metadata=False)
    problem = spectral_input_problem(ds, IR_GLOBS)
    assert problem is not None
    assert METADATA_FILENAME in problem


def test_problem_names_the_dataset(tmp_path):
    """The reason goes to a log and to hercdb `notes`; it has to be self-locating."""
    ds = make_dataset(tmp_path / 'PHerc0037Cr02', flattened=False)
    problem = spectral_input_problem(ds, IR_GLOBS)
    assert 'PHerc0037Cr02' in problem


def test_accepts_a_string_path(tmp_path):
    """Callers hand this whatever they have; --input-dir arrives as a str."""
    assert spectral_input_problem(str(make_dataset(tmp_path)), IR_GLOBS) is None
