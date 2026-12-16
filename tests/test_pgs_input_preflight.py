"""Tests for the raw PGS dataset pre-flight.

`common.pgs_input_problem()` is what turns two data-repair jobs into one-line
messages instead of allocation spent to discover them: a dataset with no
`metadata.json` otherwise raises `FileNotFoundError` out of
`read_parent_metadata()` a line after the working directory is created, and one
with no raw images pays for a whole `pgs-convert` run first. As with the
spectral pre-flight, the value is entirely in *when* it fires, so these pin the
cases it must catch and the ones it must not.

Skipped when the pipeline extra isn't installed, since `common` imports
educelab-hpc.
"""
import pytest

pytestmark = pytest.mark.pipeline

try:
    from common import METADATA_FILENAME, pgs_input_problem
except ImportError as e:  # pragma: no cover - depends on the installed extras
    pytest.skip(f'pipeline dependencies not installed: {e}',
                allow_module_level=True)

# pipeline_recon.py's RAW_INPUT_GLOBS. Restated rather than imported for the same
# reason the spectral suite restates its wavelengths: importing the stage script
# would drag in a cluster profile and educelab.hpc.lmod at collection time, and
# the helper takes the globs as a parameter precisely so it never depends on
# that module. A daily is a flat directory of
# `<dataset>_<filter>_<index>_<exposure>.tif` beside its metadata.json.
RAW_GLOBS = ['*.tif']


def make_dataset(root, raw_files=('scan_0001.tif',), metadata=True):
    """A raw PGS dataset directory, valid unless a knob says otherwise."""
    root.mkdir(parents=True, exist_ok=True)
    for name in raw_files:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).touch()
    if metadata:
        (root / METADATA_FILENAME).touch()
    return root


def test_valid_dataset_has_no_problem(tmp_path):
    assert pgs_input_problem(make_dataset(tmp_path), RAW_GLOBS) is None


def test_missing_directory_says_so_rather_than_blaming_metadata(tmp_path):
    """The commonest unattended case: the staging transfer never ran.

    This is the one reproduced on ECC 2026-08-25 -- with staging disabled,
    `calibrate` reported `FileNotFoundError: Parent metadata not found at
    <dir>/metadata.json`, which reads like a corrupt dataset rather than an
    absent one. Naming the directory is the whole point of the check.
    """
    problem = pgs_input_problem(tmp_path / 'never-staged', RAW_GLOBS)
    assert problem is not None
    assert 'no such dataset directory' in problem
    assert METADATA_FILENAME not in problem


def test_missing_metadata_is_caught(tmp_path):
    ds = make_dataset(tmp_path, metadata=False)
    problem = pgs_input_problem(ds, RAW_GLOBS)
    assert problem is not None
    assert METADATA_FILENAME in problem


def test_no_raw_images_is_caught(tmp_path):
    ds = make_dataset(tmp_path, raw_files=())
    problem = pgs_input_problem(ds, RAW_GLOBS)
    assert problem is not None
    assert 'raw image pattern' in problem


def test_wrong_raw_extension_is_caught(tmp_path):
    """A directory full of the wrong files is not a usable dataset."""
    ds = make_dataset(tmp_path, raw_files=('notes.txt', 'preview.jpg'))
    problem = pgs_input_problem(ds, RAW_GLOBS)
    assert problem is not None
    assert 'raw image pattern' in problem


def test_any_one_glob_matching_is_enough(tmp_path):
    ds = make_dataset(tmp_path, raw_files=('scan_0001.cr2',))
    assert pgs_input_problem(ds, ['*.tif', '*.cr2']) is None


def test_recursive_globs_are_supported(tmp_path):
    """Callers whose raws sit in subdirectories pass a recursive pattern.

    The globs are a parameter rather than a constant partly for this: nothing
    here assumes the raw images are at the top level of the dataset.
    """
    ds = make_dataset(tmp_path, raw_files=('filter_0/scan_0001.tif',))
    assert pgs_input_problem(ds, ['*.tif']) is not None
    assert pgs_input_problem(ds, ['**/*.tif']) is None


def test_metadata_is_reported_before_missing_raws(tmp_path):
    """First problem, not all of them -- and this is the likelier repair."""
    ds = make_dataset(tmp_path, raw_files=(), metadata=False)
    assert METADATA_FILENAME in pgs_input_problem(ds, RAW_GLOBS)


def test_accepts_a_string_path(tmp_path):
    assert pgs_input_problem(str(make_dataset(tmp_path)), RAW_GLOBS) is None
