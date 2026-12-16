"""Tests for the scratch cleanup (`delete_paths` and its script).

This is the one job in the system whose whole purpose is deleting, so most of
these pin what it *refuses* to do: paths outside the data root, parents of real
datasets, and -- structurally -- any contact with hercdb.

Skipped when the pipeline extra isn't installed, since it imports educelab-hpc.
"""
import ast
import logging
from pathlib import Path

import pytest

pytestmark = pytest.mark.pipeline

from conftest import make_layout

try:
    import pipeline_cleanup
except ImportError as e:  # pragma: no cover - depends on the installed extras
    pytest.skip(f'pipeline dependencies not installed: {e}',
                allow_module_level=True)


@pytest.fixture
def layout(tmp_path, monkeypatch):
    """A Layout rooted in tmp_path, installed as the module's own."""
    lo = make_layout(tmp_path)
    monkeypatch.setattr(pipeline_cleanup, 'load_profile', lambda: lo.profile)
    lo.data_dir.mkdir(parents=True, exist_ok=True)
    return lo


def make_dataset(data_dir, rel='Dailies/20230222/ds_x', files=('a.tif',),
                 size=100):
    d = data_dir / rel
    d.mkdir(parents=True, exist_ok=True)
    for name in files:
        (d / name).write_bytes(b'x' * size)
    return d


def run(argv, monkeypatch):
    monkeypatch.setattr('sys.argv', ['pipeline_cleanup.py', *argv])
    pipeline_cleanup.main()


# --------------------------------------------------------------------------
# the guard
# --------------------------------------------------------------------------

def test_resolves_a_normal_path(layout):
    make_dataset(layout.data_dir)
    target = pipeline_cleanup.resolve_target('Dailies/20230222/ds_x',
                                             layout.data_dir)
    assert target == (layout.data_dir / 'Dailies/20230222/ds_x').resolve()


@pytest.mark.parametrize('rel', ['/etc', '/'])
def test_absolute_paths_are_refused(layout, rel):
    with pytest.raises(ValueError, match='must be relative'):
        pipeline_cleanup.resolve_target(rel, layout.data_dir)


def test_dotdot_out_of_the_tree_is_refused(layout):
    with pytest.raises(ValueError, match='outside the data root'):
        pipeline_cleanup.resolve_target('Dailies/../../elsewhere',
                                        layout.data_dir)


def test_symlink_out_of_the_tree_is_refused(layout, tmp_path):
    """Resolved before checking, so a symlinked dataset cannot smuggle a path."""
    outside = tmp_path / 'elsewhere'
    outside.mkdir()
    link_parent = layout.data_dir / 'Dailies' / '20230222'
    link_parent.mkdir(parents=True)
    (link_parent / 'sneaky').symlink_to(outside)
    with pytest.raises(ValueError, match='outside the data root'):
        pipeline_cleanup.resolve_target('Dailies/20230222/sneaky',
                                        layout.data_dir)


@pytest.mark.parametrize('rel', ['Dailies', 'Processed', '.'])
def test_parents_of_datasets_are_refused(layout, rel):
    """"Never a glob, never a parent" -- MIN_DEPTH makes it structural."""
    with pytest.raises(ValueError, match='refusing to delete a parent'):
        pipeline_cleanup.resolve_target(rel, layout.data_dir)


def test_a_bad_path_deletes_nothing_at_all(layout, monkeypatch):
    """Every path is vetted before any is removed."""
    good = make_dataset(layout.data_dir)
    with pytest.raises(SystemExit) as e:
        run(['Dailies/20230222/ds_x', 'Dailies'], monkeypatch)
    assert e.value.code == 1
    assert good.exists()


# --------------------------------------------------------------------------
# deleting
# --------------------------------------------------------------------------

def test_removes_a_dataset_and_reports_its_size(layout, monkeypatch):
    ds = make_dataset(layout.data_dir, files=('a.tif', 'b.tif'), size=50)
    run(['Dailies/20230222/ds_x'], monkeypatch)
    assert not ds.exists()


def test_missing_path_is_not_an_error(layout, monkeypatch):
    """A half-finished cleanup is re-run by hand; the re-run must not fail."""
    run(['Dailies/20230222/never-existed'], monkeypatch)


def test_dry_run_deletes_nothing(layout, monkeypatch):
    ds = make_dataset(layout.data_dir)
    run(['-n', 'Dailies/20230222/ds_x'], monkeypatch)
    assert ds.exists()


def test_a_failed_delete_exits_nonzero_and_keeps_going(layout, monkeypatch):
    first = make_dataset(layout.data_dir, rel='Dailies/20230222/ds_a')
    second = make_dataset(layout.data_dir, rel='Dailies/20230222/ds_b')
    real_remove = pipeline_cleanup.remove

    def flaky(target, logger):
        if target.name == 'ds_a':
            raise OSError('lustre said no')
        return real_remove(target, logger)

    monkeypatch.setattr(pipeline_cleanup, 'remove', flaky)
    with pytest.raises(SystemExit) as e:
        run(['Dailies/20230222/ds_a', 'Dailies/20230222/ds_b'], monkeypatch)
    assert e.value.code == 1
    assert first.exists()
    assert not second.exists()


# --------------------------------------------------------------------------
# delete_paths, as the archive job calls it
# --------------------------------------------------------------------------

LOG = logging.getLogger('test')


def test_delete_paths_returns_what_failed(layout, monkeypatch):
    make_dataset(layout.data_dir)

    def boom(target, logger):
        raise OSError('lustre said no')

    monkeypatch.setattr(pipeline_cleanup, 'remove', boom)
    failed = pipeline_cleanup.delete_paths(['Dailies/20230222/ds_x'], LOG)
    assert failed == [str((layout.data_dir / 'Dailies/20230222/ds_x').resolve())]


def test_delete_paths_refuses_everything_if_one_path_is_bad(layout):
    good = make_dataset(layout.data_dir)
    failed = pipeline_cleanup.delete_paths(
        ['Dailies/20230222/ds_x', 'Processed'], LOG)
    assert failed == ['Dailies/20230222/ds_x', 'Processed']
    assert good.exists()


def test_delete_paths_removes_output_and_staged_inputs(layout):
    out = make_dataset(layout.data_dir, rel='Processed/PHerc1049/PGS/out_1')
    staged = make_dataset(layout.data_dir)
    assert pipeline_cleanup.delete_paths(
        ['Processed/PHerc1049/PGS/out_1', 'Dailies/20230222/ds_x'], LOG) == []
    assert not out.exists() and not staged.exists()


# --------------------------------------------------------------------------
# the invariant
# --------------------------------------------------------------------------

def test_nothing_here_imports_hercdb():
    """Load-bearing, not incidental.

    `report_stage` is last-writer-wins on `(pipeline_id, proc_type)`. A failure
    reported from here would put the dataset back on the dispatcher's work-list
    and buy a duplicate reconstruction. Pinned as an import check so it cannot
    be added by accident.
    """
    tree = ast.parse(Path(pipeline_cleanup.__file__).read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or '')
            imported.update(a.name for a in node.names)
    assert not [n for n in imported if 'hercdb' in n.lower()]
