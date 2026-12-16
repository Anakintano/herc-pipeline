"""Tests for the work-list REG and WEB are selected from.

hercdb builds it server-side (0.3.12, #66), and its selection rules are tested
there. What `worklist.candidates()` has to get right is narrow: ask once, for this
pipeline's proc_type, and refuse rows whose inputs disagree with `pipelines.py`.
`newest_usable()`, which `deploy_autoqueue` still uses, is tested here too.

Skipped when the pipeline extra isn't installed.
"""
import pytest

pytestmark = pytest.mark.pipeline

try:
    import pipelines
    import worklist
    import submit_registration_pipeline as reg_submitter
    import submit_webify_pipeline as web_submitter
except ImportError as e:  # pragma: no cover - depends on the installed extras
    pytest.skip(f'pipeline dependencies not installed: {e}',
                allow_module_level=True)


def ds(path, complete=True, date_end='2026-01-01T00:00:00'):
    """A hercdb dataset record, as `dataset_is_usable()` reads one."""
    return {'path': path, 'complete': str(complete), 'date_end': date_end}


def row(uuid='a1', **paths):
    """One hercdb work-list row, as `get_unprocessed_datasets()` returns it."""
    first = next(iter(paths.values()))
    return {'uuid': uuid, 'pherc': '37', 'cornice': None, 'pezzo': None,
            'path': first, 'paths': paths, 'date_end': None,
            'attempts': 0, 'last_status': None, 'last_notes': None}


REG_ROW = row(pgs='Processed/PHerc0037/PGS/a_recon_1',
              spec='Processed/PHerc0037/Spectral/a_spec_1')
WEB_ROW = row(pgs='Processed/PHerc0037/PGS/a_recon_1',
              spec='Processed/PHerc0037/Spectral/a_spec_1',
              reg='Processed/PHerc0037/Registration/a_reg_1')


class FakeBackend:
    """The one read call `worklist.candidates()` makes."""

    def __init__(self, rows):
        self.rows = rows
        self.calls = []

    def check(self):
        # Not used by candidates(); a whole tick calls it before anything else.
        return True

    def get_unprocessed_datasets(self, proc_type):
        self.calls.append(proc_type)
        return self.rows


# --------------------------------------------------------------------------
# candidates(): one call, checked
# --------------------------------------------------------------------------

def test_it_asks_hercdb_once_for_this_pipelines_work_list():
    """The point of the move: one request per tick, not one per artifact."""
    for kind, rows in ((pipelines.REG, [REG_ROW]), (pipelines.WEB, [WEB_ROW])):
        backend = FakeBackend(rows)
        assert worklist.candidates(kind, backend) == rows
        assert backend.calls == [kind.proc_type]


def test_an_empty_work_list_is_no_candidates():
    for rows in ([], None):
        assert worklist.candidates(pipelines.REG, FakeBackend(rows)) == []


def test_inputs_that_disagree_with_the_descriptor_are_refused():
    """A WEB row read as REG, or a server whose input table drifted, must stop
    the tick before anything is queued, not KeyError halfway through it.
    """
    with pytest.raises(ValueError, match='declares'):
        worklist.candidates(pipelines.REG, FakeBackend([WEB_ROW]))
    with pytest.raises(ValueError, match='declares'):
        worklist.candidates(pipelines.WEB, FakeBackend([REG_ROW]))


def test_a_row_carries_every_key_the_shared_helpers_read():
    """`order_candidates()`, `select()` and `as_tray()` are reused unchanged, so
    a row has to look like one of hercdb's raw-scan rows, plus `paths`.
    """
    got = worklist.candidates(pipelines.REG, FakeBackend([REG_ROW]))[0]
    for key in ('uuid', 'pherc', 'cornice', 'pezzo', 'path', 'date_end',
                'attempts', 'last_status', 'last_notes', 'paths'):
        assert key in got, key


# --------------------------------------------------------------------------
# newest_usable(), for deploy_autoqueue
# --------------------------------------------------------------------------

def test_newest_usable_is_newest_by_natsorted_path():
    """Newest-first by natsorted path, exactly as `select_dataset()` sorts, so
    `_9` does not beat `_10`.
    """
    picked = worklist.newest_usable([
        ds('Processed/PHerc0037/PGS/a_recon_9'),
        ds('Processed/PHerc0037/PGS/a_recon_10'),
        ds('Processed/PHerc0037/PGS/a_recon_2')])
    assert picked['path'] == 'Processed/PHerc0037/PGS/a_recon_10'


def test_newest_usable_ranks_the_timestamp_above_the_name():
    """A tray renamed in hercdb gets new datasets under a new name, which may
    sort below the old one."""
    picked = worklist.newest_usable([
        ds('Processed/PHerc0176/PGS/PHerc0176Cr10_recon_20260927_181118'),
        ds('Processed/PHerc0176/PGS/PHerc0176Cr03_recon_20261214_090000')])
    assert picked['path'] == (
        'Processed/PHerc0176/PGS/PHerc0176Cr03_recon_20261214_090000')


def test_newest_usable_skips_past_an_unusable_newest():
    picked = worklist.newest_usable([
        ds('Processed/PHerc0037/PGS/a_recon_3', complete=False),
        ds('Processed/PHerc0037/PGS/a_recon_2')])
    assert picked['path'] == 'Processed/PHerc0037/PGS/a_recon_2'


def test_newest_usable_of_nothing_is_none():
    assert worklist.newest_usable([]) is None
    assert worklist.newest_usable([ds('x', complete=False)]) is None


# --------------------------------------------------------------------------
# the descriptors these read
# --------------------------------------------------------------------------

def test_our_descriptors_agree_with_the_submitters():
    """`pipelines.py` restates the input tables the interactive submitters keep privately,
    because the descriptor is what `worklist` and the dispatchers read while the
    submitters keep owning their own. This is the guard that the two stay the
    same -- including the order, which is `queue_pipeline()`'s argument order.
    """
    for kind, submitter in ((pipelines.REG, reg_submitter),
                            (pipelines.WEB, web_submitter)):
        assert tuple((s.key, s.ds_type, s.label) for s in kind.inputs) == \
            tuple(submitter._INPUTS), kind.proc_type


def test_the_input_keys_are_the_ones_hercdb_names():
    """hercdb's REG/WEB rows key `paths` by `pgs` / `spec` / `reg` (its
    `_PROCESSED_WORKLISTS`); `candidates()` refuses anything else at run time,
    and this catches a rename here before it ever reaches a tick.
    """
    assert [s.key for s in pipelines.REG.inputs] == ['pgs', 'spec']
    assert [s.key for s in pipelines.WEB.inputs] == ['pgs', 'spec', 'reg']


def test_every_kind_declares_the_dataset_type_of_its_own_output():
    """`deploy_autoqueue` looks up WEB's output by it."""
    for kind in pipelines.KINDS.values():
        assert kind.output_ds_type
