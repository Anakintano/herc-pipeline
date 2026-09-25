"""Tests for the client-side work-list REG and WEB are selected from.

hercdb's own work-list walks raw scans, so these two pipelines get their
candidates from `worklist.candidates()` instead. What it has to get right is
narrow: an artifact is ready when every input type has a usable dataset and its
own output type does not yet, and the dataset it picks per input must be the one
Seth's interactive picker would have put at the top of the list.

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


class FakeBackend:
    """The four read calls `worklist.candidates()` makes.

    `datasets` is keyed by (artifact uuid, hercdb dataset type); anything not
    named is simply absent, which is what an artifact that has not got that far
    looks like.
    """

    def __init__(self, datasets=None, artifacts=None, pipelines=None,
                 stages=None):
        self.datasets = datasets or {}
        self.artifacts = artifacts if artifacts is not None else {}
        self.pipelines = pipelines
        self.stages = stages or {}
        self.dataset_calls = []

    def check(self):
        # Not used by candidates(); a whole tick calls it before anything else.
        return True

    def get_pipelines(self):
        if self.pipelines is not None:
            return self.pipelines
        # One pipeline per artifact mentioned anywhere, which is all the
        # readiness tests need.
        seen = {uuid for uuid, _t in self.datasets} | set(self.artifacts)
        return [{'pipeline_id': f'uber-{uuid}', 'artifact_uuid': uuid,
                 'start_time': '2026-01-01T00:00:00'} for uuid in sorted(seen)]

    def get_datasets_for_educelabid(self, uuid, ds_type):
        self.dataset_calls.append((uuid, ds_type))
        return list(self.datasets.get((uuid, ds_type), []))

    def get_artifact(self, uuid):
        if uuid in self.artifacts:
            return self.artifacts[uuid]
        return {'pherc': '37', 'cornice': None, 'pezzo': None}

    def get_pipeline_stages(self, pipeline_id):
        return self.stages.get(pipeline_id, [])


PGS_T = pipelines.DS_TYPE_PGS_PROCESSED
SPEC_T = pipelines.DS_TYPE_SPEC_PROCESSED
REG_T = pipelines.DS_TYPE_REGISTERED


def reg_ready(overrides=None):
    """An artifact with both registration inputs published and no output."""
    datasets = {('a1', PGS_T): [ds('Processed/PHerc0037/PGS/a_recon_1')],
                ('a1', SPEC_T): [ds('Processed/PHerc0037/Spectral/a_spec_1')]}
    datasets.update(overrides or {})
    return FakeBackend(datasets=datasets)


# --------------------------------------------------------------------------
# what makes an artifact a candidate
# --------------------------------------------------------------------------

def test_an_artifact_with_both_inputs_usable_is_a_candidate():
    rows = worklist.candidates(pipelines.REG, reg_ready())
    assert len(rows) == 1
    assert rows[0]['paths'] == {
        'pgs': 'Processed/PHerc0037/PGS/a_recon_1',
        'spec': 'Processed/PHerc0037/Spectral/a_spec_1'}


def test_an_artifact_missing_one_input_is_not_a_candidate():
    backend = FakeBackend(datasets={
        ('a1', PGS_T): [ds('Processed/PHerc0037/PGS/a_recon_1')]})
    assert worklist.candidates(pipelines.REG, backend) == []


def test_an_artifact_whose_own_output_exists_is_not_a_candidate():
    """The stand-in for hercdb's `completed` Process check: a registration that
    already published is done, and must not be queued a second time.
    """
    backend = reg_ready({('a1', REG_T): [
        ds('Processed/PHerc0037/Registration/a_reg_1')]})
    assert worklist.candidates(pipelines.REG, backend) == []


def test_an_incomplete_input_does_not_make_an_artifact_ready():
    """`complete` is the flag the interactive picker filters on, so a scan still
    being written must not start a registration against it.
    """
    backend = reg_ready({('a1', SPEC_T): [
        ds('Processed/PHerc0037/Spectral/a_spec_1', complete=False)]})
    assert worklist.candidates(pipelines.REG, backend) == []


def test_an_incomplete_output_leaves_the_artifact_on_the_list():
    """A registration that recorded completed but published nothing usable is
    still work to do -- judged on the dataset, not on the Process.
    """
    backend = reg_ready({('a1', REG_T): [
        ds('Processed/PHerc0037/Registration/a_reg_1', complete=False)]})
    assert len(worklist.candidates(pipelines.REG, backend)) == 1


def test_an_artifact_with_no_pherc_is_skipped():
    """No P.Herc. number means no object directory to publish under."""
    backend = reg_ready()
    backend.artifacts = {'a1': {'pherc': None, 'cornice': None, 'pezzo': None}}
    assert worklist.candidates(pipelines.REG, backend) == []


def test_an_unassigned_uuid_is_skipped():
    backend = reg_ready()
    backend.artifacts = {'a1': None}
    assert worklist.candidates(pipelines.REG, backend) == []


# --------------------------------------------------------------------------
# which dataset it picks
# --------------------------------------------------------------------------

def test_it_takes_the_newest_usable_dataset_of_each_type():
    """Newest-first by natsorted path, exactly as `select_dataset()` sorts, so
    `_9` does not beat `_10`.
    """
    backend = reg_ready({('a1', PGS_T): [
        ds('Processed/PHerc0037/PGS/a_recon_9'),
        ds('Processed/PHerc0037/PGS/a_recon_10'),
        ds('Processed/PHerc0037/PGS/a_recon_2')]})
    rows = worklist.candidates(pipelines.REG, backend)
    assert rows[0]['paths']['pgs'] == 'Processed/PHerc0037/PGS/a_recon_10'


def test_it_skips_past_an_unusable_newest_to_the_newest_usable():
    backend = reg_ready({('a1', PGS_T): [
        ds('Processed/PHerc0037/PGS/a_recon_3', complete=False),
        ds('Processed/PHerc0037/PGS/a_recon_2')]})
    rows = worklist.candidates(pipelines.REG, backend)
    assert rows[0]['paths']['pgs'] == 'Processed/PHerc0037/PGS/a_recon_2'


# --------------------------------------------------------------------------
# the row shape autoqueue's helpers read
# --------------------------------------------------------------------------

def test_a_row_carries_every_key_the_shared_helpers_read():
    """`order_candidates()`, `select()` and `as_tray()` are reused unchanged, so
    a row here has to look like one of hercdb's own.
    """
    row = worklist.candidates(pipelines.REG, reg_ready())[0]
    for key in ('uuid', 'pherc', 'cornice', 'pezzo', 'path', 'date_end',
                'attempts', 'last_status', 'last_notes', 'paths'):
        assert key in row, key


def test_the_row_path_is_the_first_inputs_path():
    """The throttle and the ledger key on `path`, and `--retry` takes the same
    spelling, so it has to be something a human can go and look at.
    """
    row = worklist.candidates(pipelines.REG, reg_ready())[0]
    assert row['path'] == row['paths']['pgs'] == 'Processed/PHerc0037/PGS/a_recon_1'


def test_attempts_counts_every_process_of_this_type_whatever_its_status():
    """What parks an artifact whose registration someone launched by hand: that
    run sits at `submitted` for the life of the job.
    """
    backend = reg_ready()
    backend.pipelines = [
        {'pipeline_id': 'uber-1', 'artifact_uuid': 'a1',
         'start_time': '2026-01-01T00:00:00'},
        {'pipeline_id': 'uber-2', 'artifact_uuid': 'a1',
         'start_time': '2026-01-02T00:00:00'}]
    backend.stages = {
        'uber-1': [{'proc_type': 'REG', 'status': 'failed',
                    'notes': 'reg job died'}],
        'uber-2': [{'proc_type': 'REG', 'status': 'submitted', 'notes': None}]}
    row = worklist.candidates(pipelines.REG, backend)[0]
    assert row['attempts'] == 2
    # The most recent one, by start_time.
    assert row['last_status'] == 'submitted'


def test_a_process_of_another_type_is_not_an_attempt():
    backend = reg_ready()
    backend.stages = {'uber-a1': [{'proc_type': 'PGS', 'status': 'completed'}]}
    assert worklist.candidates(pipelines.REG, backend)[0]['attempts'] == 0


def test_an_unreadable_pipeline_does_not_abandon_the_tick():
    """It undercounts attempts, which risks a duplicate; raising would drop
    every other candidate in the tick.
    """
    backend = reg_ready()

    def boom(_pipeline_id):
        raise RuntimeError('hercdb unreachable')

    backend.get_pipeline_stages = boom
    assert len(worklist.candidates(pipelines.REG, backend)) == 1


# --------------------------------------------------------------------------
# webify takes three inputs
# --------------------------------------------------------------------------

def web_datasets(**extra):
    datasets = {
        ('a1', PGS_T): [ds('Processed/PHerc0037/PGS/a_recon_1')],
        ('a1', SPEC_T): [ds('Processed/PHerc0037/Spectral/a_spec_1')],
        ('a1', REG_T): [ds('Processed/PHerc0037/Registration/a_reg_1')]}
    datasets.update(extra)
    return FakeBackend(datasets=datasets)


def test_webify_needs_all_three_inputs():
    rows = worklist.candidates(pipelines.WEB, web_datasets())
    assert rows[0]['paths'] == {
        'pgs': 'Processed/PHerc0037/PGS/a_recon_1',
        'spec': 'Processed/PHerc0037/Spectral/a_spec_1',
        'reg': 'Processed/PHerc0037/Registration/a_reg_1'}


def test_webify_without_a_registration_is_not_a_candidate():
    backend = FakeBackend(datasets={
        ('a1', PGS_T): [ds('Processed/PHerc0037/PGS/a_recon_1')],
        ('a1', SPEC_T): [ds('Processed/PHerc0037/Spectral/a_spec_1')]})
    assert worklist.candidates(pipelines.WEB, backend) == []


# --------------------------------------------------------------------------
# the descriptors these read
# --------------------------------------------------------------------------

def test_our_descriptors_agree_with_seths_submitters():
    """`pipelines.py` restates the input tables Seth's submitters keep privately,
    because the descriptor is what `worklist` and the dispatchers read while the
    submitters keep owning their own. This is the guard that the two stay the
    same -- including the order, which is `queue_pipeline()`'s argument order.
    """
    for kind, submitter in ((pipelines.REG, reg_submitter),
                            (pipelines.WEB, web_submitter)):
        assert tuple((s.key, s.ds_type, s.label) for s in kind.inputs) == \
            tuple(submitter._INPUTS), kind.proc_type


def test_every_kind_declares_the_dataset_type_of_its_own_output():
    """`candidates()` tells done from ready by looking for it."""
    for kind in pipelines.KINDS.values():
        assert kind.output_ds_type
