"""Tests for how reconcile_stale classifies a Process against sacct.

Skipped when the pipeline extra isn't installed.
"""
from datetime import date

import pytest

pytestmark = pytest.mark.pipeline

try:
    import reconcile_stale as rs
except ImportError as e:  # pragma: no cover - depends on the installed extras
    pytest.skip(f'pipeline dependencies not installed: {e}',
                allow_module_level=True)

PID = 'uber-1a2b3c4d'


def proc(status, slurm_id='102'):
    return {'proc_type': 'PGS', 'status': status, 'slurm_id': slurm_id}


def jobs(**states):
    """`recon_finish='CANCELLED'` -> {'10x': ('uber-...-recon-finish', ...)}."""
    return {str(100 + i): (f'{PID}-{stage.replace("_", "-")}', state)
            for i, (stage, state) in enumerate(states.items())}


def test_parse_sacct_keeps_the_first_word_of_the_state():
    text = ('101|uber-1a2b3c4d-staging|COMPLETED\n'
            '102|uber-1a2b3c4d-recon-finish|CANCELLED by 5012\n')
    assert rs.parse_sacct(text) == {
        '101': (f'{PID}-staging', 'COMPLETED'),
        '102': (f'{PID}-recon-finish', 'CANCELLED')}


def test_a_submitted_process_whose_jobs_all_ended_is_killed():
    category, detail = rs.classify(
        proc('submitted'), PID,
        jobs(staging='COMPLETED', calibrate='COMPLETED',
             recon_finish='CANCELLED', archive='CANCELLED'))
    assert category == 'killed'
    assert 'recon-finish CANCELLED' in detail


def test_a_job_still_running_leaves_the_process_alone():
    assert rs.classify(proc('submitted'), PID,
                       jobs(staging='COMPLETED', calibrate='RUNNING')) is None


def test_a_completed_data_job_is_unreported_not_killed():
    """It finished; marking it failed would cost a re-run of finished work."""
    category, _ = rs.classify(
        proc('submitted', slurm_id='101'), PID,
        jobs(staging='COMPLETED', recon_finish='COMPLETED', archive='CANCELLED'))
    assert category == 'unreported'


def test_no_sacct_record_is_unknown():
    assert rs.classify(proc('submitted'), PID, None)[0] == 'unknown'


def test_a_completed_process_with_a_cancelled_archive_is_not_archived():
    category, detail = rs.classify(
        proc('completed'), PID,
        jobs(staging='COMPLETED', recon_finish='COMPLETED', archive='CANCELLED'))
    assert category == 'not-archived'
    assert detail == 'archive CANCELLED'


def test_a_completed_process_with_a_completed_archive_is_fine():
    assert rs.classify(
        proc('completed'), PID,
        jobs(recon_finish='COMPLETED', archive='COMPLETED')) is None


def test_read_job_ids(tmp_path):
    (tmp_path / f'{PID}.id').write_text('101\n102\n\n')
    assert rs.read_job_ids(tmp_path, PID) == ['101', '102']
    assert rs.read_job_ids(tmp_path, 'uber-missing') is None


def test_started_since():
    cutoff = date(2026, 9, 1)
    assert rs.started_since({'start_time': '2026-09-15T10:00:00Z'}, cutoff)
    assert not rs.started_since({'start_time': '2026-08-15T10:00:00Z'}, cutoff)
    assert not rs.started_since({'start_time': ''}, cutoff)
