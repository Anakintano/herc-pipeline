"""Tests for what a job reports on success, and for the archive gate's reports.

Skipped when the pipeline extra isn't installed.
"""
import pytest

pytestmark = pytest.mark.pipeline

try:
    import hercdb_status
except ImportError as e:  # pragma: no cover - depends on the installed extras
    pytest.skip(f'pipeline dependencies not installed: {e}',
                allow_module_level=True)


@pytest.fixture
def reports(monkeypatch):
    sent = []
    monkeypatch.setattr(hercdb_status, '_report',
                        lambda proc_type, status, notes=None:
                        sent.append((proc_type, status, notes)))
    monkeypatch.delenv(hercdb_status.SUCCESS_STATUS_ENV, raising=False)
    return sent


def test_a_final_job_reports_completed_by_default(reports):
    with hercdb_status.report_stage('PGS'):
        pass
    assert reports == [('PGS', 'completed', None)]


def test_a_final_job_reports_archiving_when_an_archive_follows(reports,
                                                               monkeypatch):
    monkeypatch.setenv(hercdb_status.SUCCESS_STATUS_ENV, 'archiving')
    with hercdb_status.report_stage('PGS'):
        pass
    assert reports == [('PGS', 'archiving', None)]


def test_a_failure_is_still_failed_when_an_archive_follows(reports,
                                                           monkeypatch):
    monkeypatch.setenv(hercdb_status.SUCCESS_STATUS_ENV, 'archiving')
    with pytest.raises(SystemExit):
        with hercdb_status.report_stage('PGS', label='refine'):
            raise SystemExit(1)
    assert reports == [('PGS', 'failed', 'refine: exited 1')]


def test_an_unknown_success_status_falls_back_to_completed(reports,
                                                           monkeypatch):
    monkeypatch.setenv(hercdb_status.SUCCESS_STATUS_ENV, 'failed')
    with hercdb_status.report_stage('PGS'):
        pass
    assert reports == [('PGS', 'completed', None)]


def test_the_archive_gate_reports_completed_on_success(reports):
    with hercdb_status.report_archive('PGS'):
        pass
    assert reports == [('PGS', 'completed', None)]


@pytest.mark.parametrize('exc', [SystemExit(1), RuntimeError('globus down')])
def test_a_failed_archive_stays_archiving_and_is_never_failed(reports, exc):
    """`failed` would put a finished reconstruction back on the work-list."""
    with pytest.raises(type(exc)):
        with hercdb_status.report_archive('PGS'):
            raise exc
    [(proc_type, status, notes)] = reports
    assert (proc_type, status) == ('PGS', 'archiving')
    assert notes.startswith('archive attempt: ')
