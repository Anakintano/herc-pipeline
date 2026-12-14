"""Tests for the transfer job's endpoint-probe retry.

`login()` checks every endpoint with `operation_ls('/')` before transferring.
On 2026-08-26 that probe timed out 21 s into an archive job, marking the process
failed after the reconstruction had already completed and published -- which
unattended costs ~90 core-hours when the dispatcher re-queues the dataset. These
pin what is retried and what is not.

Skipped when the pipeline extra isn't installed, since it imports globus_sdk.
"""
import json
import logging

import pytest

pytestmark = pytest.mark.pipeline

try:
    import globus_sdk
    import requests
    import pipeline_transfer
except ImportError as e:  # pragma: no cover - depends on the installed extras
    pytest.skip(f'pipeline dependencies not installed: {e}',
                allow_module_level=True)

UUIDS = ['src-uuid', 'dst-uuid']
LOGGER = logging.getLogger('test-pipeline-transfer')


def api_error(status, code='ExternalError.DirListingFailed'):
    """A real TransferAPIError carrying `status`, built off a stub response."""
    r = requests.Response()
    r.status_code = status
    r.headers['Content-Type'] = 'application/json'
    r._content = json.dumps({'code': code, 'message': 'the operation timed out'
                             }).encode()
    r.request = requests.Request('GET', 'https://example.invalid/ls').prepare()
    return globus_sdk.TransferAPIError(r)


@pytest.fixture
def no_sleep(monkeypatch):
    """Retries wait 30 s in production; the tests should not."""
    slept = []
    monkeypatch.setattr(pipeline_transfer.time, 'sleep', slept.append)
    return slept


def fake_login(monkeypatch, *outcomes):
    """Install a `login` returning or raising `outcomes` in order."""
    calls = []

    def _login(uuids):
        calls.append(uuids)
        outcome = outcomes[len(calls) - 1]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    monkeypatch.setattr(pipeline_transfer, 'login', _login)
    return calls


def test_a_working_endpoint_is_probed_once(monkeypatch, no_sleep):
    calls = fake_login(monkeypatch, 'client')
    assert pipeline_transfer._login_with_retry(UUIDS, LOGGER) == 'client'
    assert len(calls) == 1
    assert no_sleep == []


def test_a_transient_5xx_is_retried(monkeypatch, no_sleep):
    # The 2026-08-26 case: 502 DirListingFailed, "the operation timed out".
    calls = fake_login(monkeypatch, api_error(502), 'client')
    assert pipeline_transfer._login_with_retry(UUIDS, LOGGER) == 'client'
    assert len(calls) == 2
    assert no_sleep == [pipeline_transfer.LOGIN_RETRY_WAIT]


def test_it_gives_up_after_the_attempt_limit(monkeypatch, no_sleep):
    # A genuinely unreachable endpoint must still fail, and fail informatively:
    # the TransferAPIError propagates so report_stage records its message rather
    # than a bare exit code.
    errors = [api_error(502)] * pipeline_transfer.LOGIN_ATTEMPTS
    calls = fake_login(monkeypatch, *errors)
    with pytest.raises(globus_sdk.TransferAPIError):
        pipeline_transfer._login_with_retry(UUIDS, LOGGER)
    assert len(calls) == pipeline_transfer.LOGIN_ATTEMPTS
    assert len(no_sleep) == pipeline_transfer.LOGIN_ATTEMPTS - 1


def test_a_4xx_is_not_retried(monkeypatch, no_sleep):
    # Consent and permission problems do not improve by waiting, and retrying
    # them turns a fast, clear failure into a slow one.
    calls = fake_login(monkeypatch, api_error(404, 'ClientError.NotFound'))
    with pytest.raises(globus_sdk.TransferAPIError):
        pipeline_transfer._login_with_retry(UUIDS, LOGGER)
    assert len(calls) == 1
    assert no_sleep == []


# --------------------------------------------------------------------------
# the transfer itself
# --------------------------------------------------------------------------

import argparse


class FakeTC:
    """A TransferClient over a set of existing paths and a scripted task."""

    def __init__(self, existing=(), nice=(), waits=(True,)):
        self.existing = set(existing)
        self.nice = list(nice)
        self.waits = list(waits)
        self.submitted = []
        self.cancelled = []

    def operation_stat(self, uuid, path):
        if (uuid, path) not in self.existing:
            raise api_error(404, 'ClientError.NotFound')
        return {'type': 'dir'}

    def operation_mkdir(self, uuid, path):
        pass

    def submit_transfer(self, tx):
        self.submitted.append(tx)
        return {'task_id': 'task-1'}

    def task_wait(self, task_id):
        return self.waits.pop(0)

    def get_task(self, task_id):
        if self.nice:
            return {'nice_status': self.nice.pop(0)}
        return {'status': 'SUCCEEDED', 'nice_status': None}

    def task_event_list(self, task_id, query_params=None):
        return {'DATA': [{'description': 'connection refused',
                          'details': json.dumps({'context': [{}]})}]}

    def cancel_task(self, task_id):
        self.cancelled.append(task_id)


OUT = 'Processed/PHerc1/PGS/out_1'
SRC = ('cluster-uuid', f'/scratch/{OUT}')
DST = ('archive-uuid', f'/archive/{OUT}')


def transfer(monkeypatch, tc, report_archived=True):
    roots = {'cluster': '/scratch', 'archive': '/archive'}
    monkeypatch.setattr(pipeline_transfer.config, 'get_endpoint',
                        lambda name: {'uuid': f'{name}-uuid',
                                      'basedir': roots[name]})
    monkeypatch.setattr(pipeline_transfer, '_login_with_retry',
                        lambda uuids, logger: tc)
    args = argparse.Namespace(
        path=[OUT], source_endpoint='cluster', destination_endpoint='archive',
        label=None, report_archived=report_archived)
    pipeline_transfer._transfer(args, LOGGER)


def test_the_transfer_verifies_checksums(monkeypatch, no_sleep):
    tc = FakeTC(existing={SRC})
    transfer(monkeypatch, tc)
    [tx] = tc.submitted
    assert tx['verify_checksum'] is True
    assert tx['sync_level'] in ('checksum', 3)  # 3 is Globus's 'checksum'


def test_a_fault_globus_recovers_from_is_waited_out(monkeypatch, no_sleep):
    tc = FakeTC(existing={SRC}, nice=['CONNECTION_FAILED', 'OK'],
                waits=[False, False, True])
    transfer(monkeypatch, tc)
    assert tc.cancelled == []


def test_a_fault_that_outlasts_the_grace_period_cancels(monkeypatch, no_sleep):
    clock = iter([0, pipeline_transfer.ERROR_GRACE_SECONDS + 1])
    monkeypatch.setattr(pipeline_transfer.time, 'monotonic', lambda: next(clock))
    tc = FakeTC(existing={SRC}, nice=['CONNECTION_FAILED'] * 2,
                waits=[False, False])
    with pytest.raises(SystemExit) as e:
        transfer(monkeypatch, tc)
    assert e.value.code == 1
    assert tc.cancelled == ['task-1']


def test_a_source_already_archived_and_deleted_counts_as_done(monkeypatch,
                                                              no_sleep):
    """An earlier attempt verified and deleted it but could not report."""
    tc = FakeTC(existing={DST})
    transfer(monkeypatch, tc)
    assert tc.submitted == []


def test_a_missing_source_fails_unless_this_is_the_archive_gate(monkeypatch,
                                                                no_sleep):
    tc = FakeTC(existing={DST})
    with pytest.raises(SystemExit):
        transfer(monkeypatch, tc, report_archived=False)


def test_a_missing_source_with_no_archive_copy_fails(monkeypatch, no_sleep):
    with pytest.raises(SystemExit):
        transfer(monkeypatch, FakeTC())


# --------------------------------------------------------------------------
# the archive gate: verify, delete, then report
# --------------------------------------------------------------------------

def run_main(monkeypatch, argv, transfer_fn, events, failed_deletes=()):
    """Run main() with the transfer, delete and report stubbed into `events`."""
    import hercdb_status
    import pipeline_cleanup

    def _transfer(args, logger):
        events.append('transfer')
        transfer_fn()

    def delete_paths(paths, logger):
        events.append(('delete', paths))
        return list(failed_deletes)

    monkeypatch.setattr(pipeline_transfer, '_transfer', _transfer)
    monkeypatch.setattr(pipeline_cleanup, 'delete_paths', delete_paths)
    monkeypatch.setattr(hercdb_status, '_report',
                        lambda pt, status, notes=None:
                        events.append(('report', pt, status)))
    monkeypatch.setattr(pipeline_transfer.config, 'endpoint_names',
                        lambda: ['cluster', 'archive'])
    monkeypatch.setattr('sys.argv', ['pipeline_transfer.py', '-s', 'cluster',
                                     '-d', 'archive', *argv])
    pipeline_transfer.main()


GATE = ['--report-proc-type', 'PGS', '--report-archived',
        '--delete-after', OUT, '--delete-after', 'Dailies/x/ds', OUT]


def test_the_gate_deletes_before_it_reports_completed(monkeypatch):
    events = []
    run_main(monkeypatch, GATE, lambda: None, events)
    assert events == ['transfer', ('delete', [OUT, 'Dailies/x/ds']),
                      ('report', 'PGS', 'completed')]


def test_a_failed_transfer_deletes_nothing_and_stays_archiving(monkeypatch):
    def fail():
        raise SystemExit(1)

    events = []
    with pytest.raises(SystemExit):
        run_main(monkeypatch, GATE, fail, events)
    assert events == ['transfer', ('report', 'PGS', 'archiving')]


def test_a_failed_delete_still_reports_completed_and_exits_2(monkeypatch):
    events = []
    with pytest.raises(SystemExit) as e:
        run_main(monkeypatch, GATE, lambda: None, events, failed_deletes=[OUT])
    assert e.value.code == 2
    assert events[-1] == ('report', 'PGS', 'completed')
