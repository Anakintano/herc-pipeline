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
