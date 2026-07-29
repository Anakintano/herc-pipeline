"""Best-effort pipeline-stage status reporting to hercdb (compute-node side).

A pipeline stage script wraps its ``main()`` in ``report_stage(<PROC_TYPE>)``;
when the stage finishes this updates the matching Process node in hercdb to
``completed`` (clean exit) or ``failed`` (an exception or a nonzero ``sys.exit``).

It is deliberately **best-effort**: it never raises on its own (a logging or
network hiccup must not fail the stage's actual processing job), and it is a
silent no-op when
status reporting isn't configured -- i.e. when there is no ``UBER_JOB_ID`` (the
run wasn't launched by the uber pipeline) or no host/token resolvable via
``hercdb_backend._cfg_val``. ``HERCDB_HOST``/``PORT``/``SCHEME`` are forwarded
from the submitter's shell into the SLURM job via ``sbatch --export=ALL``, but
``HERCDB_TOKEN`` deliberately is not (every stage job's environment inherits
``--export=ALL`` in full, so a forwarded token would be visible via
``scontrol show job``, core dumps, etc.). Instead the compute node reads the
token directly from ``~/.hercdb_client.env`` (chmod 600) on shared storage --
see ``pipeline/README.md``'s hercdb section.

Hard kills (OOM, timeout, ``scancel``, node failure) terminate the process
without running any Python, so they leave the Process at ``submitted`` -- that
stale status is the operator's signal to investigate and fix it manually.
"""
import logging
import os
from contextlib import contextmanager
from datetime import datetime as dt, timezone as tz

logger = logging.getLogger(__name__)


def _report(proc_type, status):
    """Send one status update to hercdb; swallow and log any problem."""
    pipeline_id = os.environ.get('UBER_JOB_ID')
    if not pipeline_id:
        logger.info(
            'hercdb status reporting disabled (no UBER_JOB_ID); skipping '
            '%s=%s', proc_type, status)
        return
    from hercdb_backend import ClientBackend, _cfg_val
    host = _cfg_val('HERCDB_HOST')
    token = _cfg_val('HERCDB_TOKEN')
    if not host or not token:
        logger.info(
            'hercdb status reporting disabled (need HERCDB_HOST + '
            'HERCDB_TOKEN via env or ~/.hercdb_client.env); skipping '
            '%s=%s', proc_type, status)
        return
    try:
        from _hercdb_compat import check_hercdb_version
        check_hercdb_version()
        backend = ClientBackend(
            host=host, token=token,
            port=int(_cfg_val('HERCDB_PORT', '8000')),
            scheme=_cfg_val('HERCDB_SCHEME', 'http'))
        now = dt.now(tz.utc).isoformat()
        result = backend.update_process_status(pipeline_id, proc_type, status, now)
        if result is None:
            logger.warning(
                'hercdb: no %s process found for pipeline %s (not recorded?)',
                proc_type, pipeline_id)
        else:
            logger.info('hercdb: marked %s %s for pipeline %s',
                        proc_type, status, pipeline_id)
    except SystemExit as e:
        # check_hercdb_version() exits on a version mismatch; status reporting
        # is best-effort, so log it instead of taking the stage job down with it.
        logger.warning('hercdb: version check failed, skipping status update: %s',
                       e.code)
    except Exception as e:
        logger.warning('hercdb: could not update %s status to %s: %s',
                       proc_type, status, e)


@contextmanager
def report_stage(proc_type):
    """Wrap a stage's work; report completed/failed to hercdb on exit.

    Re-raises whatever propagated, so the process exit status (and thus SLURM's
    afterok/afternotok dependencies) is unchanged.
    """
    try:
        yield
    except SystemExit as e:
        # sys.exit() / sys.exit(0) / sys.exit(None) == success; nonzero == failure.
        _report(proc_type, 'completed' if e.code in (0, None) else 'failed')
        raise
    except BaseException:
        _report(proc_type, 'failed')
        raise
    else:
        _report(proc_type, 'completed')
