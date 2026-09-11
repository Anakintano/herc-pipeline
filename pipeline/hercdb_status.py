#!/usr/bin/env python3
"""Best-effort pipeline-stage status reporting to hercdb (compute-node side).

A stage script wraps its ``main()`` in ``report_stage(<PROC_TYPE>)``, which marks
the matching Process ``completed`` or ``failed`` when the stage finishes. A
pipeline split across several jobs passes ``final=False`` in every job but the
last, which reports ``failed`` only: ``update_process_status()`` is keyed by
``(pipeline_id, proc_type)``, so reports are last-writer-wins and an early
``completed`` would mark the whole stage done with hours still queued.

Also submittable as a job of its own (``sbatch hercdb_status.py PGS failed``),
which is how the recon chain's failure sentinel posts a failure no stage job
survived to report.

Deliberately **best-effort**: it never raises, and is a silent no-op when
reporting isn't configured. ``HERCDB_TOKEN`` is read from
``~/.hercdb_client.env`` rather than forwarded through ``sbatch --export=ALL``,
which would expose it via ``scontrol show job``. Hard kills run no Python at all
and so leave the Process at ``submitted``; see README.md's hercdb section.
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
def report_stage(proc_type, final=True):
    """Wrap a stage's work; report completed/failed to hercdb on exit.

    ``final=False`` (a job that is one of several making up this proc_type)
    reports failure only -- see the module docstring for why a non-final job
    must never report ``completed``.

    Re-raises whatever propagated, so the process exit status (and thus SLURM's
    afterok/afternotok dependencies) is unchanged.
    """
    def done(status):
        if status == 'completed' and not final:
            logger.info('not the final job for %s; not reporting completion',
                        proc_type)
            return
        _report(proc_type, status)

    try:
        yield
    except SystemExit as e:
        # sys.exit() / sys.exit(0) / sys.exit(None) == success; nonzero == failure.
        done('completed' if e.code in (0, None) else 'failed')
        raise
    except BaseException:
        done('failed')
        raise
    else:
        done('completed')


_CLI_DESCRIPTION = (
    'Report one status for one proc_type of the pipeline named by '
    '$UBER_JOB_ID. Exits nonzero after reporting a failure, so that a sentinel '
    'job submitted with --mail-type=FAIL mails the operator: the whole point '
    'of such a job is that the pipeline it watches has failed.')


def main():
    """Report one status for one proc_type, as a standalone job."""
    import argparse
    from common import setup_logging

    parser = argparse.ArgumentParser(description=_CLI_DESCRIPTION)
    parser.add_argument('proc_type', help='hercdb Process type, e.g. PGS')
    parser.add_argument('status', choices=['submitted', 'running', 'completed',
                                          'failed'])
    parser.add_argument('--log-level',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR',
                                 'CRITICAL'], type=str.upper, default='INFO')
    args = parser.parse_args()
    setup_logging(args.log_level)
    _report(args.proc_type, args.status)
    if args.status == 'failed':
        raise SystemExit(1)


if __name__ == '__main__':
    from educelab.hpc.slurm import add_cwd_to_path

    # Submitted as a job, this runs from the pipeline dir with none of the
    # sibling modules importable yet.
    add_cwd_to_path()
    main()
