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

The spectral pipeline's sentinel adds ``--if-unreported``, so it cannot replace
the specific note of whichever job actually died with its own generic one.

Each job of a multi-job stage passes a ``label`` (``staging``, ``spec``,
``archive``), recorded in the Process's ``notes`` on failure, so a failed
pipeline says *which* job died rather than only that the stage did. A job that
exits with a message (``sys.exit("...")`` rather than ``sys.exit(1)``) has that
message recorded verbatim, so a rejected input dataset explains itself in the
database without anyone opening a log.

A stage whose output is archived by a later job reports ``archiving`` rather than
``completed``: the submitter sets ``$HERCDB_SUCCESS_STATUS`` on that job, and
the archive job's ``report_archive()`` writes ``completed`` once the transfer is
verified. Nothing reads ``archiving`` as complete, so a consumer of the output
waits for the archive.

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


# What a final job reports on success, when set: `archiving` while an archive
# job is queued behind it. Set per job by the submitter (submit_pipeline).
SUCCESS_STATUS_ENV = 'HERCDB_SUCCESS_STATUS'
_SUCCESS_STATUSES = ('completed', 'archiving')

# A note is a breadcrumb, not a log: it says *where* a multi-job stage died so an
# operator knows which log to open. Capped so a stage that fails with a huge
# message can't write a wall of text into every listing that shows it.
_MAX_NOTE = 300


def _failure_note(label, exc):
    """One line saying where a stage failed and, if it said so, why.

    ``sys.exit("some reason")`` sets ``SystemExit.code`` to that string, so a
    stage that exits with a message gets it recorded verbatim; a bare
    ``sys.exit(1)`` has only the code to report, and any other exception is
    named by type. `label` is which job of the stage this was.
    """
    if isinstance(exc, SystemExit):
        code = exc.code
        detail = code if isinstance(code, str) else f'exited {code}'
    elif exc is not None:
        detail = f'{type(exc).__name__}: {exc}'
    else:
        detail = 'failed'
    note = f'{label}: {detail}' if label else detail
    return note[:_MAX_NOTE]


def _backend():
    """A ClientBackend from the ambient config, or None if unreportable.

    Returns None (having logged why) when status reporting isn't configured --
    no UBER_JOB_ID, or no host/token -- which is the no-op case the module
    docstring describes.
    """
    pipeline_id = os.environ.get('UBER_JOB_ID')
    if not pipeline_id:
        logger.info('hercdb status reporting disabled (no UBER_JOB_ID)')
        return None, None
    from hercdb_backend import ClientBackend, _cfg_val
    host = _cfg_val('HERCDB_HOST')
    token = _cfg_val('HERCDB_TOKEN')
    if not host or not token:
        logger.info(
            'hercdb status reporting disabled (need HERCDB_HOST + '
            'HERCDB_TOKEN via env or ~/.hercdb_client.env)')
        return None, None
    return pipeline_id, ClientBackend(
        host=host, token=token,
        port=int(_cfg_val('HERCDB_PORT', '8000')),
        scheme=_cfg_val('HERCDB_SCHEME', 'http'))


def already_reported_failure(proc_type) -> bool:
    """Whether this pipeline's `proc_type` process is already marked failed.

    The failure sentinel asks before writing: it runs *after* whichever job
    actually died, so writing unconditionally would replace that job's specific
    note ("archive: transfer failed") with its own generic one. Best-effort like
    everything else here -- an unreachable database answers False, and the
    sentinel writes, which is the safer way to be wrong.
    """
    try:
        pipeline_id, backend = _backend()
        if backend is None:
            return False
        stages = backend.get_pipeline_stages(pipeline_id) or []
        return any(s.get('proc_type') == proc_type and s.get('status') == 'failed'
                   for s in stages)
    except Exception as e:
        logger.warning('hercdb: could not read current status for %s: %s',
                       proc_type, e)
        return False


def _report(proc_type, status, notes=None):
    """Send one status update to hercdb; swallow and log any problem."""
    try:
        from _hercdb_compat import check_hercdb_version
        check_hercdb_version()
        pipeline_id, backend = _backend()
        if backend is None:
            logger.info('skipping %s=%s', proc_type, status)
            return
        now = dt.now(tz.utc).isoformat()
        result = backend.update_process_status(pipeline_id, proc_type, status,
                                               now, notes=notes)
        if result is None:
            logger.warning(
                'hercdb: no %s process found for pipeline %s (not recorded?)',
                proc_type, pipeline_id)
        else:
            logger.info('hercdb: marked %s %s for pipeline %s%s',
                        proc_type, status, pipeline_id,
                        f' ({notes})' if notes else '')
    except SystemExit as e:
        # check_hercdb_version() exits on a version mismatch; status reporting
        # is best-effort, so log it instead of taking the stage job down with it.
        logger.warning('hercdb: version check failed, skipping status update: %s',
                       e.code)
    except Exception as e:
        logger.warning('hercdb: could not update %s status to %s: %s',
                       proc_type, status, e)


@contextmanager
def report_stage(proc_type, final=True, label=None):
    """Wrap a stage's work; report completed/failed to hercdb on exit.

    ``final=False`` (a job that is one of several making up this proc_type)
    reports failure only -- see the module docstring for why a non-final job
    must never report ``completed``.

    ``label`` names *which* job this is (``staging``, ``spec``, ``archive``) and
    is recorded in the Process's ``notes`` on failure. Without it a spectral
    pipeline that failed says only that ``SPEC`` failed, when the useful question
    is which of its three jobs did -- the staging transfer, the enhancement, or
    the archive transfer back.

    Re-raises whatever propagated, so the process exit status (and thus SLURM's
    afterok/afternotok dependencies) is unchanged.
    """
    def done(status, exc=None):
        if status == 'completed' and not final:
            logger.info('not the final job for %s; not reporting completion',
                        proc_type)
            return
        if status == 'completed':
            status = success_status()
        notes = _failure_note(label, exc) if status == 'failed' else None
        _report(proc_type, status, notes=notes)

    try:
        yield
    except SystemExit as e:
        # sys.exit() / sys.exit(0) / sys.exit(None) == success; nonzero == failure.
        if e.code in (0, None):
            done('completed')
        else:
            done('failed', e)
        raise
    except BaseException as e:
        done('failed', e)
        raise
    else:
        done('completed')


def success_status():
    """What a final job reports on success: `$HERCDB_SUCCESS_STATUS` or completed."""
    status = os.environ.get(SUCCESS_STATUS_ENV) or 'completed'
    if status not in _SUCCESS_STATUSES:
        logger.warning('ignoring %s=%s; reporting completed',
                       SUCCESS_STATUS_ENV, status)
        return 'completed'
    return status


@contextmanager
def report_archive(proc_type):
    """Wrap an archive transfer: `completed` on success, else stay `archiving`.

    Never reports `failed`. The output exists on the cluster, so a failed
    archive is retried (archive_sweep.py); `failed` would put the input back on
    the work-list and redo the stage. The failure is recorded in the note only.
    """
    try:
        yield
    except SystemExit as e:
        if e.code in (0, None):
            _report(proc_type, 'completed')
        else:
            _report(proc_type, 'archiving',
                    notes=_failure_note('archive attempt', e))
        raise
    except BaseException as e:
        _report(proc_type, 'archiving', notes=_failure_note('archive attempt', e))
        raise
    else:
        _report(proc_type, 'completed')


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
    parser.add_argument('status', choices=['submitted', 'running', 'archiving',
                                          'completed', 'failed'])
    parser.add_argument('--notes', default=None,
                        help='Free text recording where the stage failed.')
    parser.add_argument('--if-unreported', action='store_true',
                        help='Only write when this proc_type is not already '
                             'marked failed. For a failure sentinel, which runs '
                             'after the job that actually died and must not '
                             'replace its specific note with a generic one. The '
                             'exit status is unaffected: the pipeline failed '
                             'either way, and the failure mail is the point.')
    parser.add_argument('--log-level',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR',
                                 'CRITICAL'], type=str.upper, default='INFO')
    args = parser.parse_args()
    setup_logging(args.log_level)

    if args.if_unreported and already_reported_failure(args.proc_type):
        logger.info('%s already reported failed; leaving its note alone',
                    args.proc_type)
    else:
        _report(args.proc_type, args.status, notes=args.notes)

    if args.status == 'failed':
        raise SystemExit(1)


if __name__ == '__main__':
    from educelab.hpc.slurm import add_cwd_to_path

    # Submitted as a job, this runs from the pipeline dir with none of the
    # sibling modules importable yet.
    add_cwd_to_path()
    main()
