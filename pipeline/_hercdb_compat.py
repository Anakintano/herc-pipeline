"""Runtime educelab-hercdb version guard.

``requirements_pipeline.txt`` pins a compatible version, but nothing guarantees
the interpreter actually running these scripts matches it -- a stale venv, a
site-packages copy shadowing it, or a compute node on a different environment
all drift silently. This checks the *installed* version at startup so drift
fails loudly instead of erroring deep in a query on a missing attribute.

Shared by every tool that configures a backend. resubmit_uber_pipeline.py is
deliberately not one of them: it configures none of its own.
"""
import sys
from importlib.metadata import PackageNotFoundError, version

from packaging.specifiers import SpecifierSet

# Nested-tray display needs the `parent` field added in 0.2.1; the consolidated
# API arrived in 0.2.0; 0.2.2 fixes process recording to pool the REPLACES chain
# so pre-replacement scans record correctly (matters for the direct backend,
# which runs the query locally). 0.3.0 gives HercClient automatic retry with
# backoff + per-request timeouts that ride over the nightly Neo4j offline-backup
# window (during which the server now returns 503 instead of a misleading 404),
# so the stage jobs that report their outcome back to hercdb survive a backup or
# restart instead of failing. 0.3.2 adds the spectral work-list queries the
# autoqueue dispatcher is built on and the `notes` field that records *where* a
# multi-job stage failed; 0.3.3 parameterizes those queries by proc_type, which
# is what gives PGS a work-list at all -- on an older install the route 404s and
# `find_unprocessed_datasets` does not exist. 0.3.4 exposes pipeline outputs as
# dataset types
# (PGSProcessed/SpectralProcessed/Registered/WebProcessed) and gives them the
# `complete` flag common.dataset_is_usable() gates on -- without both, the
# registration and webify submitters' pickers ask for a type the server rejects,
# or hide every dataset they do get back. 0.3.5 then records a REG or WEB
# process whose inputs came from an *earlier* pipeline, which is every
# registration-only and webify-only submission: before it, those pipelines queued
# fine but recorded nothing, and a headless batch exited 1 on a clean run. 0.3.8
# takes an optional `version` on initialize_pipeline and records it on the Pipeline
# node; _record_pipeline() always sends one, and on an older install that argument
# is a TypeError the recording path would swallow as a warning -- so the floor moves
# rather than the call being made conditional. 0.3.9 takes `output_dataset_uuid` on
# initialize_process, which _record_pipeline() always sends, so the floor moves
# again for the same reason. 0.3.12 builds the REG and WEB work-lists server-side
# (#66), which `worklist.candidates()` now asks for: on an older install the direct
# backend raises ValueError on 'REG', and an older server answers 400. Require
# >=0.3.12 and stay below the next breaking line.
SUPPORTED_HERCDB = SpecifierSet(">=0.3.12,<0.4")


def check_hercdb_version() -> str:
    """Exit the process unless the installed educelab-hercdb satisfies
    SUPPORTED_HERCDB. Returns the installed version string on success."""
    try:
        installed = version("educelab-hercdb")
    except PackageNotFoundError:
        sys.exit(
            "ERROR: educelab-hercdb is not installed in this environment.\n"
            f"This script requires educelab-hercdb {SUPPORTED_HERCDB}."
        )
    if installed not in SUPPORTED_HERCDB:
        sys.exit(
            f"ERROR: educelab-hercdb {installed} is installed, but this script "
            f"requires {SUPPORTED_HERCDB}.\n"
            "Reinstall from requirements_pipeline.txt (e.g. `python3 -m pip "
            "install -r requirements_pipeline.txt`) and try again."
        )
    return installed
