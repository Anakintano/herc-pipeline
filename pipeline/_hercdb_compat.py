"""Runtime educelab-hercdb version guard.

The pipeline scripts depend on the hercdb API introduced in 0.2.1 (the
consolidated ``/artifacts`` resource plus the ``parent`` field on subdivisions).
``requirements_pipeline.txt`` pins a compatible version from PyPI, but nothing
guarantees the interpreter actually running these scripts matches that pin — a
venv predating the last bump, a system/user site-packages copy shadowing it, or a
compute node on a different environment all drift silently. This module checks
the *installed* version at startup and exits with a clear message on a mismatch,
so drift fails loudly instead of erroring deep in a query with a missing
attribute or key.

Shared by submit_uber_pipeline.py and resubmit_uber_pipeline.py.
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
# restart instead of failing. Require >=0.3.0 and stay below the next breaking
# line.
SUPPORTED_HERCDB = SpecifierSet(">=0.3.0,<0.4")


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
