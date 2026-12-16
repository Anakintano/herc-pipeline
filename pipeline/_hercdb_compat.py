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

# 0.3.12 is the floor because it builds the REG and WEB work-lists server-side;
# an older server answers 400. README.md ("hercdb") says what earlier versions
# added.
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
