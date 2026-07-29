from __future__ import print_function

import json
import logging
import os
import time
from pathlib import Path
from typing import List, Tuple, Union, Optional

from educelab.hpc.apptainer import find_container

# The two per-cluster roots come from the active cluster profile. The educelab-
# hpc helpers (module, run, sbatch, etc.) and the other cluster values
# (accounts/partitions/gres/modules) are imported directly from `educelab.hpc`
# and `cluster` by the scripts that use them. Select the active cluster with
# EL_CLUSTER or --cluster; see cluster.py.
from cluster import (SCRATCH_DIR as _SCRATCH_DIR, PROJECT_DIR as _PROJECT_DIR,
                     CONTAINERS_DIR as _CONTAINERS_DIR_OVERRIDE,
                     CONFIGS_DIR as _CONFIGS_DIR_OVERRIDE)


def _expand(path_str):
    """Expand ~ and environment variables (e.g. $PROJECT) in a config path."""
    return Path(os.path.expanduser(os.path.expandvars(path_str)))


def _project_subdir(override, default_name):
    """Resolve a directory that defaults to <project_dir>/<default_name> but can
    be relocated anywhere by a cluster profile override (which may use env vars
    such as $PROJECT)."""
    if override:
        return _expand(override)
    return PROJECT_DIR / default_name


# Per-cluster roots, fully determined by the active profile.
SCRATCH_DIR = _expand(_SCRATCH_DIR)
PROJECT_DIR = _expand(_PROJECT_DIR)
SLURM_JOB_ID = os.environ.get('SLURM_JOB_ID', 'n/a')
SLURM_NODE_NAME = os.environ.get('SLURMD_NODENAME', 'n/a')
UBER_JOB_ID = os.environ.get('UBER_JOB_ID', None)

REL_PROCESSED_DIR = Path('Processed')
REL_PROCESSED_DIR_PGS = REL_PROCESSED_DIR / 'PGS'
REL_PROCESSED_DIR_SPEC = REL_PROCESSED_DIR / 'Spectral'
REL_PROCESSED_DIR_REG = REL_PROCESSED_DIR / 'Registration'
REL_PROCESSED_DIR_WEB = REL_PROCESSED_DIR / 'Web'

DATA_DIR = SCRATCH_DIR / 'herculaneum'
WORKING_DIR = SCRATCH_DIR / 'herculaneum-processing'
LOG_DIR = WORKING_DIR / 'logs'
SHARED_DIR = WORKING_DIR / 'shared'
PROCESSED_DIR = DATA_DIR / REL_PROCESSED_DIR
PROCESSED_DIR_PGS = DATA_DIR / REL_PROCESSED_DIR_PGS
PROCESSED_DIR_SPEC = DATA_DIR / REL_PROCESSED_DIR_SPEC
PROCESSED_DIR_REG = DATA_DIR / REL_PROCESSED_DIR_REG
PROCESSED_DIR_WEB = DATA_DIR / REL_PROCESSED_DIR_WEB

CONTAINERS_DIR = _project_subdir(_CONTAINERS_DIR_OVERRIDE, 'containers')
CONFIGS_DIR = _project_subdir(_CONFIGS_DIR_OVERRIDE, 'herc-configs')
OVERLAY_DIR = Path()


def resolve_container(name: str, containers_dir: Path = CONTAINERS_DIR) -> Path:
    """Return the newest matching `<name>*.sif` in `containers_dir`.

    Wraps educelab-hpc `find_container` (which version-sorts matches) and takes
    the highest version. Exits with a clear message if nothing matches, so a
    missing or misnamed container fails loudly at the point of use — up front in
    the submit script, or at stage startup for a standalone run."""
    matches = find_container(containers_dir, name)
    if not matches:
        raise SystemExit(
            f"ERROR: no '{name}' container (matching '{name}*.sif') found in "
            f"{containers_dir}")
    return matches[-1]


def exclusion_filter(exclude_list):
    if isinstance(exclude_list, str):
        exclude_list = [exclude_list]

    def f(record: logging.LogRecord):
        for e in exclude_list:
            if e in record.name:
                return False
        return True

    return f


def setup_logging(level=logging.INFO, exclude=None):
    msg_fmt = '[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s'
    dt_fmt = '%Y-%m-%d %H:%M:%S %Z'
    logging.basicConfig(level=level, format=msg_fmt, datefmt=dt_fmt)
    logging.getLogger().handlers[0].formatter.converter = time.gmtime

    if exclude is not None:
        logging.getLogger().handlers[0].addFilter(exclusion_filter(exclude))


def find_n(directory: Path, pattern, cnt=1) -> Tuple[
    Union[Path, List[Path], None], Optional[str]]:
    f = list(directory.glob(pattern))
    if len(f) != cnt:
        msg = f"Found {len(f)} file(s) matching pattern '{pattern}'"
        if len(f):
            msg += f': {f}'
        return None, msg
    if cnt == 1:
        f = f[0]
    return f, None


def save_config_file(path, pipeline_batch):
    with open(path, 'w', newline='') as jsonfile:
        json.dump(pipeline_batch, jsonfile)


def load_config_file(path):
    with open(path, newline='') as jsonfile:
        data = json.load(jsonfile)
    return data
