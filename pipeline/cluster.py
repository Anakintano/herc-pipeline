"""Cluster-specific environment configuration.

Holds the per-cluster Slurm and module settings (accounts, partitions, GPU
gres, apptainer modules, and the scratch/project roots) so the pipeline can
move between HPC clusters by switching a profile rather than editing code.

Profiles are loaded from TOML. A bundled ``configs/clusters.toml`` (beside this
file) provides the defaults; an optional user file at
``~/.config/educelab-hpc/clusters.toml`` (or ``$XDG_CONFIG_HOME/...``) is merged
on top of it, per cluster, so you only specify the keys you want to change.

The active cluster is selected by, in order of precedence:

    1. the ``EL_CLUSTER`` environment variable
    2. the ``active`` key in the merged config

Switching clusters for a run is therefore just ``export EL_CLUSTER=ecc``.
"""
import os
from pathlib import Path
from typing import List, Optional

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib

BUNDLED_CONFIG = Path(__file__).resolve().parent / 'configs' / 'clusters.toml'
USER_CONFIG = Path(
    os.environ.get('XDG_CONFIG_HOME') or (Path.home() / '.config')
) / 'educelab-hpc' / 'clusters.toml'

_REQUIRED_KEYS = (
    'scratch_dir', 'project_dir', 'cpu_account', 'gpu_account',
    'cpu_partition', 'gpu_partition', 'gpu_gres', 'apptainer_modules',
)


def _load_toml(path: Path) -> dict:
    if not path.exists():
        return {}
    with open(path, 'rb') as f:
        return tomllib.load(f)


def _merge(base: dict, override: dict) -> dict:
    """Shallow-merge two config dicts, merging the per-cluster tables."""
    merged = dict(base)
    for key, val in override.items():
        if key == 'clusters' and isinstance(val, dict):
            clusters = dict(merged.get('clusters', {}))
            for name, profile in val.items():
                clusters[name] = {**clusters.get(name, {}), **profile}
            merged['clusters'] = clusters
        else:
            merged[key] = val
    return merged


def _resolve(name=None):
    """Resolve a (cluster_name, profile) pair from the merged config.

    Precedence for the cluster name: explicit ``name`` > ``$EL_CLUSTER`` >
    the config's ``active`` key.
    """
    config = _merge(_load_toml(BUNDLED_CONFIG), _load_toml(USER_CONFIG))

    cluster = name or os.environ.get('EL_CLUSTER') or config.get('active')
    if not cluster:
        raise RuntimeError(
            'No active cluster selected. Pass --cluster, set the EL_CLUSTER '
            f'environment variable, or add an "active" key to {USER_CONFIG} '
            f'or {BUNDLED_CONFIG}.')

    clusters = config.get('clusters', {})
    if cluster not in clusters:
        available = ', '.join(sorted(clusters)) or '(none defined)'
        raise RuntimeError(
            f'Unknown cluster "{cluster}". Available profiles: {available}. '
            f'Define it in {USER_CONFIG}.')

    profile = clusters[cluster]
    missing = [k for k in _REQUIRED_KEYS if k not in profile]
    if missing:
        raise RuntimeError(
            f'Cluster profile "{cluster}" is missing required keys: '
            f'{", ".join(missing)}.')
    return cluster, profile


# Configuration constants for the active cluster. Predeclared so the names and
# their types are visible to readers and tooling; populated by set_active(),
# which is invoked at import (and again by the drivers to honor --cluster).
CLUSTER: str = ''
SCRATCH_DIR: str = ''
PROJECT_DIR: str = ''
CPU_ACCOUNT: str = ''
GPU_ACCOUNT: str = ''
CPU_PARTITION: str = ''
GPU_PARTITION: str = ''
GPU_GRES: str = ''
APPTAINER_MODULES: List[str] = []
CONTAINERS_DIR: Optional[str] = None  # override; None -> <project_dir>/containers
CONFIGS_DIR: Optional[str] = None     # override; None -> <project_dir>/herc-configs


def set_active(name=None):
    """Activate a cluster profile, (re)populating this module's constants.

    Precedence: explicit ``name`` > ``$EL_CLUSTER`` > config ``active`` key.
    The resolved name is written back to ``$EL_CLUSTER`` so that child Slurm
    jobs launched with ``--export=ALL`` inherit the same cluster.
    """
    global CLUSTER, SCRATCH_DIR, PROJECT_DIR, CPU_ACCOUNT, GPU_ACCOUNT
    global CPU_PARTITION, GPU_PARTITION, GPU_GRES, APPTAINER_MODULES
    global CONTAINERS_DIR, CONFIGS_DIR
    CLUSTER, profile = _resolve(name)
    # The two per-cluster roots. May reference env vars ($PROJECT, $PSCRATCH);
    # expanded into paths in common.py.
    SCRATCH_DIR = profile['scratch_dir']
    PROJECT_DIR = profile['project_dir']
    CPU_ACCOUNT = profile['cpu_account']
    GPU_ACCOUNT = profile['gpu_account']
    CPU_PARTITION = profile['cpu_partition']
    GPU_PARTITION = profile['gpu_partition']
    GPU_GRES = profile['gpu_gres']
    APPTAINER_MODULES = list(profile['apptainer_modules'])
    # Optional overrides for the containers/configs dirs, which otherwise
    # default to <project_dir>/{containers,herc-configs}. None -> use default.
    CONTAINERS_DIR = profile.get('containers_dir')
    CONFIGS_DIR = profile.get('configs_dir')
    os.environ['EL_CLUSTER'] = CLUSTER


# Resolve once at import from $EL_CLUSTER / the config's `active` key. Drivers
# may call set_active(args.cluster) afterwards to honor a --cluster flag.
set_active()
