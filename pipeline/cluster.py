"""Cluster-specific environment configuration.

Per-cluster Slurm and module settings (accounts, partitions, GPU gres, apptainer
modules, scratch/project roots) so the pipeline moves between clusters by
switching a profile rather than editing code. Profiles come from a bundled
``configs/clusters.toml`` with an optional
``~/.config/educelab-hpc/clusters.toml`` merged on top, per cluster.
`load_profile()` reads one into a frozen `ClusterProfile`, choosing by the
explicit ``name`` argument (the submitters' ``--cluster``), then ``$EL_CLUSTER``,
then the config's ``active`` key.

The user config may also carry a ``[deploy]`` table -- where finished web
datasets are published to -- read by `load_deploy_profile()`.

A profile is a **value**, fully resolved at construction, and there is
deliberately no module-level "active profile" to mutate -- what an earlier design
got wrong, snapshotting paths at ``common``'s import, before any driver had seen
``--cluster``.

Resolving is side-effect-free, so a tool can load a profile just to print it. A
driver that means to hand its cluster down to the jobs it queues says so with
`export_cluster()`, which writes ``$EL_CLUSTER`` for ``sbatch --export=ALL`` to
forward. That is the whole contract with the stage jobs, which take no
``--cluster``: the environment is authoritative about the *cluster*, the
submitter about *paths*, so the two cannot disagree.
"""
import os
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Optional, Tuple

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


def _expand(path_str) -> Path:
    """Expand ~ and environment variables (e.g. $PROJECT) in a config path."""
    return Path(os.path.expanduser(os.path.expandvars(path_str)))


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


def _load_config() -> dict:
    """The bundled config with the user's merged on top."""
    return _merge(_load_toml(BUNDLED_CONFIG), _load_toml(USER_CONFIG))


def _resolve(name=None):
    """Resolve a (cluster_name, profile) pair from the merged config.

    Precedence for the cluster name: explicit ``name`` > ``$EL_CLUSTER`` >
    the config's ``active`` key.
    """
    config = _load_config()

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


# Globus collection names the transfer jobs move data between. The cluster one
# is a collection over a cluster's scratch filesystem, so it is per-profile; the
# archive is shared. These defaults match the UK deployment.
DEFAULT_CLUSTER_ENDPOINT = 'herc-cluster'
DEFAULT_ARCHIVE_ENDPOINT = 'herc-archive'


@dataclass(frozen=True)
class ClusterProfile:
    """One cluster's Slurm, module and filesystem settings, fully resolved.

    Frozen, and holding no ``Optional`` leftovers: `load_profile()` expands every
    path and applies every default, so a consumer reads a field rather than
    re-deriving what a missing key would have meant, and a profile handed to two
    callers cannot be re-pointed at another cluster under either. Hence also the
    tuple for ``apptainer_modules`` -- a frozen value whose field is a list is only
    shallowly frozen.
    """
    name: str                             # 'lcc', 'ecc'
    scratch_dir: Path                     # env vars already expanded
    project_dir: Path
    cpu_account: str
    gpu_account: str
    cpu_partition: str
    gpu_partition: str
    gpu_gres: str
    apptainer_modules: Tuple[str, ...]
    containers_dir: Path                  # override, else <project_dir>/containers
    configs_dir: Path                     # override, else <project_dir>/herc-configs
    overlay_dir: Path                     # override, else the job's working dir
    cluster_endpoint: str
    archive_endpoint: str                 # where the archive job writes
    stage_endpoint: str                   # where staging reads; defaults to it


def _project_subdir(profile: dict, key: str, project_dir: Path,
                    default_name: str) -> Path:
    """A directory defaulting to ``<project_dir>/<default_name>``.

    A profile may relocate it anywhere with `key` (absolute, or using env vars
    such as $PROJECT). Resolved here, once, so no consumer carries the fallback.
    """
    override = profile.get(key)
    return _expand(override) if override else project_dir / default_name


def load_profile(name: Optional[str] = None) -> ClusterProfile:
    """Load a cluster profile as a frozen, fully resolved value.

    Precedence for the cluster: explicit ``name`` > ``$EL_CLUSTER`` > the
    config's ``active`` key. Nothing is mutated -- in particular ``$EL_CLUSTER``
    is *not* written, so resolving a profile to inspect or print it cannot
    change what a later job runs on. Use `export_cluster()` to do that on
    purpose.
    """
    cluster, profile = _resolve(name)
    project_dir = _expand(profile['project_dir'])
    archive_ep = profile.get('archive_endpoint', DEFAULT_ARCHIVE_ENDPOINT)
    return ClusterProfile(
        name=cluster,
        scratch_dir=_expand(profile['scratch_dir']),
        project_dir=project_dir,
        cpu_account=profile['cpu_account'],
        gpu_account=profile['gpu_account'],
        cpu_partition=profile['cpu_partition'],
        gpu_partition=profile['gpu_partition'],
        gpu_gres=profile['gpu_gres'],
        apptainer_modules=tuple(profile['apptainer_modules']),
        containers_dir=_project_subdir(profile, 'containers_dir', project_dir,
                                       'containers'),
        configs_dir=_project_subdir(profile, 'configs_dir', project_dir,
                                    'herc-configs'),
        # Where `<container-stem>.overlay` files live (see
        # `common.resolve_overlay`). Unset keeps the historical default of the
        # job's working directory -- `Path()` rather than a project subdir, so
        # an existing deployment, which has no such key, behaves as before.
        overlay_dir=(_expand(profile['overlay_dir'])
                     if profile.get('overlay_dir') else Path()),
        cluster_endpoint=profile.get('cluster_endpoint',
                                     DEFAULT_CLUSTER_ENDPOINT),
        archive_endpoint=archive_ep,
        # One collection serves both directions in production. A sandbox that
        # only receives output sets this back to the real archive, or staging
        # goes looking for raw data in an empty tree.
        stage_endpoint=profile.get('stage_endpoint', archive_ep),
    )


# The catalog endpoint. No defaults: a wrong host is a deploy to somewhere nobody
# looks, and a wrong root is an `rsync --delete` over someone else's files, so
# both are named in the config or the deploy refuses to run.
_DEPLOY_REQUIRED_KEYS = ('data_host', 'data_root')


@dataclass(frozen=True)
class DeployProfile:
    """Where finished web datasets are published to, fully resolved.

    Site configuration rather than cluster configuration, but kept in the same
    TOML under a top-level ``[deploy]`` table so there is one config file and one
    user override.

    `data_root` is a remote POSIX path, hence `PurePosixPath`: it is only ever
    handed to rsync, never opened here.
    """
    data_host: str                 # rsync destination, '[user@]host'
    data_root: PurePosixPath       # catalog root on that host
    state_dir: Path                # deployed.json and the staged index
    ssh_identity: Optional[Path]   # ssh key, else whatever the agent offers


def load_deploy_profile(profile: ClusterProfile) -> DeployProfile:
    """Load the ``[deploy]`` table as a frozen, fully resolved value.

    Takes the cluster profile because the state directory is a path on *this*
    cluster: it defaults to ``<project_dir>/web-deploy``, persistent storage
    beside the containers, rather than scratch, whose purge would lose the
    record the catalog index is rebuilt from.
    """
    deploy = _load_config().get('deploy', {})
    missing = [k for k in _DEPLOY_REQUIRED_KEYS if not deploy.get(k)]
    if missing:
        raise RuntimeError(
            f'The [deploy] table is missing required keys: '
            f'{", ".join(missing)}. Add them to {USER_CONFIG}.')
    identity = deploy.get('ssh_identity')
    return DeployProfile(
        data_host=deploy['data_host'],
        data_root=PurePosixPath(deploy['data_root']),
        state_dir=_project_subdir(deploy, 'state_dir', profile.project_dir,
                                  'web-deploy'),
        ssh_identity=_expand(identity) if identity else None,
    )


def export_cluster(profile: ClusterProfile) -> None:
    """Pin `profile` as the cluster every job this process queues inherits.

    Writes ``$EL_CLUSTER``, which ``sbatch --export=ALL`` forwards into each
    stage job, where `load_profile()` reads it back. That round trip is the only
    channel a submitter has to tell its jobs which cluster they are on, so it is
    a named function rather than a side effect of resolving: dropping it would
    silently run the jobs against the config's ``active`` cluster instead.
    """
    os.environ['EL_CLUSTER'] = profile.name
