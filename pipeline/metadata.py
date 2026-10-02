"""Pipeline output dataset metadata.

Helpers for building, reading, hashing, and writing the `metadata.json` file
that every processed dataset directory carries. See METADATA_SCHEMA.md for the
schema definition.
"""
import argparse
import hashlib
import json
import logging
import os
import subprocess as sp
import uuid as _uuid
from datetime import datetime as dt, timezone as tz
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

SCHEMA_VERSION = '2.1'

# What the pipelines themselves are at: one semver shared by all of them, recorded
# in every dataset's `software.pipeline.version`, so a corpus can be split by
# output rather than by reading each record's git commit. Any change to a pipeline
# is worth weighing for a bump; METADATA_SCHEMA.md says what moves which component
# and leaves the call to whoever makes the change.
PIPELINE_VERSION = '2.2.0'

DATASET_TYPE_PGS_RAW = 'pgs_raw'
DATASET_TYPE_SPECTRAL_RAW = 'spectral_raw'
DATASET_TYPE_PGS_PROCESSED = 'pgs_processed'
DATASET_TYPE_SPECTRAL_PROCESSED = 'spectral_processed'
DATASET_TYPE_REGISTRATION = 'registration'
DATASET_TYPE_WEB = 'web'

_RAW_DATASET_TYPES = {DATASET_TYPE_PGS_RAW, DATASET_TYPE_SPECTRAL_RAW}

METADATA_FILENAME = 'metadata.json'

# pgs-recon's own manifest. 2.0 renamed it off `metadata.json`, which an EduceLab
# scan directory -- and this pipeline -- already use for something else; the old
# name is still read (never written) by pgs-recon itself, and still what a
# reconstruction or an `intermediate.tar.gz` made before 2.0 carries. Everything
# here reads whichever of the two is present, so an archive from either era
# resolves.
RECON_MANIFEST_FILENAME = 'pgs-recon.json'
RECON_MANIFEST_LEGACY_FILENAME = METADATA_FILENAME
RECON_MANIFEST_NAMES = (RECON_MANIFEST_FILENAME, RECON_MANIFEST_LEGACY_FILENAME)

_ISO_FMT = '%Y-%m-%dT%H:%M:%SZ'


class SampleMismatchError(Exception):
    """Raised when parent samples disagree on EduceLab UUID."""


def now_utc_iso() -> str:
    return dt.now(tz.utc).strftime(_ISO_FMT)


def _elapsed_seconds(start_iso: Optional[str],
                     end: Optional[dt] = None) -> Optional[int]:
    """Whole seconds from an ISO timestamp we wrote to `end` (default now).

    Returns None if the timestamp is missing or unparseable, so a hand-edited
    or truncated record degrades to "unknown" rather than raising.
    """
    if end is None:
        end = dt.now(tz.utc)
    try:
        start = dt.strptime(start_iso, _ISO_FMT).replace(tzinfo=tz.utc)
    except (TypeError, ValueError):
        return None
    return int((end - start).total_seconds())


def hash_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(chunk_size), b''):
            h.update(chunk)
    return h.hexdigest()


def two_component_path(path: Path) -> str:
    parts = Path(path).parts
    if len(parts) >= 2:
        return str(Path(*parts[-2:]))
    return str(path)


def _default_data_root() -> Optional[Path]:
    """The active cluster's data root, or None if this process has no cluster.

    Imported lazily to keep this module stdlib-only at import time: `common`
    pulls in educelab-hpc, and the metadata helpers are used (and tested)
    without it. The `except` also covers `load_profile()` failing to resolve a
    cluster at all, which is a "no data root to be relative to" for our purposes
    rather than something to raise through a metadata write.
    """
    try:
        from cluster import load_profile
        from common import Layout
        return Layout(load_profile()).data_dir
    except Exception:  # pragma: no cover - depends on the installed extras
        return None


def data_relative_path(path: Path, data_root: Optional[Path] = None) -> str:
    """`path` relative to the data root, for recording a parent dataset.

    One string addresses a dataset on either endpoint, since the cluster and archive
    trees mirror each other. Falls back to `two_component_path()` for a path not
    under the data root at all -- what a standalone stage run with a custom
    `--processed-root` produces, and where `relative_to` would raise.
    """
    if data_root is None:
        data_root = _default_data_root()
    if data_root is not None:
        try:
            return str(Path(path).resolve().relative_to(Path(data_root).resolve()))
        except ValueError:
            pass
    return two_component_path(path)


def git_info(repo_path: Optional[Path] = None) -> Dict[str, Any]:
    if repo_path is None:
        repo_path = Path(__file__).resolve().parent
    try:
        # One rev-parse for both values: it takes several revs and prints a line
        # each, so the commit and the branch cost one process rather than two.
        commit, branch = sp.check_output(
            ['git', 'rev-parse', 'HEAD', '--abbrev-ref', 'HEAD'],
            cwd=str(repo_path), stderr=sp.DEVNULL).decode().split()[:2]
        dirty_status = sp.check_output(
            ['git', 'status', '--porcelain'], cwd=str(repo_path),
            stderr=sp.DEVNULL).decode().strip()
        return {
            'commit': commit,
            'branch': branch,
            'dirty': bool(dirty_status),
        }
    except (sp.CalledProcessError, FileNotFoundError, OSError, ValueError):
        return {'commit': None, 'branch': None, 'dirty': None}


def _image_digest(path: Path) -> Optional[str]:
    """sha256 of a container image or overlay, cached in a sidecar file.

    Container images are immutable, version-named files of several GB, and every
    stage job hashes the ones it used into its dataset record -- the single largest
    avoidable read in a run. The digest is written once to `<image>.sha256` and
    keyed on size and mtime, so a replaced file is re-hashed rather than trusted.

    Best-effort in both directions: a malformed sidecar is ignored, and a containers
    directory we cannot write to just means hashing every time. Only a failure to
    read the image itself propagates.
    """
    if not path.exists():
        return None
    try:
        st = path.stat()
        stamp = f'{st.st_size} {int(st.st_mtime)}'
    except OSError:
        return hash_file(path)

    sidecar = path.with_name(path.name + '.sha256')
    try:
        cached_stamp, _, cached = sidecar.read_text().strip().partition('\n')
        if cached_stamp == stamp and cached:
            return cached.strip()
    except (OSError, ValueError):
        pass

    digest = hash_file(path)
    try:
        sidecar.write_text(f'{stamp}\n{digest}\n')
    except OSError:
        pass
    return digest


def container_entry(role: str, container_path: Optional[Any],
                    overlay_path: Optional[Any] = None) -> Dict[str, Any]:
    if container_path is None:
        return {
            'role': role,
            'path': None,
            'sha256': None,
            'overlay': None,
        }
    cp = Path(container_path)
    entry: Dict[str, Any] = {
        'role': role,
        'path': str(cp),
        'sha256': _image_digest(cp),
    }
    if overlay_path is not None and Path(overlay_path).exists():
        op = Path(overlay_path)
        entry['overlay'] = {'path': str(op), 'sha256': _image_digest(op)}
    else:
        entry['overlay'] = None
    return entry


def explicit_arg_dests(parser, argv: Sequence[str]) -> List[str]:
    """Return argparse dest names for options explicitly given in argv."""
    long_to_dest: Dict[str, str] = {}
    short_to_dest: Dict[str, str] = {}
    for action in parser._actions:
        for opt in action.option_strings:
            if opt.startswith('--'):
                long_to_dest[opt] = action.dest
            elif opt.startswith('-'):
                short_to_dest[opt] = action.dest
    seen: set = set()
    for tok in argv:
        name = tok.split('=', 1)[0]
        if name in long_to_dest:
            seen.add(long_to_dest[name])
        elif name in short_to_dest:
            seen.add(short_to_dest[name])
    return sorted(seen)


# pgs-recon stages that hand an SfM scene down the chain, latest first. The
# scene the mesh was built from is the one `convert` consumed, so that is the
# first thing we look for; the rest are fallbacks for a manifest whose convert
# record predates or postdates the run we care about.
_SFM_STAGE_ROLES = (('convert', 'inputs'), ('autoscale', 'outputs'),
                    ('robust', 'outputs'), ('sfm', 'outputs'))


def _first_existing(candidates: Iterable[Path]) -> Optional[Path]:
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def _load_json(path: Path) -> Any:
    """Parse a JSON file, or return None if it is absent or unreadable."""
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def find_recon_manifest(recon_root: Path) -> Optional[Path]:
    """The pgs-recon manifest in `recon_root`, under whichever name it has.

    `pgs-recon.json` if present, else the pre-2.0 `metadata.json` -- but never one of
    *our* dataset records, which wear that older name too. Telling those apart is
    what lets this be called against a recon working directory, where
    `write_metadata()` has our own `metadata.json` from the first job on.
    """
    recon_root = Path(recon_root)
    current = recon_root / RECON_MANIFEST_FILENAME
    if current.is_file():
        return current
    legacy = recon_root / RECON_MANIFEST_LEGACY_FILENAME
    if legacy.is_file() and not is_pipeline_metadata(_load_json(legacy)):
        return legacy
    return None


def recon_sfm_scene(recon_root: Path) -> Optional[Path]:
    """Locate the structured SfM scene the reconstructed mesh lives in.

    `recon_root` holds a pgs-recon manifest and its `mvg/` tree (a live recon
    working dir, or a registration working dir with the recon archive extracted).
    Returns None if no scene can be found.

    Two records can name the scene, and the per-stage one is authoritative:
    `stages`, where `convert`'s `sfm` input is exactly the scene the MVS mesh was
    built from; and `paths`, keyed `sfm_recon_structured` or `sfm_recon`.

    `paths` is a fallback for pre-2.0 manifests only, and a poor one even there: a
    staged run overwrites it with whichever job wrote the manifest last, so a job
    running only `texture` leaves the key absent from the archived manifest. 2.0
    stopped recording artifacts there for exactly that reason.
    """
    recon_root = Path(recon_root)
    meta_path = find_recon_manifest(recon_root)
    if meta_path is None:
        return None
    meta = _load_json(meta_path)
    if not isinstance(meta, dict):
        return None

    stages = meta.get('stages') or {}
    for stage, role in _SFM_STAGE_ROLES:
        rel = ((stages.get(stage) or {}).get(role) or {}).get('sfm')
        if not rel:
            continue
        found = recon_root / rel
        found = found if found.exists() else None
        if found is not None:
            return found

    paths = meta.get('paths', {})
    base = paths.get('output')
    for key in ('sfm_recon_structured', 'sfm_recon'):
        raw = paths.get(key)
        if not raw:
            continue
        p = Path(raw)
        candidates: List[Path] = []
        if base:
            try:
                candidates.append(recon_root / p.relative_to(base))
            except ValueError:
                pass
        # Fall back to matching the scene file by name under mvg/.
        candidates.extend(sorted(recon_root.glob(f'mvg/**/{p.name}')))
        found = _first_existing(candidates)
        if found is not None:
            return found
    return None


def recon_textured_mesh_rel(recon_root: Path) -> Optional[str]:
    """Where pgs-recon's `texture` stage put the mesh, relative to the run root.

    Unlike `recon_sfm_scene()` this returns the recorded path rather than resolving
    it against the filesystem, because the caller names it to `tar` to get the file
    extracted in the first place. Reads the same stage record as pgs-recon's own
    `resolve_textured_mesh()`, so what this names is what that will look for.
    """
    meta_path = find_recon_manifest(recon_root)
    if meta_path is None:
        return None
    meta = _load_json(meta_path)
    if not isinstance(meta, dict):
        return None
    stages = meta.get('stages') or {}
    return ((stages.get('texture') or {}).get('outputs') or {}).get('mesh')


# Per-stage execution facts worth keeping out of the intermediate archive. Copied
# under pgs-recon's own key names (and its own units — `max_rss_units` says
# which) so the numbers mean exactly what that tool recorded.
#
# The face counts are `coarsen`'s, which records them as stage facts rather than
# as outputs (pgs-recon ADR 0009). They are that stage's drift canary: the ratio
# it achieved was only ever observable in `RefineMesh`'s own log, and disabling
# that pass removes it, so a rig or `--densify-resolution-level` change shows up
# as `achieved_ratio` moving off 0.375 instead of passing unnoticed. Absent from
# every other stage's record, and `if k in record` simply skips them there.
_RECON_STAT_KEYS = ('status', 'started', 'finished', 'elapsed_s', 'max_rss',
                    'max_rss_units', 'max_rss_exact',
                    'input_faces', 'target_faces', 'achieved_faces',
                    'achieved_ratio')


def recon_stage_stats(recon_root: Path) -> List[Dict[str, Any]]:
    """Lift pgs-recon's per-stage timing/peak-memory records from its manifest.

    The manifest goes into `intermediate.tar.gz` and is then removed, which would
    leave the only record of what each stage cost on the archive rather than in the
    dataset. Returns [] when `recon_root` holds no pgs-recon manifest -- including
    once it has been packaged away.
    """
    meta_path = find_recon_manifest(recon_root)
    if meta_path is None:
        return []
    meta = _load_json(meta_path)
    stages = meta.get('stages') if isinstance(meta, dict) else None
    if not isinstance(stages, dict):
        return []
    stats = []
    for stage, record in stages.items():
        if not isinstance(record, dict):
            continue
        entry = {'stage': stage}
        entry.update({k: record[k] for k in _RECON_STAT_KEYS if k in record})
        stats.append(entry)
    return stats


def recon_stage_record(recon_root: Path, stage: str) -> Dict[str, Any]:
    """One pgs-recon stage's whole manifest record, or {} if there is none.

    `recon_stage_stats` deliberately narrows each record to the sizing keys;
    this returns it intact, for a caller that needs what the stage actually
    did -- the `commands` it ran and the `outputs` it declared. Those are how
    an artifact pgs-recon wrote but left out of `outputs` (a landmark dump,
    say) is still findable, without hardcoding pgs-recon's own file names.
    """
    meta_path = find_recon_manifest(recon_root)
    if meta_path is None:
        return {}
    meta = _load_json(meta_path)
    stages = meta.get('stages') if isinstance(meta, dict) else None
    record = stages.get(stage) if isinstance(stages, dict) else None
    return record if isinstance(record, dict) else {}


def read_parent_metadata(parent_dir: Path) -> Dict[str, Any]:
    meta_path = Path(parent_dir) / METADATA_FILENAME
    if not meta_path.exists():
        raise FileNotFoundError(
            f'Parent metadata not found at {meta_path}')
    with open(meta_path) as f:
        return json.load(f)


def extract_parent_uuid(parent_meta: Dict[str, Any],
                        parent_dataset_type: str) -> Optional[str]:
    if parent_dataset_type in _RAW_DATASET_TYPES:
        return parent_meta.get('scan', {}).get('uuid')
    return parent_meta.get('uuid')


def build_parent_entry(role: str, parent_dir: Path, parent_dataset_type: str,
                       data_root: Optional[Path] = None) -> Dict[str, Any]:
    meta = read_parent_metadata(parent_dir)
    return {
        'role': role,
        'uuid': extract_parent_uuid(meta, parent_dataset_type),
        'dataset_type': parent_dataset_type,
        # Data-root-relative for raw and processed parents alike. The two-component
        # form this used to record would still *work* under the object-scoped
        # layout -- it would just silently go on saying `PGS/<dataset>`, a path no
        # longer resolvable from any root.
        'path': data_relative_path(parent_dir, data_root),
    }


def get_parent_sample(parent_dir: Path) -> Dict[str, Any]:
    return read_parent_metadata(parent_dir).get('sample', {})


def verify_sample_consistency(samples: 'dict[str, dict]',
                              override: bool = False) -> Dict[str, Any]:
    """Verify parent samples all share the same EduceLab UUID.

    `samples` is an ordered dict keyed by role. The canonical sample is the
    first entry. Raises SampleMismatchError on mismatch unless override is set,
    in which case a warning is logged and the canonical sample is returned.
    The error message is prefixed with `SAMPLE_MISMATCH ` followed by a JSON
    payload, so automation can parse it.
    """
    if not samples:
        return {}
    role_uuids = {role: s.get('EduceLab UUID') for role, s in samples.items()}
    unique = set(role_uuids.values())
    canonical_role = next(iter(samples))
    canonical = samples[canonical_role]
    if len(unique) <= 1:
        return canonical
    payload = {'error': 'sample_uuid_mismatch', 'parents': role_uuids}
    msg = 'SAMPLE_MISMATCH ' + json.dumps(payload)
    logger = logging.getLogger('pipeline-metadata')
    if override:
        logger.warning(
            '%s (override active; continuing with canonical role=%s)',
            msg, canonical_role)
        return canonical
    logger.error(msg)
    raise SampleMismatchError(msg)


def atomic_write_json(path: Path, data: Dict[str, Any]) -> None:
    path = Path(path)
    tmp = path.with_name(path.name + '.write-tmp')
    with open(tmp, 'w') as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def file_entry(path: Path, base: Path) -> Dict[str, Any]:
    p = Path(path)
    return {
        'path': str(p.relative_to(base)),
        'size_bytes': p.stat().st_size,
        'sha256': hash_file(p),
    }


def file_entries(paths: Iterable[Path], base: Path) -> List[Dict[str, Any]]:
    return [file_entry(p, base) for p in paths]


def mesh_sidecars(mesh: Path) -> List[Path]:
    """The .mtl files an OBJ names, and the texture images those reference.

    A mesh whose atlas exceeds the texture cap ships as several pages, so its
    textures are a list rather than `mesh.with_suffix('.jpg')`. References that
    do not resolve are skipped: this records what shipped, and is no validator.
    """
    mesh = Path(mesh)
    found: List[Path] = []

    def _add(path: Path) -> bool:
        if path.is_file() and path not in found:
            found.append(path)
            return True
        return False

    for line in mesh.read_text(errors='replace').splitlines():
        if not line.startswith('mtllib '):
            continue
        for name in line.split()[1:]:
            mtl = mesh.parent / name
            if not _add(mtl):
                continue
            for mtl_line in mtl.read_text(errors='replace').splitlines():
                # `map_Kd [options] <file>`: the filename is the last token, and
                # OpenMVS writes no options.
                if mtl_line.startswith('map_Kd ') and mtl_line.split()[1:]:
                    _add(mesh.parent / mtl_line.split()[-1])
    return found


def directory_entries(directory: Path, base: Path) -> List[Dict[str, Any]]:
    """Recursively enumerate every file under directory, relative to base."""
    directory = Path(directory)
    files = sorted(p for p in directory.rglob('*') if p.is_file())
    return file_entries(files, base)


def stage_entry(stage: Optional[str], *, slurm_job_id: str, slurm_node: str,
                argv: Sequence[str],
                git_commit: Optional[str] = None) -> Dict[str, Any]:
    """Build an open (unfinished) entry for `environment.stages`.

    One entry per SLURM job that worked on the dataset. `stage` is None when a
    single job ran the whole pipeline. `git_commit` is per entry because a
    multi-day job chain can straddle a repo update; pass it when the caller
    already has git info, to save a second subprocess.
    """
    if git_commit is None:
        git_commit = git_info()['commit']
    return {
        'stage': stage,
        'slurm_job_id': slurm_job_id,
        'slurm_node': slurm_node,
        'started': now_utc_iso(),
        'finished': None,
        'elapsed_seconds': None,
        'peak_rss_kb': None,
        'argv': list(argv),
        'git_commit': git_commit,
    }


def append_stage_entry(metadata: Dict[str, Any], stage: Optional[str], *,
                       slurm_job_id: str, slurm_node: str,
                       argv: Sequence[str]) -> Dict[str, Any]:
    """Append an open stage entry to `metadata` and return it.

    Appended, never replaced: a stage that failed and was resubmitted leaves
    both attempts on the record, and an entry whose `finished` is still null is
    the signature of a job that died without running Python (OOM, timeout,
    scancel).
    """
    entry = stage_entry(stage, slurm_job_id=slurm_job_id,
                        slurm_node=slurm_node, argv=argv)
    env = metadata.setdefault('environment', {})
    env.setdefault('stages', []).append(entry)
    return entry


def close_stage_entry(metadata: Dict[str, Any],
                      peak_rss_kb: Optional[int] = None
                      ) -> Optional[Dict[str, Any]]:
    """Stamp `finished`/`elapsed_seconds` on the newest still-open stage entry.

    A no-op when every entry is already closed, so calling it twice -- or on a
    resumed job whose entry another attempt closed -- is safe.

    `peak_rss_kb` is what the job's heaviest child process tree cost, the quantity
    its `--mem` request has to cover. Per entry rather than per dataset because each
    stage job is sized separately.
    """
    stages = (metadata.get('environment') or {}).get('stages') or []
    for entry in reversed(stages):
        if entry.get('finished') is None:
            finished = dt.now(tz.utc)
            entry['finished'] = finished.strftime(_ISO_FMT)
            entry['elapsed_seconds'] = _elapsed_seconds(entry.get('started'),
                                                        finished)
            if peak_rss_kb:
                entry['peak_rss_kb'] = int(peak_rss_kb)
            return entry
    return None


def compute_seconds(metadata: Dict[str, Any]) -> Optional[int]:
    """Seconds actually spent computing, summed over the closed stage entries.

    Differs from `duration_seconds` (wall clock from `created_at`) by the queue
    waits between the jobs of a staged pipeline. Returns None when no entry has
    a usable elapsed time.
    """
    stages = (metadata.get('environment') or {}).get('stages') or []
    values = [e.get('elapsed_seconds') for e in stages]
    values = [v for v in values if isinstance(v, (int, float))]
    return int(sum(values)) if values else None


def new_dataset_uuid() -> str:
    """A fresh UUID for one output dataset."""
    return str(_uuid.uuid4())


def dataset_uuid_arg(value: str) -> str:
    """argparse `type` for `--dataset-uuid`: the UUID in canonical form."""
    try:
        return str(_uuid.UUID(value))
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{value}' is not a UUID") from None


def add_dataset_uuid_arg(group) -> None:
    """Register `--dataset-uuid` on a stage script's parser or arg group."""
    group.add_argument(
        '--dataset-uuid', type=dataset_uuid_arg, default=None,
        help='UUID for the output dataset, as the submitter recorded it in '
             'hercdb (default: mint a new one)')


def initial_metadata(
    *,
    dataset_type: str,
    pipeline_name: str,
    parents: List[Dict[str, Any]],
    sample: Dict[str, Any],
    containers: List[Dict[str, Any]],
    processing_params: Dict[str, Any],
    invocation_argv: Sequence[str],
    invocation_explicit: Sequence[str],
    overrides: Sequence[str],
    slurm_job_id: str,
    slurm_node: str,
    uber_job_id: Optional[str],
    stage: Optional[str] = None,
    dataset_uuid: Optional[str] = None,
) -> Dict[str, Any]:
    """Open a dataset's record.

    `dataset_uuid` is the UUID the submitter minted and sent to hercdb. A
    standalone run has none and gets a fresh one.
    """
    git = git_info()
    return {
        'schema_version': SCHEMA_VERSION,
        'dataset_type': dataset_type,
        'uuid': dataset_uuid or new_dataset_uuid(),
        'created_at': now_utc_iso(),
        'completed_at': None,
        'duration_seconds': None,
        'compute_seconds': None,
        'complete': False,
        'overrides': list(overrides),
        'parents': parents,
        'sample': sample,
        'software': {
            'pipeline': {
                'name': pipeline_name,
                'version': PIPELINE_VERSION,
                'git_commit': git['commit'],
                'git_branch': git['branch'],
                'git_dirty': git['dirty'],
            },
            'containers': containers,
        },
        # One entry per job that worked on this dataset. A pipeline that runs as
        # a single job gets a one-element list whose `stage` is null.
        'environment': {
            'uber_job_id': uber_job_id,
            'stages': [stage_entry(stage, slurm_job_id=slurm_job_id,
                                   slurm_node=slurm_node,
                                   argv=invocation_argv,
                                   git_commit=git['commit'])],
        },
        'parameters': {
            'processing': processing_params,
            'invocation': {
                'argv': list(invocation_argv),
                'explicit_args': list(invocation_explicit),
            },
        },
        'outputs': {},
        # Three categories, and the record needs a name for each: `parameters`
        # is what was requested, `outputs` is what was produced as fetchable
        # files, and this is what was *measured* about the result. Without it a
        # measurement has only two bad homes -- `parameters`, which then stops
        # answering "what did we ask for", or `outputs`, whose values are all
        # `file_entry()` shaped and are how downstream pipelines locate
        # deliverables. Scalars only, keyed by what they measure; the
        # evidence a ratio came from belongs here too, so it can be re-checked.
        'measurements': {},
    }


def record_measurements(metadata: Dict[str, Any],
                        values: Dict[str, Any]) -> None:
    """Merge measured values into the dataset record, dropping unknowns.

    A None means the measurement could not be taken (an absent input, a stage
    range that did not run it), which is not the same as a measured zero -- so
    it is left out rather than recorded. `setdefault` because a record written
    before this key existed is still appendable.
    """
    block = metadata.setdefault('measurements', {})
    block.update({k: v for k, v in values.items() if v is not None})


def write_metadata(working_dir: Path, metadata: Dict[str, Any]) -> Path:
    """Write the dataset record into working_dir; returns its path.

    Called repeatedly as a run progresses, at its final name from the first
    write: `complete` is what says whether the record describes a finished
    dataset, and `atomic_write_json` means a reader never sees a partial one.
    (Until pgs-recon 2.0 renamed its manifest, this name was taken in a recon
    working directory, and the record had to spend the run under a `.tmp`
    suffix.)
    """
    path = Path(working_dir) / METADATA_FILENAME
    atomic_write_json(path, metadata)
    return path


def read_metadata(working_dir: Path) -> Dict[str, Any]:
    """Load the dataset record a previous job of this pipeline wrote.

    This is how a staged pipeline hands the record from one job to the next.
    Raises FileNotFoundError when there is none — which for a middle stage means
    its predecessor never got far enough to write one — including when the name
    is taken by a record that is not ours (`is_pipeline_metadata`), as it is in a
    working directory a pre-2.0 pgs-recon wrote its manifest into.
    """
    path = Path(working_dir) / METADATA_FILENAME
    data = _load_json(path)
    if not is_pipeline_metadata(data):
        raise FileNotFoundError(f'No dataset metadata at {path}')
    return data


def is_pipeline_metadata(data: Any) -> bool:
    """Whether `data` is one of our dataset records (vs. a tool's own manifest).

    `metadata.json` is also what a pre-2.0 pgs-recon called its manifest and what
    an EduceLab scan directory calls its descriptor, so anything reading that
    name out of a directory both tools have written to has to be able to tell
    them apart. See `find_recon_manifest()` for the other side of the same
    question.
    """
    return (isinstance(data, dict) and 'schema_version' in data
            and 'dataset_type' in data)


def finalize(working_dir: Path, metadata: Dict[str, Any],
             outputs: Dict[str, Any],
             peak_rss_kb: Optional[int] = None) -> Path:
    """Stamp the dataset record complete and write it into working_dir.

    Closes the last open stage entry, so a pipeline that runs as a single job
    gets its elapsed time (and `peak_rss_kb`, if it measured one) recorded
    without doing anything else.

    Returns the path of the record, which is the one `write_metadata()` has been
    updating all along: this sets `complete`, it does not move anything.
    """
    metadata['outputs'] = outputs
    close_stage_entry(metadata, peak_rss_kb=peak_rss_kb)
    completed = dt.now(tz.utc)
    metadata['completed_at'] = completed.strftime(_ISO_FMT)
    metadata['duration_seconds'] = _elapsed_seconds(metadata.get('created_at'),
                                                    completed)
    metadata['compute_seconds'] = compute_seconds(metadata)
    metadata['complete'] = True
    return write_metadata(working_dir, metadata)
