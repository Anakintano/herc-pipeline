"""Pipeline output dataset metadata.

Helpers for building, reading, hashing, and writing the `metadata.json` file
that every processed dataset directory carries. See METADATA_SCHEMA.md for the
schema definition.
"""
from __future__ import print_function

import hashlib
import json
import logging
import os
import subprocess as sp
import uuid as _uuid
from datetime import datetime as dt, timezone as tz
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

SCHEMA_VERSION = '2.0'

DATASET_TYPE_PGS_RAW = 'pgs_raw'
DATASET_TYPE_SPECTRAL_RAW = 'spectral_raw'
DATASET_TYPE_PGS_PROCESSED = 'pgs_processed'
DATASET_TYPE_SPECTRAL_PROCESSED = 'spectral_processed'
DATASET_TYPE_REGISTRATION = 'registration'
DATASET_TYPE_WEB = 'web'

_RAW_DATASET_TYPES = {DATASET_TYPE_PGS_RAW, DATASET_TYPE_SPECTRAL_RAW}

METADATA_FILENAME = 'metadata.json'
METADATA_TMP_FILENAME = 'metadata.json.tmp'

_ISO_FMT = '%Y-%m-%dT%H:%M:%SZ'


class SampleMismatchError(Exception):
    """Raised when parent samples disagree on EduceLab UUID."""


def now_utc_iso() -> str:
    return dt.now(tz.utc).strftime(_ISO_FMT)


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


def git_info(repo_path: Optional[Path] = None) -> Dict[str, Any]:
    if repo_path is None:
        repo_path = Path(__file__).resolve().parent
    try:
        commit = sp.check_output(
            ['git', 'rev-parse', 'HEAD'], cwd=str(repo_path),
            stderr=sp.DEVNULL).decode().strip()
        branch = sp.check_output(
            ['git', 'rev-parse', '--abbrev-ref', 'HEAD'], cwd=str(repo_path),
            stderr=sp.DEVNULL).decode().strip()
        dirty_status = sp.check_output(
            ['git', 'status', '--porcelain'], cwd=str(repo_path),
            stderr=sp.DEVNULL).decode().strip()
        return {
            'commit': commit,
            'branch': branch,
            'dirty': bool(dirty_status),
        }
    except (sp.CalledProcessError, FileNotFoundError, OSError):
        return {'commit': None, 'branch': None, 'dirty': None}


def container_entry(role: str, container_path: Optional[Any],
                    overlay_path: Optional[Any] = None) -> Dict[str, Any]:
    if container_path is None or str(container_path) == 'local':
        return {
            'role': role,
            'path': str(container_path) if container_path is not None else None,
            'sha256': None,
            'overlay': None,
        }
    cp = Path(container_path)
    entry: Dict[str, Any] = {
        'role': role,
        'path': str(cp),
        'sha256': hash_file(cp) if cp.exists() else None,
    }
    if overlay_path is not None and Path(overlay_path).exists():
        op = Path(overlay_path)
        entry['overlay'] = {'path': str(op), 'sha256': hash_file(op)}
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


def recon_sfm_scene(recon_root: Path) -> Optional[Path]:
    """Locate the structured SfM scene the reconstructed mesh lives in.

    `recon_root` is a directory holding a pgs-recon `metadata.json` and its
    `mvg/` tree (either a live recon working dir, or a registration working dir
    with the recon archive extracted into it). pgs-recon records its solved
    scenes in `paths`, keyed `sfm_recon_structured` (preferred — carries
    structure) and `sfm_recon`. Those values are absolute paths from the
    original run, so they are re-rooted under `recon_root`. Returns None if no
    scene can be found.
    """
    recon_root = Path(recon_root)
    meta_path = recon_root / METADATA_FILENAME
    if not meta_path.exists():
        return None
    with open(meta_path) as f:
        meta = json.load(f)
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
        for cand in candidates:
            if cand.exists():
                return cand
    return None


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


def build_parent_entry(role: str, parent_dir: Path,
                       parent_dataset_type: str) -> Dict[str, Any]:
    meta = read_parent_metadata(parent_dir)
    return {
        'role': role,
        'uuid': extract_parent_uuid(meta, parent_dataset_type),
        'dataset_type': parent_dataset_type,
        'path': two_component_path(parent_dir),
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


def directory_entries(directory: Path, base: Path) -> List[Dict[str, Any]]:
    """Recursively enumerate every file under directory, relative to base."""
    directory = Path(directory)
    files = sorted(p for p in directory.rglob('*') if p.is_file())
    return file_entries(files, base)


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
    repo_path: Optional[Path] = None,
) -> Dict[str, Any]:
    git = git_info(repo_path)
    return {
        'schema_version': SCHEMA_VERSION,
        'dataset_type': dataset_type,
        'uuid': str(_uuid.uuid4()),
        'created_at': now_utc_iso(),
        'completed_at': None,
        'duration_seconds': None,
        'complete': False,
        'overrides': list(overrides),
        'parents': parents,
        'sample': sample,
        'software': {
            'pipeline': {
                'name': pipeline_name,
                'git_commit': git['commit'],
                'git_branch': git['branch'],
                'git_dirty': git['dirty'],
            },
            'containers': containers,
        },
        'environment': {
            'slurm_job_id': slurm_job_id,
            'slurm_node': slurm_node,
            'uber_job_id': uber_job_id,
        },
        'parameters': {
            'processing': processing_params,
            'invocation': {
                'argv': list(invocation_argv),
                'explicit_args': list(invocation_explicit),
            },
        },
        'outputs': {},
    }


def write_intermediate(working_dir: Path, metadata: Dict[str, Any]) -> Path:
    """Write metadata.json.tmp into working_dir; returns its path."""
    path = Path(working_dir) / METADATA_TMP_FILENAME
    atomic_write_json(path, metadata)
    return path


def finalize(working_dir: Path, metadata: Dict[str, Any],
             outputs: Dict[str, Any]) -> Path:
    """Write the final metadata.json into working_dir, delete the .tmp file.

    Returns the path of the final file.
    """
    metadata['outputs'] = outputs
    completed = dt.now(tz.utc)
    metadata['completed_at'] = completed.strftime(_ISO_FMT)
    try:
        created = dt.strptime(metadata['created_at'], _ISO_FMT).replace(
            tzinfo=tz.utc)
        metadata['duration_seconds'] = int(
            (completed - created).total_seconds())
    except (KeyError, ValueError, TypeError):
        metadata['duration_seconds'] = None
    metadata['complete'] = True
    final_path = Path(working_dir) / METADATA_FILENAME
    atomic_write_json(final_path, metadata)
    tmp_path = Path(working_dir) / METADATA_TMP_FILENAME
    if tmp_path.exists():
        tmp_path.unlink()
    return final_path
