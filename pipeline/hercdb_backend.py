"""Data-access backend for the pipeline submit scripts.

Hides the difference between talking to hercdb directly (Neo4j via
``GraphDBConnection``) and talking to it over the REST API (``HercClient``), so
the selection/orchestration code stays backend-agnostic. Both implementations
expose the same small surface:

    check()                                   -> bool      connectivity / auth ok?
    get_subdivisions(pherc)                   -> dict|None {pherc, cornici, pezzi}
    get_datasets_for_educelabid(uuid, ds_type,
                                newest_completed=False) -> list[dict]
    resolve(name)                             -> list[dict] ranked [{displayName, score}]
    initialize_pipeline(pipeline_id, artifact_uuid, datetime)        -> dict|None
    initialize_process(pipeline_id, proc_type, input_dataset_paths,
                       output_dataset_path, slurm_id, start_datetime) -> dict|None
    update_process_status(pipeline_id, proc_type, status, end_datetime) -> dict|None
    delete_pipeline(pipeline_id)              -> dict|None

The read methods (check / get_subdivisions / get_datasets_for_educelabid /
resolve) back sample selection; the write methods record submitted pipelines and
update process status as stages finish.

``ds_type`` is the string ``"PGSRaw"`` or ``"SpectralRaw"`` on both backends; the
direct backend maps it to hercdb's ``DatasetType`` enum internally.

Selected at runtime with ``--backend {direct,client}`` (default ``client``, which
decouples the login node from Neo4j; ``direct`` is the no-server fallback that
talks straight to the database).
"""
import logging
import os
from functools import lru_cache
from pathlib import Path

import requests

from educelab import hercdb

logger = logging.getLogger(__name__)

# Fallback credential file for the REST (`client`) backend. Read directly by
# both the submitting process (add_backend_args) and the compute-node stage
# scripts (hercdb_status._report), so HERCDB_TOKEN never has to be forwarded
# through `sbatch --export=ALL` (which every stage job's environment inherits
# in full). Must be chmod 600 -- see pipeline/README.md's hercdb section.
CLIENT_ENV_PATH = Path.home() / '.hercdb_client.env'


@lru_cache(maxsize=1)
def _load_client_env_file():
    """Best-effort parse of CLIENT_ENV_PATH as KEY=VALUE (optionally
    `export KEY=VALUE`) lines. Returns {} if the file doesn't exist or a line
    can't be parsed; never raises."""
    if not CLIENT_ENV_PATH.exists():
        return {}
    values = {}
    try:
        for line in CLIENT_ENV_PATH.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            if line.startswith('export '):
                line = line[len('export '):]
            if '=' not in line:
                continue
            key, _, val = line.partition('=')
            values[key.strip()] = val.strip().strip('"\'')
    except OSError as e:
        logger.warning('could not read %s: %s', CLIENT_ENV_PATH, e)
        return {}
    return values


def _cfg_val(env_key, default=None):
    """Resolve a hercdb client config value: env var, then CLIENT_ENV_PATH,
    then default."""
    val = os.environ.get(env_key)
    if val is not None:
        return val
    return _load_client_env_file().get(env_key, default)


class DirectBackend:
    """Talks straight to Neo4j via hercdb.GraphDBConnection (no server required)."""

    def __init__(self):
        hercdb.config.request_required()
        self._db = hercdb.connect()

    def check(self) -> bool:
        return bool(self._db.verify_connection())

    def get_subdivisions(self, pherc):
        return self._db.list_cornici_and_pezzi_for_pherc(pherc)

    def get_datasets_for_educelabid(self, uuid, ds_type, newest_completed=False):
        from educelab.hercdb.db import DatasetType
        dt = DatasetType(ds_type) if ds_type else None
        return self._db.find_datasets_for_educelabid_with_predecessors(
            uuid, ds_type=dt, newest_completed=newest_completed)

    def resolve(self, name, limit=10):
        raw = self._db.fuzzy_find_node(name, label="PHerc", limit=limit)
        return [{'displayName': r['displayName'], 'score': r['score']} for r in raw]

    def initialize_pipeline(self, pipeline_id, artifact_uuid, datetime):
        return self._db.initialize_pipeline(pipeline_id, artifact_uuid, datetime)

    def initialize_process(self, pipeline_id, proc_type, input_dataset_paths,
                           output_dataset_path, slurm_id, start_datetime):
        return self._db.initialize_process(
            pipeline_id, proc_type, input_dataset_paths,
            output_dataset_path, slurm_id, start_datetime)

    def update_process_status(self, pipeline_id, proc_type, status, end_datetime):
        return self._db.update_process_status(
            pipeline_id, proc_type, status, end_datetime)

    def delete_pipeline(self, pipeline_id):
        return self._db.delete_pipeline(pipeline_id)


def _not_found_as_none(fn, *args, not_found_codes=(404,), **kwargs):
    """Call fn(*args, **kwargs); map an HTTPError with one of not_found_codes
    to None (mirroring the direct backend's None-on-missing convention).
    Any other HTTPError (or non-HTTP exception) propagates."""
    try:
        return fn(*args, **kwargs)
    except requests.exceptions.HTTPError as e:
        if e.response is not None and e.response.status_code in not_found_codes:
            return None
        raise


class ClientBackend:
    """Talks to the REST API via HercClient (decoupled from Neo4j)."""

    def __init__(self, host, token, port=8000, scheme="http"):
        from educelab.hercdb.client import HercClient
        self._client = HercClient(host=host, token=token, port=port, scheme=scheme)

    def check(self) -> bool:
        try:
            return bool(self._client.check_token().get("valid"))
        except requests.exceptions.RequestException as e:
            logger.warning('hercdb: connection check failed: %s', e)
            return False

    def get_subdivisions(self, pherc):
        # PHerc not found -> None
        return _not_found_as_none(self._client.get_subdivisions, pherc)

    def get_datasets_for_educelabid(self, uuid, ds_type, newest_completed=False):
        return self._client.get_datasets_for_educelabid(
            uuid, dataset_type=ds_type, newest_completed=newest_completed)

    def resolve(self, name, limit=10):
        raw = self._client.resolve(name, label="PHerc", limit=limit)
        return [{'displayName': r['displayName'], 'score': r['score']} for r in raw]

    def initialize_pipeline(self, pipeline_id, artifact_uuid, datetime):
        # artifact_uuid not found -> None
        return _not_found_as_none(
            self._client.initialize_pipeline, pipeline_id, artifact_uuid, datetime)

    def initialize_process(self, pipeline_id, proc_type, input_dataset_paths,
                           output_dataset_path, slurm_id, start_datetime):
        # pipeline/input not found (404) or bad proc_type (400) -> None
        return _not_found_as_none(
            self._client.initialize_process, pipeline_id, proc_type,
            input_dataset_paths, output_dataset_path, slurm_id, start_datetime,
            not_found_codes=(404, 400))

    def update_process_status(self, pipeline_id, proc_type, status, end_datetime):
        # process/pipeline not found (404) or bad status/proc_type (400) -> None
        return _not_found_as_none(
            self._client.update_process_status, pipeline_id, proc_type, status,
            end_datetime, not_found_codes=(404, 400))

    def delete_pipeline(self, pipeline_id):
        return _not_found_as_none(self._client.delete_pipeline, pipeline_id)


def add_backend_args(parser):
    """Register the backend-selection CLI flags on an argparse parser."""
    parser.add_argument(
        "--backend", choices=["direct", "client"], default="client",
        help="hercdb access mode: 'client' (REST API; default) or "
             "'direct' (Neo4j, no server).")
    parser.add_argument(
        "--host", default=_cfg_val("HERCDB_HOST"),
        help="REST API host (client backend). Env: HERCDB_HOST, or "
             f"{CLIENT_ENV_PATH}.")
    parser.add_argument(
        "--token", default=_cfg_val("HERCDB_TOKEN"),
        help="REST API bearer token (client backend). Env: HERCDB_TOKEN, or "
             f"{CLIENT_ENV_PATH} (must be chmod 600 -- it holds a live "
             "credential).")
    parser.add_argument(
        "--port", type=int, default=int(_cfg_val("HERCDB_PORT", "8000")),
        help="REST API port (client backend; default 8000).")
    parser.add_argument(
        "--scheme", default=_cfg_val("HERCDB_SCHEME", "http"),
        help="REST API scheme (client backend; default http).")


def make_backend(args):
    """Construct the backend chosen by the parsed CLI args."""
    if args.backend == "client":
        if not args.host or not args.token:
            raise SystemExit(
                "ERROR: --backend client requires --host and --token "
                "(or HERCDB_HOST / HERCDB_TOKEN env vars) — "
                f"e.g. create {CLIENT_ENV_PATH} (chmod 600) first.")
        return ClientBackend(host=args.host, token=args.token,
                             port=args.port, scheme=args.scheme)
    return DirectBackend()
