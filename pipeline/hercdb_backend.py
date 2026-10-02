"""Data-access backend for the pipeline submit scripts.

Hides the difference between talking to hercdb directly (Neo4j via
``GraphDBConnection``) and over the REST API (``HercClient``), so the
selection/orchestration code stays backend-agnostic. ``check``,
``get_subdivisions``, ``get_all_datasets_for_pherc``,
``get_datasets_for_educelabid`` and ``resolve`` back sample selection;
``initialize_pipeline``, ``initialize_process`` and ``update_process_status``
record submitted pipelines and their progress.

    check()                                   -> bool      connectivity / auth ok?
    get_subdivisions(pherc)                   -> dict|None {pherc, cornici, pezzi}
    get_all_datasets_for_pherc(pherc)         -> list[dict] artifacts w/ datasets
    get_datasets_for_educelabid(uuid, ds_type)  -> list[dict]
    resolve(name)                             -> list[dict] ranked [{displayName, score}]
    get_unprocessed_datasets(proc_type)       -> list[dict] the work-list
    get_ambiguous_datasets(proc_type)         -> list[dict] what it skips, and why
    get_unprocessed_spectral_datasets()       -> list[dict] the SPEC work-list
    get_ambiguous_spectral_datasets()         -> list[dict] what it skips, and why
    get_pipeline_stages(pipeline_id)          -> list[dict]|None one pipeline's processes
    initialize_pipeline(pipeline_id, artifact_uuid, datetime)        -> dict|None
    initialize_process(pipeline_id, proc_type, input_dataset_paths,
                       output_dataset_path, slurm_id, start_datetime,
                       output_dataset_uuid=None)              -> dict|None
    update_process_status(pipeline_id, proc_type, status, end_datetime,
                          notes=None)                                 -> dict|None

Two constraints before extending it:

* ``ds_type`` may only ever be a ``DatasetType`` whose name and value match.
  The direct backend resolves ``DatasetType(ds_type)`` **by value** while the
  REST server resolves ``DatasetType[dataset_type]`` **by name**, so a member
  spelling the two differently works through one backend and raises through the
  other. That rules out ``FlatbedScan`` (value ``FlatbedScanDataset``) and
  nothing else: the two raw types and the four pipeline-output types readable
  from 0.3.4 on (``PGSProcessed``, ``SpectralProcessed``, ``Registered``,
  ``WebProcessed``) all match. ``get_all_datasets_for_pherc`` exposes no type
  filter at all -- callers filter on the returned record's ``type`` field.
* No read method takes hercdb's ``newest_completed`` flag: its server-side
  filter would hide exactly the incomplete records ``list_datasets.py`` is asked
  to explain.

The work-list queries back unattended processing rather than an operator at a
prompt: ``get_unprocessed_datasets(proc_type)`` is one row per artifact with its
newest complete scan, minus anything already processed, and
``get_ambiguous_datasets`` is what it declined to decide. ``proc_type`` is 'SPEC'
or 'PGS'; both need hercdb >= 0.3.3 server-side on the client backend, see
``_hercdb_compat``. The ``*_spectral_datasets`` pair predates that
parameterization and stays on the 0.3.2 routes, so ``spectral_autoqueue.py``
keeps working against an unupgraded server.

``update_process_status``'s ``notes`` records *where* a stage split across
several jobs failed. It is written only when given, so a job reporting without
one cannot blank a note another just wrote.

Selected with ``--backend {direct,client}``; ``client`` is the default so the
login node needs no Neo4j credentials.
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


def export_client_env(args) -> None:
    """Mirror the resolved (non-secret) client config into the environment.

    The per-stage Slurm jobs inherit it via `sbatch --export=ALL` and so know which
    host to report status to, whether the config came from ~/.hercdb_client.env or
    from --host/--port/--scheme.

    HERCDB_TOKEN is deliberately NOT mirrored: --export=ALL forwards the *entire*
    environment to every stage job, so the bearer token would be exposed via
    `scontrol show job`. Compute-node jobs read it directly from
    ~/.hercdb_client.env instead.

    Lives here beside `_cfg_val` so which variables are safe to forward is decided
    once by the module that also decides which are read.
    """
    if args.backend != 'client':
        return
    os.environ['HERCDB_HOST'] = args.host
    os.environ['HERCDB_PORT'] = str(args.port)
    os.environ['HERCDB_SCHEME'] = args.scheme


class DirectBackend:
    """Talks straight to Neo4j via hercdb.GraphDBConnection (no server required)."""

    def __init__(self):
        hercdb.config.request_required()
        self._db = hercdb.connect()

    def check(self) -> bool:
        return bool(self._db.verify_connection())

    def get_subdivisions(self, pherc):
        return self._db.list_cornici_and_pezzi_for_pherc(pherc)

    def get_all_datasets_for_pherc(self, pherc):
        return self._db.find_all_datasets_for_pherc(pherc)

    def get_datasets_for_educelabid(self, uuid, ds_type):
        from educelab.hercdb.db import DatasetType
        dt = DatasetType(ds_type) if ds_type else None
        return self._db.find_datasets_for_educelabid_with_predecessors(
            uuid, ds_type=dt)

    def resolve(self, name, limit=10):
        raw = self._db.fuzzy_find_node(name, label="PHerc", limit=limit)
        return [{'displayName': r['displayName'], 'score': r['score']} for r in raw]

    def initialize_pipeline(self, pipeline_id, artifact_uuid, datetime, version=None):
        return self._db.initialize_pipeline(pipeline_id, artifact_uuid, datetime,
                                            version=version)

    def initialize_process(self, pipeline_id, proc_type, input_dataset_paths,
                           output_dataset_path, slurm_id, start_datetime,
                           output_dataset_uuid=None):
        return self._db.initialize_process(
            pipeline_id, proc_type, input_dataset_paths,
            output_dataset_path, slurm_id, start_datetime,
            output_dataset_uuid=output_dataset_uuid)

    def update_process_status(self, pipeline_id, proc_type, status, end_datetime,
                              notes=None):
        return self._db.update_process_status(
            pipeline_id, proc_type, status, end_datetime, notes=notes)

    def get_unprocessed_datasets(self, proc_type):
        return self._db.find_unprocessed_datasets(proc_type)

    def get_ambiguous_datasets(self, proc_type):
        return self._db.find_ambiguous_datasets(proc_type)

    def get_pipelines(self):
        # Routed through the summary query the REST layer uses rather than the
        # cheaper find_pipelines(), so both backends hand callers records with
        # the same keys -- the same reason get_pipeline_stages() renames below.
        return self._db.get_all_pipeline_summaries()

    def get_artifact(self, uuid):
        # UUID -> {pherc, cornice, pezzo, ...}, or None when the UUID is not
        # assigned to any artifact. The work-list for a processed-input pipeline
        # starts from a pipeline's artifact rather than from a scan, so this is
        # where its output directory name comes from.
        return self._db.find_artifact_location_by_uuid(uuid)

    # Kept on hercdb's own 0.3.2 methods rather than routed through the pair
    # above, so the spectral surface works against either hercdb version --
    # the same reason ClientBackend's stay on the 0.3.2 routes.

    def get_unprocessed_spectral_datasets(self):
        return self._db.find_unprocessed_spectral_datasets()

    def get_ambiguous_spectral_datasets(self):
        return self._db.find_ambiguous_spectral_datasets()

    def get_pipeline_stages(self, pipeline_id):
        # The DB layer calls this get_pipeline_status and names the key `stage`;
        # the REST layer renames it to `proc_type`. Match the REST spelling here
        # so the two backends hand callers the same records.
        procs = self._db.get_pipeline_status(pipeline_id)
        if procs is None:
            return None
        return [{**p, 'proc_type': p.pop('stage')} for p in procs]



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

    def get_all_datasets_for_pherc(self, pherc):
        # The REST resource wraps the artifact list in {pherc, artifacts} (and
        # HercClient already turns its 404-on-empty into an empty wrapper);
        # the direct backend returns the bare list. Unwrap so both backends
        # hand back the same thing.
        res = self._client.get_all_datasets_for_pherc(pherc)
        return (res or {}).get('artifacts', [])

    def get_datasets_for_educelabid(self, uuid, ds_type):
        return self._client.get_datasets_for_educelabid(uuid,
                                                       dataset_type=ds_type)

    def resolve(self, name, limit=10):
        raw = self._client.resolve(name, label="PHerc", limit=limit)
        return [{'displayName': r['displayName'], 'score': r['score']} for r in raw]

    def initialize_pipeline(self, pipeline_id, artifact_uuid, datetime, version=None):
        # artifact_uuid not found -> None. A malformed version is a 422 and is
        # deliberately not mapped: it means the caller sent a bad version, not
        # that something was missing.
        return _not_found_as_none(
            self._client.initialize_pipeline, pipeline_id, artifact_uuid, datetime,
            version=version)

    def initialize_process(self, pipeline_id, proc_type, input_dataset_paths,
                           output_dataset_path, slurm_id, start_datetime,
                           output_dataset_uuid=None):
        # pipeline/input not found (404) or bad proc_type (400) -> None. A
        # malformed UUID is a 422 and, like a bad version, is left to raise.
        return _not_found_as_none(
            self._client.initialize_process, pipeline_id, proc_type,
            input_dataset_paths, output_dataset_path, slurm_id, start_datetime,
            output_dataset_uuid=output_dataset_uuid,
            not_found_codes=(404, 400))

    def update_process_status(self, pipeline_id, proc_type, status, end_datetime,
                              notes=None):
        # process/pipeline not found (404) or bad status/proc_type (400) -> None
        return _not_found_as_none(
            self._client.update_process_status, pipeline_id, proc_type, status,
            end_datetime, notes=notes, not_found_codes=(404, 400))

    def get_unprocessed_datasets(self, proc_type):
        # A 404 here would mean the *route* is missing (a pre-0.3.3 server), not
        # an empty work-list -- an empty list is returned as 200 with []. So this
        # deliberately does not map 404 to None: a stale server should raise
        # rather than look like "nothing left to process".
        return self._client.get_unprocessed_datasets(proc_type)

    def get_ambiguous_datasets(self, proc_type):
        return self._client.get_ambiguous_datasets(proc_type)

    def get_pipelines(self):
        # Every pipeline, with the artifact each runs FOR. Deliberately not
        # 404-mapped: an empty database is a 200 with [], so a 404 here means the
        # route is missing (a stale server) and should raise rather than read as
        # "no pipelines" -- which would make every artifact look unstarted.
        return self._client.get_pipelines()

    def get_artifact(self, uuid):
        # UUID not assigned to any artifact -> None, matching the direct backend.
        return _not_found_as_none(self._client.get_artifact, uuid)

    # The spectral pair keeps calling the client's own aliases, which are still
    # on the literal /datasets/spectral/... routes -- so these work against a
    # 0.3.2 server as well as a 0.3.3 one.

    def get_unprocessed_spectral_datasets(self):
        return self._client.get_unprocessed_spectral_datasets()

    def get_ambiguous_spectral_datasets(self):
        return self._client.get_ambiguous_spectral_datasets()

    def get_pipeline_stages(self, pipeline_id):
        # pipeline not found (or no processes recorded) -> None
        return _not_found_as_none(self._client.get_pipeline_stages, pipeline_id)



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
