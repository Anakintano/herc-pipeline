# Install

```shell
# set up and activate virtual environment
python3 -m venv venv
source venv/bin/activate

# install dependencies
python3 -m pip install -U pip setuptools wheel
python3 -m pip install -r requirements_pipeline.txt  # in project root
```

# Cluster configuration

Cluster-specific Slurm and module settings — accounts, partitions, GPU `gres`,
the apptainer module(s) to load, and the scratch/project roots — live in TOML
cluster profiles instead of being hardcoded. Each profile gives two roots,
`scratch_dir` and `project_dir` (which may use env vars like `$PSCRATCH` /
`$PROJECT`), and the pipeline derives the data, working, containers, and config
locations from them. The repo ships `configs/clusters.toml` with built-in profiles
(`lcc`, `ecc`); to add a cluster or override any value, create a user file at
`~/.config/educelab-hpc/clusters.toml` (merged on top of the bundled file, per
cluster, so you only specify what changes).

Select the active cluster, in order of precedence, with: the `--cluster` flag,
the `EL_CLUSTER` environment variable, or the config's `active` key. The
submit/resubmit drivers pin the resolved cluster into the environment so the
queued worker jobs inherit it.

```shell
python3 submit_uber_pipeline.py --cluster ecc   # one-off override
# or, for the whole session:
export EL_CLUSTER=ecc
python3 submit_uber_pipeline.py
```

Standing up the pipeline on a brand-new cluster? See
[`NEW_CLUSTER_SETUP.md`](NEW_CLUSTER_SETUP.md).

# Globus configuration

Globus access is provided by the `educelab-globus` package, which reads its
endpoints from `~/.globuscp/config.toml`. The pipeline refers to the two
endpoints by the names `herc-archive` and `herc-cluster` (namespaced so they
won't collide with any other endpoints you have configured); set them to the
UUID and base directory for your deployment. For example:

```toml
[herc-archive]
uuid = "219646dd-ea5d-472a-9a98-f054656f3775"
basedir = "/mnt/volume4/herculaneum"

[herc-cluster]
uuid = "0297de3c-363c-467a-9e34-a511daeec6f1"
basedir = "/pscratch/seales_uksr/herculaneum"
```

You can also manage this file interactively with `el-globus-config --edit`.

# hercdb

The submission scripts talk to hercdb to look up samples/datasets and to record
the pipelines they submit. They require `educelab-hercdb>=0.3.0,<0.4`, installed
from PyPI via the `==0.3.0` pin in `requirements_pipeline.txt`. A runtime version
guard (`_hercdb_compat.py`) enforces the same range at startup, so a venv that
has drifted from the pin fails with a clear message instead of erroring deep in a
query. With the default `client` backend the version that actually serves
requests is the one running on the REST server, so that host must also be on
`v0.3.0`; the local pin/guard governs only the `direct` backend.

## Backend

`submit_uber_pipeline.py` accepts `--backend {client,direct}` (default
`client`):

- `client` talks to the REST API via `HercClient` — pass `--host`/`--token` (or
  set `HERCDB_HOST`/`HERCDB_TOKEN`; also `--port`/`--scheme`). This is the
  default so the login node needs no Neo4j credentials. The easiest setup is to
  create `~/.hercdb_client.env` with:

  ```shell
  HERCDB_HOST=hercdb.example.org
  HERCDB_TOKEN=<bearer token>
  HERCDB_PORT=8000
  HERCDB_SCHEME=https
  ```

  **This file must be `chmod 600` (owner read/write only)** — it holds a live
  bearer credential. `--host`/`--token`/`--port`/`--scheme` > the matching
  `HERCDB_*` env var > this file, in that order (`hercdb_backend._cfg_val`).
  You can still `source` it into your shell if you prefer (it's plain
  `KEY=VALUE` lines), but that's no longer required — both the submitting
  process and the compute-node stage jobs read the file directly.
- `direct` talks to Neo4j via `hercdb.connect()` (no server needed) and is the
  fallback for running on the database host itself.

## Pipeline recording

On submission the script records the pipeline and its processes in hercdb (keyed
by the run's `uber_job_id`). Pass `--no-record-pipeline` to skip recording.

`--dry-run` implies `--no-record-pipeline`, so a dry run has no side effects at
all. To verify the write path without queuing jobs, pass `--dry-run
--record-pipeline` explicitly; the records are written with placeholder slurm
ids. Those are real records — to remove them afterward, a database admin runs
`el-hercdb-pipeline-cleanup <uber_job_id> ...` (a tool in the educelab-hercdb
package, run on the DB host).

## Process status

Each stage script reports its outcome back to hercdb when it finishes —
`completed` on a clean exit, `failed` on an error — so a pipeline's processes
move from `submitted` to their final status as the jobs run. The stage jobs
report over the REST client using `HERCDB_HOST`/`HERCDB_TOKEN`.
`submit_uber_pipeline.py` forwards `HERCDB_HOST`/`PORT`/`SCHEME` (not secret)
to every job via `sbatch --export=ALL`, but deliberately does **not** forward
`HERCDB_TOKEN` that way — `--export=ALL` gives every stage job the *entire*
submitting environment, and a bearer credential sitting in a Slurm job's
environment is visible via `scontrol show job`, core dumps, etc. Instead each
stage job reads the token straight from `~/.hercdb_client.env` on shared
storage (same file described above; **must be `chmod 600`**). With the
default `client` backend the submit script requires a resolvable host+token,
so if neither is set it exits immediately rather than submitting jobs that
can't report. A job killed hard (OOM, time limit, `scancel`, node failure)
can't report, so it stays `submitted` — treat a long-stuck `submitted` as a
prompt to check on it.

# Usage
```shell
# activate the venv 
source venv/bin/activate

# login to globus
el-globus-login
# WARNING: Your Globus account can be connected to multiple identities, but for 
# security reasons you must periodically reauthenticate with the identity 
# providers in order to access their endpoints. Before proceeding, make sure 
# that you can access and browse the herc-archive and herc-cluster endpoints at:
# https://app.globus.org

# start the submission CLI
python3 submit_uber_pipeline.py
```