# Setting up the pipeline on a new cluster

This is the checklist for standing the Herculaneum processing pipeline up on a
new Slurm/HPC cluster. The migration from LCC to ECC is the worked example.

## 1. Python environment

On the login node, in a checkout of this repo:

```shell
python3 -m venv venv
source venv/bin/activate
python3 -m pip install -U pip setuptools wheel
python3 -m pip install -r requirements_pipeline.txt  # in project root
```

All three EduceLab dependencies (`educelab-hercdb`, `educelab-hpc`,
`educelab-globus`) come from PyPI along with everything else, so the requirements
file is all you need. Two version constraints matter:

- **`educelab-hercdb`** is pinned to `==0.3.0`. A runtime guard
  (`_hercdb_compat.py`) independently requires `>=0.3.0,<0.4` and exits with a
  clear message if the installed version drifts from the pin — if you see that
  error, the venv is stale, so reinstall from `requirements_pipeline.txt`.
- **`educelab-hpc`** must be `>=0.2.2`, which reads `$LMOD_CMD` to find `lmod`
  instead of assuming LCC's OpenHPC path (see section 3).

Python < 3.11 also needs `tomli` for the TOML profiles; that's already a
conditional dependency in the requirements file.

## 2. Add a cluster profile

Cluster-specific Slurm and module settings live in TOML profiles, not in code.
Add one for the new cluster, either by editing the bundled
`pipeline/configs/clusters.toml` or (preferred for per-user/per-deployment values)
creating a user file at `~/.config/educelab-hpc/clusters.toml`. The user file is
merged on top of the bundled file, per cluster, so you only specify the keys
that differ.

Each profile needs all of these keys:

| Key | What it is |
| --- | --- |
| `scratch_dir` | scratch root; data → `<scratch_dir>/herculaneum`, working/logs/shared → `<scratch_dir>/herculaneum-processing` (e.g. `"$PSCRATCH/cpa232_pherc"`) |
| `project_dir` | project root; containers and configs default beneath it (e.g. `"$PROJECT/director_educelabstaff"`) |
| `cpu_account` | Slurm account for CPU jobs (`sbatch -A`) |
| `gpu_account` | Slurm account for GPU jobs |
| `cpu_partition` | partition for CPU jobs (`sbatch -p`) |
| `gpu_partition` | partition for GPU jobs |
| `gpu_gres` | GPU generic resource, e.g. `gpu:1` (LCC) or `h100:1` (ECC) |
| `apptainer_modules` | list of Lmod modules to load to get `apptainer` (ECC needs two: `["ecc/spack/0.23.1", "apptainer/1.3.6-m6hnups"]`) |

`scratch_dir` and `project_dir` may be absolute or use env vars (`$PSCRATCH`,
`$PROJECT`, ...). These keys are optional and relocate the two project-side
directories independently (default to `<project_dir>/<dir>`):

| Key | What it is |
| --- | --- |
| `containers_dir` | apptainer `.sif` store, if it lives outside `project_dir` |
| `configs_dir` | pipeline config files (the old `herc-configs`), if relocated |

Select the active cluster at runtime with the `--cluster <name>` flag, the
`EL_CLUSTER=<name>` environment variable, or the config's `active` key (in that
order of precedence). Verify resolution with:

```shell
EL_CLUSTER=ecc python3 -c "import cluster; print(cluster.CLUSTER, cluster.GPU_GRES, cluster.APPTAINER_MODULES)"
```

## 3. Environment prerequisites

- Any environment variables referenced by `scratch_dir` / `project_dir` (e.g.
  `$PROJECT`, `$PSCRATCH`) must be exported in the login (and therefore batch)
  environment. Confirm the trees resolve where you expect:
  ```shell
  python3 -c "import common; print(common.DATA_DIR); print(common.WORKING_DIR); print(common.CONTAINERS_DIR); print(common.CONFIGS_DIR)"
  ```
- Lmod must initialize `$LMOD_CMD` in the batch environment. `educelab-hpc`
  (>= 0.2.2) reads `$LMOD_CMD` to locate the `lmod` executable, falling back to
  the LCC OpenHPC path only when it is unset. On an initialized Lmod shell this
  is automatic; if `module load` raises `FileNotFoundError`, `$LMOD_CMD` is not
  exported into the job environment.

## 4. hercdb access

The submit scripts look up samples/datasets in hercdb and record the pipelines
they submit, and each stage job reports its outcome back when it finishes. The
default `client` backend needs a host and a bearer token, and
`submit_uber_pipeline.py` **exits immediately** if it can't resolve both.

Create `~/.hercdb_client.env` and `chmod 600` it — it holds a live credential:

```shell
HERCDB_HOST=hercdb.example.org
HERCDB_TOKEN=<bearer token>
HERCDB_PORT=8000
HERCDB_SCHEME=https
```

Three things about this are cluster-specific and easy to miss:

- **The file must be on storage the compute nodes can read** (a shared home is
  fine). The stage jobs read the token straight from it rather than receiving it
  through `sbatch --export=ALL`, which would expose a bearer credential via
  `scontrol show job`. `HERCDB_HOST`/`PORT`/`SCHEME` (not secret) *are*
  forwarded that way.
- **Compute nodes need outbound network access to the REST host.** If they
  don't, status reporting fails *silently* — it's deliberately best-effort, so
  the stage still succeeds and only logs a warning, and processes sit at
  `submitted` forever. Verify this on a real run, not a dry run.
- **The server must be on hercdb 0.3.0 too.** With the `client` backend the
  version that actually serves requests is the server's; the local pin and the
  `_hercdb_compat.py` guard only govern the `direct` backend.

## 5. Globus (educelab-globus)

Staging and archiving go through `educelab-globus`, installed from
`requirements_pipeline.txt` in section 1. It provides the `el-globus-config` and
`el-globus-login` commands and keeps everything in `~/.globuscp/`:

| Path | What it is |
| --- | --- |
| `~/.globuscp/config.toml` | endpoint names → UUID / `basedir` |
| `~/.globuscp/tokenstore.json` | the Globus tokens, written by `el-globus-login` |

No client registration is needed — the package ships its own Globus app client
ID, so a new cluster only needs the config file and a login. (That `~/.globuscp/`
layout is educelab-globus 1.x; the requirement is unpinned, and 0.x kept its
tokens at `~/.globuscp.json`, which 1.x migrates on first use.)

### Endpoint config

The pipeline uses exactly two endpoint names, **`herc-archive`** and
**`herc-cluster`**, hardcoded where the transfers are queued
(`submit_uber_pipeline.py:587`, `:758`); the names in the config must match. Add
them with `el-globus-config --edit`, or write the file directly:

```toml
[herc-archive]
uuid = "<archive collection UUID>"
basedir = "/herculaneum"

[herc-cluster]
uuid = "<new cluster's collection UUID>"
basedir = "<scratch_dir>/herculaneum"
```

`basedir` is the root every transfer path is taken relative to (defaults to `/`
if omitted), so it must be the cluster's data directory — the same
`<scratch_dir>/herculaneum` that `common.DATA_DIR` resolves to, since the submit
script passes paths relative to `DATA_DIR`. A new cluster generally means a new
Globus collection over its scratch filesystem, so `herc-cluster` is the entry
that changes. Check what's configured with a bare `el-globus-config`.

### Login

Then log in on the login node and confirm both endpoints are reachable:

```shell
el-globus-login
```

That does more than fetch a token: it `operation_ls`es every configured endpoint
and re-runs the auth flow until each one is actually authorized. Two things
about it are specific to a fresh cluster:

- **A new collection needs a new consent.** GCSv5 collections require a
  per-collection `data_access` scope, so the first login after adding
  `herc-cluster` will send you back through the auth flow to grant it. Endpoints
  can also demand a particular identity domain or MFA; `el-globus-login` prompts
  and retries, and gives up with a message naming the requirement.
- **Over SSH there's no browser.** The local-server flow can't bind a port in a
  remote session, so `el-globus-login` detects `$SSH_TTY`/`$SSH_CONNECTION` and
  prints a URL to paste instead. `--no-browser` forces this; `--force` re-runs a
  login with valid tokens already cached.

Both submit scripts pre-flight this on the login node before queueing anything
(`submit_uber_pipeline.py:901`), skipped by `--dry-run` and `--offline`. That's
deliberate: it's the last point where an interactive consent is possible, so run
a real submit — not a dry run — to shake out a missing consent.

### In the batch environment

Staging and archiving run as **batch jobs** (`pipeline_transfer.py` is
sbatch'd), not on the login node, so the compute nodes need:

- outbound HTTPS to the Globus API, and
- read/write access to `~/.globuscp/` — a shared home is fine. The login flow
  requests refresh tokens, so the job renews its own access token without a
  prompt, but it can't complete an interactive flow if the consent isn't already
  there; that's what the login-node pre-flight covers.

## 6. Move required files into place

Everything the pipeline expects to already exist on the new cluster, in one
place:

| What | Where it goes | Source |
| --- | --- | --- |
| `pgs-recon*.sif`, `registration-toolkit*.sif`, `spectral-analysis*.sif`, `preppy*.sif` | `<project_dir>/containers/` (or `containers_dir`) | copy from the old cluster / rebuild |
| `pgs-recon-import-global.txt` | `<project_dir>/herc-configs/` (or `configs_dir`) | this repo's `pipeline/configs/` |
| `<container-stem>.overlay`, if used | the directory you submit from | copy from the old cluster |
| `~/.hercdb_client.env` | shared home, `chmod 600` | write by hand (section 4) |
| `~/.globuscp/config.toml` + `tokenstore.json` | shared home | `el-globus-config --edit` / `el-globus-login` (section 5) |
| `~/.config/educelab-hpc/clusters.toml`, if used | home | new file, merged over the bundled profiles (section 2) |

That's the whole list — those four container prefixes and that one config file
are the only paths the pipeline resolves under `CONTAINERS_DIR` /
`CONFIGS_DIR`. Details and the ways each one bites:

The container and config directories default to `project_dir`, but each can be
relocated with the `containers_dir` / `configs_dir` profile keys (see section 2):

- `containers/` — the apptainer `.sif` images, discovered under `CONTAINERS_DIR`
  by `common.resolve_container`, which takes the newest version-sorted match for
  a **prefix**: `<name>*.sif`. All four names are matched literally:

  | Prefix | Used by |
  | --- | --- |
  | `pgs-recon*.sif` | recon, registration |
  | `registration-toolkit*.sif` | recon, registration |
  | `spectral-analysis*.sif` | spectral |
  | `preppy*.sif` | webify |

  The webify container was renamed from `voyager-preppy` to `preppy` — because
  the glob is prefix-anchored, a copied-over `voyager-preppy-*.sif` will **not**
  be found. Rename it.
- `herc-configs/` — pipeline config files under `CONFIGS_DIR`. Currently exactly
  one file is read: `pgs-recon-import-global.txt` (the pgs-recon import/SfM
  settings), used by `pipeline_recon.py` as the default `--config-file`. Copy it
  from this repo's `pipeline/configs/`. (This directory was previously named
  `mellon-configs`; rename it when copying.)
- overlays, if used — optional apptainer overlays named after the container they
  belong to (`pgs-recon-1.2.3.overlay` for `pgs-recon-1.2.3.sif`). Note these are
  **not** looked for beside the containers: each stage resolves them relative to
  `--overlay-root`, which defaults to the job's working directory — i.e. the
  checkout you ran `submit_uber_pipeline.py` from, since the submit script
  doesn't pass `--overlay-root`. A missing overlay is silently ignored (the
  stage just runs without one), so a misplaced overlay looks like success.

The working/processing trees (`<scratch_dir>/herculaneum-processing`, including
`logs/` and `shared/`) are created automatically on first submit.

## 7. Smoke test

```shell
export EL_CLUSTER=<name>
python3 submit_uber_pipeline.py --dry-run
```

A dry run resolves every job's account/partition/gres without queuing anything
and has no side effects (it implies `--no-record-pipeline`); check the printed
allocation matches the new cluster's profile.

Be aware of what a dry run does **not** cover, so you don't read it as a green
light:

- **Containers aren't resolved.** Container lookup is skipped entirely under
  `--dry-run`, since no jobs are queued — a missing or misnamed `.sif` (see
  section 6) will not surface here.
- **Nothing touches the network or the batch environment**, so it proves nothing
  about compute-node access to hercdb or Globus, `$LMOD_CMD`, or module loads.

So follow it with one real single-sample run, which is the first thing that
exercises the containers, the module loads, the transfers, and status reporting
end to end. Confirm its processes actually move from `submitted` to `completed`
in hercdb — that's the check that catches a compute node with no route to the
REST host.

To exercise the hercdb write path on its own, without queuing jobs, opt in
explicitly:

```shell
python3 submit_uber_pipeline.py --dry-run --record-pipeline
```

That writes real pipeline records with placeholder slurm ids; removing them
afterward takes a database admin running `el-hercdb-pipeline-cleanup
<uber_job_id>` on the DB host.
