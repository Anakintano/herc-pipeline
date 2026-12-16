# Setting up the pipeline on a new cluster

The checklist for standing the Herculaneum processing pipeline up on a new
Slurm/HPC cluster. The LCC → ECC migration is the worked example.

## 1. Python environment

On the login node, in a checkout of this repo, with Python 3.10 or newer:

```shell
python3 -m venv venv
source venv/bin/activate
python3 -m pip install -U pip setuptools wheel
python3 -m pip install -r requirements_pipeline.txt   # in project root
```

All three EduceLab dependencies come from PyPI, so the requirements file is all
you need. Two constraints matter:

- **`educelab-hercdb`** must be `>=0.3.12,<0.4`, with `_hercdb_compat.py`
  independently requiring the same range at runtime. If you see that error the
  venv is stale — reinstall from `requirements_pipeline.txt`.
- **`educelab-hpc`** must be `>=0.2.2`, which reads `$LMOD_CMD` to find `lmod`
  instead of assuming LCC's OpenHPC path (see section 3).

Python < 3.11 also needs `tomli`, already a conditional dependency.

## 2. Add a cluster profile

Cluster-specific Slurm and module settings live in TOML profiles, not in code. Add
one by editing the bundled `pipeline/configs/clusters.toml`, or — preferred for
per-user or per-deployment values — creating `~/.config/educelab-hpc/clusters.toml`,
which is merged on top per cluster so you only specify what differs.

Every profile needs all of these:

| Key | What it is |
| --- | --- |
| `scratch_dir` | scratch root; data → `<scratch_dir>/herculaneum`, working/logs/shared → `<scratch_dir>/herculaneum-processing` (e.g. `"$PSCRATCH/cpa232_pherc"`) |
| `project_dir` | project root; containers and configs default beneath it (e.g. `"$PROJECT/director_educelabstaff"`) |
| `cpu_account` / `gpu_account` | Slurm accounts (`sbatch -A`) |
| `cpu_partition` / `gpu_partition` | Slurm partitions (`sbatch -p`) |
| `gpu_gres` | GPU generic resource, e.g. `gpu:1` (LCC) or `h100:1` (ECC) |
| `apptainer_modules` | list of Lmod modules to load to get `apptainer` (ECC needs two: `["ecc/spack/0.23.1", "apptainer/1.3.6-m6hnups"]`) |

Optional keys, each relocating one directory independently:

| Key | Default | What it is |
| --- | --- | --- |
| `containers_dir` | `<project_dir>/containers` | apptainer `.sif` store |
| `configs_dir` | `<project_dir>/herc-configs` | pipeline config files |
| `overlay_dir` | the job's working directory | apptainer overlays |
| `archive_endpoint` / `cluster_endpoint` | `herc-archive` / `herc-cluster` | Globus endpoint names, if this deployment's collections are named differently |

`scratch_dir` and `project_dir` may be absolute or use env vars (`$PSCRATCH`,
`$PROJECT`, …).

Select the cluster with `--cluster <name>`, `EL_CLUSTER=<name>`, or the config's
`active` key, in that order of precedence. The stage jobs have no `--cluster` of
their own: the submitter pins what it resolved into `EL_CLUSTER` and
`sbatch --export=ALL` forwards it.

Verify resolution — **paths included**, since those are half of what `--cluster`
covers:

```shell
python3 -c "
import cluster
from common import Layout
p = cluster.load_profile('ecc')     # or load_profile() to use \$EL_CLUSTER
l = Layout(p)
print(p.name, p.gpu_gres, p.apptainer_modules)
print(l.data_dir, l.working_dir, p.containers_dir, p.configs_dir)
"
```

## 3. Environment prerequisites

- **Any env vars referenced by `scratch_dir` / `project_dir`** (`$PROJECT`,
  `$PSCRATCH`, …) must be exported in the login — and therefore batch —
  environment. The snippet above confirms where the trees resolve.
- **Lmod must initialize `$LMOD_CMD` in the batch environment.** `educelab-hpc`
  (>= 0.2.2) reads it to locate `lmod`, falling back to the LCC OpenHPC path only
  when unset. If `module load` raises `FileNotFoundError`, `$LMOD_CMD` is not
  exported into the job environment.

## 4. hercdb access

The default `client` backend needs a host and a bearer token, and the submitters
**exit immediately** if they can't resolve both.

Create `~/.hercdb_client.env` and **`chmod 600`** it — it holds a live credential:

```shell
HERCDB_HOST=hercdb.example.org
HERCDB_TOKEN=<bearer token>
HERCDB_PORT=8000
HERCDB_SCHEME=https
```

Three cluster-specific things that are easy to miss:

- **The file must be on storage the compute nodes can read** (a shared home is
  fine). Stage jobs read the token straight from it rather than receiving it
  through `sbatch --export=ALL`, which would expose a bearer credential via
  `scontrol show job`. `HERCDB_HOST`/`PORT`/`SCHEME` *are* forwarded that way.
- **Compute nodes need outbound network access to the REST host.** If they don't,
  status reporting fails *silently* — it is deliberately best-effort, so the stage
  still succeeds and only logs a warning, and processes sit at `submitted` forever.
  **Verify this on a real run, not a dry run.**
- **The server must be on hercdb 0.3.3 too.** With the `client` backend the
  version that serves requests is the server's; the local requirement and the
  compat guard govern only what this environment can ask for. An older server
  404s the work-list queries and silently drops the `notes` field rather than
  rejecting it — check for a `notes` key in a `GET /pipelines/{id}/stages`
  response to confirm the deployment.

## 5. Globus

`educelab-globus` provides `el-globus-config` and `el-globus-login` and keeps
everything in `~/.globuscp/` — `config.toml` (endpoint names → UUID / `basedir`)
and `tokenstore.json` (written by `el-globus-login`). No client registration is
needed; the package ships its own Globus app client ID. (That layout is
educelab-globus 1.x; 0.x kept tokens at `~/.globuscp.json`, which 1.x migrates on
first use.)

### Endpoint config

The pipeline uses exactly two endpoint names, defaulting to **`herc-archive`** and
**`herc-cluster`**, taken from the cluster profile's optional
`archive_endpoint` / `cluster_endpoint` keys. Add them with `el-globus-config
--edit`, or write the file directly:

```toml
[herc-archive]
uuid = "<archive collection UUID>"
basedir = "/herculaneum"

[herc-cluster]
uuid = "<new cluster's collection UUID>"
basedir = "<scratch_dir>/herculaneum"
```

`basedir` is the root every transfer path is taken relative to (defaults to `/`),
so it **must** be the cluster's data directory — the same
`<scratch_dir>/herculaneum` that `common.Layout.data_dir` resolves to, since the
submitter passes paths relative to it. A new cluster generally means a new Globus
collection over its scratch filesystem, so `herc-cluster` is the entry that
changes. Check what's configured with a bare `el-globus-config`.

### Login

```shell
el-globus-login
```

This does more than fetch a token: it `operation_ls`es every configured endpoint
and re-runs the auth flow until each is actually authorized. Two things specific to
a fresh cluster:

- **A new collection needs a new consent.** GCSv5 collections require a
  per-collection `data_access` scope, so the first login after adding
  `herc-cluster` will send you back through the auth flow. Endpoints can also
  demand a particular identity domain or MFA; `el-globus-login` prompts and
  retries, and gives up with a message naming the requirement.
- **Over SSH there's no browser.** The local-server flow can't bind a port in a
  remote session, so `el-globus-login` detects `$SSH_TTY`/`$SSH_CONNECTION` and
  prints a URL to paste. `--no-browser` forces this; `--force` re-runs a login with
  valid tokens cached.

The submitters pre-flight this on the login node before queueing anything, skipped
by `--dry-run` and `--offline`. That's deliberate — it's the last point where an
interactive consent is possible, **so run a real submit, not a dry run, to shake
out a missing consent.**

### In the batch environment

Staging and archiving run as batch jobs (`pipeline_transfer.py` is sbatch'd), so
compute nodes need outbound HTTPS to the Globus API and read/write access to
`~/.globuscp/`. The login flow requests refresh tokens, so a job renews its own
access token without a prompt — but it cannot complete an interactive flow if the
consent isn't already there.

## 6. Move required files into place

| What | Where | Source |
| --- | --- | --- |
| `pgs-recon*.sif`, `registration-toolkit*.sif`, `spectral-analysis*.sif`, `preppy*.sif` | `containers_dir` | copy from the old cluster / rebuild |
| `pgs-recon-import-global.txt`, `spectral_camera.txt` | `configs_dir` | this repo's `pipeline/configs/` |
| `<container-stem>.overlay`, if used | `overlay_dir` | copy from the old cluster |
| `~/.hercdb_client.env` | shared home, `chmod 600` | by hand (section 4) |
| `~/.globuscp/config.toml` + `tokenstore.json` | shared home | `el-globus-config --edit` / `el-globus-login` (section 5) |
| `~/.config/educelab-hpc/clusters.toml`, if used | home | new file (section 2) |

**That is the whole list** — those four container prefixes and those two config
files are the only paths the pipeline resolves under `containers_dir` /
`configs_dir`.
The working trees (`<scratch_dir>/herculaneum-processing`, including `logs/` and
`shared/`) are created automatically on first submit.

### Containers

`common.resolve_container` takes the newest version-sorted match for a **prefix**,
`<name>*.sif`:

| Prefix | Used by | Minimum version |
| --- | --- | --- |
| `pgs-recon*.sif` | recon, registration | **`>=2.0.0-alpha.10`** |
| `registration-toolkit*.sif` | recon, registration | **`>=2.0.0-alpha.3`** |
| `spectral-analysis*.sif` | spectral | — |
| `preppy*.sif` | webify | **`>=1.2.2`** |

Three ways this bites:

- **The webify container was renamed** from `voyager-preppy` to `preppy`. Because
  the glob is prefix-anchored, a copied-over `voyager-preppy-*.sif` will **not** be
  found. Rename it.
- **The version comes from the filename** (`pgs-recon-2.0.0-alpha.10.sif`). A
  container called plain `pgs-recon.sif` cannot satisfy a requirement however new
  it is, and is refused with a message saying so. Rename it rather than rebuilding.
- **The minimums are enforced** in `common.CONTAINER_MIN_VERSIONS`, before the
  newest match is taken — so an older `.sif` left in the directory is ignored, and
  one that is the *only* match fails at submit time naming the file and the version
  it needs. 2.0.0 is unreleased, so the pins name prereleases; semver sorts every
  prerelease below the release, and a plain `>=2.0.0` would refuse all of them.
  Which alpha added what is in [`DECISIONS.md`](DECISIONS.md#container-version-pins).

### Configs and overlays

`configs_dir` holds two files the pipeline reads, both copied from this repo's
`pipeline/configs/`:

| file | read by | override |
| --- | --- | --- |
| `pgs-recon-import-global.txt` | `pipeline_recon.py` | `--config-file` |
| `spectral_camera.txt` | `pipeline_registration.py` | `--camera` |

(This directory was previously named `mellon-configs`; rename it when copying.)

Neither is resolved relative to its script, and **must not be**: `sbatch` is
handed the script path, so SLURM runs a copy out of its spool directory and a
`__file__`-relative path names something under `/var/spool` with no `configs/`
beside it. That is also why the stage scripts call `add_cwd_to_path()` to import
their siblings. A module that is *imported* rather than submitted resolves
`__file__` normally, which is why `cluster.py`'s bundled `clusters.toml` is fine.

Every submitter that queues a REG stage (`submit_registration_pipeline.py` and
`submit_uber_pipeline.py`) checks for `spectral_camera.txt` at submission,
so a cluster missing it is refused on the login node rather than after the job's
turn in the queue. Registering without it is not possible: it carries the
measured intrinsic and the prior pose that `pgs-localize` resects from.

Overlays are optional, named after the container they belong to
(`pgs-recon-1.2.3.overlay` for `pgs-recon-1.2.3.sif`). They are **not** looked for
beside the containers by default — `common.resolve_overlay()` resolves them
relative to `--overlay-root`, which defaults to the profile's `overlay_dir`, i.e.
the job's working directory unless the profile sets that key. Set it if you want
overlays kept with the containers; otherwise they must sit in the checkout you
submit from. **A missing overlay is silently ignored**, so a misplaced one looks
like success.

## 7. Smoke test

```shell
python3 submit_uber_pipeline.py --dry-run --cluster <name>
```

A dry run builds every job — account, partition, gres, containers and paths all
resolved — without queuing anything, and has no side effects (it implies
`--no-record-pipeline`). It confirms the cluster on its first line (`Cluster:
<name>`) and prints the plan: which stage jobs a pipeline consists of, in order,
and the dataset each produces.

What it does **not** cover, so you don't read it as a green light:

- **The allocation and paths are resolved but not printed.** The plan table is job
  ids, stage labels and dataset names. Use the section 2 snippet to confirm
  accounts, partitions and directories.
- **A missing container is a warning, not a failure.** The `.sif` files *are*
  resolved under `--dry-run` — that preflight is the point — but a miss prints
  `WARNING: ... (dry run: continuing)` and carries on, so that one line is easy to
  scroll past. On a real submission the same miss exits. Read the warnings against
  section 6.
- **Nothing touches the network or the batch environment**, so it proves nothing
  about compute-node access to hercdb or Globus, `$LMOD_CMD`, or module loads.

**So follow it with one real single-sample run.** That is the first thing that
exercises the containers, the module loads, the transfers and status reporting end
to end. Confirm its processes actually move from `submitted` to `completed` in
hercdb — that is the check that catches a compute node with no route to the REST
host.

To exercise the hercdb write path alone, without queuing jobs:

```shell
python3 submit_uber_pipeline.py --dry-run --record-pipeline
```

That writes real records with placeholder slurm ids; removing them afterward takes
a DB admin running `el-hercdb-pipeline-cleanup <uber_job_id>` on the DB host.
