# Herculaneum processing pipeline

Submits and runs the cluster pipelines that turn raw PGS and spectral scans into
published datasets, and puts the finished web derivatives in front of the
public. Five drivers submit; the `pipeline_*.py` scripts are what the Slurm jobs
run, `pipeline_deploy.py` among them — it takes no submitter, since what it
publishes is named on its command line.

Design rationale, measurements and the history behind the defaults live in
[`DECISIONS.md`](pipeline/DECISIONS.md). Read it before changing a default.

- [`METADATA_SCHEMA.md`](pipeline/METADATA_SCHEMA.md) — the `metadata.json` every dataset carries
- [`NEW_CLUSTER_SETUP.md`](pipeline/NEW_CLUSTER_SETUP.md) — standing this up on a new cluster

## Releases

Every version of the pipeline (`PIPELINE_VERSION` in `pipeline/metadata.py`) has a
matching tag, such as `v2.2.1`, and every dataset records the version that made
it. Clusters run tagged releases only. To release, bump `PIPELINE_VERSION` in a pull
request, then tag the merged commit; CI checks that the two match.

Before `2.2.1` the pipeline lived in
[acquisition-workflow](https://gitlab.com/educelab/acquisition-workflow). The
`git_commit` in an older dataset's `metadata.json` refers to that repo.

## Install

```shell
python3 -m venv venv
source venv/bin/activate
python3 -m pip install -U pip setuptools wheel
python3 -m pip install -r requirements.txt
```

## Usage

```shell
source venv/bin/activate
el-globus-login                        # see "Globus" below

cd pipeline                            # the scripts only run from here
python3 submit_uber_pipeline.py          # everything
python3 submit_spectral_pipeline.py      # stage, spectral, archive
python3 submit_recon_pipeline.py         # stage, 3D recon, archive
python3 submit_registration_pipeline.py  # stage, 2D->3D registration, archive
python3 submit_webify_pipeline.py        # stage, web prep, archive
```

They all ask for the same three per-tray names — pipeline name, group title,
item title — prefilled from the tray record. **Up (or Ctrl-P) goes back to the
previous one**, keeping what you typed. Ctrl-C abandons the run; Ctrl-D at a text
prompt stops it cleanly.

## Cluster configuration

Accounts, partitions, GPU `gres`, apptainer modules and the scratch/project roots
live in TOML profiles, not in code. `pipeline/configs/clusters.toml` ships `lcc` and `ecc`;
override or add a cluster in `~/.config/educelab-hpc/clusters.toml`, which is
merged on top per cluster so you only specify what changes.

Select a cluster with `--cluster`, `EL_CLUSTER`, or the config's `active` key, in
that order of precedence. `--cluster` covers **everything** a submitted pipeline
depends on — accounts, partitions, gres, containers, and every path it reads or
writes.

```shell
python3 submit_uber_pipeline.py --cluster ecc
export EL_CLUSTER=ecc                  # or for the whole session
```

A driver resolves its profile once, up front, and hands it down as a value
(`cluster.load_profile()` → a frozen `ClusterProfile`; `common.Layout` derives the
directories from one). It pins the resolved name into `EL_CLUSTER` and
`sbatch --export=ALL` forwards it, so stage jobs have no `--cluster` of their own
and cannot disagree with the submitter about which cluster they are on.

## Globus

`educelab-globus` reads endpoints from `~/.globuscp/config.toml`. The pipeline
uses two names, `herc-archive` and `herc-cluster` (overridable per cluster profile
with `archive_endpoint` / `cluster_endpoint`):

```toml
[herc-archive]
uuid = "219646dd-ea5d-472a-9a98-f054656f3775"
basedir = "/mnt/volume4/herculaneum"

[herc-cluster]
uuid = "0297de3c-363c-467a-9e34-a511daeec6f1"
basedir = "/pscratch/seales_uksr/herculaneum"
```

`el-globus-config --edit` manages the file interactively.

## Output layout

A processed dataset is published to `Processed/<OBJECT>/<TYPE>/<dataset>`, so
everything for one papyrus sits together:

```
Processed/PHerc0037/PGS/PHerc0037Cr02_recon_20260804_121458
Processed/PHerc0037/Spectral/PHerc0037Cr02_spec_20260804_121458
Processed/PHerc0037/Registration/PHerc0037Cr02_reg_20260804_121458
Processed/PHerc0037/Web/PHerc0037Cr02_webify_20260804_121458
```

- **OBJECT is the P.Herc. number alone**, not the tray, and it comes from the
  hercdb tray record rather than from parsing a dataset name. It is not prompted
  for; fix a misfiled run in `resubmit_uber_pipeline.py`'s `[M]etadata` →
  `[O]bject name`.
- **The cluster and archive trees mirror each other**, so a dataset's address is
  one data-root-relative string everywhere: scratch, archive, `metadata.json`'s
  `parents[].path`, hercdb and the saved config.
- **The submitter is authoritative** — it passes `--processed-root` to every stage
  job. The stage scripts' flat `Processed/<TYPE>` default is only for standalone
  runs.
- **Raw data (`Dailies/`) and working directories stay flat.**
- **Datasets published before this layout are not migrated** and nothing probes
  two locations; a saved config carries the full path its run produced. This works
  only because nothing derives a location from a bare dataset name — do not
  reintroduce that.

`pipeline_transfer.py` creates each transfer item's destination directory before
submitting, because Globus creates only the leaf of a recursive transfer.

## Re-transfers

Transfers run at `sync_level='checksum'`, so an item already at the destination
with matching contents is skipped and one that differs is re-copied. This matters
once published outputs are retained on scratch: a staging transfer then routinely
finds its inputs already there. `'checksum'` rather than the cheaper `'exists'`
is a correctness choice — a transfer that died partway leaves partial files,
which `'exists'` would skip, handing a truncated input to the next stage.
Every transfer also sets `verify_checksum`, so a task that succeeds has
checksummed each file it copied on both ends.

A checksum sync *overwrites* a destination file that differs. Toward the archive
that is right for a pipeline's own new output, and wrong for anything that was
staged *from* the archive: a staging transfer killed partway leaves a truncated
copy on scratch that would replace the good one. So don't push staged data back
to the archive by hand; `archive_sweep.py --backfill` (below) clears it without
writing to the archive at all.

## Checking the archive

`check_archived.py` walks `Processed/` on the cluster and archive endpoints and
lists everything on the cluster that the archive lacks or holds at a different
size, followed by the `pipeline_transfer.py` command that copies it. It is
read-only, so run it by hand whenever you like:

```bash
cd pipeline
EL_CLUSTER=ecc python3 check_archived.py                   # all of Processed/
EL_CLUSTER=ecc python3 check_archived.py Processed/PHerc0037
EL_CLUSTER=ecc python3 check_archived.py --dirs-only       # quick check
```

`--dirs-only` compares directories alone, down to the
`<OBJECT>/<TYPE>/<dataset>` level (`--depth 3`), and lists no files. It finds a
dataset that was never archived in a fraction of the time, but not a partial
copy; run the full check for that.

Items modified within `--min-age` hours (default 24) are listed separately,
because a pipeline may still be archiving them. The exit status is 0 when
everything is copied, 1 when something is missing and 2 when a directory
couldn't be listed.

## Unattended dispatch

`dispatch_all.sh` is one scrontab tick, every 10 minutes, that runs:

1. `archive_sweep.py`;
2. `recon_autoqueue.py` and `spectral_autoqueue.py`;
3. `reg_autoqueue.py`;
4. `web_autoqueue.py`.

Each dispatcher keeps its own ledger, work-list and in-flight cap, and counts
only the pipelines in its own ledger against that cap. The install block and
the per-dispatcher flags are in the script.

- **Pause or resume everything** with a file: `touch <shared>/PAUSED` to pause,
  `rm` it to resume.
- **Safe inputs for REG and WEB** need no check of their own: an input is
  usable only once its Process is `completed`, which the archive gate writes
  after the copy is verified on Seagate.

`deploy_dispatch.sh` keeps its own entry.

## hercdb

The submit scripts look up samples/datasets and record the pipelines they submit.
Requires `educelab-hercdb>=0.3.12,<0.4`; `_hercdb_compat.py` enforces that at
startup. With the default `client` backend the serving host must also be on
`v0.3.12` — the local pin governs only `direct`, and **nothing checks the server's
version**, so a stale serving host fails at first use rather than at startup (the
REG/WEB dispatchers' work-list request gets a 400).

The floor was 0.3.5 for the registration and webify submitters' sake, in two
steps. 0.3.4 exposes pipeline outputs as dataset types (`PGSProcessed`,
`SpectralProcessed`, `Registered`, `WebProcessed`) and gives them the `complete`
flag `common.dataset_is_usable()` gates on; without both, their pickers find
nothing. 0.3.5 then records a REG or WEB process whose inputs came from an
earlier pipeline — which is *every* run of either, since each mints a fresh
`uber_job_id` with one stage in it. Before it, those pipelines queued fine but
hercdb recorded nothing, and a headless batch exited `1` on a clean run. 0.3.8
takes the pipeline `version` and 0.3.9 the output dataset UUID, both described
below. The other tools work against
anything `>=0.3.0`; the floor is shared because the version guard is.

Two earlier steps the autoqueue depends on: 0.3.2 added the `notes` field that
records where a multi-job stage failed (pre-0.3.2 a server accepts it and
silently drops it — the tell is a missing `notes` key in a
`GET /pipelines/{id}/stages` response), and 0.3.3 parameterized the work-list
route by `proc_type`, which is what gives PGS a work-list at all.

**Upgrade the server and this venv before raising the floor here.**
`check_hercdb_version()` runs in every dispatcher tick — `spectral_autoqueue`,
`recon_autoqueue`, `deploy_autoqueue`, and `reg_autoqueue`/`web_autoqueue`
through `processed_autoqueue.main()` — and in `hercdb_status._report()` inside every
stage job of every running pipeline, so a floor above what is installed turns
each of those into a hard exit.

### Backend

`--backend {client,direct}`, default `client`:

- **`client`** talks to the REST API. Pass `--host`/`--token` (also
  `--port`/`--scheme`), or set `HERCDB_*`, or create `~/.hercdb_client.env`:

  ```shell
  HERCDB_HOST=hercdb.example.org
  HERCDB_TOKEN=<bearer token>
  HERCDB_PORT=8000
  HERCDB_SCHEME=https
  ```

  **`chmod 600` it** — it holds a live credential. Precedence: flags > `HERCDB_*`
  env > this file (`hercdb_backend._cfg_val`).
- **`direct`** talks to Neo4j via `hercdb.connect()`; the fallback for running on
  the database host.

### Recording and status

On submission the pipeline and its processes are recorded, keyed by the run's
`uber_job_id`. The Pipeline node also carries `metadata.PIPELINE_VERSION` — the
same semver the stages write into each dataset's `software.pipeline.version`, so a
submission that never produced a dataset still says which code queued it. hercdb
validates the format at the REST boundary and a malformed one is a `422`, which
`_record_pipeline()` reports as a warning like any other recording failure.
Pipelines recorded before 0.3.8 have no version and read back as `null`; they were
all `2.0.0`, and nothing backfills them.

Each process also carries its output's dataset UUID. The submitter mints it,
sends it as `output_dataset_uuid`, and passes it to the stage job as
`--dataset-uuid`, so the hercdb record and the output's `metadata.json` carry the
same UUID from submission on, including for runs that later fail. A stage script
run standalone mints its own. A pre-0.3.9 server drops the field without
complaint; hercdb's `migrate_dataset_uuids.py` backfills those datasets from
their `metadata.json`.

`--no-record-pipeline` skips recording; `--dry-run` implies that, so a dry
run has no side effects. `--dry-run --record-pipeline` exercises the write path
with placeholder slurm ids — a DB admin removes those with
`el-hercdb-pipeline-cleanup <uber_job_id>`.

Each stage reports `completed` or `failed` when it finishes. A stage with an
archive job behind it reports `archiving` instead of `completed`, and the
archive job moves it to `completed` once the copy is verified; see
[Archive gate](#archive-gate-and-scratch-cleanup). Nothing reads `archiving` as
complete, so registration and webify never stage an output that isn't on
Seagate yet. hercdb's work-list does treat it as processed, so the input isn't
queued again while the archive is retried. The server must accept `archiving`
(hercdb with the `archiving` status) before submitters from this version run.
`HERCDB_HOST`/`PORT`/`SCHEME` are forwarded via `sbatch --export=ALL`;
**`HERCDB_TOKEN` deliberately is not** — `--export=ALL` would expose it via
`scontrol show job`. Stage jobs read the token from `~/.hercdb_client.env` on
shared storage instead.

A job killed hard (OOM, time limit, `scancel`, node failure) can't report and
stays `submitted` — treat a long-stuck `submitted` as a prompt to investigate.
The reconstruction is the exception; see [Failure sentinel](#failure-sentinel).
`reconcile_stale.py` finds them in bulk: it compares every `submitted` Process
against squeue and sacct (via `<shared>/<uber>.id`), and with `--apply` marks
those whose jobs are all gone `failed`. It also lists `completed` Processes whose
archive job did not complete; `--apply --mark-archiving` hands those to the
archive sweep. It is a dry run by default:

```bash
cd pipeline
EL_CLUSTER=ecc python3 reconcile_stale.py
EL_CLUSTER=ecc python3 reconcile_stale.py --apply --note "pscratch-full shutdown"
```

A staged pipeline reports one status for the whole chain: every job but the last
passes `final=False` and reports failure only. Per-stage detail lives in
pgs-recon's manifest and in the dataset's `environment.stages`.

## Listing datasets

`list_datasets.py` is a read-only lookup of the raw datasets hercdb has recorded
under one or more P.Herc. numbers. It shares the backend flags but needs **no
`--cluster`** — it touches neither filesystem, Slurm nor Globus.

```shell
python3 list_datasets.py 118            # one
python3 list_datasets.py 118 1478       # several
python3 list_datasets.py                # prompts, like the submitter
python3 list_datasets.py 118 --json | jq -r '.[].artifacts[].datasets[].path'
```

```
P.Herc. 118, Cr. 2
  PGSRaw
    INCOMPLETE  2024-06-13  20240613_PHerc118_Cr2_PGS   [cccccccc]
                            complete=False, 12 missing, 3 zero-byte
    ok          2024-06-01  20240601_PHerc118_Cr2_PGS   [bbbbbbbb]
  SpectralRaw
    ok          2024-06-12  20240612_PHerc118_Cr2_SPEC  [eeeeeeee] (predecessor)
```

Differences from the submitter's view:

- **Incomplete and pathless datasets are shown**, since the usual reason to run
  this is to find out why a scan isn't on offer. `--complete-only` reproduces the
  submitter's view.
- **All three dataset types**, flatbed included. `--type pgs|spectral|flatbed`
  (repeatable) narrows it, filtered locally — see the `DatasetType` note in
  `hercdb_backend.py`.
- **Paths print exactly as hercdb recorded them**, not re-rooted the way the
  `common.raw_dataset_path()` shim does.
- **`(predecessor)`** marks a dataset pooled in from a replaced UUID.
- **Trays with no datasets don't appear** — hercdb's `all-datasets` query only
  returns artifacts that have some. Use the submitter for the full roster.

Exit codes: `0` found, `2` unknown P.Herc. or no selection, `1` connection/auth
failure; with several numbers the worst wins. The fuzzy-match picker only opens on
a terminal — piped or under `--json` it prints candidates and exits `2`.

## Web deployment

`pipeline_deploy.py` publishes finished Web datasets to the data host over
rsync: each object's preppy catalog directory and JPEG ladder, then the
regenerated catalog index and UUID lookup. The website never needs deploying for it — the web
host symlinks the same catalog in as its `data/`, which the site's own rsync
leaves alone.

```shell
python3 pipeline_deploy.py Processed/PHerc0010/Web/PHerc0010Cr01_webify_20260804_121458
python3 pipeline_deploy.py <dataset> -n            # validate and diff only
python3 pipeline_deploy.py <dataset> --force       # redeploy an unchanged one
python3 pipeline_deploy.py --retract PHerc0010Cr01  # take a deployed object down
python3 pipeline_deploy.py --retract-file ids.txt --max-retract 40   # a vetted mass retraction
```

It is handed the datasets to publish and reads no database: which object
deserves publishing is a curation decision made elsewhere. Its inputs must
already be staged on this cluster — an archived-and-reclaimed dataset needs a
staging transfer first.

The catalog root on the data host:

```
index.json                  the viewer's sidebar tree; manifests relative to here
uuids.json                  EduceLab UUID -> {object, manifest}, for database lookups
voyager/<object-id>/        manifest.json, hashed .glb variants, thumbnail
jpg/<object-id>/            the JPEG ladder
```

**`uuids.json` links the catalog back to hercdb.** It maps each object's EduceLab
UUID, read from the dataset's `sample` record, to its object id and manifest. A
UUID names one object, so two published objects claiming the same one stop the
run before anything is uploaded. An object whose record has no UUID is published
but left out, with a warning.

**The target lives in a `[deploy]` table** in
`~/.config/educelab-hpc/clusters.toml` (`data_host`, `data_root`, optionally
`state_dir` and `ssh_identity`; see the comment in `pipeline/configs/clusters.toml`).
Nothing ships, because a wrong host or root is an `rsync --delete` somewhere
nobody is looking.

**`<project_dir>/web-deploy/deployed.json` is the record of what is live.** It is
the diff input and what the index is regenerated from, and it is written
only after the uploads it describes succeed — so an interrupted run redeploys
those objects next time rather than losing them. Project storage rather than
scratch, since a purge would lose the record the next index is rebuilt from. A
lock in the same directory keeps two runs from publishing over each other. If it
is lost anyway, herc-website's `tools/build-catalog-index.py` rebuilds both
catalog files from the webify outputs, in the same shapes.

**The order of the uploads is the correctness argument** and is pinned by
`tests/test_web_deploy.py`: object assets, then the index that names them, then
the directories of any retracted objects. Each object's `--delete` is scoped to
its own directory, which is what collects the previous generation's hashed
assets when a rebuilt object replaces one. Retracting an object that isn't
deployed is a no-op, so a repeated retraction is safe. Every rsync and removal in
a run shares one ssh login (`ControlMaster`), since the data host resets
connections that arrive too fast. A dropped connection (rsync's socket,
protocol or timeout errors, or ssh's 255) is retried up to three times, 30 s,
60 s and 120 s apart, before the job fails. More than
`--max-retract` (default 10) deployed objects in one run is refused before
anything happens, since a work-list that shrank by accident looks exactly like
a mass retraction.

### Deploy dispatcher

`deploy_autoqueue.py`, driven every three hours by `deploy_dispatch.sh` under
scrontab (the install block is in the wrapper), keeps the catalog in step with
hercdb without an operator. Each tick is a reconciliation. It builds the whole
desired catalog, one dataset per artifact, diffs that against `deployed.json`,
and queues a single chain to close all of the gap (`--limit N` caps it): a staging transfer from the archive, then
`pipeline_deploy.py --skip-invalid` over the batch.

- **Only released datasets are public.** A dataset whose `released` flag is off in
  hercdb is never published. Turning the flag off on a live one replaces it at the
  next tick with the artifact's newest released dataset. If there is none, or it
  can't go out that tick, the object is retracted. An older dataset built under a
  different label (object id) is never used as the replacement, so a relabelled
  tray that is rebuilt comes down until its new dataset is released. A replacement that fails inside
  the deploy job leaves the old object live until it reaches the retry cap.
- **Which dataset is a stand-in:** each artifact's newest usable released
  `WebProcessed` dataset. A curated "primary" dataset from hercdb is meant to
  replace it, and `wanted()` is the one function that changes when it does.
- **One live object per artifact.** A newer dataset normally keeps its object
  id and overwrites the old one in place. If the id changes (a hand-run under
  another name), the old object is retracted in the same run. A deployed object
  whose artifact no longer has a usable released dataset is retracted too.
- **Relabelled trays trade ids in one run.** If two trays' labels are swapped in
  hercdb and both are rebuilt, each new dataset's object id is still live for
  the other tray. They are published together, each overwriting the other's old
  object, and never one without the other. A tray whose label changed is not
  republished until it is rebuilt, since its titles and object id are baked into
  its webify dataset.
- **Mass retractions are held.** If a tick would retract more than
  `--max-retract`'s default, or more than a fifth of the live catalog, it
  retracts nothing that tick. It also holds back any replacement that depends on
  one of those retractions. It writes the ids to
  `deploy-autoqueue.held-retractions` in the shared dir, which is itself a
  `--retract-file`. Check that list against hercdb, then release it by hand
  with `python3 pipeline_deploy.py --retract-file <that file> --max-retract <n>`.
  After that the next tick finds nothing to hold and deletes the file.
- **A failed fetch, or no web datasets at all over a live catalog, skips the
  tick** and exits nonzero rather than reading as "retract everything". If
  hercdb lists datasets but none are released, the retractions are held instead.
- **One chain at a time.** A tick that finds its last chain still in squeue does
  nothing, since `deployed.json` hasn't moved yet.
- **Failures are capped.** A dataset queued `--retry-cap` times (default 3)
  without being published is parked in the ledger until `--retry <path>`, or
  `--retry-all` for every dataset not yet in `deployed.json` at once. Either
  applies only to the tick it is passed to. Going live resets a dataset's count.
  `--skip-invalid` keeps one malformed dataset from failing the rest of its
  batch.

Its ledger and heartbeat are `deploy-autoqueue.jsonl` and
`deploy-autoqueue.heartbeat` in the shared dir, the same as the other
dispatchers. It writes nothing back to hercdb.

## Cut-down submitters

All four are `submit_uber_pipeline.py` with everything else removed, importing
the shared parts (tray/dataset selection, fuzzy P.Herc. match, naming, the
raw-path shim, hercdb recording, batch-file and interrupt handling) rather than
copying them.

```shell
python3 submit_spectral_pipeline.py
python3 submit_registration_pipeline.py
python3 submit_webify_pipeline.py
python3 submit_recon_pipeline.py
python3 submit_recon_pipeline.py --no-gpu         # densify/refine on CPU nodes

# any of them:
  --no-archive                                    # don't upload the result
  --no-publish                                    # ...and don't move it either
  -n / --dry-run                                  # preflight only
  --load-config batch.json
  --non-interactive --load-config batch.json      # headless
```

| | spectral-only | recon-only | registration-only | webify-only |
|---|---|---|---|---|
| dataset selected | `SpectralRaw` | `PGSRaw` | `PGSProcessed` **and** `SpectralProcessed` | those two **and** `Registered` |
| inputs are | raw scans | raw scans | already-published datasets | already-published datasets |
| jobs | 3 | 3 + the recon chain's 5 stages + sentinel | 3 | 3 |
| hercdb process | one `SPEC` | one `PGS`, against the `finish` job | one `REG` | one `WEB` |
| containers resolved | spectral-analysis | pgs-recon, registration-toolkit | pgs-recon, registration-toolkit | preppy |
| `--gpu`/`--gpu-partition` | no (nothing touches CUDA) | yes (densify, refine) | no (nothing touches CUDA) | no (nothing touches CUDA) |
| failure sentinel | no (each job carries `--mail-type`) | yes | no | no |

Disabling the one stage that produces a dataset (`spec`, `pgs`, `reg`, `webify`)
is refused: the archive transfer depends on it, so the pipeline would do nothing.

**Registration-only and webify-only consume processed datasets**, which makes
them different from the other two in three ways worth knowing before you use
them. Webify-only takes a third such input — the registration result, on top of
the PGS and spectral datasets — since its three mesh sources live in different
published datasets.

*They are why the hercdb floor is what it is.* Before 0.3.4 pipeline outputs are
written as nodes but cannot be read back, so there is nothing for the picker to
list; before 0.3.5 the run records nothing once submitted. The startup guard covers
the `direct` backend; with `client` the **serving host** must meet the floor too,
and nothing verifies that — the picker asks for a `dataset_type` the server
rejects.

*No raw-path shim.* A processed dataset's `path` is data-root-relative as hercdb
holds it — it is the `output_path` the producing pipeline recorded — so
`common.raw_dataset_path()` is deliberately **not** applied. A record whose path
is not under `Processed/` is refused rather than re-rooted.

*An uber config is refused here, not part-run.* The raw submitters spot somebody
else's config by the dataset key it carries; every key these two use (`pgs`,
`spec`, `reg`) is their own, so the tell is the record's `type` instead. An uber
or recon config's `pgs` is a **raw** scan, and a raw daily holds no mesh and no
enhanced bands — so it is turned away interactively as well as headlessly, naming
the record it found. (Webify-only also refuses it for the `reg` dataset an uber
config does not carry at all.)

**Test flags.** `--no-archive` drops the closing transfer but still publishes
to the cluster's `Processed/` tree. `--no-publish` is a stage-script flag
(`pipeline_spectral.py`, `pipeline_recon.py`, `pipeline_registration.py`,
`pipeline_webify.py`) that skips publishing entirely — nothing is rsynced out
and the working directory survives with all its intermediates — so it **implies
`--no-archive`** (`--no-publish --archive` is refused). Both are tri-state: unset
defers to a loaded config, so a debugging batch resubmits unchanged. `--no-publish`
also implies `--no-record-pipeline`: the process would otherwise be recorded with an
output path nothing ever writes, and hercdb calls a processed dataset complete as soon
as its process completes, so the phantom turns up in the downstream submitters' pickers.
Pass `--record-pipeline` to record it anyway. Cleanup is manual:
`<scratch>/herculaneum-processing/<dataset name>/`.

`--publish` lives in the stage's `flags` rather than being a stage of its own, so
it rides into the saved config and out again on a resubmission; `--archive` is a
stage, so it is recorded as `stages.archive.enabled`. Either way the saved config
records what actually ran, which means reloading a `--no-archive` batch keeps
archiving off until you pass `--archive` or edit the file. For registration,
`--no-publish` is the flag for inspecting a solve: the pgs-localize report, the QA
renders and the alignment diffs all survive in the working directory. For webify
it is the flag for eyeballing a derivative set — the glb variants, the object
manifest and the JPEG ladders — before any of it is published, and for spectral
the flag for comparing enhancement passes before a retune is committed to.

`--mvs-smooth` (recon-only) is a third tri-state and goes *after* the `--`, into
the passthrough, because `pipeline_recon.py` does not know it.

**Config files load in one direction only.** Spectral or recon → uber is refused
(the missing `spec`/`pgs` key). Uber → spectral or recon works, running that
third of the batch, but is *silent* about the stages it drops; the config it
saves drops their `stages` entries too. Headlessly, an uber config is **refused**
and the rejection names the dropped stages. Uber → registration or webify is
refused in *both* modes — see above; their inputs are the wrong kind of dataset,
not merely a subset. There is no `resubmit` counterpart — the interactive
stage/flag editor is `resubmit_uber_pipeline.py`, for uber configs.

## Headless batches

`--non-interactive` requires `--load-config`, prompts for nothing, and never exits
`0` without having done the work.

```shell
python3 submit_spectral_pipeline.py --non-interactive \
    --load-config batch.json --save-configs submitted.json
python3 submit_recon_pipeline.py --non-interactive \
    --load-config batch.json --dry-run            # validate only
```

`--save-configs PATH` replaces the save prompt. It has no default and **will not
overwrite** — the saved config is the only durable record tying each
`uber_job_id` to the path its run published. Without it a headless run saves
nothing.

**Entry schema.** A JSON list of complete configs; a run's own `--save-configs`
output is valid input. Everything is named exactly — no tray resolution, no
"newest dataset" policy, no fuzzy matching. Unknown keys are ignored.

| key | |
|---|---|
| `pipeline_name` | non-empty string, a single directory name; every output dataset name is built from it |
| `spec` / `pgs` | an **object** with a non-empty `path` as hercdb records it (relative to `Dailies/Spectral/` and `Dailies/` respectively). A bare string is refused, not normalised; an absolute path is refused, because it would silently read outside the data root |
| `spec` / `pgs` / `reg` *(registration, webify)* | the same shape, but **processed** records: `path` is data-root-relative (under `Processed/`) and `type`, when present, must be `PGSProcessed` / `SpectralProcessed` / `Registered`. A raw record is refused. Registration takes `spec` and `pgs`; webify takes all three |
| `group_title`, `item_title` | non-empty strings |
| `artifact_uuid` | **required here**, unlike interactively — without it nothing is recorded, and unattended that leaves a live pipeline hercdb has never heard of |
| `object_name`, `stages` | optional. An absent `object_name` is derived from `group_title` with a warning. A `stages` entry that *is* given must carry both `enabled` and `flags` |

**One preflight, then the whole batch.** Every entry is validated, every
`object_name` resolved, containers looked up, the `--save-configs` destination
checked and Globus authorized *before* the first job is submitted — and every
problem in the file is reported, not just the first. This matters because
pipelines are queued one at a time and `sbatch` exits the process on a failed
submission, so a bad entry found late would leave the ones before it live.

The recon submitter additionally reads each entry's `pgs` flags in the preflight:
`--mvs-densify`/`--mvs-coarsen`/`--mvs-refine` decide how many jobs a
reconstruction *has*, and `--no-publish` alongside an enabled archive stage would
transfer a path that does not exist. The other three read their own stage's
flags for that second contradiction, applying any command-line
`--publish`/`--archive` exactly as the submission would. The GPU allocation is
**not** per-entry — `--gpu`/`--gpu-partition` come from the command line and
cover the whole batch.

**Exit codes.** Nothing here protects against duplicate submission: a resubmitted
batch mints fresh job ids and fresh timestamped datasets rather than colliding, so
a blind retry costs double and leaves an ambiguous archive.

| code | meaning | what to do |
|---|---|---|
| `0` | every pipeline queued and recorded | — |
| `2` | refused before queueing; **nothing was submitted** | fix the batch file, retry verbatim |
| `1` | something queued, then trouble — a partial batch, or a pipeline that queued but did not record | reconcile before retrying |

Every run ends with one summary line naming the batch file, `queued/total` and
`recorded/total`. A recording failure counts as `1` on purpose.

**`--dry-run --non-interactive` is validate-only.** It skips the Globus login
(a login writes tokens to disk), so a clean dry run does not prove the real run
will authorize — that is the one preflight check it cannot make. Globus needing an
interactive login is itself a `2`: run `el-globus-login` on the host and retry.

## Staged reconstruction

`pipeline_recon.py` is submitted as **five chained jobs**, each sized for what its
stages need, plus a [failure sentinel](#failure-sentinel). Refine is both the
memory hog and the longest stage, and the only long CUDA stage, so a single job
had to hold a big-memory GPU node through hours that needed neither.

| stage | does | cpus | mem | time | gpu | observed |
|---|---|---|---|---|---|---|
| `calibrate` | `pgs-convert`, then pgs-recon `import`..`convert` (SfM) | 32 | 64G | 01:30:00 | no | 16m–35m |
| `densify` | pgs-recon `densify` | 16 | 64G | 00:45:00 | yes | 13m–19m |
| `reconstruct` | pgs-recon `reconstruct` | 16 | 96G | 02:00:00 | no | 22m–46m |
| `refine` | pgs-recon `coarsen`, then `refine` | 16 | 168G | 04:30:00 | yes | 9m–21m + 2h10m |
| `finish` | pgs-recon `decimate`, `texture`, then the post-recon tail | 16 | 76G | 03:30:00 | no | 10m–35m + 34m–53m |

The table lives in `pipeline_recon.py` as `RECON_STAGES`, imported by the
submitters, so sizing and stage ranges cannot drift apart. `--no-gpu` moves only
`densify` and `refine` onto the CPU account. Provenance of every figure — and what
to re-measure before changing one — is in
[`DECISIONS.md`](pipeline/DECISIONS.md#stage-sizing).

Every stage job logs its elapsed time and peak RSS against what it requested, so
the next sizing pass reads out of `pipeline/logs/`:

```
[INFO]   matches           576.1s  peak RSS 11.3 GiB     <- pgs-recon's own records
[INFO]   sfm               743.5s  peak RSS 23.4 GiB
[INFO] complete (27m52s, peak RSS 23.4 GiB)              <- the step's containers
[INFO] stage calibrate complete (33m25s, peak RSS 23.4 GiB) against 32 cpus, 64G, 01:30:00
```

The peak also lands in the dataset record as `environment.stages[].peak_rss_kb`,
and pgs-recon's per-stage records in `environment.recon_stages`.

All five jobs share one working directory and one `--name`, and get **the same
command line apart from `--stage`**. State lives in `<working_dir>/pgs-recon.json`
(pgs-recon's manifest) and `<working_dir>/metadata.json` (the dataset record each
job appends to, `complete: false` until the last). `finish` publishes the dataset,
reports the PGS process complete, and is what REG/WEB/archive depend on.

Running without `--stage` runs every stage in one process — the standalone and
debugging path. `--stage` requires `--name`, because a derived timestamp name
would resolve a different working directory in the next job and silently start
over.

### Container requirements

Enforced in `common.CONTAINER_MIN_VERSIONS`, where the container is resolved, so
an out-of-date `.sif` fails on the login node rather than an hour into a job.

| container | minimum | why |
|---|---|---|
| `pgs-recon` | `>=2.0.0-alpha.10` | the staged `--from`/`--to` range, the `pgs-recon.json` manifest, stage-level `--mvs-decimate`/`--decimate-ratio`, and `pgs-localize` |
| `registration-toolkit` | `>=2.0.0-alpha.3` | `rt_reorder_texture --orientation canonical`, which `finish` passes unconditionally |
| `preppy` | `>=1.2.2` | required by the webify pipeline |

2.0.0 is unreleased, so the pin names a prerelease — semver sorts every prerelease
below the release, and a plain `>=2.0.0` would refuse all of them. Which alpha
added what, and which failures each older one produces, is in
[`DECISIONS.md`](pipeline/DECISIONS.md#container-version-pins).

**`alpha.10` is the bump to be careful about.** Every earlier one fails loudly on
a flag the container does not have. `alpha.9` still carries a working
`pgs-calibrate`, so a registration run that resolved it would not fail at all —
it would quietly take the old sparse path, which produces a pose and passes its
own validation on every dataset while being wrong on half of them.

Two consequences of the 2.0 work before you reprocess something:

- **A CIELab TIFF capture decodes differently under 2.0** — against the file's own
  white point, where the old path assumed D65 for a file that (untagged) means
  D50. The `jpg/` and `jpg_ir940/` conversions and both textures will not match a
  pre-2.0 run. sRGB captures are bit-for-bit unchanged.
- **The `pgs-recon` image no longer ships ImageMagick**, so a step added here
  cannot call `convert` in it. registration-toolkit and preppy still have it.

### Mesh budgets

Two stages reduce meshes and are easy to confuse. `coarsen` prepares the mesh
`refine` works on and states a **face count**, guaranteeing nothing about
geometry. `decimate` bounds what ships and states a **face target**, with a
deviation that is measured rather than enforced.

**`coarsen`** replaces `RefineMesh`'s own single-threaded CGAL pass, whose cost
varies 135× between meshes and put 14 of our 84 refine jobs past the wall clock.
It shares the refine job. Default `--coarsen-ratio 0.375`;
`--coarsen-ratio`/`--coarsen-max-faces` go through the passthrough. On by default,
off with `--no-mvs-coarsen`, and dropped along with refine under `--no-mvs-refine`.

**`decimate`** runs at the front of the `finish` job, so the deliverable is
textured once at its final resolution.

| flag | default | |
|---|---|---|
| `--decimate-ratio` | `0.3` | fraction of the mesh the stage is handed; one round, because a ratio is knowable before the stage runs |
| `--decimate-prefer` | `faces` | what makes the ratio the budget that binds. `error` restores pgs-recon's precedence and the old multi-hour search, which the `03:30:00` wall is not sized for |
| `--decimate-max-error` | `0.1` (cm) | **measured on the result, not enforced.** Recorded in both directions in `mvs/decimate_report.json` and the dataset record |
| `--decimate-max-faces` | — | a count **overrides** the ratio outright. The budget to reach for on a scan with no scale |
| `--mvs-decimate` | on | the shape switch. Off shortens `finish`'s range to `texture`..`texture` rather than removing a job |

**None of the four may go after a `--`.** The switch would change pgs-recon's
shape without the submitter seeing it and the stage would silently never run; the
other three would land after ours, win, and leave `processing_params` describing a
run that did not happen.

**An unscaled run does not inherit the default.** `--no-mvg-autoscale` leaves the
units arbitrary, so the default is withheld and the run is left undecimated,
saying so in the log. A budget you *state* is still passed through, with a warning
that the units are the solve's.

When reading a deviation figure, `decimate_deviation_max_decimated_to_original` —
how far the shipped surface actually moved — is the one to compare against a
physical feature size. The symmetric `decimate_deviation_max` that the budget
bounds runs 4–31× larger, because it is dominated by original geometry left with
nothing near it (mostly noise spikes being deleted). Two flags are worth sweeping
a batch on: `decimate_pass_through` (the run removed nothing — an answer, not a
failure, but also what too tight a budget looks like) and
`decimate_budget_exceeded` (the face target won). The second is *expected* under
`--decimate-prefer faces`.

Why the search was abandoned, why `0.3`, why `0.1` cm, why decimation runs before
ground-plane removal and why it shares the `finish` job are all in
[`DECISIONS.md`](pipeline/DECISIONS.md#mesh-budgets).

### Texture budget

**The atlas edge is capped at 8192 px** (`TEXTURE_MAX_SIZE`), on both paths that
texture a mesh: `texture`'s `--texture-max-size` and the IR940 retexture's
`--max-texture-size`. pgs-recon leaves both at `0`, unbounded, which this capture
takes to a single 16384-square atlas.

**The cap does not cost texels; it splits them.** OpenMVS `TextureMesh` answers a
mesh that overruns the limit with a *multi-chart* atlas — several pages at the cap
rather than one page above it — which is what makes the meshes practical to deliver
downstream (WebGL, where one oversized texture is the thing clients refuse). One
constant covers both paths because the two atlases are of the same mesh.

**So a textured mesh is an OBJ plus an unknown number of images.** They are named
`<stem>.jpg`, `<stem>1.jpg`, … (pgs-recon's own convention, in `wavefront.py` and
`sfm_orient`), they all sit beside the mesh in the dataset root, and the dataset
record lists each mesh's `.mtl` and pages under `<mesh>_sidecars`. Nothing in this
pipeline may reach for `<stem>.jpg` as *the* texture. `rt_reorder_texture` takes a
multi-chart mesh as input and writes a single ordered image, so `*_final.obj` is
one page whatever the others do.

`-- --texture-max-size 0` restores pgs-recon's own default for the recon side only,
leaving an uncapped colour atlas against a capped IR940 one. `texture_max_size` in
the dataset record is the value pgs-recon acted on, so a run that did this says so.

**The IR940 atlas is also reordered, into an image rather than a mesh.**
`finish` runs a second `rt_reorder_texture` over `*_IR940.obj` and writes
`*_IR940_reordered.tif` (`outputs.ir940_ortho_texture`): the 940 nm band as one
flat ortho picture instead of the multi-chart atlas the retexture answers with.
`--orientation canonical` is for repeatability, not to match the colour reorder:
the default `obb` frame takes its axis signs from a bounding box that follows no
convention, so the same object comes out rotated or mirrored from one scan to the
next. Sampling stays at the default `--sampling-mode auto`, which takes the scale
from the atlas `pgs-retexture` packed — so the image is the resolution the 940
band was captured at, and is **not** on the colour reorder's pixel grid (`auto`
reads each mesh's own atlas density: measured, a 2048² atlas reorders to 2047²
and a 512² one to 511²). Nothing wants them matched — the web's colour is the
spectral CIELab master, not this photogrammetry texture.

The name is `_reordered` and not `_final` because registration resolves the colour
mesh with a `*_final.obj` glob, which a second `_final` stem would make ambiguous.

It is written **after** packaging rather than inside it, since it reads only the
mesh and its atlas — both of which survive into the dataset — so a job resumed
past the archive still backfills it. Reconstructions from before pipeline 2.2.0
have no such image; [`pipeline_webify.py`](pipeline/pipeline_webify.py) treats it as its one
optional input and ships a shorter image ladder rather than refusing them.

Why the cap is 8192, and what it implies for packaging, is in
[`DECISIONS.md`](pipeline/DECISIONS.md#texture-budget).

### Ground removal and component filtering

`finish` hands the textured mesh to `pgs-remove-ground-plane`, or to
`pgs-filter-small-components` under `--no-ground-plane-removal`. Both take the
same two knobs.

**`--gp-threshold` (default `0.02`) is in centimetres**, because `--mvg-autoscale`
rescales the scene until the sample square's ArUco marker edge measures 0.47 cm
(`SAMPLE_SQUARE_MARKER_CM`). **The number is not portable to a mm-scaled
pipeline.** The tool reports its fitted-surface residual rms as a fraction of the
threshold; **0.1–0.25 is healthy**, and above **0.4** the fit is refused.

> **The trap worth knowing before it costs you an afternoon:** a unit mismatch
> surfaces as that same refusal, and the message names neither units nor scale.
>
> ```
> ground surface fills its distance threshold (rms 0.00123 of 0.02, covering
> 34.2% of the mesh) -- the threshold is below the mesh noise, or wide enough to
> reach the object
> ```
>
> Both named causes are about the threshold, so a scale error reads as a
> mysterious tuning failure. Check the mesh's units first: if the marker edge does
> not measure ~0.47, no threshold value will work.

**`--filter-cc-area` (default `0.5`, cm²)** drops connected components below that
surface area; `0` keeps every one. It is a cleanup pass, not a selector — several
items on one ground plane are legitimate output, which is why the pipeline states
an area rather than inheriting pgs-recon's `--filter-cc largest`.

**`--drop-below-ground` is passed on every ground-removal run** and is not a
pipeline option. The scan bed's fiducial squares reconstruct as shallow recesses
*under* the bed, which ground removal cannot take; without this they reach the
delivered mesh as 20–22 isolated components per scan. `--filter-cc-area` cannot
reach them and raising it is the wrong instinct — they measure 0.51–2.84 cm²,
straddling what a real fragment reads at. There is no counterpart under
`--no-ground-plane-removal`.

### Cheirality gate

`calibrate` splits its pgs-recon range at `sfm` and judges the solve before
anything is built on it: the fraction of the sparse cloud in front of each camera,
taken as the **median** over every pose, against a threshold of `0.5`.

It catches openMVG's global engine occasionally returning a **cheirality-inverted**
scene — structure reflected through the camera centres. Reprojection error cannot
see it (a pinhole projects a negative-depth point to the same pixel), so it
otherwise surfaces ~23 minutes later as `pgs-global-scaler` failing to triangulate
any sample-square corner.

An inverted solve is **re-solved**, not failed — `pgs-recon --from sfm --to sfm
--rerun`, up to **four retries**, then the stage exits and says so. The inversion
is not a property of the data: identical inputs invert nondeterministically.

Every run records `cheirality_median`, `cheirality_min`, `cheirality_poses`,
`cheirality_poses_inverted`, `cheirality_points` and `cheirality_solve_attempts`
under `measurements`, on passing runs as well as stopped ones. A gate that cannot
run does not fail the scan: with no solved scene the check logs that it was not
taken and the range carries on ungated.

The measurements behind the threshold and the retry count are in
[`DECISIONS.md`](pipeline/DECISIONS.md#cheirality-gate).

### Failure sentinel

A seventh job, `<uber>-recon-failed`, is queued with
`--dependency=afternotok:<each stage>` (`?`-separated, so *any* stage failing is
enough) and `--kill-on-invalid-dep=yes`. It posts `failed` for the PGS process and
exits nonzero, and it is the only recon job with `--mail-type`, so a failed
reconstruction sends exactly one email.

It exists because an OOM-killed stage never runs Python again and reports nothing,
while every job behind it is cancelled for `DependencyNeverSatisfied` — without
the sentinel the process would sit at `submitted` forever. On success the
dependency becomes unsatisfiable and Slurm deletes the job silently
(`INVALID_DEPEND` is deliberately not requested).

### Archive gate and scratch cleanup

Every submitter's archive job (`submit_pipeline.queue_archive`) is the gate
between a stage's output existing and it counting as done:

1. The producing job reports `archiving` (the submitter sets
   `$HERCDB_SUCCESS_STATUS` on it).
2. The archive job transfers the output with checksum verification.
3. It deletes the published output and the inputs it staged from scratch
   (`--delete-after`, via `pipeline_cleanup.delete_paths`).
4. Only then does it report `completed`.

Deleting before reporting means nothing gated on `completed` can stage into a
path that is about to be deleted. A failed delete is logged and the job exits 2,
but the report is still `completed`: the copy on Seagate is what matters.

A failed transfer leaves the Process `archiving` and everything on scratch. It
never reports `failed`, which would put the input back on the work-list and
redo the stage. The failure sentinel does not watch the archive job.

A transfer fault Globus is retrying is tolerated for 30 minutes before the job
cancels the task. A retry whose source is already gone and whose destination
exists counts as done: an earlier attempt verified and deleted it but could not
report.

`archive_sweep.py` runs first in every [dispatch tick](#unattended-dispatch). It
re-queues the archive job of each `archiving` pipeline with nothing left in
squeue, from the command saved in `<shared>/<uber>.archive.json`. If there is no
saved command it rebuilds one from hercdb's output path, deleting only the
output. It re-queues at most `--max-retries` (3) times, `--retry-spacing` (1) hours
apart. Then it lists the pipeline in `<shared>/archive-sweep.needs-attention` and
exits 1 once. Fix the cause and pass `--retry <uber>`.

`archive_sweep.py --backfill` clears data from before the gate. It compares each
dataset directory under `Processed/`, `Dailies/` and `Dailies/Spectral/` with the
archive (the `check_archived.py` walk) and queues a `pipeline_cleanup.py` job for
those whose every file is on the archive at the same size. A dataset with
anything missing or different is listed and kept. It writes nothing to the
archive. Run it with the dispatchers paused, dry run first:

```bash
EL_CLUSTER=ecc python3 archive_sweep.py --backfill -n
```

`pipeline_cleanup.py` reports nothing to hercdb. Paths are data-root-relative
and refused if they resolve outside `Layout(profile).data_dir` or name a
directory less than two levels below it, so neither `..` nor a parent directory
can be passed. Nothing here deletes on the archive endpoint.

### Resuming a failed stage

Nothing is cleaned up until `finish` succeeds, so a failed chain leaves the working
directory intact with the manifest recording how far it got.

1. **Read the job's log.** Each step reports peak RSS, and each pgs-recon stage's
   `elapsed_s`/`max_rss` is logged as the range finishes; the same numbers are in
   `<working_dir>/pgs-recon.json`. `sacct -j <id>` confirms an OOM kill — the
   stage job exits with the status of whatever died inside the container, so an
   OOM shows as `137` rather than a bare `1`.
2. **Resubmit the failed stage** with the identical command line and a bigger
   `--mem` (or `--time`). Every stage job's command line differs only in
   `--stage`; copy it from the log header or from `environment.stages[].argv`.
3. **Resubmit the later stages in order**, each depending on the previous
   (`sbatch --dependency=afterok:<id> ...`).

Every stage is re-runnable. A step is skipped only when its output is present
**and** it left a marker in `<working_dir>/.steps/` — an output that exists is not
an output that is whole, and a job killed mid-write leaves a half-converted `jpg/`
or a truncated `.obj`. Markers are written only after the tool exits 0, and are
not copied into the published dataset. The one destructive step writes
`intermediate.tar.gz.part` and renames it into place.

**Changing a reconstruction parameter mid-chain is a different matter.** A
resubmitted job must carry the same arguments as the rest: pgs-recon treats a
stage's arguments changing as a reason to re-run that stage, so a change that
invalidates a stage *before* the job's `--from` is a hard error naming it. Shape
flags (`--mvs-densify`/`--mvs-coarsen`/`--mvs-refine`) belong on the first job for
the same reason, and editing `pipeline/configs/pgs-recon-import-global.txt` mid-chain has
the same effect. Start over with a new `--name` instead.

## Spectral registration

`pipeline_registration.py` puts the MegaVision E7 into the reconstruction's frame
and projects the spectral bands onto the mesh. One camera is solved per dataset;
every band is retextured through it.

### Solving the camera

`pgs-localize` **renders** the IR940 mesh from a predicted pose and matches that
render against the native 940 band — same band, same viewpoint, same scale. The
path it replaced matched the spectral RGB composite *blind* against the SfM
descriptor cloud, which is built from oblique 16/12 mm rig views; descriptors do
not transfer across that scale and obliquity gap, and the resection that followed
failed on half the corpus.

It failed **silently**, which is the part to carry forward. Over twelve measured
datasets the old path produced a pose every time, passed its own validation every
time, and was wrong six times — 10.5 to 23.1 px against 1.8 to 2.5 px for this
one, with nothing in between the two clusters. Neither correcting the intrinsics
(worth 0.5%) nor masking the sample square (0 of 6 rescued) moves those failures;
rendering before comparing is what moves them.

Three inputs, and the pairing is this pipeline's job rather than the tool's —
`pgs-localize` knows nothing about modality and will happily match a 940 render
against an RGB query, producing a worse answer without complaint:

| | |
|---|---|
| query | `*MB940IR_*_FN.tif`, the native 940 band. **Not** an `_FE*` enhancement — those are tone-mapped variants |
| mesh | `*_IR940.obj` from the recon, the same modality as the query |
| camera | `spectral_camera.txt` in the cluster's `configs_dir`, deployed from this repo's `pipeline/configs/` |

**The camera file is a measured constant of the rig, not a per-dataset solve.**
`fx = fy = 21700.2` px, from the sample square across twelve datasets and three
years (stable to 0.004%); the principal point from a corpus fit; `k1` a measured
null. Its `pose` line is the generic prior that converged on 12/12 from up to
861 px off — and it is the 4×4 **world-to-camera** matrix, so its translation is
`t` and not the camera centre. `pgs-localize` logs the centre it derived, which is
the way to check; misreading one for the other is a proper rigid motion and no
residual will reveal it.

Supplying a whole camera matters more than the numbers in it. It is what sends
resection down P3P rather than letting DLT estimate a degenerate intrinsic — with
neither K nor a prior, DLT has been measured recovering `f = 35954` against a true
21700 and a standoff of 239.5 cm against a true 153.2, while posting a held-out
rms of 1.768 px that passes every residual gate.

It is bundled with the code rather than read from the cluster's `configs_dir`
because it is a property of the rig that the code depends on, so re-measuring it
is a commit with a diff. Re-measure when the table moves.

### Mesh-only, and what that saves

The run passes `--mesh` and `--camera` and nothing else. `pgs-localize` also has a
sparse backend, and chaining the two is marginally more accurate — it moved the
solved pose about 0.15 mm closer to an independent reference on the one dataset
where both were measured. That is well under the ~150 µm accuracy floor, which is
set by the reconstruction and its texture rather than by the camera: sweeping `f`
from 18000 to 26000 moves held-out rms by 0.1 px, while a same-camera control puts
the matcher itself at 0.345 px against a ~2 px floor.

What it costs is the `mvg` member of `intermediate.tar.gz` — about 2.2 GB of
`.feat`/`.desc` regions — extracted per dataset. So the extraction step now takes
the recon manifest and nothing else, which is also why this stage no longer cares
whether regions survive archiving at all.

### Gates

**Gate on the report, not on the exit status.** A failing gate warns and still
exits 0, matching `pgs-decimate`'s `budget_exceeded`, so `--report` is the only
thing that distinguishes a good solve from a bad one. The stage reads it before
the retextures — all five project a band through this camera — and stops on a
`fail` row unless `--allow-gate-failure` says otherwise. A `review` row is logged
and continues; the thresholds sit at roughly 1.5× the worst of twelve datasets, so
review means unusual rather than broken.

**`--expected-standoff` is not optional, and `unset` is not a pass.** Every other
gate is computed on the solver's own correspondences, so a self-consistent wrong
pose sails through all of them: a 180° frame error made during this work posted a
*bit-identical* held-out rms either way. Standoff is the only row independent of
the correspondence set, and it is `unset` whenever no expected distance is given —
which this stage treats as a configuration error in itself rather than a result,
because it means the check never ran.

The solved standoff is worth trusting for a reason the fit statistics do not
show: it is rigid to ~0.3 mm across the corpus, while lateral camera position
floats by 1.7 cm through the planar translation/tilt degeneracy. So a lateral pose
delta is not a usable anomaly signal and `object_standoff_cm` is — it is recorded
per dataset under `measurements`, along with the held-out rms, p99, bias, inlier
count and spread.

`--qa-render` writes the render at the solved pose and a difference against the
query, both shipped loose beside the alignment diffs. It costs one extra render.
Keep it: the failure modes above move no residual, and looking is the only thing
that catches them. On a good solve the difference is dark over the object and
bright only where the mesh does not reach — the marker board, the label, the tray
edge.

### Retexturing

One calibration, reused for `*_PSC.tif` and each of the four `*1050IR*_FE*.tif`.
The calibration records the 940 band as its view, but that is provenance: in
`--calibration` mode `pgs-retexture` textures from the single image given by `-i`,
whatever it is named. The bands share a camera because the spectral capture does
not move between them — the 940 and 1050 frames sit within 0.2 px of each other.

The color band is retextured **twice**, from the same image through the same
calibration, differing only in what the atlas is written as:

| Mesh | Atlas | Role |
| --- | --- | --- |
| `*_CIELAB.obj` | 16bpc CIELab `.tif`, untouched master | the deliverable |
| `*_sRGB.obj` | 8-bit sRGB `.jpg`, quality 100 | convenience only |

`*_CIELAB.obj` takes **no `--convert-texture`** — its atlas is the spectral
master as captured, which is what anyone measuring off this mesh needs and the
only version the others can still be derived from. It is also the one the
alignment diffs resolve by suffix, so it has to stay a `.tif`.

It is named `_CIELAB` and not `_RGB`, which is what it used to be called: the
texture is a CIELab TIFF (untagged, so D50), the old name was wrong about the
colorspace, and it now has to be right because `_sRGB` sits beside it and the two
differ in exactly that.

`*_sRGB.obj` exists because a 16bpc CIELab TIFF does not open in MeshLab or
Blender — the master is correct and unreadable to most of the people we hand it
to. Same geometry, same UVs, readable atlas. It is a convenience and never the
reference: nothing downstream measures off it.

**`--convert-texture` has no knobs**, so nothing here is tuned. `prepare_8bit_image`
writes `{stem}.jpg` at a hardcoded `quality=100`, and `project_texture_mesh` copies
it beside the mesh as `{mesh stem}.jpg` (it renames the texture to the mesh stem
and preserves the extension — which is also why the CIELab mesh's atlas is
`*_CIELAB.tif`, the name the alignment diff resolves).

`quality=100` is **not** artifact-free: imageio's JPEG writer still defaults to
**4:2:0 chroma subsampling**, so the delivered atlas carries full-resolution luma
and half-resolution chroma in each axis. On these largely achromatic surfaces that
is invisible, and it is not reachable from the CLI. If it ever needs to be exact,
the fix is upstream in `pgs_recon/utils/images.py` — pass `subsampling=0` to the
`imwrite`, or write a lossless format — not anything in this pipeline.

**Web derivatives still come off the CIELab master.**
[`pipeline_webify.py`](pipeline/pipeline_webify.py) globs `*_CIELAB.obj` specifically — the
old `*RGB.obj` would now match `_sRGB.obj` too — so the Lab→sRGB conversion
happens once, at full depth, rather than being inherited from an already
quantized atlas.

### The sample square is not a reference

It is bolted to the imaging table, and the printed label is a loose insert in the
holder — so it sits in a different physical place during the photogrammetry
capture than during the spectral one. The label in the mesh and the label in the
spectral frame are different scenes.

This is not a detail. It is the mechanism behind the old path's failures: the
square carries 12% of the query's features from 5% of the frame, so a blind
resection anchors on the one object in the image that is not rigid with respect to
the sample, and the pose is dragged off the papyrus in proportion. **A registration
that aligns the label is exhibiting the defect, not the fix**, and any metric
computed on the square measures furniture that moved. Render-and-match is largely
immune — its correspondences come from a render of the fragment surface, and the
square's mismatch between the two captures is what RANSAC rejects.
