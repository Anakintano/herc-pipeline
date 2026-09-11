# Herculaneum processing pipeline

Submits and runs the cluster pipelines that turn raw PGS and spectral scans into
published datasets. Three drivers submit; the `pipeline_*.py` scripts are what
the Slurm jobs run.

Design rationale, measurements and the history behind the defaults live in
[`DECISIONS.md`](DECISIONS.md). Read it before changing a default.

- [`METADATA_SCHEMA.md`](METADATA_SCHEMA.md) — the `metadata.json` every dataset carries
- [`NEW_CLUSTER_SETUP.md`](NEW_CLUSTER_SETUP.md) — standing this up on a new cluster

## Install

```shell
python3 -m venv venv
source venv/bin/activate
python3 -m pip install -U pip setuptools wheel
python3 -m pip install -r requirements_pipeline.txt   # in project root
```

## Usage

```shell
source venv/bin/activate
el-globus-login                        # see "Globus" below

python3 submit_uber_pipeline.py        # everything
python3 submit_spectral_pipeline.py    # stage, spectral, archive
python3 submit_recon_pipeline.py       # stage, 3D recon, archive
```

All three ask for the same three per-tray names — pipeline name, group title,
item title — prefilled from the tray record. **Up (or Ctrl-P) goes back to the
previous one**, keeping what you typed. Ctrl-C abandons the run; Ctrl-D at a text
prompt stops it cleanly.

## Cluster configuration

Accounts, partitions, GPU `gres`, apptainer modules and the scratch/project roots
live in TOML profiles, not in code. `configs/clusters.toml` ships `lcc` and `ecc`;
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

## hercdb

The submit scripts look up samples/datasets and record the pipelines they submit.
Requires `educelab-hercdb>=0.3.0,<0.4`; `_hercdb_compat.py` enforces that at
startup. With the default `client` backend the serving host must also be on
`v0.3.0` — the local pin governs only `direct`.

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
`uber_job_id`. `--no-record-pipeline` skips it; `--dry-run` implies that, so a dry
run has no side effects. `--dry-run --record-pipeline` exercises the write path
with placeholder slurm ids — a DB admin removes those with
`el-hercdb-pipeline-cleanup <uber_job_id>`.

Each stage reports `completed` or `failed` when it finishes.
`HERCDB_HOST`/`PORT`/`SCHEME` are forwarded via `sbatch --export=ALL`;
**`HERCDB_TOKEN` deliberately is not** — `--export=ALL` would expose it via
`scontrol show job`. Stage jobs read the token from `~/.hercdb_client.env` on
shared storage instead.

A job killed hard (OOM, time limit, `scancel`, node failure) can't report and
stays `submitted` — treat a long-stuck `submitted` as a prompt to investigate.
The reconstruction is the exception; see [Failure sentinel](#failure-sentinel).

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

## Spectral-only and recon-only submitters

Both are `submit_uber_pipeline.py` with everything else removed, importing the
shared parts (tray/dataset selection, fuzzy P.Herc. match, naming, the raw-path
shim, hercdb recording, batch-file and interrupt handling) rather than copying
them.

```shell
python3 submit_spectral_pipeline.py
python3 submit_recon_pipeline.py
python3 submit_recon_pipeline.py --no-archive     # don't upload the result
python3 submit_recon_pipeline.py --no-publish     # ...and don't move it either
python3 submit_recon_pipeline.py --no-gpu         # densify/refine on CPU nodes

# either one:
  -n / --dry-run                                  # preflight only
  --load-config batch.json
  --non-interactive --load-config batch.json      # headless
```

| | spectral-only | recon-only |
|---|---|---|
| dataset selected | `SpectralRaw` only | `PGSRaw` only |
| jobs | 3 | 3 + the recon chain's 5 stages + sentinel |
| hercdb process | one `SPEC` | one `PGS`, against the `finish` job |
| containers resolved | spectral-analysis | pgs-recon, registration-toolkit |
| `--gpu`/`--gpu-partition` | no (nothing touches CUDA) | yes (densify, refine) |
| failure sentinel | no (each job carries `--mail-type`) | yes |

Disabling the one stage that produces a dataset (`spec`, `pgs`) is refused: the
archive transfer depends on it, so the pipeline would do nothing.

**Recon-only test flags.** `--no-archive` drops the closing transfer but still
publishes to the cluster's `Processed/` tree. `--no-publish` is a
`pipeline_recon.py` flag that skips the last step of `finish` entirely — nothing
is rsynced out and the working directory survives with all its intermediates — so
it **implies `--no-archive`** (`--no-publish --archive` is refused). Both are
tri-state: unset defers to a loaded config, so a debugging batch resubmits
unchanged. Neither changes hercdb, so a `--no-publish` run records a path that
never gets created — pair it with `--no-record-pipeline`. Cleanup is manual:
`<scratch>/herculaneum-processing/<dataset name>/`.

`--mvs-smooth` (recon-only) is a third tri-state and goes *after* the `--`, into
the passthrough, because `pipeline_recon.py` does not know it.

**Config files load in one direction only.** Spectral or recon → uber is refused
(the missing `spec`/`pgs` key). Uber → either works, running that third of the
batch, but is *silent* about the stages it drops; the config it saves drops their
`stages` entries too. Headlessly, an uber config is **refused** and the rejection
names the dropped stages. There is no `resubmit` counterpart — the interactive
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
transfer a path that does not exist. The GPU allocation is **not** per-entry —
`--gpu`/`--gpu-partition` come from the command line and cover the whole batch.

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
[`DECISIONS.md`](DECISIONS.md#stage-sizing).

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
| `pgs-recon` | `>=2.0.0-alpha.9` | the staged `--from`/`--to` range, the `pgs-recon.json` manifest, and stage-level `--mvs-decimate`/`--decimate-ratio` |
| `registration-toolkit` | `>=2.0.0-alpha.3` | `rt_reorder_texture --orientation canonical`, which `finish` passes unconditionally |

2.0.0 is unreleased, so the pin names a prerelease — semver sorts every prerelease
below the release, and a plain `>=2.0.0` would refuse all of them. Which alpha
added what, and which failures each older one produces, is in
[`DECISIONS.md`](DECISIONS.md#container-version-pins).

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
[`DECISIONS.md`](DECISIONS.md#mesh-budgets).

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
[`DECISIONS.md`](DECISIONS.md#cheirality-gate).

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
the same reason, and editing `configs/pgs-recon-import-global.txt` mid-chain has
the same effect. Start over with a new `--name` instead.
