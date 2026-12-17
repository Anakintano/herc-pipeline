# Processed dataset metadata schema

Every processed dataset directory produced by `pipeline_*.py` contains a
`metadata.json` at its root: the canonical on-disk record of what the dataset is,
where it came from, and how it was made. Catalog databases are populated from it,
and operators use it to trace provenance and debug bad results.

## Lifecycle

- A pipeline writes `working_dir/metadata.json` at job start with
  `complete: false` and everything knowable up front (UUID, parents, sample,
  parameters, software, environment). Every write is atomic (temp file +
  `os.replace`), so a reader never sees half a record.
- A pipeline split across several Slurm jobs (`pipeline_recon.py --stage`) keeps
  that file as its handoff: each job appends to `environment.stages` and rewrites
  it; only the last job finalizes.
- After all steps finish the pipeline hashes its outputs, fills in
  `outputs`/`completed_at`/`duration_seconds`/`compute_seconds`, and sets
  `complete: true`. The file does not move — `complete` is what says the record
  describes a finished dataset.
- The finished file is rsynced into `processed_dir` with the rest of the dataset.
  **Failed jobs leave theirs — `complete: false` — in `working_dir`** for forensic
  inspection, and never populate `processed_dir`.

## Schema version

`schema_version` is `major.minor`, and deliberately not semver: a schema has no
patch component, since a change either moves the shape of the record or is not a
change to the schema at all. Bump the minor when adding optional fields, the major
when changing required ones.

Current version is **`"2.1"`**. It adds `software.pipeline.version`
and `pipeline_recon`'s `texture_max_size`; a record at `"2.0"` carries neither, and
was textured into an uncapped atlas.

`"2.0"` was an alpha, so several changes landed in it without a bump: the
`environment.stages` list replacing `slurm_job_id`/`slurm_node` scalars,
`compute_seconds`, `parents[].path` becoming data-root-relative, `ir940_stretch`
being dropped from `pipeline_recon`'s `processing_params`, and `filter_cc_area`
being added to it. A record without `filter_cc_area` was filtered to the single
largest component.

## Pipeline version

`software.pipeline.version` (`metadata.PIPELINE_VERSION`) is the version of the
**pipelines**, not of this schema: one semver string — three components, unlike
`schema_version` above — shared by every `pipeline_*.py`, moved when a change
alters what they produce. It is what splits a corpus by output without reading each
record's git commit, which is exact but says nothing about whether the difference
matters.

The submitters send the same string to hercdb (`>=0.3.8`), which stores it on the
Pipeline node — so a submission that failed before writing any dataset still says
which code queued it. Pipelines recorded before 0.3.8 have no version and read
back as `null`; they were all `2.0.0`, and nothing backfills them.

| | what moves it |
|---|---|
| major | a consumer that reads these datasets has to change. A deliverable renamed or dropped, a layout consumers walk, an `outputs` key they resolve by name |
| minor | what a pipeline produces changes in a way two datasets can be told apart by: a new default, a new deliverable, a different tool doing the same job |
| patch | the output is identical. Refactors, logging, job sizing, docs, a fix that only ever prevented a failure |

**In general, a change to any pipeline is a reason to consider a bump**, and the
question is worth raising on every one — including changes that look like plumbing,
since job shape and container pins reach the output more often than they look like
they do.

It is a judgment about the output rather than a rule that follows from the diff,
so it belongs to whoever is making the change. **If you are an agent working here:
say which component you think applies and why, and leave the decision to the
person you are working with.** Bump it in the same commit as the change it
describes, and add the row below. Each version is released as a matching `v` tag,
and clusters run only tagged releases.

| version | |
|---|---|
| `2.0.0` | everything before the field existed. A record with no `version` is 2.0.0 |
| `2.1.0` | the texture atlas capped at 8192 px on both texturing paths, so a mesh whose atlas exceeds it ships as several texture pages |
| `2.2.0` | the recon stage reorders the IR940 texture into `*_IR940_reordered.tif`, and webify deploys a JPEG ladder from it when the PGS parent carries one |
| `2.2.1` | output identical. The pipeline moved to its own repo, `educelab/herc-pipeline` |

## Top level

```json
{
  "schema_version": "2.1",
  "dataset_type": "pgs_processed | spectral_processed | registration | web",
  "uuid": "<random UUID v4 minted at submission>",
  "created_at": "<ISO 8601 UTC at job start>",
  "completed_at": "<ISO 8601 UTC at job end, or null if complete is false>",
  "duration_seconds": 1234,
  "compute_seconds": 1180,
  "complete": true,
  "overrides": ["skip_uuid_mismatch"],
  "parents": [...],
  "sample": {...},
  "software": {...},
  "environment": {...},
  "parameters": {...},
  "outputs": {...}
}
```

| field | |
|---|---|
| `dataset_type` | `pgs_processed` (`pipeline_recon.py`), `spectral_processed` (`pipeline_spectral.py`), `registration` (`pipeline_registration.py`), `web` (`pipeline_webify.py`). Raw inputs are referenced by parents with synthetic types `pgs_raw` / `spectral_raw`; the raw datasets do not yet carry this field themselves |
| `uuid` | random UUID v4, new on every run. The submitter mints it and records it in hercdb as the dataset's UUID; a standalone stage run mints its own at job start. A rerun with the same `--name` overwrites both the directory and the UUID |
| `duration_seconds` | wall clock, `created_at` → `completed_at`. For a staged pipeline this includes queue waits, so it can be much larger than the compute it paid for |
| `compute_seconds` | sum of `environment.stages[].elapsed_seconds` — time inside a job. `null` when no stage entry has a usable elapsed time |
| `overrides` | override-flag names active during the run (e.g. `skip_uuid_mismatch`), so an auditor sees a result produced with a non-default safety setting. Empty list if none |

### `parents`

Input datasets, in the order the pipeline took them.

```json
[
  {
    "role": "pgs",
    "uuid": "045eac4b-8253-582e-bbd3-3ef9d1e859c9",
    "dataset_type": "pgs_processed",
    "path": "Processed/PHerc0037/PGS/<dataset_name>"
  }
]
```

- `role` distinguishes inputs in multi-parent pipelines: `pgs` and `spectral` for
  registration; `spectral`, `registration` and `pgs` for webify, which reads the
  PGS dataset for the IR940 mesh variant.
- `uuid` comes from the parent's metadata — `scan.uuid` for raw parents, top-level
  `uuid` for processed ones.
- `path` is **relative to the data root**, for raw and processed parents alike
  (`Dailies/20240612_PHerc37_Cr2_PGS`, `Processed/PHerc0037/PGS/<name>`). The
  cluster and archive trees mirror each other, so that one string resolves on
  either endpoint, and it is the same spelling used in the saved config and in
  hercdb. A parent not under the data root at all — a standalone stage run with a
  custom `--processed-root` — falls back to its last two components, which is what
  this field held before the object-scoped layout; such a record reads as
  `PGS/<dataset_name>`.

### `sample`

Copied verbatim from the parent's `sample` block. For multi-parent pipelines the
canonical sample is the first parent in role order (`pgs` for registration,
`registration` for webify). Mismatched `EduceLab UUID` between parents is a hard
failure unless `--skip-uuid-mismatch` is set; the message is line-prefixed
`SAMPLE_MISMATCH ` followed by a JSON payload listing each parent's UUID, so
automation can parse it.

### `software`

```json
{
  "pipeline": {
    "name": "pipeline_recon",
    "version": "2.1.0",
    "git_commit": "ab896ee...",
    "git_branch": "python-pipeline",
    "git_dirty": false
  },
  "containers": [
    {
      "role": "pgs-recon",
      "path": "/.../containers/pgs-recon.sif",
      "sha256": "<hex>",
      "overlay": {"path": "/.../pgs-recon.overlay", "sha256": "<hex>"}
    }
  ]
}
```

`pipeline.name` is the script's filename without extension and `pipeline.version`
is the shared pipeline version above. Git info is the
`herc-pipeline` repo's, or `acquisition-workflow`'s before `2.2.1`; `git_dirty` is
`true` when `git status --porcelain` is non-empty, and any field may be `null` if the repo is unavailable. `overlay` is
`null` when none is in use.

### `environment`

```json
{
  "uber_job_id": "uber-ab12cd34",
  "stages": [
    {
      "stage": "calibrate",
      "slurm_job_id": "12345",
      "slurm_node": "node042",
      "started": "2026-07-30T11:02:14Z",
      "finished": "2026-07-30T14:31:07Z",
      "elapsed_seconds": 12533,
      "peak_rss_kb": 13421772,
      "argv": ["pipeline_recon.py", "-i", "...", "--stage", "calibrate"],
      "git_commit": "ab896ee..."
    }
  ],
  "recon_stages": [
    {
      "stage": "refine",
      "status": "complete",
      "started": "2026-07-30T15:04:02Z",
      "finished": "2026-07-30T19:44:51Z",
      "elapsed_s": 16849.3,
      "max_rss": 159383552,
      "max_rss_units": "kb",
      "max_rss_exact": true
    }
  ]
}
```

`uber_job_id` is `null` when the pipeline ran outside an uber-job.

**`stages`** has one entry per Slurm job that worked on the dataset, appended in
order and never replaced — a stage that failed and was resubmitted leaves both
attempts on the record. `stage` is `null` when a single job ran the whole pipeline
(everything except a staged `pipeline_recon.py` run). Slurm fields are the literal
string `"n/a"` outside Slurm. `git_commit` is per entry because a multi-day chain
can straddle a repo update.

**`finished: null` on the newest entry** means that job died without running Python
again — an OOM kill, a time limit, a `scancel`, or a node failure. On an earlier
entry it means the same for an attempt that was later retried.

**`peak_rss_kb`** is the peak RSS of the heaviest container process tree the job
ran, measured with `wait4` (`common.run_container`). It is the quantity Slurm
enforces `--mem` against and reports as `sacct` MaxRSS, so it is directly
comparable to `pipeline_recon.RECON_STAGES` — unlike the VmPeak the OpenMVS tools
print, which counts address space. `null` when the job ran no container, or ran on
a platform without `wait4`.

**`recon_stages`** (`pgs_processed` only) is copied out of `pgs-recon.json` before
that file is packaged into `intermediate.tar.gz`, so the cost of each
reconstruction stage stays with the dataset. The keys and units are pgs-recon's:
`max_rss_units` says whether `max_rss` is `kb` or `bytes`, and `max_rss_exact` is
false when the peak is a high-water mark shared with another stage in the same job.

The `coarsen` entry additionally carries `input_faces`, `target_faces`,
`achieved_faces` and `achieved_ratio`, which no other stage records. They are that
stage's drift canary: `achieved_ratio` moving off `0.375` is how a rig or
`--densify-resolution-level` change shows up.

### `parameters`

```json
{
  "processing": { ...curated per-pipeline... },
  "invocation": {
    "argv": ["pipeline_recon.py", "-i", "/path/to/raw", "--gp-scale", "20"],
    "explicit_args": ["input_dir", "gp_scale"]
  }
}
```

`processing` is a curated, per-pipeline view of the science-relevant parameters,
including hardcoded constants that affect the output — not only CLI knobs.
`invocation.argv` is the original argv including the script name;
`explicit_args` lists the argparse dest names actually passed, so everything else
came from defaults.

#### `pipeline_recon`

| key | |
|---|---|
| `config_file` | path to the pgs-recon config (its contents are saved into the output directory by pgs-recon itself) |
| `convert_args` | resolved `pgs-convert` enhancement args for the primary band the reconstruction solves from |
| `ir940_convert_args` | the same for the IR940 band the mesh is textured from. Independent of `convert_args` |
| `ground_plane_removal` | bool |
| `gp_scale`, `gp_threshold` | float or `null` |
| `filter_cc_area` | cm². Connected components under this surface area are dropped by whichever filter ran; `0` kept every component. **Not a component count** — several components are legitimate output |
| `mvg_autoscale` | bool — scale the MVG scene to real-world units via the detected sample square |
| `mvg_marker_size` | sample square ArUco marker size in cm; `null` when `mvg_autoscale` is false |
| `autoscale_method` | `"sample-square"` or `null` |
| `mvs_densify`, `mvs_refine`, `mvs_coarsen` | bools. **All three change which pgs-recon stages exist**, and so which stage jobs a staged run queues. `mvs_coarsen` is recorded as *asked for*: without `mvs_refine` there is no coarsen stage whatever it says |
| `texture_max_size` | texture atlas edge in px, hardcoded `8192` on both texturing paths. Recorded as pgs-recon will act on it, so a passthrough `-- --texture-max-size` shows here — and splits the two atlases, since the IR940 retexture always takes the pipeline's value. `null` when unstated or unparseable |
| `depth_preview_colormap` | hardcoded, `"viridis"` |
| `depth_preview_clip_percentiles` | hardcoded `[low, high]` stretched across the colormap. Taken over each depth map's valid pixels, so preview colors are **not** comparable between datasets |

The decimate block (`mvs_decimate`, `decimate_ratio`, `decimate_max_error`,
`decimate_max_faces`) is recorded as resolved, so a dataset records the target it
was given as well as the one it hit.

#### `pipeline_spectral`

| key | |
|---|---|
| `backend` | `"singularity"` (always; the stage runs containerized) |
| `normalize_args` | `["-normalize"]` |
| `enhancement_passes` | list of `{suffix, input_glob, args}` — one per hardcoded E1/E2/E3/E4 pass |

#### `pipeline_registration`

| key | |
|---|---|
| `output_stem` | filename stem |
| `camera_file` | path to the camera file passed to `pgs-localize --camera` |
| `camera_file_contents` | that file's text, verbatim — the measured intrinsic the registration rests on. Recorded in full because the file is bundled with the code and re-measured in place, so a path alone points at whatever it says *now* |
| `reg_band_pattern` | glob for the localization query (hardcoded `"*MB940IR_*_FN.tif"`) |
| `reg_band` | filename the glob resolved to |
| `expected_standoff_cm`, `standoff_tolerance_cm` | the standoff gate, in cm |
| `mesh_z_extent_cm` | Z range of the centered mesh. Recorded because the standoff expectation is fixed while the scene origin is the mesh's OBB centre, so a sample much taller than the validated corpus moves the solved standoff for a reason that is not a fault; outside `VALIDATED_MESH_Z_EXTENT_CM` a failed standoff row is downgraded to review |
| `ir_diff_enhancement` | enhancement pass targeted by the IR alignment diff (hardcoded, e.g. `"FE1"`) |
| `allow_gate_failure` | bool — the run retextured through a camera that failed a gate |
| `skip_uuid_mismatch` | bool, also in top-level `overrides` |

#### `pipeline_webify`

| key | |
|---|---|
| `group_title`, `item_title` | strings |
| `skip_uuid_mismatch` | bool, also in top-level `overrides` |
| `image_resolutions` | hardcoded `["full", 2048, 1024, 640]` |
| `image_quality` | hardcoded `95` |
| `preppy_args` | hardcoded `["--keep-tmp"]` |
| `mesh_units` | hardcoded `"cm"` |
| `rgb_nodata_fill` | hardcoded `"#000000"` |

### `outputs`

Semantic labels per pipeline. Every leaf entry is an object, with paths relative to
the directory containing `metadata.json`; lists of files are arrays of these.

```json
{ "path": "Processed/foo.tif", "size_bytes": 12345, "sha256": "<hex>" }
```

| `dataset_type` | keys |
|---|---|
| `pgs_processed` | `final_mesh` (reordered), `centered_original_mesh`, `ir940_mesh`, each with a `*_sidecars` list beside it, `depth_map`, `depth_map_preview`, `intermediate_archive` |
| `spectral_processed` | `color_image`, `normalized_images` (list), `enhanced_images` (list). No intermediate archive |
| `registration` | `spectral_cielab_mesh` (16bpc CIELab master), `spectral_srgb_mesh` (8-bit sRGB convenience copy of the same geometry), `spectral_ir_meshes` (list), the three `*_sidecars` lists beside them (`spectral_ir_mesh_sidecars` is flat, covering every IR mesh), `rgb_alignment_diff`, `ir_alignment_diff`, `localize_report`, `localize_qa_render` (list — the render at the solved pose and its difference against the query), `intermediate_archive` |
| `web` | `voyager_package` (list — recursive enumeration of everything in `voyager/`), `web_jpgs` (list of `jpg/*.jpg`), `intermediate_archive` |

**A mesh's `*_sidecars` list is its `.mtl` and every texture the `.mtl` names**,
in the order the mesh names them. It is a list because `pipeline_recon`'s atlas is
capped at 8192 px (`texture_max_size`), so a mesh that exceeds it ships as several
pages — `<stem>.jpg`, `<stem>1.jpg`, … — and the count is a property of the mesh,
not of the pipeline. `pipeline_registration`'s retextures are projective-UV and so
are single-atlas, but they are listed the same way: a reader should not have to
know which path made a mesh to know what its texture is. The files publish whether or not they are listed here; what the
list adds is their hashes and the count. A reference that does not resolve is left
out rather than raising, so the list is empty only for a mesh that names no
material at all.

**`depth_map` is the full-bit-depth float TIFF and is the artifact to measure
against.** `depth_map_preview` is an 8bpc colormapped RGBA PNG rendered from it by
`pgs-depth-preview`, for human inspection only:

- its ramp is percentile-clipped **per dataset**, so equal colors in two previews
  do not mean equal depths;
- depth maps carry NaN where a texel has no surface (~9% of a real sample), and
  those pixels are fully transparent rather than colormapped, so no-data does not
  masquerade as the shallowest measured depth.
