# Processed Dataset Metadata Schema

Every processed dataset directory produced by `pipeline_*.py` contains a
`metadata.json` file at its root describing what the dataset is, where it came
from, and how it was made.

This file is the canonical on-disk record of the dataset. Catalog databases are
populated from it, and operators use it to trace provenance and debug bad
results.

## File location and lifecycle

- The file lives at `<processed_dir>/metadata.json`.
- A pipeline writes `metadata.json.tmp` into its `working_dir` at job start
  with `complete: false` and everything knowable up front (UUID, parents,
  sample, parameters, software, environment).
- After all processing steps finish, the pipeline hashes its outputs, fills in
  `outputs`/`completed_at`/`duration_seconds`, sets `complete: true`, writes
  `working_dir/metadata.json` atomically, then deletes `metadata.json.tmp`.
- The final `metadata.json` is rsynced into `processed_dir` along with the
  rest of the dataset contents. Failed jobs leave their `metadata.json.tmp` in
  `working_dir` for forensic inspection and never populate `processed_dir`.

## Schema version

`schema_version` is a semver string starting at `"1.0"`. Bump the minor when
adding optional fields; bump the major when changing required ones.

## Top-level structure

```json
{
  "schema_version": "1.0",
  "dataset_type": "pgs_processed | spectral_processed | registration | web",
  "uuid": "<random UUID v4 generated at job start>",
  "created_at": "<ISO 8601 UTC at job start>",
  "completed_at": "<ISO 8601 UTC at job end, or null if complete is false>",
  "duration_seconds": 1234,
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

### `dataset_type`

Enum identifying the kind of processed dataset. Possible values:

| Value                | Producer                  |
|----------------------|---------------------------|
| `pgs_processed`      | `pipeline_recon.py`       |
| `spectral_processed` | `pipeline_spectral.py`    |
| `registration`       | `pipeline_registration.py`|
| `web`                | `pipeline_webify.py`      |

Raw input datasets (PGS and spectral scans) are referenced by parents with
synthetic types `pgs_raw` and `spectral_raw`; the raw datasets themselves do
not yet carry this schema's `dataset_type` field.

### `uuid`

Random UUID v4 generated at job start. New on every run; reruns with the same
`--name` overwrite both the directory and the UUID.

### `overrides`

A list of override-flag names that were active during this run. Surfaces to
auditors that a result was produced with a non-default-safety setting (e.g.,
`skip_uuid_mismatch`). Empty list if no overrides were used.

### `parents`

Array of input datasets, in the order the pipeline took them.

```json
[
  {
    "role": "pgs",
    "uuid": "045eac4b-8253-582e-bbd3-3ef9d1e859c9",
    "dataset_type": "pgs_processed",
    "path": "PGS/<dataset_name>"
  }
]
```

- `role` distinguishes inputs in multi-parent pipelines
  (`pgs` and `spectral` for registration; `spectral` and `registration` for
  webify).
- `uuid` is read from the parent's metadata. For raw parents it comes from
  `scan.uuid`; for processed parents it comes from top-level `uuid`.
- `path` is the parent dataset's last two path components, giving the dataset
  directory plus its containing Daily folder for time context.

### `sample`

Copied verbatim from the parent's `sample` block. For multi-parent pipelines
(registration, webify), the canonical sample is taken from the first parent in
role order (`pgs` for registration, `registration` for webify). The pipeline
hard-fails on mismatched `EduceLab UUID` between parents unless
`--skip-uuid-mismatch` is set; the failure message is line-prefixed
`SAMPLE_MISMATCH ` followed by a JSON payload listing each parent's UUID, so
that automation can parse it.

### `software`

```json
{
  "pipeline": {
    "name": "pipeline_recon",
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

- `pipeline.name` is the script's filename without extension.
- Git info comes from the `acquisition-workflow` repo. `git_dirty` is `true`
  when `git status --porcelain` is non-empty. Any field may be `null` if the
  repo is unavailable.
- Container `path` and `sha256` identify each `.sif` used. Overlay is `null`
  when none is in use.

### `environment`

```json
{
  "slurm_job_id": "12345",
  "slurm_node": "node042",
  "uber_job_id": "uber-ab12cd34"
}
```

`uber_job_id` is `null` when the pipeline was invoked outside of an uber-job.
SLURM fields are the literal string `"n/a"` when the pipeline runs outside of
SLURM.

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

- `processing` is a curated, per-pipeline view of the science-relevant
  parameters. It includes hardcoded constants that affect the output (e.g., the
  spectral pipeline's E1–E4 ImageMagick arg sets), not only CLI knobs.
- `invocation.argv` captures the original argv (including the script name).
- `invocation.explicit_args` is the list of argparse dest names that were
  explicitly passed; everything else came from defaults.

#### Per-pipeline `processing` contents

**`pipeline_recon` →**
```
config_file              path string to pgs-recon config (file's contents are
                         saved into the output directory by pgs-recon itself)
convert_args             resolved list of pgs-convert enhancement args
ground_plane_removal     bool
gp_scale                 float
gp_threshold             float | null
```

**`pipeline_spectral` →**
```
backend                  "singularity" | "local"
normalize_args           ["-normalize"]
enhancement_passes       list of {suffix, input_glob, args} — one entry per
                         hardcoded E1/E2/E3/E4 pass
```

**`pipeline_registration` →**
```
mask_open_iterations     int
output_stem              filename stem string
skip_uuid_mismatch       bool (also reflected in top-level overrides)
```

**`pipeline_webify` →**
```
group_title              string
item_title               string
skip_uuid_mismatch       bool (also reflected in top-level overrides)
image_resolutions        ["full", 4092, 2048, 1024, 800, 640]   (hardcoded)
image_quality            95                                     (hardcoded)
voyager_preppy_args      ["--keep-tmp"]                         (hardcoded)
```

### `outputs`

Semantic labels per pipeline. Every leaf entry is an object:

```json
{ "path": "Processed/foo.tif", "size_bytes": 12345, "sha256": "<hex>" }
```

Paths are relative to the directory containing `metadata.json` (i.e., the
`processed_dir`). Lists of files are arrays of these entries.

#### Per-pipeline `outputs` contents

**`pgs_processed` →** `final_mesh`, `centered_original_mesh`,
`intermediate_archive`.

**`spectral_processed` →** `color_image`, `normalized_images` (list),
`enhanced_images` (list). No intermediate archive.

**`registration` →** `pgs_mesh`, `rgb_mesh`, `spectral_meshes` (list),
`eval_image`, `eval_diff`, `intermediate_archive`.

**`web` →** `voyager_package` (list — recursive enumeration of every file in
`voyager/`), `web_jpgs` (list of `jpg/*.jpg`), `web_webps` (list of
`webp/*.webp`), `intermediate_archive`.
