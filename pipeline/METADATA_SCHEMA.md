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

`schema_version` is a semver string. Bump the minor when adding optional
fields; bump the major when changing required ones. The current version is
`"2.0"`: the reconstruction pipeline was reworked (orient/center via
`pgs-sfm-orient`, IR940 retexture) and the registration pipeline switched from
`rt_register` to `pgs-calibrate`/`pgs-retexture`, renaming the registration
`outputs` keys.

## Top-level structure

```json
{
  "schema_version": "2.0",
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
  (`pgs` and `spectral` for registration; `spectral`, `registration`, and `pgs`
  for webify — webify reads the PGS dataset for the IR940 mesh variant).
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
gp_scale                 float | null (null when no pre-removal scale applied)
gp_threshold             float | null
mvg_autoscale            bool (scale MVG scene to real-world units via the
                         detected sample square)
mvg_marker_size          float | null (sample square ArUco marker size in cm;
                         null when mvg_autoscale is false)
autoscale_method         "sample-square" | null (null when mvg_autoscale is
                         false)
ir940_stretch            ImageMagick stretch applied to the IR940 band before
                         retexturing (hardcoded constant)
ir940_convert_args       resolved pgs-convert args for the IR940 band (primary
                         convert_args plus ir940_stretch)
depth_preview_colormap   colormap applied to the depth preview by
                         pgs-depth-preview (hardcoded, "viridis")
depth_preview_clip_percentiles
                         [low, high] percentile range stretched across the
                         colormap (hardcoded). Taken over the valid pixels of
                         each depth map, so preview colors are not comparable
                         between datasets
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
output_stem              filename stem string
focal_length             float (known spectral-camera focal in pixels, passed
                         to pgs-calibrate --focal-length)
ir_diff_enhancement      enhancement pass targeted by the IR alignment diff
                         (hardcoded, e.g. "FE1")
skip_uuid_mismatch       bool (also reflected in top-level overrides)
```

**`pipeline_webify` →**
```
group_title              string
item_title               string
skip_uuid_mismatch       bool (also reflected in top-level overrides)
image_resolutions        ["full", 2048, 1024, 640]              (hardcoded)
image_quality            95                                     (hardcoded)
preppy_args              ["--keep-tmp"]                         (hardcoded)
mesh_units               "cm"                                   (hardcoded)
rgb_nodata_fill          "#000000"                              (hardcoded)
```

### `outputs`

Semantic labels per pipeline. Every leaf entry is an object:

```json
{ "path": "Processed/foo.tif", "size_bytes": 12345, "sha256": "<hex>" }
```

Paths are relative to the directory containing `metadata.json` (i.e., the
`processed_dir`). Lists of files are arrays of these entries.

#### Per-pipeline `outputs` contents

**`pgs_processed` →** `final_mesh` (reordered), `centered_original_mesh`,
`ir940_mesh`, `depth_map`, `depth_map_preview`, `intermediate_archive`.

`depth_map` is the full-bit-depth float TIFF and is the artifact to measure
against. `depth_map_preview` is an 8bpc colormapped RGBA PNG rendered from it
by `pgs-depth-preview`, for human inspection only, with two properties worth
knowing before reading anything off it:

- Its ramp is percentile-clipped per dataset, so equal colors in two previews
  do not mean equal depths.
- Depth maps carry NaN where a texel has no surface (~9% of a real sample), and
  those pixels are fully transparent in the preview rather than colormapped, so
  no-data does not masquerade as the shallowest measured depth.

**`spectral_processed` →** `color_image`, `normalized_images` (list),
`enhanced_images` (list). No intermediate archive.

**`registration` →** `spectral_rgb_mesh`, `spectral_ir_meshes` (list),
`rgb_alignment_diff`, `ir_alignment_diff`, `intermediate_archive`.

**`web` →** `voyager_package` (list — recursive enumeration of every file in
`voyager/`), `web_jpgs` (list of `jpg/*.jpg`), `intermediate_archive`.
