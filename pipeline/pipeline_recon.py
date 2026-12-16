#!/usr/bin/env python3
# Defaults for a standalone `sbatch`; the submitter overrides them. No
# --mail-type on purpose: it can't be overridden, and the failure sentinel is
# the one email a broken reconstruction should send.

import argparse
import json
import logging
import os
import re
import shutil
import struct
import sys
from datetime import datetime as dt, timezone as tz
from math import dist, sqrt
from pathlib import Path
from statistics import median
from typing import (Any, Dict, List, NamedTuple, Optional, Sequence,
                    Tuple)

from educelab.hpc.lmod import module
from educelab.hpc.perf import timedelta_str
from educelab.hpc import slurm, local

# add cwd to path to import common.py
slurm.add_cwd_to_path()
from cluster import load_profile
from common import (Layout, PROCESSED_TYPE_PGS,
                    SLURM_JOB_ID, SLURM_NODE_NAME, UBER_JOB_ID,
                    PEAK_RSS, pgs_input_problem, setup_logging, log_container,
                    log_gpu_context,
                    resolve_container, resolve_overlay, run_container,
                    rss_str, step, publish as publish_dataset)
import metadata as pipeline_meta

# The cluster this job runs on, from the $EL_CLUSTER the submitter pinned. Stage
# jobs take no --cluster, so they can't disagree with it.
_PROFILE = load_profile()
_LAYOUT = Layout(_PROFILE)

# ArUco marker edge on the EduceLab sample square, in cm: a 2/3 cm ChArUco
# square times the board's 7/10 marker ratio. --mvg-autoscale measures against
# it.
SAMPLE_SQUARE_MARKER_CM = 2 / 3 * 7 / 10

# The pgs-recon stage whose output the cheirality gate below judges. Named
# rather than indexed because it is the *solve*, wherever it sits in calibrate's
# span, and because `--from`/`--to` take it by name.
SFM_PGS_STAGE = 'sfm'
# Median fraction of the sparse cloud that must be in front of each camera.
# openMVG can return an inverted solve that reprojection error can't see; it
# reads 0.0, a correct one 1.0. Evidence in DECISIONS.md.
CHEIRALITY_MIN_MEDIAN = 0.5

# Cloud points sampled for that measurement. Both outcomes are near 0 or 1, so a
# sample decides it and keeps the check to a few seconds.
CHEIRALITY_SAMPLE_POINTS = 2000

# Re-solves allowed before giving up on a scan. The inversion is random (1 in 3
# on the worst scan), so retrying works, and four fit in calibrate's wall time.
# Evidence in DECISIONS.md.
CHEIRALITY_SOLVE_RETRIES = 4

# Colours openMVG's PLY writer hardcodes for camera poses and pose priors. An
# exact match tells cameras apart from scene points.
_PLY_RIG_COLOURS = ((0, 255, 0), (0, 0, 255))

# PLY scalar type names mapped to their `struct` codes. openMVG writes doubles
# for coordinates and uchars for colour; the rest are here so an unexpected
# header is parsed rather than guessed at.
_PLY_STRUCT_CODES = {
    'char': 'b', 'int8': 'b', 'uchar': 'B', 'uint8': 'B',
    'short': 'h', 'int16': 'h', 'ushort': 'H', 'uint16': 'H',
    'int': 'i', 'int32': 'i', 'uint': 'I', 'uint32': 'I',
    'float': 'f', 'float32': 'f', 'double': 'd', 'float64': 'd',
}

# Half-width, in cm, of the band around the fitted bed surface that is removed
# as ground. Working range is 0.01-0.05: lower and the fit is refused, higher
# and it cuts into the artifact. See README.md ("Ground removal").
GROUND_PLANE_THRESHOLD = 0.02

# Components smaller than this (cm^2) are dropped as debris. An area rather than
# pgs-recon's `largest` default, which would silently drop all but one item on a
# shared tray.
COMPONENT_AREA_CM2 = 0.5

# Capture 0 is what the reconstruction solves from; capture 1 is the 940 nm band
# the mesh is retextured from. Used for both pgs-convert's --filter-cap and
# pgs-retexture's --capture, which must agree.
PRIMARY_CAPTURE = 0
IR940_CAPTURE = 1

# Tuned to make Greek legible in the IR940 band, independently of the primary
# recipe. Corners are rounded because -curves fits a spline that rings on sharp
# ones. Override with --ir940-convert-args.
IR940_CONVERT_ARGS = [
    '-gamma=0.4545',
    '-curves=0,0:0.1,0.05:0.2,0.101:0.277,0.179:0.316,0.283:0.348,0.391'
    ':0.377,0.498:0.407,0.606:0.439,0.713:0.481,0.816:0.569,0.882'
    ':0.671,0.926:0.78,0.953:0.89,0.972:1,0.99',
]

# Only answers "is there anything to convert" for `common.pgs_input_problem()`.
# A daily is a flat directory of .tif files; pgs-convert finds them itself.
RAW_INPUT_GLOBS = ('*.tif',)

# Colormapped 8-bit preview of the depth map. The clip is a percentile range, so
# colours don't mean the same depth across datasets; measure from the TIFF.
# Stated explicitly so the metadata records them.
DEPTH_PREVIEW_COLORMAP = 'viridis'
DEPTH_PREVIEW_CLIP = (2.0, 98.0)

# get environment info
PGS_CONFIG_FILE = _PROFILE.configs_dir / 'pgs-recon-import-global.txt'

# Directories packaged into intermediate.tar.gz and deleted afterwards. The
# loose files that go in with them -- pgs-recon's manifest and the config it
# wrote -- are resolved at packaging time (see stage_finish).
ARCHIVED_DIRS = ('jpg', 'jpg_ir940', 'mvg', 'mvs')

# Markers for steps that finished, so a resumed job doesn't trust output left
# half-written by a killed one. Written only after the tool exits 0, and never
# published.
STEPS_DIR = '.steps'

# Defaults for the three boolean flags that can remove a pgs-recon stage from
# the pipeline shape. They match pgs-recon's own defaults as amended by
# configs/pgs-recon-import-global.txt (which sets mvs-densify = true).
MVS_DENSIFY_DEFAULT = True
MVS_REFINE_DEFAULT = True

# Only matters while --mvs-refine is on: coarsen prepares refine's input and
# nothing else uses it. `recon_stage_plan` enforces that.
MVS_COARSEN_DEFAULT = True


class ReconStage(NamedTuple):
    """One SLURM job's worth of reconstruction.

    `pgs_stages` is the contiguous span of pgs-recon stages the job owns, from
    which its --from/--to are resolved against the pipeline shape. The resource
    fields size the job: `reconstruct` and `refine` are the two memory hogs and
    `refine` is also the long CUDA stage, which is why they are separate jobs.
    """
    name: str
    pgs_stages: Tuple[str, ...]
    cpus: int
    mem: str
    time: str
    gpu: bool


# 0, not pgs-recon's default of 2: that smoothing pass ran out of memory on ~16%
# of jobs and made refine far slower, at the cost of a ~18% coarser mesh.
# `-- --mvs-smooth 2` still overrides it. See DECISIONS.md.
MVS_SMOOTH_DEFAULT = 0

# Texture atlas edge for both texturing paths. Larger atlases are split into
# pages, so a textured mesh is an OBJ plus n images (see
# `metadata.mesh_sidecars`). `-- --texture-max-size 0` removes the cap.
TEXTURE_MAX_SIZE = 8192

# Deviation budget in cm, reported but not enforced: DECIMATE_RATIO_DEFAULT is
# the limit. It includes deleted noise spikes, so it isn't how far the surface
# moved. 0 means no check. See DECISIONS.md.
DECIMATE_MAX_ERROR_CM = 0.1

# `--mvs-decimate` switches the stage on or off. The budgets below don't.
MVS_DECIMATE_DEFAULT = True

# Fraction of the mesh to keep, and the target decimation actually uses. 0.3 is
# where the old deviation search landed, not a geometric argument; read
# DECISIONS.md before changing it.
DECIMATE_RATIO_DEFAULT = 0.3

# Keeps the face target binding when a deviation budget is also given;
# pgs-recon's default, `error`, would search instead.
DECIMATE_PREFER = 'faces'

# The stage table: this script takes each job's pgs-recon range from it, and the
# submitter sizes and chains jobs from it. Read DECISIONS.md ("Stage sizing")
# before changing a figure.
RECON_STAGES: Tuple[ReconStage, ...] = (
    # The wall time covers four cheirality re-solves, not just the slowest run.
    # Memory is sized by the raw->jpg converter, not openMVG.
    ReconStage('calibrate', ('import', 'features', 'matches', 'filter', 'sfm',
                             'robust', 'autoscale', 'colorize', 'convert'),
               cpus=32, mem='64G', time='01:30:00', gpu=False),
    # The most predictable stage. Keep the wall time short: it holds a GPU, and
    # fair-share reads the request.
    ReconStage('densify', ('densify',),
               cpus=16, mem='64G', time='00:45:00', gpu=True),
    # Memory peaks in the Delaunay step and scales with dense points (~1 GiB per
    # million). It runs closest to its request of any stage, so don't trim it.
    ReconStage('reconstruct', ('reconstruct',),
               cpus=16, mem='96G', time='02:00:00', gpu=False),
    # coarsen only prepares refine's input, so they share a job;
    # --no-mvs-coarsen just shortens the range. refine's share of the wall time
    # is still unmeasured in this shape. See DECISIONS.md.
    ReconStage('refine', ('coarsen', 'refine'),
               cpus=16, mem='168G', time='04:30:00', gpu=True),
    # Decimates first so the mesh is textured once, at final resolution.
    # Decimation is single-threaded; the cores are for `texture`. See
    # DECISIONS.md for why this precedes ground removal.
    ReconStage('finish', ('decimate', 'texture'),
               cpus=16, mem='76G', time='03:30:00', gpu=False),
)
RECON_STAGE_NAMES = tuple(s.name for s in RECON_STAGES)

# The first stage builds the dataset metadata; the last one publishes the
# dataset, so it is the stage that reports completion to hercdb and the one
# everything downstream depends on.
FIRST_STAGE = RECON_STAGES[0].name
FINAL_STAGE = RECON_STAGES[-1].name

# pgs-recon stages that the flags below can remove from the shape, and so that
# this script may have to drop from a job's range. `robust` is deliberately
# absent: --mvg-robust only ever *adds* a stage, and inside calibrate's span.
_OPTIONAL_PGS_STAGES = {'densify': 'mvs_densify', 'coarsen': 'mvs_coarsen',
                        'refine': 'mvs_refine', 'decimate': 'mvs_decimate'}

# Shape flags, as tokens, mapped to what they mean. Used both to reject them in
# the pgs-recon passthrough and to recover the shape from a saved flag list.
_SHAPE_FLAG_TOKENS = {
    '--mvs-densify': ('mvs_densify', True),
    '--no-mvs-densify': ('mvs_densify', False),
    '--mvs-refine': ('mvs_refine', True),
    '--no-mvs-refine': ('mvs_refine', False),
    '--mvs-coarsen': ('mvs_coarsen', True),
    '--no-mvs-coarsen': ('mvs_coarsen', False),
    '--mvs-decimate': ('mvs_decimate', True),
    '--no-mvs-decimate': ('mvs_decimate', False),
}

# Rejected in the passthrough: one given after `--` would win over ours and
# leave the dataset record describing a run that didn't happen.
DECIMATE_ERROR_FLAG = '--decimate-max-error'
DECIMATE_FACES_FLAG = '--decimate-max-faces'
DECIMATE_RATIO_FLAG = '--decimate-ratio'
DECIMATE_PREFER_FLAG = '--decimate-prefer'
DECIMATE_VALUE_FLAGS = (DECIMATE_ERROR_FLAG, DECIMATE_FACES_FLAG,
                        DECIMATE_RATIO_FLAG, DECIMATE_PREFER_FLAG)


class ReconShape(NamedTuple):
    """Which optional pgs-recon stages a run's flags leave in the pipeline.

    In `recon_stage_plan()`'s parameter order, so a caller that has read a shape
    off a flag list can splat it straight into the planner. That order is
    pgs-recon's pipeline order, which is why `mvs_coarsen` sits before
    `mvs_refine` even though it is the flag that depends on the other.
    """
    mvs_densify: bool
    mvs_coarsen: bool
    mvs_refine: bool
    mvs_decimate: bool


# Whether the dataset is moved into the processed tree. --no-publish is for
# testing, and keeps the intermediates publishing would delete.
PUBLISH_DEFAULT = True

_PUBLISH_FLAG_TOKENS = {'--publish': True, '--no-publish': False}


def recon_stage_plan(mvs_densify: bool = MVS_DENSIFY_DEFAULT,
                     mvs_coarsen: bool = MVS_COARSEN_DEFAULT,
                     mvs_refine: bool = MVS_REFINE_DEFAULT,
                     mvs_decimate: bool = MVS_DECIMATE_DEFAULT
                     ) -> List[Tuple[ReconStage, str, str]]:
    """The stage jobs to run for a shape, with each one's pgs-recon range.

    Returns `(stage, from_stage, to_stage)` triples for the stages that have work to
    do. A stage whose whole span is switched off is dropped: pgs-recon hard-errors
    on a --from/--to naming a stage that is not part of the pipeline.

    `coarsen` is the one stage two flags decide, because that is how pgs-recon's own
    `pipeline_shape` reads them: it prepares refine's input, so `--mvs-coarsen`
    against `--no-mvs-refine` means nothing rather than meaning a stage.
    """
    enabled = {'mvs_densify': mvs_densify, 'mvs_refine': mvs_refine,
               'mvs_coarsen': mvs_coarsen and mvs_refine,
               'mvs_decimate': mvs_decimate}
    absent = {stage for stage, dest in _OPTIONAL_PGS_STAGES.items()
              if not enabled[dest]}
    plan = []
    for stage in RECON_STAGES:
        present = [s for s in stage.pgs_stages if s not in absent]
        if present:
            plan.append((stage, present[0], present[-1]))
    return plan


def shape_flags_in_passthrough(tokens: Sequence[str]) -> List[str]:
    """Shape flags found in the arguments meant for pgs-recon.

    Handed through, they would change the pipeline shape unseen -- and a stage
    removed from the shape makes its job's --from/--to unresolvable, so the chain
    would die at link three with hours already paid for.

    The decimate flags are here for a different reason, since alpha.9 gave that
    stage a real `--mvs-decimate`: this script records the budgets it asked for in
    `processing_params`, and one after `--` would land after ours, win, and leave
    the record describing a run that did not happen.
    """
    known = set(_SHAPE_FLAG_TOKENS).union(DECIMATE_VALUE_FLAGS)
    return [t for t in tokens if t.split('=', 1)[0] in known]


def split_passthrough(flags: Sequence[str]) -> Tuple[List[str], List[str]]:
    """Split a flag list into this script's own flags and pgs-recon's.

    Everything after the first `--` belongs to pgs-recon. Stated once because
    three readers need the same split: `recon_shape()` and `publishes()`, which
    must not read a token pgs-recon owns, and the submitter, which must not
    *insert* one there.
    """
    flags = list(flags)
    if '--' in flags:
        split = flags.index('--')
        return flags[:split], flags[split + 1:]
    return flags, []


def _last_flag_value(tokens: Sequence[str],
                     flag: str) -> Optional[str]:
    """The value of the last `flag` in a flag list, unparsed, or None.

    Both spellings argparse accepts (`--flag v` and `--flag=v`), and the last
    occurrence wins as argparse would have it -- which is what lets a submitted
    run override a token a saved config already carried by appending its own.
    """
    found = None
    for i, token in enumerate(tokens):
        if token == flag:
            found = tokens[i + 1] if i + 1 < len(tokens) else None
        elif token.startswith(flag + '='):
            found = token.split('=', 1)[1]
    return found


def _number(value, cast):
    """`cast(value)`, or None if it is absent or not a number.

    Reading the shape off a command line is not validating one: a bad value is
    the parser's job (`_decimate_max_error`, `_decimate_max_faces`), which the
    submitter reaches through `pipeline_recon.py`'s own argv.
    """
    try:
        return cast(value)
    except (TypeError, ValueError):
        return None


def resolve_decimate_shape(mvs_decimate: bool,
                           max_error: Optional[float],
                           max_faces: Optional[int],
                           mvg_autoscale: bool) -> Tuple[bool, float, int]:
    """Whether this run decimates, and the two budgets pgs-recon is told.

    `None` for either budget means the flag was not passed: the face count defaults
    to 0 (so `--decimate-ratio` sets the target) and the deviation budget to
    `DECIMATE_MAX_ERROR_CM`, but *only on an autoscaled run*.

    That exception is the whole reason this is a function. The budget is a distance
    in the solved scene, physical only because --mvg-autoscale put the scene in
    centimetres. It is also the one place this pipeline is deliberately stricter than
    pgs-recon 2.0.0-alpha.9, which would decimate an unscaled run to
    `--decimate-ratio` and not check it; here the stage is turned off instead.
    Reversing that is one line: drop the `and mvg_autoscale` below.

    Not a refusal either way -- a *stated* budget is passed through whatever the
    scale, and a face count needs no scale at all. A stated zero is the operator
    asking for no check rather than naming a bound, so it does not rescue an unscaled
    run. build_job says out loud which happened.

    Both submitters and every stage job land here, so the queued plan and the
    pipeline the jobs run cannot disagree about whether `decimate` is in it.
    """
    stated = bool(max_error) or bool(max_faces)
    if max_error is None:
        max_error = DECIMATE_MAX_ERROR_CM if mvg_autoscale else 0.0
    return (mvs_decimate and (stated or mvg_autoscale),
            float(max_error), int(max_faces or 0))


def publishes(flags: Sequence[str] = ()) -> bool:
    """Whether a run with these flags publishes its dataset, per --no-publish.

    Lets the submitter learn from an operator's recon flags that there will be
    nothing at the published path for an archive transfer to send, without running
    the job first. The last token wins, as argparse would have it.

    Only this script's own flags are read. A `--no-publish` smuggled into the
    passthrough reaches pgs-recon, which exits on it in the first stage job; unlike
    a shape flag it cannot take effect unseen.
    """
    publish = PUBLISH_DEFAULT
    for token in split_passthrough(flags)[0]:
        if token in _PUBLISH_FLAG_TOKENS:
            publish = _PUBLISH_FLAG_TOKENS[token]
    return publish


def recon_shape(flags: Sequence[str]) -> ReconShape:
    """Resolve the optional-stage shape from a list of this script's flags.

    Lets the submitter learn the pipeline shape -- and so which stage jobs to
    queue -- from the extra recon flags an operator configured, without running
    the job first. Raises ValueError if a shape flag sits in the pgs-recon
    passthrough (after `--`), where it would take effect unseen.
    """
    head, tail = split_passthrough(flags)
    smuggled = shape_flags_in_passthrough(tail)
    if smuggled:
        raise ValueError(
            f'{", ".join(smuggled)} must be passed to pipeline_recon.py '
            f'directly, not after `--`')
    shape = {'mvs_densify': MVS_DENSIFY_DEFAULT,
             'mvs_coarsen': MVS_COARSEN_DEFAULT,
             'mvs_refine': MVS_REFINE_DEFAULT,
             'mvs_decimate': MVS_DECIMATE_DEFAULT}
    # Not a shape flag itself, but it decides whether the default deviation
    # budget applies, and so whether `decimate` runs (see
    # `resolve_decimate_shape`). Last one wins.
    autoscale = True
    for token in head:
        known = _SHAPE_FLAG_TOKENS.get(token)
        if known is not None:
            shape[known[0]] = known[1]
        elif token in ('--mvg-autoscale', '--no-mvg-autoscale'):
            autoscale = token == '--mvg-autoscale'
    shape['mvs_decimate'] = resolve_decimate_shape(
        shape['mvs_decimate'],
        _number(_last_flag_value(head, DECIMATE_ERROR_FLAG), float),
        _number(_last_flag_value(head, DECIMATE_FACES_FLAG), int),
        autoscale)[0]
    return ReconShape(**shape)


class ReconJob(NamedTuple):
    """Everything the stage functions share, resolved once at startup."""
    args: argparse.Namespace
    job_name: str
    dataset_dir: Path
    working_dir: Path
    processed_dir: Path
    jpg_dir: Path
    ir940_dir: Path
    pgs_container: Path
    pgs_overlay: Optional[Path]
    rt_container: Path
    rt_overlay: Optional[Path]
    convert_args: List[str]
    ir940_convert_args: List[str]
    # The pgs-recon arguments every stage job shares, minus --from/--to.
    recon_args: List[str]
    threads: Optional[str]
    # As resolved, not as passed (see resolve_decimate_budgets), so the chain
    # plan and the metadata both hold what pgs-recon was told.
    mvs_decimate: bool
    decimate_max_error: float
    decimate_max_faces: int


def _present(path: Path) -> bool:
    """Whether `path` is a file, or a directory holding something."""
    path = Path(path)
    if path.is_dir():
        return any(path.iterdir())
    return path.is_file()


def _marker(job: ReconJob, output: Path) -> Path:
    """A step's completion marker, named for the step's first output."""
    return job.working_dir / STEPS_DIR / Path(output).name


def _done(logger, job: ReconJob, label: str, *outputs: Path) -> bool:
    """Whether a step already ran to completion, so it can be skipped.

    True only when every output is present *and* the step recorded finishing (see
    STEPS_DIR): output that exists is not output that is whole.

    The filesystem is the only state these steps have, which is what makes every
    stage job re-runnable. pgs-recon answers the same question from its manifest
    rather than from disk, so a step whose output was deleted by hand re-runs here
    but not there.
    """
    if not all(_present(p) for p in outputs):
        return False
    if not _marker(job, outputs[0]).exists():
        logger.info(f'{label}: output present but unfinished (no completion '
                    f'marker), so an earlier attempt was killed while writing '
                    f'it; redoing')
        return False
    logger.info(f'{label}: output present, skipping')
    return True


def _mark_done(job: ReconJob, output: Path) -> None:
    """Record that a step finished, so a retry may trust what it wrote."""
    marker = _marker(job, output)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.touch()


def _enhancements(convert_args: Sequence[str]) -> str:
    """pgs-convert enhancement args as one loggable string.

    `--` is the separator that hands the rest to the enhancement parser, not an
    enhancement, so it is dropped; an empty list means pgs-convert's own
    defaults applied rather than ours.
    """
    args = [a for a in convert_args if a != '--']
    return ' '.join(args) if args else 'no enhancements'


def _convert_args(override: Optional[Sequence[str]],
                  default: Sequence[str]) -> List[str]:
    """One band's resolved pgs-convert command line.

    `override` is what the command line asked for, without the leading `-` the
    enhancement parser wants: absent means the pipeline default, empty means no
    enhancements at all. `--` separates the enhancements from pgs-convert's own
    flags, so it leads any non-empty list.
    """
    args = list(default) if override is None else [f'-{a}' for a in override]
    return ['--', *args] if args else []


def _filter_cc_area(value: str) -> float:
    """Validate a `--filter-cc-area` value: a non-negative area in cm^2.

    `0` is the no-filter case -- every component is kept -- which is why this
    admits zero rather than demanding a positive area. Validated here so a bad
    value is refused where the submitter parses these flags, on the login node,
    rather than by the filter an hour into the `finish` job.
    """
    try:
        area = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f'{value!r} is not a number of cm2')
    if area < 0:
        raise argparse.ArgumentTypeError(
            f'{value!r} is a negative area')
    return area


def _decimate_max_error(value: str) -> float:
    """Validate a `--decimate-max-error` value: a non-negative distance in cm.

    `0` is admitted as the off switch. A negative one is refused rather than handed
    on: pgs-recon reads a non-positive budget as *no* budget, so `-1` is not a
    tighter bound but a stage this script has planned a job for and pgs-recon has
    dropped from its shape, which dies on `--from decimate` with densify,
    reconstruct and refine already paid for. Refused on the login node instead.
    """
    try:
        error = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f'{value!r} is not a distance in cm')
    if error < 0:
        raise argparse.ArgumentTypeError(
            f'{value!r} is a negative distance; pass 0 for no distance budget')
    return error


def _decimate_max_faces(value: str) -> int:
    """Validate a `--decimate-max-faces` value: a non-negative face count.

    `0` is no cap, the same reading pgs-decimate gives it. Negative is refused
    for the reason `_decimate_max_error` refuses one, and one of its own: the
    count reached pgs-decimate as a `std::size_t` before 2.0.0-alpha.5, where
    `-1` became 2^64-1 and the cast inside `SetTargetSimplices` would have
    collapsed the mesh to nothing.
    """
    try:
        faces = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f'{value!r} is not a face count')
    if faces < 0:
        raise argparse.ArgumentTypeError(
            f'{value!r} is a negative face count; pass 0 for no face cap')
    return faces


def _clear(path: Path) -> None:
    """Delete an unfinished output before its step redoes itself.

    Wanted for the directory outputs in particular: a re-converted `jpg/` must
    be written from nothing rather than topped up, since what a killed attempt
    left in there came from a command line this run can no longer see.
    """
    path = Path(path)
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def build_parser() -> argparse.ArgumentParser:
    """Build the parser.

    Factored out of main() so __main__ can read --stage before entering the
    hercdb status context, which needs to know whether this job is the one that
    finishes the dataset.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-dir', '-i', required=True, type=str,
                        help='Path to input dataset')
    parser.add_argument('--name', '-n', type=str, help='Job name')
    parser.add_argument('--stage', choices=RECON_STAGE_NAMES, default=None,
                        help='Run a single stage of the reconstruction against '
                             'a shared working directory, so each stage can be '
                             'queued as a job sized for its own needs. '
                             'Requires --name, since the working directory is '
                             'derived from it. Omit to run every stage in '
                             'order in this process, which is the standalone '
                             'and debugging path.')
    parser.add_argument('--config-file', type=Path, default=PGS_CONFIG_FILE)
    parser.add_argument('--convert-args', metavar='ARG', type=str, nargs='*',
                        help='Enhancements commands to pass to pgs-convert for '
                             'the primary band, the one the reconstruction '
                             'solves from. DO NOT provide the preceding \'-\' '
                             'that would be passed when directly running '
                             'pgs-convert: e.g. \'--convert-args gamma=0.4545 '
                             'clahe\'. Providing this flag with no arguments '
                             'will disable enhancements. If not provided, the '
                             'default pipeline enhancements will be used. Does '
                             'not affect the IR940 band; see '
                             '--ir940-convert-args.')
    parser.add_argument('--ir940-convert-args', metavar='ARG', type=str,
                        nargs='*',
                        help='As --convert-args, but for the IR940 band the '
                             'finished mesh is textured from. Defaults to the '
                             'pipeline\'s IR940 enhancements, which are tuned '
                             'for text legibility and are independent of the '
                             'primary band\'s.')
    parser.add_argument('--mvg-autoscale', default=True,
                        action=argparse.BooleanOptionalAction,
                        help='Automatically scale the reconstructed scene to '
                             'real-world units by detecting the EduceLab sample '
                             'square. If the sample square cannot be detected, '
                             'reconstruction fails. See pgs-recon --mvg-autoscale.')
    parser.add_argument('--mvg-marker-size', metavar='FLOAT', type=float,
                        default=SAMPLE_SQUARE_MARKER_CM,
                        help='Sample square ArUco marker size (in cm) used for '
                             'autoscaling. See pgs-global-scaler --marker-size.')
    # First-class rather than passed through: these can remove a stage, and the
    # submitter needs to know which stage jobs to queue.
    parser.add_argument('--mvs-densify', default=MVS_DENSIFY_DEFAULT,
                        action=argparse.BooleanOptionalAction,
                        help='Densify the point cloud before meshing. See '
                             'pgs-recon --mvs-densify.')
    parser.add_argument('--mvs-refine', default=MVS_REFINE_DEFAULT,
                        action=argparse.BooleanOptionalAction,
                        help='Refine the reconstructed mesh. See pgs-recon '
                             '--mvs-refine.')
    parser.add_argument('--mvs-coarsen', default=MVS_COARSEN_DEFAULT,
                        action=argparse.BooleanOptionalAction,
                        help='Cut the mesh to a face budget with pgs-decimate '
                             'before refinement, instead of leaving that to '
                             'RefineMesh\'s own single-threaded CGAL pass -- '
                             'the one that has killed refine jobs on the wall '
                             'clock. Shares the refine job, and does nothing '
                             'without --mvs-refine. Both this and `decimate` '
                             'now state a face count; what separates them is '
                             'that this one prepares an input refine will '
                             'move again, while `decimate` produces the '
                             'deliverable and measures it. --coarsen-ratio '
                             'and --coarsen-max-faces set the target and go '
                             'through the passthrough. See pgs-recon '
                             '--mvs-coarsen.')
    parser.add_argument('--mvs-decimate', default=MVS_DECIMATE_DEFAULT,
                        action=argparse.BooleanOptionalAction,
                        help=f'Shrink the refined mesh before it is textured, '
                             f'to {DECIMATE_RATIO_FLAG}. On by default: '
                             f'refine\'s last act is a uniform subdivision '
                             f'that multiplies the face count by ~3.9, and '
                             f'this is what takes it back off. Shortens the '
                             f'finish job\'s range rather than removing a '
                             f'job. Also switched off implicitly by '
                             f'--no-mvg-autoscale with no budget stated, '
                             f'which is this pipeline being stricter than '
                             f'pgs-recon. See pgs-recon --mvs-decimate.')
    parser.add_argument('--decimate-ratio', metavar='F', type=float,
                        default=DECIMATE_RATIO_DEFAULT,
                        help=f'Fraction of the refined mesh\'s faces the '
                             f'decimate stage keeps, and the target it '
                             f'actually decimates to. A ratio is knowable '
                             f'before the stage runs, so the collapse is one '
                             f'round -- which is what a deviation search is '
                             f'not. Overridden by --decimate-max-faces. See '
                             f'pgs-recon --decimate-ratio.')
    # None means unstated; resolve_decimate_budgets picks the value, since it
    # depends on --mvg-autoscale.
    parser.add_argument('--decimate-max-error', metavar='CM', default=None,
                        type=_decimate_max_error,
                        help=f'Deviation budget for the decimate stage, in '
                             f'the solved scene\'s units: the largest distance '
                             f'any point of either surface ends up from the '
                             f'other. Measured and recorded, but not binding '
                             f'-- {DECIMATE_RATIO_FLAG} is the target and '
                             f'{DECIMATE_PREFER_FLAG} {DECIMATE_PREFER} is '
                             f'what keeps it so. Put '
                             f'`-- {DECIMATE_PREFER_FLAG} error` after the '
                             f'passthrough to make this one bind again, at '
                             f'the price of a search. Defaults to '
                             f'{DECIMATE_MAX_ERROR_CM} cm on an autoscaled run '
                             f'(which is what puts the scene in cm) and to '
                             f'nothing without one, where the units are '
                             f'arbitrary -- state a value there if you know '
                             f'your own scale, or use --decimate-max-faces. '
                             f'Zero is no check at all. To drop the stage, '
                             f'--no-mvs-decimate. See pgs-recon '
                             f'--decimate-max-error.')
    parser.add_argument('--decimate-max-faces', metavar='N', default=None,
                        type=_decimate_max_faces,
                        help=f'Face target for the decimate stage, as a '
                             f'count. Overrides {DECIMATE_RATIO_FLAG} -- a '
                             f'count is more specific than a ratio, so a '
                             f'stated one wins outright rather than joining '
                             f'it. Also the budget to use on a run that was '
                             f'never scaled, where a distance means nothing. '
                             f'See pgs-recon '
                             f'--decimate-max-faces.')
    parser.add_argument('--ground-plane-removal', default=True,
                        action=argparse.BooleanOptionalAction,
                        help='Perform ground plane removal for the '
                             'reconstructed mesh.')
    parser.add_argument('--gp-scale', metavar='FLOAT', type=float, default=None,
                        help='Ground plane removal scale. Disabled by default '
                             'since --mvg-autoscale already scales the mesh to '
                             'real-world units. See pgs-remove-ground-plane for '
                             'more details.')
    parser.add_argument('--gp-threshold', metavar='FLOAT', type=float,
                        default=GROUND_PLANE_THRESHOLD,
                        help='Half-width, in cm, of the band around the fitted '
                             'ground surface that is classified as ground and '
                             'removed; the slab taken out is twice this thick. '
                             'See pgs-remove-ground-plane '
                             '--distance-threshold.')
    parser.add_argument('--filter-cc-area', metavar='CM2',
                        type=_filter_cc_area, default=COMPONENT_AREA_CM2,
                        help='Drop connected components of the reconstructed '
                             'mesh whose surface area is under this many cm2 '
                             '(0 keeps every component). Applies to whichever '
                             'filter runs, ground plane removal or component '
                             'filtering. See pgs-remove-ground-plane and '
                             'pgs-filter-small-components --filter-cc-area.')
    parser.add_argument('--log-level',
                        choices=['DEBUG', 'INFO', 'WARNING', 'ERROR',
                                 'CRITICAL'], type=str.upper, default='INFO')
    parser.add_argument('args', metavar='ARG', type=str, nargs='*',
                        help='Additional arguments to pass to pgs-recon')

    env_args = parser.add_argument_group('workflow')
    env_args.add_argument('--working-root', type=Path, default=_LAYOUT.working_dir)
    # --no-publish leaves everything in the working directory, for testing.
    # Nothing downstream can read the result, because the published path is what
    # hercdb and the archive use.
    env_args.add_argument('--publish', default=PUBLISH_DEFAULT,
                          action=argparse.BooleanOptionalAction,
                          help='Move the finished dataset into the processed '
                               'tree and remove the working directory. '
                               '--no-publish leaves the whole working directory '
                               'in place, for inspecting a test run.')
    # The submitter always passes this, since it owns the Processed/<OBJECT>/PGS
    # layout. The flat default is for standalone runs.
    env_args.add_argument('--processed-root', type=Path,
                          default=_LAYOUT.processed_dir(PROCESSED_TYPE_PGS))
    pipeline_meta.add_dataset_uuid_arg(env_args)

    cnt_args = parser.add_argument_group('containers')
    cnt_args.add_argument('--pgs-container', type=Path, default=None,
                          help='pgs-recon container (default: newest '
                               'pgs-recon*.sif in the containers dir)')
    cnt_args.add_argument('--rt-container', type=Path, default=None,
                          help='registration-toolkit container (default: newest '
                               'registration-toolkit*.sif in the containers dir)')
    cnt_args.add_argument('--overlay-root', type=Path, default=_PROFILE.overlay_dir)
    return parser


def build_job(args) -> ReconJob:
    """Resolve the names, paths, containers, and tool arguments for this run.

    Every stage job of one reconstruction gets the same command line apart from
    --stage, so this has to land on the same answers in every one of them.
    """
    dataset_dir = Path(args.input_dir)
    if args.name is not None:
        job_name = args.name
    else:
        # A derived name computes a different working_dir on the next job, which
        # would silently start the reconstruction over instead of resuming it.
        if args.stage is not None:
            sys.exit('ERROR: --name is required with --stage, so that every '
                     'stage job resolves the same working directory.')
        job_name = (f'{dataset_dir.name}_recon_'
                    f'{dt.now(tz.utc).strftime("%Y%m%d_%H%M%S")}')

    smuggled = shape_flags_in_passthrough(args.args)
    if smuggled:
        sys.exit(f'ERROR: {", ".join(smuggled)} cannot be passed through to '
                 f'pgs-recon; use this script\'s own --mvs-densify/'
                 f'--no-mvs-densify, --mvs-coarsen/--no-mvs-coarsen, '
                 f'--mvs-refine/--no-mvs-refine, '
                 f'{DECIMATE_ERROR_FLAG} and {DECIMATE_FACES_FLAG}, which the '
                 f'submitter reads to decide which stage jobs to queue.')

    # Resolved once so the pgs-recon command, the chain plan and the dataset
    # record agree. Logged, because the command line doesn't show which case
    # applied.
    mvs_decimate, decimate_max_error, decimate_max_faces = (
        resolve_decimate_shape(args.mvs_decimate, args.decimate_max_error,
                               args.decimate_max_faces, args.mvg_autoscale))
    _log_decimate_budgets(args, mvs_decimate, decimate_max_error,
                          decimate_max_faces)

    working_dir = args.working_root / job_name
    processed_dir = args.processed_root / job_name

    # containers and overlays
    pgs_container = args.pgs_container or resolve_container(
        'pgs-recon', _PROFILE.containers_dir)
    rt_container = args.rt_container or resolve_container(
        'registration-toolkit', _PROFILE.containers_dir)

    pgs_overlay = resolve_overlay(pgs_container, args.overlay_root)
    rt_overlay = resolve_overlay(rt_container, args.overlay_root)

    # Resolved early so the metadata records what pgs-convert is given. The
    # primary's leading curve rolls off highlights that would otherwise clip to
    # white.
    convert_args = _convert_args(
        args.convert_args,
        ['-curves=0,0:0.30,0.30:0.60,0.60:0.80,0.76:1,0.85',
         '-gamma=0.4545', '-brightness-contrast=-.1,.35',
         '-shadows-highlights=.5,0', '-brightness-contrast=.05'])
    ir940_convert_args = _convert_args(args.ir940_convert_args,
                                       IR940_CONVERT_ARGS)

    # Shared by every stage, and always explicit: pgs-recon inherits an omitted
    # argument from its manifest, and re-runs a stage whose arguments changed.
    recon_args = []
    if args.mvg_autoscale:
        recon_args.extend(('--mvg-autoscale', str(args.mvg_marker_size),
                           '--autoscale-method', 'sample-square'))
    recon_args.append('--mvs-densify' if args.mvs_densify
                      else '--no-mvs-densify')
    recon_args.append('--mvs-refine' if args.mvs_refine else '--no-mvs-refine')
    # Only with refine on. Otherwise pgs-recon ignores --mvs-coarsen and warns
    # about it.
    if args.mvs_refine:
        recon_args.append('--mvs-coarsen' if args.mvs_coarsen
                          else '--no-mvs-coarsen')
    recon_args.append('--mvs-decimate' if mvs_decimate
                      else '--no-mvs-decimate')
    recon_args.extend(('--mvs-smooth', str(MVS_SMOOTH_DEFAULT)))
    recon_args.extend(('--texture-max-size', str(TEXTURE_MAX_SIZE)))
    # Explicit on every job, like the shape flags above. The ratio is the target
    # and the error only a check, where 0 means none; `-- --decimate-prefer
    # error` restores pgs-recon's own order.
    recon_args.extend((DECIMATE_RATIO_FLAG, str(args.decimate_ratio),
                       DECIMATE_ERROR_FLAG, str(decimate_max_error),
                       DECIMATE_FACES_FLAG, str(decimate_max_faces),
                       DECIMATE_PREFER_FLAG, DECIMATE_PREFER))
    # Threads describe the node, not the reconstruction, so they come from the
    # allocation rather than the config file. Omitted entirely when unset, which
    # leaves pgs-recon to its own default.
    threads = os.environ.get('SLURM_CPUS_PER_TASK')
    if threads:
        recon_args.extend(('--threads', threads))
    recon_args.extend(args.args)

    return ReconJob(
        args=args, job_name=job_name, dataset_dir=dataset_dir,
        working_dir=working_dir, processed_dir=processed_dir,
        jpg_dir=working_dir / 'jpg', ir940_dir=working_dir / 'jpg_ir940',
        pgs_container=pgs_container, pgs_overlay=pgs_overlay,
        rt_container=rt_container, rt_overlay=rt_overlay,
        convert_args=convert_args, ir940_convert_args=ir940_convert_args,
        recon_args=recon_args, threads=threads,
        mvs_decimate=mvs_decimate,
        decimate_max_error=decimate_max_error,
        decimate_max_faces=decimate_max_faces)


def _log_decimate_budgets(args, mvs_decimate: bool, max_error: float,
                          max_faces: int) -> None:
    """Say what decimation this run will do, and why -- especially when none.

    The interesting cases are all on an unscaled run, where what happens stops
    following from the command line alone: nothing stated and no scale (the
    deviation default was withheld and the stage is off -- the case an operator is
    least likely to expect, since every autoscaled run decimates); a distance stated
    against a scene with no known scale (they get it, told the number means whatever
    the solve landed on); and a face count, which needs no scale and warrants
    nothing.
    """
    logger = logging.getLogger('pipeline-recon')
    if mvs_decimate:
        target = (f'{DECIMATE_FACES_FLAG} {max_faces:,}' if max_faces
                  else f'{DECIMATE_RATIO_FLAG} {args.decimate_ratio:g} of the '
                       f'mesh refine produces')
        check = (f'{DECIMATE_ERROR_FLAG} {max_error} measured on the result'
                 if max_error else 'no deviation check')
        logger.info(f'decimation: to {target} '
                    f'({DECIMATE_PREFER_FLAG} {DECIMATE_PREFER}); {check}')
        if max_error and not args.mvg_autoscale:
            logger.warning(
                f'{DECIMATE_ERROR_FLAG} {max_error} is a distance in the '
                f'solved scene\'s units, and --no-mvg-autoscale leaves those '
                f'arbitrary rather than centimetres. Measuring against it '
                f'anyway, on the assumption you know this scan\'s scale; '
                f'{DECIMATE_FACES_FLAG} needs no scale at all.')
        return
    if not args.mvs_decimate:
        logger.info('decimation off: --no-mvs-decimate')
    else:
        logger.info(
            f'decimation off: {DECIMATE_ERROR_FLAG} defaults to '
            f'{DECIMATE_MAX_ERROR_CM} cm only on an autoscaled run, and this '
            f'one has no scale to read a distance in. State a budget, or a '
            f'{DECIMATE_FACES_FLAG}, to decimate anyway.')


def effective_int_arg(recon_args: Sequence[str], flag: str) -> Optional[int]:
    """The value of `flag` pgs-recon will act on, given the args we built.

    The last one wins, which is how the passthrough overrides a default of ours,
    so the value a dataset was reconstructed with is the *last* occurrence, not
    the one we emitted. Recording it means `processing_params` names the setting
    rather than leaving it to be recovered from `invocation_argv`.

    None if the flag is absent or non-integer: a record of our intent, not a
    validator.
    """
    found = None
    for i, token in enumerate(recon_args[:-1]):
        if token == flag:
            try:
                found = int(recon_args[i + 1])
            except (TypeError, ValueError):
                found = None
    return found


def run_pgs(job: ReconJob, args: List[str], enable_nv: bool = False) -> None:
    """Run one pgs-* tool in the pgs-recon container.

    `run_container` rather than educelab-hpc's `apptainer.run` so that a failure
    exits this job with the tool's own status: pgs-recon reports the exit code of
    the binary that failed, and 137 (an OOM-killed `RefineMesh`) is a different
    instruction to the operator than 127 (a missing binary) or 2 (a bad
    argument).
    """
    run_container(args, container=job.pgs_container,
                  overlay=job.pgs_overlay, enable_nv=enable_nv)


def _run_recon(job: ReconJob, stage: ReconStage, first: str, last: str,
               rerun: bool = False) -> None:
    """Run pgs-recon over one contiguous stage range.

    pgs-recon decides for itself which stages still need work, so this is
    unconditional: re-running it is how a killed stage resumes.

    `rerun` is the opposite instruction -- pgs-recon's own `--rerun`, which re-runs
    every stage in the range even where its manifest records one complete. The
    cheirality gate needs it because a solve that has to be thrown away is recorded
    as a perfectly successful `sfm`.
    """
    run_pgs(job, [
        'pgs-recon', '-c', str(job.args.config_file),
        '-i', str(job.jpg_dir),
        '-o', str(job.working_dir),
        '-n', job.job_name,
        '--from', first,
        '--to', last,
        *(('--rerun',) if rerun else ()),
        *job.recon_args,
    ], enable_nv=stage.gpu)


def run_recon_range(job: ReconJob, stage: ReconStage, first: str,
                    last: str, logger) -> None:
    """Run one pgs-recon stage range, then log what the whole stage cost.

    The costs come off pgs-recon's manifest rather than this call, so this is
    the form to use for the *last* range a stage job runs: called after an
    intermediate range it would report the stages recorded so far and then
    report them again at the end.
    """
    _run_recon(job, stage, first, last)
    log_recon_stage_costs(job, stage, logger)


def measure_match_retention(job: ReconJob, logger) -> Dict[str, Any]:
    """Measure how much of the putative match set survived geometric filtering.

    openMVG prints the two counts only above the verbosity this pipeline runs at, so
    the match files stand in for them. A size ratio rather than a count, but it
    separates a scan whose features matched from one whose did not -- the number
    that was missing when a new sample type turned out to solve badly.

    Both byte counts go in the record beside the ratio: a bare fraction cannot be
    re-derived later, and the putative volume is its own signal -- a scene of
    repeated background structure matches copiously *and* filters well, which the
    ratio alone would report as healthy.

    Returns {} when either file is absent. A diagnostic, not a gate.
    """
    matches_dir = job.working_dir / 'mvg' / 'matches_dir'
    putative = matches_dir / 'matches.bin'
    filtered = matches_dir / 'matches_filtered.bin'
    if not (putative.is_file() and filtered.is_file()):
        return {}
    before, after = putative.stat().st_size, filtered.stat().st_size
    retained = f', {after / before:.1%} retained' if before else ''
    logger.info(f'geometric filter: {before / 1048576:.1f} MiB putative -> '
                f'{after / 1048576:.1f} MiB filtered{retained}')
    return {'match_putative_bytes': before,
            'match_filtered_bytes': after,
            'match_retention': (after / before) if before else None}

def _ply_points(path: Path) -> List[Tuple[float, float, float]]:
    """The xyz of every vertex in an ASCII PLY, ignoring other properties.

    pgs-global-scaler's landmark dumps are 32-vertex ascii files, so a parser
    that reads the header for `end_header` and splits the first three fields
    off each line after it is the whole job. Returns [] for anything it cannot
    read that way, including a binary PLY, since every caller here treats a
    missing measurement as "not taken".
    """
    try:
        lines = path.read_text().splitlines()
        start = lines.index('end_header') + 1
    except (OSError, UnicodeDecodeError, ValueError):
        return []
    points = []
    for line in lines[start:]:
        fields = line.split()
        if len(fields) < 3:
            continue
        try:
            points.append((float(fields[0]), float(fields[1]),
                           float(fields[2])))
        except ValueError:
            return []
    return points


def _ply_header(handle) -> Tuple[Optional[str], int,
                                 List[Tuple[str, str]]]:
    """(format, vertex count, [(type, name)]) from a PLY already open in 'rb'.

    Leaves the handle on the first byte after `end_header`, which is where a
    binary body starts. Returns a None format for a header this cannot describe
    -- including one whose vertex element carries a `list` property, which has
    no fixed width and which no scene dump openMVG writes has.
    """
    fmt, count, props, in_vertex = None, 0, [], False
    while True:
        line = handle.readline()
        if not line:
            return None, 0, []
        tokens = line.split()
        if not tokens:
            continue
        key = tokens[0].decode('ascii', 'replace')
        if key == 'format' and len(tokens) > 1:
            fmt = tokens[1].decode('ascii', 'replace')
        elif key == 'element' and len(tokens) > 2:
            in_vertex = tokens[1] == b'vertex'
            if in_vertex:
                count = int(tokens[2])
        elif key == 'property' and in_vertex:
            if len(tokens) != 3:
                return None, 0, []
            props.append((tokens[1].decode('ascii', 'replace'),
                          tokens[2].decode('ascii', 'replace')))
        elif key == 'end_header':
            return fmt, count, props


def _ply_sample_xyz(path: Path,
                    limit: int) -> List[Tuple[float, float, float]]:
    """Up to `limit` *structure* vertices from an openMVG scene PLY.

    openMVG writes the rig into the same file as the cloud and colours it to say
    which is which, so `_PLY_RIG_COLOURS` is what leaves the cameras out of a
    measurement about where the cameras are looking.

    Binary as well as ascii, unlike `_ply_points`, and strided rather than
    exhaustive: a scene dump is hundreds of thousands of binary vertices where the
    landmark dumps are 32 ascii ones. Returns [] for anything it cannot parse that
    way, since the caller treats an unavailable measurement as one not taken.
    """
    try:
        with open(path, 'rb') as handle:
            fmt, count, props = _ply_header(handle)
            names = [name for _, name in props]
            if fmt is None or count <= 0 or not {'x', 'y', 'z'} <= set(names):
                return []
            xyz = [names.index(axis) for axis in ('x', 'y', 'z')]
            rgb = ([names.index(c) for c in ('red', 'green', 'blue')]
                   if {'red', 'green', 'blue'} <= set(names) else None)
            # Stride over the whole file: it lists cameras first and then points
            # in track order, so the first `limit` lines would be one corner of
            # the scene.
            stride = max(1, count // limit)

            def keep(values) -> bool:
                return not (rgb and tuple(values[i] for i in rgb)
                            in _PLY_RIG_COLOURS)

            points = []
            if fmt == 'binary_little_endian':
                codes = '<' + ''.join(_PLY_STRUCT_CODES[kind]
                                      for kind, _ in props)
                width = struct.calcsize(codes)
                start = handle.tell()
                for index in range(0, count, stride):
                    handle.seek(start + index * width)
                    raw = handle.read(width)
                    if len(raw) < width:
                        break
                    values = struct.unpack(codes, raw)
                    if keep(values):
                        points.append(tuple(float(values[i]) for i in xyz))
                    if len(points) >= limit:
                        break
                return points
            if fmt == 'ascii':
                for index, line in enumerate(handle):
                    if index >= count or len(points) >= limit:
                        break
                    if index % stride:
                        continue
                    fields = line.split()
                    if len(fields) < len(props):
                        continue
                    values = [float(field) for field in fields]
                    if keep(values):
                        points.append(tuple(values[i] for i in xyz))
                return points
            return []
    except (OSError, KeyError, ValueError, struct.error):
        return []


def _scale_between(before: Sequence[Tuple[float, float, float]],
                   after: Sequence[Tuple[float, float, float]]):
    """The uniform scale from one point set to its corresponding scaled copy.

    Returns (factor, cv) from the ratio of every pairwise distance, or None if
    the two sets do not correspond or hold no distinct pair. Pairwise distances
    rather than a single edge because the ratio must be *the same* for all of
    them if the transform was a similarity: the coefficient of variation over
    the n(n-1)/2 ratios is therefore the measurement's own validity check, and
    a scale reported without it cannot be told apart from one fitted to a
    misdetected marker.

    Pure Python: 32 landmarks is 496 pairs, and this is not worth a numpy
    dependency in the stage scripts.
    """
    if len(before) != len(after) or len(before) < 2:
        return None
    ratios = []
    for i in range(len(before)):
        for j in range(i + 1, len(before)):
            da = dist(before[i], before[j])
            if da <= 1e-12:
                continue
            ratios.append(dist(after[i], after[j]) / da)
    if not ratios:
        return None
    mean = sum(ratios) / len(ratios)
    if mean <= 0:
        return None
    var = sum((r - mean) ** 2 for r in ratios) / len(ratios)
    return mean, sqrt(var) / mean


def _autoscale_landmark_plys(job: ReconJob) -> Tuple[Optional[Path],
                                                     Optional[Path]]:
    """The unscaled/scaled landmark dumps pgs-global-scaler saved, if any.

    pgs-recon records the `autoscale` stage's scene but not the landmark dumps, so
    the file names come from the `--save-landmarks` / `--save-scaled-landmarks`
    flags in the recorded command and the directory from the stage's declared
    output. That pairing is deliberate: the names are pgs-recon's to change, and the
    absolute paths in the command are from the machine the stage ran on.
    """
    record = pipeline_meta.recon_stage_record(job.working_dir, 'autoscale')
    scene = (record.get('outputs') or {}).get('sfm')
    command = ' '.join(record.get('commands') or [])
    if not scene or not command:
        return None, None
    scene_dir = (job.working_dir / scene).parent
    found = []
    for flag in ('--save-landmarks', '--save-scaled-landmarks'):
        match = re.search(rf'{flag}\s+(\S+)', command)
        if match is None:
            return None, None
        candidate = scene_dir / Path(match.group(1)).name
        found.append(candidate if candidate.is_file() else None)
    return found[0], found[1]


def measure_autoscale(job: ReconJob, logger) -> Dict[str, Any]:
    """Measure the factor `--mvg-autoscale` applied, from its own landmarks.

    The factor is the one number saying a reconstruction is in real units, and
    pgs-recon records neither it nor (at the pinned revision) prints it. It is
    recoverable anyway: pgs-global-scaler dumps the marker landmarks both before and
    after scaling, so the ratio between the two point sets *is* the factor, exactly.
    Both dumps live in `mvg/`, which `finish` packages, so this works retroactively.

    Returns {} when autoscaling was off or the dumps are absent. Diagnostic, never a
    gate.
    """
    unscaled, scaled = _autoscale_landmark_plys(job)
    if unscaled is None or scaled is None:
        return {}
    before, after = _ply_points(unscaled), _ply_points(scaled)
    measured = _scale_between(before, after)
    if measured is None:
        logger.warning(f'autoscale landmarks in {unscaled.parent} do not '
                       f'correspond ({len(before)} vs {len(after)} points); '
                       f'scale factor not measured')
        return {}
    factor, cv = measured
    logger.info(f'autoscale factor: {factor:.6f} from {len(before)} landmarks '
                f'(cv {cv:.1e})')
    return {'autoscale_factor': factor,
            'autoscale_factor_cv': cv,
            'autoscale_landmarks': len(before)}


def _export_scene(job: ReconJob, scene: Path, out: Path, logger,
                  structure: bool = False) -> bool:
    """Rewrite an openMVG scene in a format this script can read.

    `sfm_data.bin` is a cereal archive, so poses and cloud are only reachable
    through openMVG's own converter. Two calls rather than one because the output
    format follows the extension: poses come back in a ~1 MB json, the cloud in a
    .ply. Asking for structure as json instead produces a gigabyte of landmark
    observations the caller has no use for (measured, on the scan this was written
    against).

    False rather than an exit when the converter fails. `run_container` is
    deliberately fatal because for the tools a stage *is*, the tool's failure is the
    stage's; this is a check bolted onto a stage that has otherwise succeeded. The
    caller says so in the log and carries on ungated.
    """
    args = ['openMVG_main_ConvertSfM_DataFormat',
            '-i', str(scene), '-o', str(out), '-V', '-I', '-E']
    if structure:
        args.append('-S')
    try:
        run_pgs(job, args)
    except (SystemExit, RuntimeError) as exc:
        logger.warning(f'could not export {scene.name} as {out.suffix}: {exc}')
        return False
    return out.is_file()


def _scene_poses(path: Path) -> List[Tuple[List[List[float]], List[float]]]:
    """(rotation, centre) for every pose in an openMVG json scene.

    Returns [] for a scene with no extrinsics, which is what a converter run
    over an unsolved scene produces.
    """
    try:
        scene = json.loads(path.read_text())
        poses = []
        for entry in scene.get('extrinsics') or []:
            value = entry.get('value') or {}
            rotation, centre = value.get('rotation'), value.get('center')
            if len(rotation) == 3 and len(centre) == 3:
                poses.append(([[float(v) for v in row] for row in rotation],
                              [float(v) for v in centre]))
        return poses
    except (OSError, ValueError, TypeError, AttributeError):
        return []


def _fraction_in_front(rotation: List[List[float]], centre: List[float],
                       points: Sequence[Tuple[float, float, float]]) -> float:
    """Fraction of `points` that a pose sees at positive depth.

    openMVG's pose maps a world point to the camera as `R (X - C)`, so the
    depth is that product's third component and the third row of R is the only
    part of the rotation this needs.
    """
    ax, ay, az = rotation[2]
    cx, cy, cz = centre
    front = sum(1 for x, y, z in points
                if ax * (x - cx) + ay * (y - cy) + az * (z - cz) > 0.0)
    return front / len(points)


def measure_cheirality(job: ReconJob, logger) -> Dict[str, Any]:
    """Measure how much of the solved cloud sits in front of the solved poses.

    The one check that can tell a cheirality-inverted solve from a correct one (see
    CHEIRALITY_MIN_MEDIAN for why reprojection error cannot). Both halves come out
    of the solved scene itself, so it needs nothing a later stage has to have run.

    Returns {} when the measurement could not be taken. The caller distinguishes
    that from a measured failure: one is a gate that did not run, the other a gate
    that said no.
    """
    record = pipeline_meta.recon_stage_record(job.working_dir, SFM_PGS_STAGE)
    relative = (record.get('outputs') or {}).get('sfm')
    if not relative:
        return {}
    scene = job.working_dir / relative
    if not scene.is_file():
        return {}
    # Beside the scene, on the same filesystem. Always removed: the .ply is
    # large, and the numbers are in the record.
    poses_path = scene.parent / 'cheirality_poses.json'
    cloud_path = scene.parent / 'cheirality_cloud.ply'
    try:
        if not (_export_scene(job, scene, poses_path, logger)
                and _export_scene(job, scene, cloud_path, logger,
                                  structure=True)):
            return {}
        poses = _scene_poses(poses_path)
        cloud = _ply_sample_xyz(cloud_path, CHEIRALITY_SAMPLE_POINTS)
    finally:
        for temporary in (poses_path, cloud_path):
            temporary.unlink(missing_ok=True)
    if not poses or not cloud:
        logger.warning(f'cheirality not measured: {len(poses)} poses and '
                       f'{len(cloud)} cloud points read back from '
                       f'{scene.name}')
        return {}

    fractions = [_fraction_in_front(rotation, centre, cloud)
                 for rotation, centre in poses]
    middle = median(fractions)
    inverted = sum(1 for f in fractions if f < CHEIRALITY_MIN_MEDIAN)
    logger.info(f'cheirality: median {middle:.3f} of the cloud in front of '
                f'each pose, {inverted} of {len(fractions)} poses under '
                f'{CHEIRALITY_MIN_MEDIAN} ({len(cloud)} points sampled)')
    return {'cheirality_median': middle,
            'cheirality_min': min(fractions),
            'cheirality_poses': len(fractions),
            'cheirality_poses_inverted': inverted,
            'cheirality_points': len(cloud)}


def _inverted(measured: Dict[str, Any]) -> bool:
    """Whether a cheirality measurement says the solve is inside out.

    A measurement that was not taken is not a failure: `measure_cheirality`
    returns {} for that, and this reads it as nothing to object to.
    """
    middle = measured.get('cheirality_median')
    return middle is not None and middle < CHEIRALITY_MIN_MEDIAN


def solve_with_cheirality_gate(job: ReconJob, stage: ReconStage, first: str,
                               last: str, logger) -> Dict[str, Any]:
    """Run a stage's pgs-recon range, refusing to build on an inverted solve.

    Splits the range at `sfm` so the solve can be judged before anything is built on
    it, re-solves up to CHEIRALITY_SOLVE_RETRIES times when it comes back inverted,
    and exits rather than hand one to `autoscale` -- which is where an inverted
    scene surfaces today, as pgs-global-scaler reporting "Not enough landmarks".

    The second call is the whole range again rather than the part after `sfm`:
    pgs-recon skips what its manifest records complete, so re-stating the range
    resumes it, and that avoids naming the stage that follows the solve, which is
    `robust` or `autoscale` depending on a flag this would otherwise have to read.

    Returns the measurement for the record. A range with no `sfm` runs unchanged and
    measures nothing. See DECISIONS.md's "Cheirality gate".
    """
    span = list(stage.pgs_stages)
    span = span[span.index(first):span.index(last) + 1]
    if SFM_PGS_STAGE not in span:
        run_recon_range(job, stage, first, last, logger)
        return {}

    _run_recon(job, stage, first, SFM_PGS_STAGE)
    measured = measure_cheirality(job, logger)
    attempts = 1
    while _inverted(measured) and attempts <= CHEIRALITY_SOLVE_RETRIES:
        logger.warning(
            f'solve {attempts} is cheirality-inverted (median '
            f'{measured["cheirality_median"]:.3f} of the cloud in front of '
            f'each pose, {measured["cheirality_poses_inverted"]} of '
            f'{measured["cheirality_poses"]} poses inside out); re-solving')
        _run_recon(job, stage, SFM_PGS_STAGE, SFM_PGS_STAGE, rerun=True)
        measured = measure_cheirality(job, logger)
        attempts += 1
    if _inverted(measured):
        sys.exit(
            f'ERROR: the scene solved cheirality-inverted {attempts} times '
            f'in a row (median {measured["cheirality_median"]:.3f} of the '
            f'cloud in front of each pose, against '
            f'{CHEIRALITY_MIN_MEDIAN}). The '
            f'structure is behind the cameras, so the solve is wrong however '
            f'good its reprojection error looks, and autoscale would fail on '
            f'it. Re-solving is what fixes a single inverted solve; this many '
            f'in a row is not that, and wants a look at the scan.')
    if attempts > 1:
        logger.info(f'solve accepted after {attempts - 1} inverted '
                    f'{"solve" if attempts == 2 else "solves"}')
    if last != SFM_PGS_STAGE:
        run_recon_range(job, stage, first, last, logger)
    else:
        log_recon_stage_costs(job, stage, logger)
    return {**measured, 'cheirality_solve_attempts': attempts}


def _mm(value: Optional[float]) -> str:
    """A distance in the scene's centimetres, printed in mm.

    Only for the log line: what goes in the record stays in the units the
    reconstruction is solved in, which is what `--decimate-max-error` is stated
    in and what the report itself carries.
    """
    if not isinstance(value, (int, float)):
        return 'unknown'
    return f'{value * 10:.3f} mm'


def measure_decimation(job: ReconJob, logger) -> Dict[str, Any]:
    """Read what the decimate stage achieved out of pgs-decimate's own report.

    The report path comes off the manifest's `deviation` role rather than a name
    hardcoded here. Lifting the numbers into `measurements` is what makes the budget
    answerable from a batch of published datasets: the report goes into
    intermediate.tar.gz with the rest of mvs/, and the manifest naming it does not
    survive `finish` at all.

    Both the max and the RMS, because they say different things here. The max is the
    distance from the single worst *original* vertex and is what the budget bounds;
    it runs a couple of orders above the RMS because the budget is spent on spikes
    in the refine output rather than on the surface, so a record carrying only the
    max reads as a far coarser mesh than these budgets produce.

    Returns {} when the stage did not run or its report cannot be read.
    """
    record = pipeline_meta.recon_stage_record(job.working_dir, 'decimate')
    relative = (record.get('outputs') or {}).get('deviation')
    if not relative:
        return {}
    path = job.working_dir / relative
    try:
        report = json.loads(path.read_text())
    except (OSError, ValueError) as e:
        logger.warning(f'could not read the decimation report at {path} ({e}); '
                       f'deviation not recorded')
        return {}
    # The budgets off the report rather than off our own args: they are what
    # pgs-decimate was handed and acted on, and the two disagreeing is a fact
    # worth being able to see. What we asked for is in `processing_params`.
    targets = report.get('targets') or {}
    budget = targets.get('max_error')
    faces_in = (report.get('input_mesh') or {}).get('faces')
    faces_out = (report.get('output_mesh') or {}).get('faces')
    deviation = report.get('deviation') or {}
    directions = deviation.get('directions') or {}
    # Both maxima, because they differ 4-31x. `original_to_decimated` is mostly
    # deleted spikes; `decimated_to_original` is how far the shipped surface
    # moved.
    forward = directions.get('original_to_decimated') or {}
    reverse = directions.get('decimated_to_original') or {}
    search = report.get('search') or {}
    ratio = (faces_in / faces_out) if faces_in and faces_out else None
    measured = {
        'decimate_max_error': budget,
        'decimate_max_faces': targets.get('max_faces'),
        'decimate_prefer': targets.get('prefer'),
        'decimate_faces_in': faces_in,
        'decimate_faces_out': faces_out,
        'decimate_face_ratio': ratio,
        'decimate_deviation_max': deviation.get('max'),
        'decimate_deviation_max_original_to_decimated': forward.get('max'),
        'decimate_deviation_max_decimated_to_original': reverse.get('max'),
        'decimate_deviation_mean': forward.get('mean'),
        'decimate_deviation_rms': forward.get('rms'),
        'decimate_rounds': search.get('rounds'),
        'decimate_bound': search.get('bound'),
        # `quadric_error` can seed a later run (`-- --decimate-quadric-seed`).
        # `stop` says why the search ended, and `max_rounds` is the cap to read
        # `rounds` against.
        'decimate_quadric_error': search.get('quadric_error'),
        'decimate_search_stop': search.get('stop'),
        'decimate_max_rounds': search.get('max_rounds'),
        'decimate_min_gain': search.get('min_gain'),
        'decimate_quadric_seed': search.get('quadric_seed'),
        'decimate_pass_through': report.get('pass_through'),
        # True only when the face target won and the deviation budget was
        # missed.
        'decimate_budget_exceeded': report.get('budget_exceeded'),
        'decimate_face_budget_met': report.get('face_budget_met'),
        'decimate_elapsed_s': report.get('elapsed_s'),
    }
    faces = f'{faces_in:,} -> {faces_out:,} faces' \
        if faces_in and faces_out else 'faces unreported'
    logger.info(f'decimation: {faces}'
                f'{f" ({ratio:.2f}x)" if ratio else ""}, '
                f'max deviation {_mm(deviation.get("max"))} against a '
                f'{_mm(budget)} budget '
                f'[{search.get("rounds", "?")} round(s), '
                f'{search.get("bound", "unknown bound")}]')
    # Logged because it's what someone reading a batch's logs wants: why the
    # search stopped, and what to seed the next run with.
    if search.get('stop'):
        logger.info(f'decimation: search ended, {search["stop"]}')
    if search.get('quadric_error') is not None:
        seed = f'{search["quadric_error"]:.4g}'
        logger.info(f'decimation: converged at quadric error {seed} -- pass '
                    f'it back as `-- --decimate-quadric-seed {seed}` on the '
                    f'next run of *this object*, and never on another')
    # Logged apart from the gate rather than beside it, because reading them as
    # one number is the mistake: the line above is bounded by original geometry
    # that was deleted, and this one is how far the mesh we ship actually moved.
    logger.info(f'decimation: delivered surface within '
                f'{_mm(reverse.get("max"))} of the original everywhere, RMS '
                f'{_mm(forward.get("rms"))}')
    # pgs-decimate exits 0 when the budget allows no reduction. That can be
    # correct, or mean the budget is too tight, so say it.
    if report.get('pass_through'):
        logger.warning(f'decimation removed no faces: {report.get("reason")}')
    return measured


def _manifest_rss_kb(stat: dict) -> Optional[int]:
    """A manifest stage record's `max_rss` as kB, in whichever unit it is in."""
    value = stat.get('max_rss')
    if not isinstance(value, (int, float)) or value <= 0:
        return None
    units = str(stat.get('max_rss_units') or 'kb').lower()
    if units in ('b', 'byte', 'bytes'):
        return int(value / 1024)
    return int(value)


def log_recon_stage_costs(job: ReconJob, stage: ReconStage, logger) -> None:
    """Log the time and peak RSS pgs-recon recorded for the stages it just ran.

    pgs-recon measures each of its own stages -- including the openMVG ones, which
    print nothing about memory themselves -- but writes the numbers only to its
    manifest, which `finish` packages away. So the evidence for re-sizing a stage
    job lived either on scratch or in a published `environment.recon_stages`, never
    in the job log an operator reads after a stage dies.

    Only this job's own stages, so a later stage job does not re-report an earlier
    one's records out of the shared manifest.
    """
    owned = set(stage.pgs_stages)
    stats = [s for s in pipeline_meta.recon_stage_stats(job.working_dir)
             if s.get('stage') in owned]
    if not stats:
        return
    logger.info(f'pgs-recon recorded {len(stats)} stage(s):')
    for stat in stats:
        elapsed = stat.get('elapsed_s')
        elapsed = f'{elapsed:.1f}s' if isinstance(elapsed, (int, float)) \
            else 'unknown'
        peak = rss_str(_manifest_rss_kb(stat))
        # False means the peak is a high-water mark shared with another stage in
        # the same pgs-recon call, which one stage per job should never produce.
        shared = '' if stat.get('max_rss_exact', True) else ' (shared peak)'
        logger.info(f'  {stat["stage"]:<12}{elapsed:>10}  '
                    f'peak RSS {peak}{shared}')


# --------------------------------------------------------------------------
# dataset metadata
# --------------------------------------------------------------------------

def build_initial_metadata(job: ReconJob, stage: Optional[str]):
    """Build this dataset's metadata record.

    Only done once per reconstruction, by whichever job finds no record in the
    working directory: container_entry() sha256s every .sif, and doing that once
    per stage job is gigabytes of pointless IO.
    """
    args = job.args
    parent_entry = pipeline_meta.build_parent_entry(
        'pgs', job.dataset_dir, pipeline_meta.DATASET_TYPE_PGS_RAW)
    parent_sample = pipeline_meta.get_parent_sample(job.dataset_dir)
    containers_meta = [
        pipeline_meta.container_entry('pgs-recon', job.pgs_container,
                                      job.pgs_overlay),
        pipeline_meta.container_entry('registration-toolkit', job.rt_container,
                                      job.rt_overlay),
    ]
    processing_params = {
        'config_file': str(args.config_file),
        'convert_args': list(job.convert_args),
        'ground_plane_removal': args.ground_plane_removal,
        'gp_scale': args.gp_scale,
        'gp_threshold': args.gp_threshold,
        'filter_cc_area': args.filter_cc_area,
        'mvg_autoscale': args.mvg_autoscale,
        'mvg_marker_size': args.mvg_marker_size if args.mvg_autoscale else None,
        'autoscale_method': 'sample-square' if args.mvg_autoscale else None,
        'mvs_densify': args.mvs_densify,
        'mvs_refine': args.mvs_refine,
        # As asked for, not as it took effect: without mvs_refine there is no
        # coarsen stage whatever this says (see build_job).
        'mvs_coarsen': args.mvs_coarsen,
        'mvs_smooth': effective_int_arg(job.recon_args, '--mvs-smooth'),
        # pgs-recon's, which the passthrough can override. The IR940 retexture
        # is always TEXTURE_MAX_SIZE, so an override splits the two atlases.
        'texture_max_size': effective_int_arg(job.recon_args,
                                              '--texture-max-size'),
        # As resolved, not as passed: an unscaled run with no stated budget
        # isn't decimated, and 0 means no limit. What was achieved goes in
        # `measurements`.
        'mvs_decimate': job.mvs_decimate,
        'decimate_ratio': args.decimate_ratio,
        'decimate_max_error': job.decimate_max_error,
        'decimate_max_faces': job.decimate_max_faces,
        'ir940_convert_args': list(job.ir940_convert_args),
        'depth_preview_colormap': DEPTH_PREVIEW_COLORMAP,
        'depth_preview_clip_percentiles': list(DEPTH_PREVIEW_CLIP),
    }
    return pipeline_meta.initial_metadata(
        dataset_type=pipeline_meta.DATASET_TYPE_PGS_PROCESSED,
        pipeline_name='pipeline_recon',
        parents=[parent_entry],
        sample=parent_sample,
        containers=containers_meta,
        processing_params=processing_params,
        invocation_argv=sys.argv,
        invocation_explicit=pipeline_meta.explicit_arg_dests(
            build_parser(), sys.argv[1:]),
        overrides=[],
        slurm_job_id=SLURM_JOB_ID,
        slurm_node=SLURM_NODE_NAME,
        uber_job_id=UBER_JOB_ID,
        stage=stage,
        dataset_uuid=args.dataset_uuid,
    )


def begin_stage(job: ReconJob, stage: ReconStage, logger):
    """Open this stage's record in the dataset metadata and persist it.

    Every stage appends to the record already in the working directory; only one
    that has none gets a fresh record built. That includes a re-run of the *first*
    stage, which must append like any other -- the stage list is the forensic record
    of a chain, and a resubmitted calibrate rebuilding it from scratch would delete
    the entries describing why the attempt before it died.

    The entry stays open until the stage finishes, so a job killed without running
    Python (OOM, timeout, scancel) is legible afterwards as an entry with no
    `finished`.
    """
    if stage.name == FIRST_STAGE:
        job.working_dir.mkdir(parents=True, exist_ok=True)
    try:
        metadata = pipeline_meta.read_metadata(job.working_dir)
    except FileNotFoundError:
        # Only the first stage may be the one to find nothing here. For any
        # later stage it means its predecessor never got far enough to write a
        # record, and there is nothing to append to.
        if stage.name != FIRST_STAGE:
            raise FileNotFoundError(
                f'No dataset metadata in {job.working_dir}; the previous stage '
                f'did not get far enough to write one.') from None
        logger.info('initializing dataset metadata')
        metadata = build_initial_metadata(job, stage.name)
    else:
        # A final stage retrying after it finalized and then failed to publish
        # reads back its own complete record, and appends this attempt to it.
        pipeline_meta.append_stage_entry(
            metadata, stage.name, slurm_job_id=SLURM_JOB_ID,
            slurm_node=SLURM_NODE_NAME, argv=sys.argv)
    pipeline_meta.write_metadata(job.working_dir, metadata)
    return metadata


def already_published(job: ReconJob) -> bool:
    """Whether a complete dataset is already sitting in the processed dir."""
    try:
        data = pipeline_meta.read_metadata(job.processed_dir)
    except FileNotFoundError:
        return False
    return data.get('complete') is True


# --------------------------------------------------------------------------
# stages
# --------------------------------------------------------------------------

def stage_calibrate(job: ReconJob, stage: ReconStage, first: str, last: str,
                    metadata, logger) -> None:
    """Convert the raw images, then solve the scene up to the MVS handoff."""
    if not _done(logger, job, 'raw image conversion', job.jpg_dir):
        _clear(job.jpg_dir)
        # The enhancements are the one input to a reconstruction that no log
        # recorded: they are resolved from --convert-args into metadata, and a
        # scan that solved badly gave no way to see which curve produced it.
        with step(logger, 'converting raw images to jpg '
                          f'[{_enhancements(job.convert_args)}]'):
            run_pgs(job, [
                'pgs-convert', '-i', str(job.dataset_dir),
                f'--filter-cap={PRIMARY_CAPTURE}',
                '-o', str(job.jpg_dir),
                *job.convert_args
            ])
        _mark_done(job, job.jpg_dir)

    with step(logger, f'reconstructing ({first}..{last})'):
        cheirality = solve_with_cheirality_gate(job, stage, first, last,
                                                logger)

    # Measured, so not with the parameters. The cheirality figures are recorded
    # on passing runs too, to show how often scans need re-solving.
    pipeline_meta.record_measurements(metadata, {
        **cheirality,
        **measure_match_retention(job, logger),
        **measure_autoscale(job, logger),
    })


def stage_recon_only(job: ReconJob, stage: ReconStage, first: str, last: str,
                     metadata, logger) -> None:
    """Run nothing but pgs-recon: densify, reconstruct, coarsen, refine."""
    with step(logger, f'reconstructing ({first}..{last})'):
        run_recon_range(job, stage, first, last, logger)


def stage_finish(job: ReconJob, stage: ReconStage, first: str, last: str,
                 metadata, logger) -> None:
    """Decimate and texture the mesh, derive the deliverables, and publish.

    `decimate` is the front of this range rather than a job of its own since it
    stopped searching (see DECISIONS.md). Two things that were `stage_decimate`'s
    therefore happen here: the face target is resolved against the mesh refine
    produced, which only a job running after refine can look at, and what the
    decimation achieved is recorded, because pgs-decimate's report is named by a
    manifest record that packaging deletes along with the rest of `mvs/`.

    Both sit inside the archive guard: a job resuming after packaging has no `mvs/`
    to read, and reporting nothing is the right answer there.
    """
    args = job.args
    working_dir = job.working_dir
    job_name = job.job_name

    # Orient, reorder and retexture the mesh. Meshes are written straight to the
    # dataset root, because renaming an OBJ would orphan its materials.
    recon_mesh = working_dir / 'mvs' / f'{job_name}.obj'
    suffix = 'gp' if args.ground_plane_removal else 'cc'
    filtered_mesh = working_dir / 'mvs' / f'{job_name}_0_{suffix}.obj'
    centered_mesh = working_dir / f'{job_name}_centered.obj'
    center_tfm = working_dir / 'mvs' / f'{job_name}_center.tfm.npy'
    reordered_mesh = working_dir / f'{job_name}_final.obj'
    depth_map = working_dir / f'{job_name}_depth.tif'
    depth_preview = working_dir / f'{job_name}_depth_preview.png'
    position_map = working_dir / 'mvs' / f'{job_name}_2_position_map.tif'
    ir940_mesh = working_dir / f'{job_name}_IR940.obj'
    # Not '*_final.tif': registration resolves the reordered colour mesh with a
    # '*_final.obj' glob that a second '_final' stem would make ambiguous.
    ir940_ortho = working_dir / f'{job_name}_IR940_reordered.tif'
    archive = working_dir / 'intermediate.tar.gz'

    # Everything up to packaging reads mvg/ and mvs/, which packaging deletes.
    # The archive's existence is therefore the guard for the whole block: it
    # cannot be there unless all of this already ran.
    if archive.exists():
        logger.info(f'{archive.name} present, skipping to publication')
    else:
        # `first` is `texture` on a run with decimation switched off, which is
        # the one case with nothing to record: pgs-decimate wrote no report.
        decimating = first == 'decimate'
        label = ('decimating and texturing mesh' if decimating
                 else 'texturing mesh')
        with step(logger, f'{label} ({first}..{last})'):
            run_recon_range(job, stage, first, last, logger)
        if decimating:
            pipeline_meta.record_measurements(
                metadata, measure_decimation(job, logger))

        # Both filters default to keeping only the largest component, which is
        # wrong for a tray of separate fragments, so both get --filter-cc-area.
        if not _done(logger, job, 'mesh filtering', filtered_mesh):
            cc_flags = ['--filter-cc-area', str(args.filter_cc_area)]
            if args.ground_plane_removal:
                with step(logger, 'removing ground plane '
                                  f'[>={args.filter_cc_area} cm2]'):
                    gp_flags = []
                    if args.gp_scale is not None:
                        gp_flags.extend(('--scale', str(args.gp_scale)))
                    gp_flags.extend(('--distance-threshold',
                                     str(args.gp_threshold)))
                    # Always on: it drops the bed's fiducial recesses, and
                    # nothing real sits below the bed. The other branch fits no
                    # ground surface, so it can't.
                    gp_flags.append('--drop-below-ground')
                    run_pgs(job, [
                        'pgs-remove-ground-plane',
                        '-i', str(recon_mesh),
                        '-o', str(filtered_mesh),
                        *cc_flags,
                        *gp_flags
                    ])
            else:
                with step(logger, 'filtering small components '
                                  f'[>={args.filter_cc_area} cm2]'):
                    run_pgs(job, [
                        'pgs-filter-small-components',
                        '-i', str(recon_mesh),
                        '-o', str(filtered_mesh),
                        *cc_flags,
                    ])
            _mark_done(job, filtered_mesh)

        # Locate the structured SfM scene produced by pgs-recon (read from its
        # manifest, which is live in working_dir at this point).
        sfm_scene = pipeline_meta.recon_sfm_scene(working_dir)
        if sfm_scene is None:
            logger.error('could not locate SfM scene from the pgs-recon '
                         f'manifest in {working_dir}')
            sys.exit(1)

        # Orient and center the mesh against the SfM scene (replaces
        # pgs-center). --no-scale because --mvg-autoscale already put the scene
        # in real units.
        if not _done(logger, job, 'mesh orientation', centered_mesh, center_tfm):
            with step(logger, 'orienting and centering mesh'):
                run_pgs(job, [
                    'pgs-sfm-orient',
                    '-i', str(sfm_scene),
                    '--input-mesh', str(filtered_mesh),
                    '-o', str(centered_mesh),
                    '--save-transform', str(center_tfm),
                    '--sfm-root', str(job.jpg_dir),
                    '--no-scale',
                    '-m', 'sample-square',
                ])
            _mark_done(job, centered_mesh)

        # --orientation canonical because the default frame's axis signs follow
        # no convention and came out mirrored on our scans. It also limits which
        # other options rt_reorder_texture accepts.
        if not _done(logger, job, 'texture reordering', reordered_mesh,
                     depth_map, position_map):
            with step(logger, 'reordering mesh texture'):
                run_container([
                    'rt_reorder_texture',
                    '-i', str(centered_mesh),
                    '-o', str(reordered_mesh),
                    '--orientation', 'canonical',
                    '--depth-map', str(depth_map),
                    '--position-map', str(position_map),
                ], container=job.rt_container, overlay=job.rt_overlay)
            _mark_done(job, reordered_mesh)

        # pgs-convert copies the scan's metadata.json into its output, which
        # makes jpg_ir940/ the PGS scan directory the retexture below needs.
        if not _done(logger, job, 'IR940 image conversion', job.ir940_dir):
            _clear(job.ir940_dir)
            with step(logger, 'converting IR940 images to jpg '
                              f'[{_enhancements(job.ir940_convert_args)}]'):
                run_pgs(job, [
                    'pgs-convert', '-i', str(job.dataset_dir),
                    f'--filter-cap={IR940_CAPTURE}',
                    '-f', 'jpg',
                    '-o', str(job.ir940_dir),
                    *job.ir940_convert_args,
                ])
            _mark_done(job, job.ir940_dir)

        # --sfm-transform moves the camera poses into the centered mesh frame.
        # --capture is stated, though it could be inferred, so a change to the
        # conversion filter fails here.
        if not _done(logger, job, 'IR940 retexture', ir940_mesh):
            with step(logger, 'retexturing mesh from IR940'):
                run_pgs(job, [
                    'pgs-retexture',
                    '-i', str(job.ir940_dir),
                    '--capture', str(IR940_CAPTURE),
                    '-r', str(working_dir),
                    '--mesh', str(centered_mesh),
                    '--sfm-transform', str(center_tfm),
                    '-o', str(ir940_mesh),
                    '--empty-color', '0',
                    '--max-texture-size', str(TEXTURE_MAX_SIZE),
                ])
            _mark_done(job, ir940_mesh)

    # Copied before the manifest is packaged away. With one pgs-recon stage per
    # job these are true per-stage peaks, usable for re-sizing.
    recon_stats = pipeline_meta.recon_stage_stats(working_dir)
    if recon_stats:
        logger.info(f'recording stats for {len(recon_stats)} recon stage(s)')
        metadata['environment']['recon_stages'] = recon_stats
        pipeline_meta.write_metadata(working_dir, metadata)

    # Written to .part and renamed, so a killed tar can't leave a truncated
    # archive that looks finished. Deleting is separate from tar's
    # --remove-files so this can be re-run safely.
    recon_manifest = pipeline_meta.find_recon_manifest(working_dir)
    if not archive.exists():
        if recon_manifest is None:
            logger.error(f'no pgs-recon manifest in {working_dir}; the '
                         f'reconstruction is not one this job can package.')
            sys.exit(1)
        with step(logger, 'packaging intermediate files'):
            part = archive.with_suffix(archive.suffix + '.part')
            local.run(['tar',
                       '-czvf', str(part),
                       '-C', str(working_dir),
                       *ARCHIVED_DIRS, recon_manifest.name,
                       *[i.name for i in sorted(working_dir.glob('*.txt'))],
                       ])
            os.replace(part, archive)

    if any((working_dir / d).exists() for d in ARCHIVED_DIRS):
        with step(logger, 'removing packaged intermediates'):
            for name in ARCHIVED_DIRS:
                shutil.rmtree(working_dir / name, ignore_errors=True)
            for txt in working_dir.glob('*.txt'):
                txt.unlink()
            if recon_manifest is not None:
                recon_manifest.unlink(missing_ok=True)

    # The 940 band as one flat image, for the web ladder. --orientation
    # canonical keeps it from coming out rotated or mirrored between scans.
    # Outside the archive guard, so a resumed job can backfill it.
    if not _done(logger, job, 'IR940 texture reorder', ir940_ortho):
        with step(logger, 'reordering IR940 texture'):
            run_container([
                'rt_reorder_texture',
                '-i', str(ir940_mesh),
                '-o', str(ir940_ortho),
                '--orientation', 'canonical',
            ], container=job.rt_container, overlay=job.rt_overlay)
        _mark_done(job, ir940_ortho)

    # Render the colormapped depth preview. Texels with no surface are NaN in
    # the depth map and come through transparent here rather than colormapped,
    # so they don't read as the shallowest measured depth.
    if not _done(logger, job, 'depth preview', depth_preview):
        with step(logger, 'generating colormapped depth preview'):
            run_pgs(job, [
                'pgs-depth-preview',
                '-i', str(depth_map),
                '-o', str(depth_preview),
                '--colormap', DEPTH_PREVIEW_COLORMAP,
                '--clip', *[str(p) for p in DEPTH_PREVIEW_CLIP],
            ])
        _mark_done(job, depth_preview)

    # Finalize dataset metadata: hash outputs, set complete=true.
    logger.info('finalizing dataset metadata')
    if metadata.get('complete'):
        # A retry of a job that finalized and then failed to publish. The
        # deliverables may already be partly moved, so keep the hashes the
        # finalizing run recorded instead of re-reading files.
        logger.info('outputs already hashed by an earlier attempt')
        outputs = metadata.get('outputs') or {}
    else:
        # Each mesh's `.mtl` and texture pages are listed, since a capped atlas
        # can span several pages.
        outputs = {
            'final_mesh': pipeline_meta.file_entry(
                reordered_mesh, working_dir),
            'final_mesh_sidecars': pipeline_meta.file_entries(
                pipeline_meta.mesh_sidecars(reordered_mesh), working_dir),
            'centered_original_mesh': pipeline_meta.file_entry(
                centered_mesh, working_dir),
            'centered_original_mesh_sidecars': pipeline_meta.file_entries(
                pipeline_meta.mesh_sidecars(centered_mesh), working_dir),
            'ir940_mesh': pipeline_meta.file_entry(
                ir940_mesh, working_dir),
            'ir940_mesh_sidecars': pipeline_meta.file_entries(
                pipeline_meta.mesh_sidecars(ir940_mesh), working_dir),
            'ir940_ortho_texture': pipeline_meta.file_entry(
                ir940_ortho, working_dir),
            'depth_map': pipeline_meta.file_entry(
                depth_map, working_dir),
            'depth_map_preview': pipeline_meta.file_entry(
                depth_preview, working_dir),
            'intermediate_archive': pipeline_meta.file_entry(
                archive, working_dir),
        }
    # finalize() closes this stage's entry, so the peak goes in here rather than
    # in main() as it does for every earlier stage. Only publish() runs after,
    # and it is a copy and an rmtree.
    pipeline_meta.finalize(working_dir, metadata, outputs,
                           peak_rss_kb=PEAK_RSS.stage_kb or None)

    publish(job, logger)


def publish(job: ReconJob, logger) -> None:
    """Move the finished dataset to the processed dir and clean up.

    The step markers resume a killed job and are no part of the dataset, so they are
    excluded from the copy rather than deleted first -- a publish that is itself
    interrupted can then be retried with every guard still standing.

    --no-publish stops here instead. The dataset is finished either way, since the
    record in the working directory is already `complete` by this point; it just
    isn't anywhere anything else can read.
    """
    if not job.args.publish:
        logger.info(f'--no-publish: leaving the finished dataset in '
                    f'{job.working_dir}; nothing written to '
                    f'{job.processed_dir}')
        return
    publish_dataset(job.working_dir, job.processed_dir, logger,
                    exclude=[f'/{STEPS_DIR}/'])


def remove_working_dir(job: ReconJob, logger) -> None:
    if job.working_dir.exists():
        with step(logger, 'removing working directory'):
            shutil.rmtree(job.working_dir)


STAGE_FUNCTIONS = {
    'calibrate': stage_calibrate,
    'densify': stage_recon_only,
    'reconstruct': stage_recon_only,
    'coarsen': stage_recon_only,
    'refine': stage_recon_only,
    'finish': stage_finish,
}


def main(args=None):
    if args is None:
        args = build_parser().parse_args()

    # set up logging
    setup_logging(args.log_level)
    logger = logging.getLogger('pipeline-recon')

    job_start = dt.now(tz.utc)
    job = build_job(args)

    # The OpenMVG/OpenMVS binaries read OMP_NUM_THREADS independently of
    # pgs-recon's --threads, and apptainer passes the environment through.
    if job.threads:
        os.environ['OMP_NUM_THREADS'] = job.threads

    plan = recon_stage_plan(mvs_densify=args.mvs_densify,
                            mvs_coarsen=args.mvs_coarsen,
                            mvs_refine=args.mvs_refine,
                            mvs_decimate=job.mvs_decimate)
    if args.stage is None:
        selected = plan
    else:
        selected = [entry for entry in plan if entry[0].name == args.stage]
        if not selected:
            sys.exit(f'ERROR: stage {args.stage!r} has no work to do in this '
                     f'reconstruction; every pgs-recon stage it owns is '
                     f'switched off.')

    # report job info
    logger.info(f'job name: {job.job_name}'
                f'{f" ({UBER_JOB_ID})" if UBER_JOB_ID is not None else ""}')
    logger.info(f'stages: {", ".join(e[0].name for e in selected)}')
    logger.info(f'dataset directory: {str(job.dataset_dir)}')
    logger.info(f'working directory: {str(job.working_dir)}')
    logger.info(f'processed directory: {str(job.processed_dir)}')
    logger.info(f'node: {SLURM_NODE_NAME}, slurm job id: {SLURM_JOB_ID}')
    log_container(logger, 'pgs-recon', job.pgs_container, job.pgs_overlay)
    log_container(logger, 'registration-toolkit', job.rt_container,
                  job.rt_overlay)

    # Before any directory is created, so a rejected dataset leaves nothing
    # behind. Only the first stage reads `dataset_dir`.
    if args.stage in (None, FIRST_STAGE):
        problem = pgs_input_problem(job.dataset_dir, RAW_INPUT_GLOBS)
        if problem is not None:
            # Exit with the message, not a bare 1: report_stage records it, so
            # hercdb says why the dataset was rejected.
            logger.error(f'unusable input dataset: {problem}')
            sys.exit(f'unusable input dataset: {problem}')

    # load apptainer
    logger.info('loading apptainer')
    module('load', *_PROFILE.apptainer_modules)

    # Log whether a GPU stage really has a GPU. Once per job is enough, since
    # its stages share an image and a node.
    if any(entry[0].gpu for entry in selected):
        log_gpu_context(job.pgs_container, job.pgs_overlay, logger)

    for stage, first, last in selected:
        # Already published, so only cleanup can be left. Under --no-publish the
        # working directory is the operator's to remove.
        if stage.name == FINAL_STAGE and already_published(job):
            logger.info(f'dataset already published to {job.processed_dir}')
            if args.publish:
                remove_working_dir(job, logger)
            continue

        stage_start = dt.now(tz.utc)
        PEAK_RSS.start_stage()
        metadata = begin_stage(job, stage, logger)
        STAGE_FUNCTIONS[stage.name](job, stage, first, last, metadata, logger)
        if stage.name != FINAL_STAGE:
            # The final stage's entry is closed by finalize(), which stamps its
            # own peak; every other stage's is stamped here.
            pipeline_meta.close_stage_entry(
                metadata, peak_rss_kb=PEAK_RSS.stage_kb or None)
            pipeline_meta.write_metadata(job.working_dir, metadata)
        # The peak is this stage's --mem in the units it is requested in: log it
        # beside the elapsed time, which is the other half of what the next
        # sizing pass needs and the only half the log used to carry.
        peak = f', peak RSS {rss_str(PEAK_RSS.stage_kb)}' \
            if PEAK_RSS.stage_kb else ''
        logger.info(f'stage {stage.name} complete '
                    f'({timedelta_str(dt.now(tz.utc) - stage_start)}{peak}) '
                    f'against {stage.cpus} cpus, {stage.mem}, {stage.time}')

    # Report total processing time
    logger.info(f'job complete ({timedelta_str(dt.now(tz.utc) - job_start)})')


if __name__ == '__main__':
    from hercdb_status import report_stage

    _args = build_parser().parse_args()
    # Only the publishing stage may report PGS complete. `label` goes in the
    # failure note, so a parked dataset says which job died.
    with report_stage('PGS', final=_args.stage in (None, FINAL_STAGE),
                      label=_args.stage or 'recon'):
        main(_args)
