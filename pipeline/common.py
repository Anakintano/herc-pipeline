import json
import logging
import os
import re
import shutil
import subprocess as sp
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime as dt, timezone as tz
from functools import lru_cache
from pathlib import Path
from typing import List, NamedTuple, Sequence, Tuple, Union, Optional

from educelab.hpc.apptainer import application, find_container
from educelab.hpc.local import run as local_run
from educelab.hpc.perf import timedelta_str
from educelab.hpc.semver import get_version

# The per-cluster roots, accounts, partitions, gres and modules all live on a
# `ClusterProfile` value (see cluster.py); `Layout` below is this pipeline's
# directory convention over one. The educelab-hpc helpers (module, run, sbatch,
# etc.) are imported directly from `educelab.hpc` by the scripts that use them.
from cluster import ClusterProfile
# One constant, for the raw-dataset pre-flight below. `metadata` imports nothing
# from here (it is stdlib-only), so this direction stays acyclic.
from metadata import METADATA_FILENAME

SLURM_JOB_ID = os.environ.get('SLURM_JOB_ID', 'n/a')
SLURM_NODE_NAME = os.environ.get('SLURMD_NODENAME', 'n/a')
UBER_JOB_ID = os.environ.get('UBER_JOB_ID', None)

REL_PROCESSED_DIR = Path('Processed')

# The per-type component of a published dataset's path. A pipeline publishes to
# `Processed/<OBJECT>/<TYPE>/<dataset>` -- see `processed_rel_dir()` -- and these
# are the TYPE part. The OBJECT part is the P.Herc. number, which only the
# submitter knows, so the composed path is built there rather than here.
PROCESSED_TYPE_PGS = 'PGS'
PROCESSED_TYPE_SPEC = 'Spectral'
PROCESSED_TYPE_REG = 'Registration'
PROCESSED_TYPE_WEB = 'Web'


@dataclass(frozen=True)
class Layout:
    """This pipeline's absolute directory layout over one cluster's roots.

    A `ClusterProfile` describes a *cluster* and is owned by `clusters.toml`;
    `herculaneum/` and `herculaneum-processing/` are this pipeline's convention laid
    over that scratch root, and are owned here.

    Every path is a property derived from the profile on access, never a constant
    copied out of it -- module-level constants used to snapshot the active profile
    at import, before any driver had read `--cluster`, so `--cluster ecc` queued
    jobs on ecc's partitions that read and wrote lcc's filesystem.

    Note what is *not* here: `processed_rel_dir()`, `raw_dataset_path()` and the
    `REL_*` / `PROCESSED_TYPE_*` constants are data-root-*relative* and carry no
    cluster knowledge, so they stay module-level.
    """
    profile: ClusterProfile

    @property
    def data_dir(self) -> Path:
        """The dataset tree, mirroring the archive's."""
        return self.profile.scratch_dir / 'herculaneum'

    @property
    def working_dir(self) -> Path:
        """Where a stage job builds a dataset before publishing it."""
        return self.profile.scratch_dir / 'herculaneum-processing'

    @property
    def log_dir(self) -> Path:
        """Slurm's `--output` destination for every job of a pipeline."""
        return self.working_dir / 'logs'

    @property
    def shared_dir(self) -> Path:
        """Cross-job bookkeeping; holds each pipeline's `<uber job id>.id`."""
        return self.working_dir / 'shared'

    def processed_dir(self, type_name: str) -> Path:
        """The flat, object-less root for datasets of `type_name`.

        *Not* where the pipeline publishes: a submitted run is told its
        `--processed-root` explicitly. This survives as the stage scripts'
        `--processed-root` default, which only a standalone run of one stage (no
        submitter, so no object name to hand) ever falls back to, and as the
        location a pre-object-layout dataset was published to.
        """
        return self.data_dir / REL_PROCESSED_DIR / type_name


def record_name(tray) -> str:
    """Human label for an artifact: ``P.Herc. 118, Cr. 1, Pz. 2``.

    The artifact dicts hercdb returns carry the same ``pherc``/``cornice``/
    ``pezzo`` keys everywhere, and this is how an operator matches a row of
    `list_datasets` output against a row of a submitter's batch listing -- so it
    lives here rather than in either tool. hercdb's own ``artifact_name`` is
    deliberately not used: it formats as ``PHerc118 Cornice 1``, which is not
    what the submitters show you.
    """
    cr = tray['cornice']
    pz = tray['pezzo']
    is_scorze = bool(cr) and ('Scorze' in cr or 'Scorza' in cr)
    cr_part = f', {"" if is_scorze else "Cr. "}{cr}' if cr else ''
    pz_part = f', Pz. {pz}' if pz else ''
    return f'P.Herc. {tray["pherc"]}{cr_part}{pz_part}'


def record_sort(tray):
    """Sort key ordering trays the way `record_name` reads."""
    return (tray['cornice'] or '') + ', ' + (tray['pezzo'] or '')


def dataset_status(ds) -> str:
    """Classify a dataset record as ``ok``, ``INCOMPLETE`` or ``NO PATH``.

    ``ok`` means a record that can drive a pipeline stage. The two failure cases are
    split apart because they need different fixes -- an incomplete scan gets
    rescanned, a pathless record gets repaired in the database.

    ``complete`` is stored as the string "True"/"False"/"unknown", and hercdb only
    writes the property when it's truthy, so a record may carry no ``complete`` key
    at all; whitelisting "True" covers all three cases. A record with no ``path`` is
    reported that way even when marked complete, since the path is what a stage job
    would be pointed at.
    """
    if not ds.get('path'):
        return 'NO PATH'
    if str(ds.get('complete')) != 'True':
        return 'INCOMPLETE'
    return 'ok'


def dataset_is_usable(ds) -> bool:
    """Whether a dataset record can drive a pipeline stage."""
    return dataset_status(ds) == 'ok'


# What `pipeline_spectral.py` needs to find *inside* a raw spectral dataset: it
# reads Flattened/ for the normalize pass, globs the IR wavelengths out of it for
# the four enhancement passes, and copies the RGB composite out of Processed/.
# Named here rather than spelled inline so the pre-flight below and the stage
# script cannot drift apart about which directories those are.
REL_SPEC_FLATTENED_DIR = Path('Flattened')
REL_SPEC_RGB_DIR = Path('Processed')
SPEC_RGB_GLOB = '*_PSC.tif'


def spectral_input_problem(dataset_dir, ir_globs) -> Optional[str]:
    """Why `dataset_dir` can't drive pipeline_spectral.py, or None if it can.

    The companion to `dataset_is_usable()`: that one reports what *hercdb* knows
    about a dataset (its `complete` flag and whether it has a path), which says
    nothing about what is actually inside the directory. This one reads the
    directory, so it can only be asked once the data has been staged to the
    cluster -- not at submission time.

    Worth having because the stage script's RGB lookup is its **last** step: a
    dataset missing the composite runs the normalize pass and all four
    enhancement passes before exiting 1. Asking up front turns ten minutes of
    wasted allocation into a one-second exit that names the reason -- which
    matters once nothing is watching each run.

    Returns the first problem found as one human-readable line, suitable for a
    log and for the hercdb `notes` field. First rather than all of them: the
    fixes differ per case, and an operator repairs the dataset and re-runs either
    way.

    `ir_globs` is a parameter, not an import, so this module stays free of any
    dependency on a stage script -- the wavelength list belongs to
    pipeline_spectral.py (its `IR_INPUT_GLOBS`), which is also what makes this
    reusable for any caller that wants to pre-flight a dataset.

    Deliberately does **not** treat more than one RGB match as a problem.
    pipeline_spectral.py logs an error and proceeds with the first, and turning
    that into a hard failure is a separate decision from adding this check.
    """
    dataset_dir = Path(dataset_dir)

    flattened = dataset_dir / REL_SPEC_FLATTENED_DIR
    if not flattened.is_dir():
        return f'no {REL_SPEC_FLATTENED_DIR}/ directory in {dataset_dir}'
    if not any(flattened.iterdir()):
        return f'{flattened} is empty'
    # The normalize pass reads the whole directory, but the enhancement passes
    # glob these specific wavelengths; a Flattened/ full of the wrong files
    # fails four passes in rather than here.
    if not any(True for g in ir_globs for _ in flattened.glob(g)):
        return (f'no file in {flattened} matches the IR wavelength pattern(s) '
                f'{", ".join(ir_globs)}')

    rgb_dir = dataset_dir / REL_SPEC_RGB_DIR
    if not rgb_dir.is_dir():
        return (f'no {REL_SPEC_RGB_DIR}/ directory in {dataset_dir} '
                f'(source of the RGB composite)')
    if next(iter(rgb_dir.glob(SPEC_RGB_GLOB)), None) is None:
        return f'no {SPEC_RGB_GLOB} RGB composite in {rgb_dir}'

    # The stage script records its parent in the output's metadata, and
    # `metadata.read_parent_metadata()` *raises* when this is absent rather than
    # degrading -- one line after the working directory is created, so without
    # this the failure is an unhandled traceback plus a stray working dir. A raw
    # daily missing it was probably never registered by the acquisition-side
    # tooling (datasets/gen_spectral_metadata.py), which is a data-repair job
    # rather than a pipeline bug, so say so plainly.
    if not (dataset_dir / METADATA_FILENAME).is_file():
        return f'no {METADATA_FILENAME} in {dataset_dir}'

    return None


def pgs_input_problem(dataset_dir, raw_globs) -> Optional[str]:
    """Why `dataset_dir` can't drive pipeline_recon.py, or None if it can.

    The recon counterpart to `spectral_input_problem()`, with the same contract:
    read the staged directory, return the first problem as one human-readable
    line suitable for a log and for the hercdb `notes` field, or None. Like that
    one, it can only be asked once the data is on the cluster -- not at
    submission time.

    Both of its checks catch a failure that costs real allocation today. A
    dataset with no `metadata.json` reaches `metadata.read_parent_metadata()`,
    which *raises* rather than degrading, from `begin_stage()` one line after the
    working directory is created: unattended that is an unhandled traceback, a
    stray working directory, and a `notes` field reading `FileNotFoundError: ...`
    that looks like a pipeline bug rather than the data-repair job it is. A
    dataset with no raw images pays for a whole `pgs-convert` run first.

    `raw_globs` is a parameter rather than an import for the same reason
    `spectral_input_problem`'s is: it keeps this module free of any dependency on
    a stage script, and it lets a caller whose raws sit in subdirectories pass a
    recursive pattern.

    Deliberately does **not** catch the expensive case. `--mvg-autoscale` fails
    inside pgs-recon roughly 25 minutes into `calibrate` when it cannot find its
    sample square -- after conversion, features, matches and SfM -- and that is
    not checkable from out here. Until pgs-recon grows a cheap standalone
    detection pass, such a dataset is diagnosable only because `report_stage`'s
    `label=` names which job died.
    """
    dataset_dir = Path(dataset_dir)

    # Checked separately from the metadata file below so the commonest
    # unattended case -- a staging transfer that never ran -- says exactly that,
    # rather than blaming a missing metadata.json inside a directory that is not
    # there to hold one.
    if not dataset_dir.is_dir():
        return f'no such dataset directory: {dataset_dir}'

    if not (dataset_dir / METADATA_FILENAME).is_file():
        return f'no {METADATA_FILENAME} in {dataset_dir}'

    if not any(True for g in raw_globs for _ in dataset_dir.glob(g)):
        return (f'no file in {dataset_dir} matches the raw image pattern(s) '
                f'{", ".join(raw_globs)}')

    return None


class UberStage(NamedTuple):
    """One stage of the full pipeline, as the submitters and editor see it."""
    key: str        # the config['stages'] key
    label: str      # what an operator sees in the plan table and the editor
    required: bool  # cannot be disabled (outside --admin-mode)
    dataset: bool   # produces a dataset, so it has a `<key>_out_path`


# The stage roster, in dependency order. One ordered table rather than a set of
# parallel tuples: the resubmit editor used to zip a separate labels tuple
# against `cfg['stages']`, so the labels were right only while a dict's
# insertion order matched a tuple defined in another module, and it named the
# dataset-bearing stages a third time as a hardcoded index range (`2, 5`).
# Adding or reordering a stage is now one edit here.
UBER_STAGES = (
    UberStage('staging', 'Staging', required=True, dataset=False),
    UberStage('pgs', 'PGS', required=False, dataset=True),
    UberStage('spec', 'Spectral', required=False, dataset=True),
    UberStage('reg', 'Registration', required=False, dataset=True),
    UberStage('prep', 'Web prep', required=False, dataset=True),
    UberStage('archive', 'Archive', required=True, dataset=False),
)
UBER_STAGE_KEYS = tuple(s.key for s in UBER_STAGES)


def default_stages(keys=UBER_STAGE_KEYS):
    """A fresh `config['stages']`, every stage enabled and carrying no flags."""
    return {k: {'enabled': True, 'flags': []} for k in keys}


# SLURM sizing for the non-recon stage jobs, keyed by the stage's job-name
# suffix. Stated once so the two submitters cannot ask for different resources
# for the same stage -- the spectral job is queued by both, and a wall-time bump
# applied to one copy only is invisible until the other submitter's job is the
# one that gets killed. The recon chain is sized the same way, per stage, in
# pipeline_recon.RECON_STAGES, which the submitter imports rather than restates.
#
# `cpus` absent means no --cpus-per-task: the two transfer stages are Globus
# waits, not compute.
STAGE_RESOURCES = {
    'stage': {'time': '00:20:00'},
    'spec': {'time': '00:10:00', 'cpus': 16},
    'reg': {'time': '02:00:00', 'cpus': 16},
    'webify': {'time': '00:30:00', 'cpus': 16},
    'archive': {'time': '00:20:00'},
    # Read by autoqueue.reclaim(), which queues pipeline_cleanup.py on its own
    # schedule rather than as a stage of any pipeline.
    'cleanup': {'time': '00:20:00'},
    # deploy_autoqueue.py's chain. Longer than a pipeline's own staging, since
    # one chain carries every dataset that changed since the last tick.
    'deploy-stage': {'time': '02:00:00'},
    'deploy': {'time': '02:00:00'},
}


def processed_rel_dir(object_name: str, type_name: str) -> Path:
    """`Processed/<OBJECT>/<TYPE>`, relative to the data root.

    Data-root-relative because that one string is the dataset's address everywhere:
    the cluster and archive trees mirror each other, so it is also what a Globus
    transfer item, a saved config, `metadata.json`'s `parents[].path` and hercdb's
    `output_path` all carry. Shared by every submitter so a tray's outputs can't
    land in two places.
    """
    return REL_PROCESSED_DIR / object_name / type_name


# TEMPORARY: Raw datasets live under Dailies/ on both the archive and the
# cluster, but hercdb records their paths relative to that root rather than to
# the data root, so the staging transfer asked Globus for a path that exists on
# neither endpoint. The two raw types have different roots: PGS dailies sit
# directly in Dailies/, spectral ones a level down in Dailies/Spectral/. Put the
# missing root back on when building filesystem/transfer paths. Remove these
# (and the raw_dataset_path() calls) once hercdb returns paths relative to the
# data root -- the shim is idempotent, so a fixed database keeps working in the
# meantime.
REL_RAW_DIR_PGS = Path('Dailies')
REL_RAW_DIR_SPEC = Path('Dailies/Spectral')


def raw_dataset_path(path, rel_raw_dir: Path) -> Path:
    """Re-root a raw dataset's hercdb path under `rel_raw_dir` (see its comment).

    Returns a path relative to the data root, for a transfer item or for joining
    onto the data dir. Pass REL_RAW_DIR_PGS or REL_RAW_DIR_SPEC -- the two raw types
    are recorded relative to different roots. A path already starting with the root
    passes through unchanged, so this stays correct once hercdb starts returning
    data-root-relative paths.

    Only for paths handed to Globus or a stage job: paths sent *back* to hercdb
    (``_record_pipeline``'s input datasets) must stay exactly as recorded or the
    lookup misses.
    """
    p = Path(path)
    if p.parts[:len(rel_raw_dir.parts)] == rel_raw_dir.parts:
        return p
    return rel_raw_dir / p


# Minimum container versions, keyed by the same prefix `resolve_container`
# matches on and expressed as an educelab-hpc version requirement. A container
# older than this cannot run the pipeline at all, so it is refused where it is
# resolved rather than left to fail inside a queued job.
#
# `pgs-recon` 2.0 is what the staged recon chain is written against: `--from` /
# `--to` do not exist before it, and its manifest is `pgs-recon.json` -- a 1.x
# container would write `metadata.json` over the dataset record instead. 2.0.0
# itself has not landed, so the pin names a prerelease and has to be spelled as
# one: semver sorts every prerelease *below* the release, so a plain `>=2.0.0`
# would refuse every image that exists. Prerelease ordering is numeric, so this
# admits `alpha.10`, `-beta`, `-rc1` and the eventual release alike, and still
# refuses 1.x including `1.8.0-alpha.1`.
#
# The floor is alpha.10 because each alpha from .3 on added something this
# pipeline now states unconditionally -- `pgs-retexture --capture`,
# `--filter-cc-area`, the `decimate` stage, `--drop-below-ground`,
# `--mvs-coarsen`, `--mvs-decimate`/`--decimate-ratio` -- and alpha.9 is
# excluded on top of that: it is the last build carrying `pgs-calibrate`,
# which a registration run silently falls back to instead of failing.
# DECISIONS.md ("Container version pins") has the table of which alpha added
# what and how each older one fails; the expensive ones fail an hour into
# `finish`, which is what these pins move onto the login node.
#
# `registration-toolkit` is pinned for `rt_reorder_texture --orientation
# canonical` (2.0.0-alpha.3), which `finish` passes unconditionally. Without it
# reorder derives its sampling frame from an OBB whose axis signs follow no
# convention, so the flattened texture's orientation is unrelated to the one
# `pgs-sfm-orient` just established -- mirrored, on our scans.
#
# `preppy` is pinned at 1.2.2, the minimum the webify pipeline requires.
CONTAINER_MIN_VERSIONS = {'pgs-recon': '>=2.0.0-alpha.10',
                          'registration-toolkit': '>=2.0.0-alpha.3',
                          'preppy': '>=1.2.2'}


@lru_cache(maxsize=None)
def resolve_container(name: str, containers_dir: Path,
                      version: Optional[str] = None) -> Path:
    """Return the newest `<name>*.sif` in `containers_dir` meeting `version`.

    Wraps educelab-hpc `find_container` and takes the highest match. `version`
    defaults to this container's `CONTAINER_MIN_VERSIONS` entry.

    Cached because `find_container` *recursively* walks a directory holding
    multi-GB images, and a batch submitter resolves the same four names once per
    pipeline. The cache also reinforces what the submitter promises: one run pins
    one set of containers even if a newer image lands mid-batch.

    Exits with a clear message when nothing qualifies, so a missing, misnamed or
    outdated container fails at the point of use -- up front in the submit script.
    """
    if version is None:
        version = CONTAINER_MIN_VERSIONS.get(name)
    matches = find_container(containers_dir, name, version)
    if matches:
        return matches[-1]

    # Nothing usable. Distinguish "no such container" from "every one of them is
    # too old", and name what is there: the version comes from the filename, so
    # a rejection is nearly always something the operator can see and fix.
    present = find_container(containers_dir, name) if version else []
    if present:
        found = ', '.join(
            p.name if get_version(p.stem) is not None else f'{p.name} (no '
            f'version in its filename, so it can never meet a requirement)'
            for p in present)
        raise SystemExit(
            f"ERROR: no '{name}' container matching '{version}' in "
            f"{containers_dir}; found {found}")
    raise SystemExit(
        f"ERROR: no '{name}' container (matching '{name}*.sif') found in "
        f"{containers_dir}")


def resolve_overlay(container, overlay_root: Path) -> Optional[Path]:
    """The `<container-stem>.overlay` beside `overlay_root`, if it exists.

    The counterpart to `resolve_container`, and the single statement of the
    naming convention that ties an overlay to its image. Returns None when there
    is no such file: an overlay is optional everywhere it is used, so a miss is
    "run without one" rather than an error.
    """
    overlay = overlay_root / Path(container).with_suffix('.overlay').name
    return overlay if overlay.exists() else None


def log_container(logger, role: str, container, overlay=None) -> None:
    """Report one resolved image, and its overlay, into the job log.

    INFO, not DEBUG: the image decides which binaries ran, and reasoning about a
    batch of runs means proving the image was constant across them. The .sif name
    carries the version, so this line is the difference between a comparison and
    a guess -- reading a tool's own build banner out of the output is the
    workaround, and only some of them print one.
    """
    logger.info(f'{role}: {str(container)}'
                f'{f" ({str(overlay)})" if overlay is not None else ""}')


def rss_str(kb: Optional[int]) -> str:
    """A peak-RSS number in the units a `--mem` request is written in."""
    if not kb:
        return 'unknown'
    if kb >= 1024 ** 2:
        return f'{kb / 1024 ** 2:.1f} GiB'
    if kb >= 1024:
        return f'{kb / 1024:.0f} MiB'
    return f'{kb} kiB'


class PeakRSS:
    """Peak RSS, in kB, of the container process trees this job has run.

    Three scopes because each answers a different question: the step's peak says
    which step is the memory hog, the stage's is what that stage job's `--mem` had
    to cover, and the job's covers an unstaged run. `run_container` measures each
    tree; nothing here samples anything.

    A step's peak is only the containers it ran -- `finalize()` and the rsync are
    ours, and Python's own footprint next to RefineMesh's is noise.
    """

    def __init__(self):
        self.job_kb = 0
        self.stage_kb = 0
        self._step_kb = 0

    def record(self, kb: Optional[int]) -> None:
        if not kb:
            return
        self.job_kb = max(self.job_kb, kb)
        self.stage_kb = max(self.stage_kb, kb)
        self._step_kb = max(self._step_kb, kb)

    def start_stage(self) -> None:
        """Forget the last stage's peak. `job_kb` keeps the whole job's."""
        self.stage_kb = 0
        self._step_kb = 0

    def take_step_peak(self) -> int:
        """The peak since the last call, so each step reports only its own."""
        peak, self._step_kb = self._step_kb, 0
        return peak


# One process runs one job, so the tracker is process-wide, like SLURM_JOB_ID.
# `run_container` feeds it, so every stage script measures its containers by
# doing nothing at all.
PEAK_RSS = PeakRSS()


@contextmanager
def step(logger, message):
    """Log a step, then how long it took and the peak RSS it cost.

    Shared by every stage script so one edit changes what a completed step
    reports. The peak comes from `run_container`, which records into PEAK_RSS.
    """
    logger.info(message)
    start = dt.now(tz.utc)
    PEAK_RSS.take_step_peak()
    yield
    peak = PEAK_RSS.take_step_peak()
    cost = f', peak RSS {rss_str(peak)}' if peak else ''
    logger.info(f'complete ({timedelta_str(dt.now(tz.utc) - start)}{cost})')


def _rusage_peak_kb(usage) -> Optional[int]:
    """`ru_maxrss` as kB, whatever the platform reports it in.

    Linux counts kB and macOS bytes; there is no third case to care about, and
    the difference is a factor of 1024 in a number used to set `--mem`.
    """
    if usage is None or usage.ru_maxrss <= 0:
        return None
    if sys.platform == 'darwin':
        return int(usage.ru_maxrss / 1024)
    return int(usage.ru_maxrss)


def run_container(args: Sequence[str], container, overlay=None,
                  enable_nv: bool = False) -> Optional[int]:
    """Run a container, exiting with the child's own status when it fails.

    educelab-hpc's `apptainer.run()` reports every failure as `sys.exit(<msg>)`,
    always exit 1, discarding the one number saying *how* a tool died. Our containers
    are careful about that status -- an OOM-killed `RefineMesh` surfaces as 137, a
    missing binary as 127 -- and flattening it to 1 leaves an operator resizing by
    guesswork. A container killed by a signal is reported as `128 + signum`.

    Records the container tree's peak RSS into `PEAK_RSS` and returns it in kB (None
    without `wait4`), so `step()` can report a step's memory cost without every stage
    script threading the figure through. That is the number a `--mem` request must
    cover: Slurm enforces it and `sacct` reports it as MaxRSS, unlike the VmPeak the
    OpenMVS tools print, which counts address space and overstates the peak by tens
    of GiB on the big stages.
    """
    logger = logging.getLogger(__name__)
    app = application()
    if app is None:
        raise RuntimeError('apptainer/singularity not detected!')
    cmd = [app, 'run']
    if enable_nv:
        cmd.append('--nv')
    if overlay is not None:
        cmd.extend(['--overlay', str(overlay)])
    cmd.append(str(container))
    cmd.extend(str(a) for a in args)
    logger.debug(f'running command: \'{" ".join(cmd)}\'')
    code, peak_kb = _run_measured(cmd)
    if code != 0:
        if code < 0:
            code = 128 - code
        logger.error(f'{Path(container).name} exited {code}: {" ".join(cmd)}')
        raise SystemExit(code)
    PEAK_RSS.record(peak_kb)
    return peak_kb


def _run_measured(cmd: Sequence[str]) -> Tuple[int, Optional[int]]:
    """Run `cmd` to completion, returning its exit status and peak RSS in kB.

    `os.wait4` rather than `sp.run` for the rusage, which covers the whole
    process tree the container starts: apptainer's peak is its child binary's,
    since the kernel folds a reaped child's high-water mark into its parent's.
    The `returncode` assignment is not cosmetic -- wait4 already reaped the pid
    that `Popen` would have waited on, and a Popen left thinking its child is
    alive warns at garbage-collection time.
    """
    if not hasattr(os, 'wait4'):
        return sp.run(cmd).returncode, None
    proc = sp.Popen(cmd)
    _pid, status, usage = os.wait4(proc.pid, 0)
    if os.WIFSIGNALED(status):
        code = -os.WTERMSIG(status)
    elif os.WIFEXITED(status):
        code = os.WEXITSTATUS(status)
    else:
        code = 1
    proc.returncode = code
    return code, _rusage_peak_kb(usage)


# The binary whose CUDA linkage stands in for "did this image get a GPU". The
# OpenMVS densifier is the first CUDA consumer in the recon chain and ships in
# every pgs-recon image, CPU-only builds included -- which is exactly the point:
# a CPU-only build has the binary and simply does not link a CUDA runtime.
GPU_PROBE_BINARY = 'DensifyPointCloud'

# libcudart (the runtime a CUDA build links) and libcuda (the driver stub
# `--nv` binds in from the host). Matching both, rather than libcudart alone,
# keeps the reported line useful when an image links one and not the other.
_CUDA_SONAME = re.compile(r'libcud[a-z]+\.so[0-9.]*')

# A probe is diagnostics, not work: it must never be the reason a stage job
# dies, so every call is bounded and every failure degrades to "unknown".
_PROBE_TIMEOUT_S = 120


def container_exec(script: str, container, overlay=None,
                   enable_nv: bool = False) -> Tuple[int, str]:
    """Run one short shell command *in* a container, capturing its output.

    `apptainer exec` and `sp.run`, deliberately unlike `run_container`: that one
    runs the image's runscript, streams to the job log and raises `SystemExit` on a
    non-zero status, all wrong for a probe where the output *is* the result and a
    non-zero status is an answer.

    Returns the status and stdout+stderr combined -- combined because the tools
    worth probing are inconsistent about which stream they report on (`nvidia-smi`
    and `ldd` both use stderr for the interesting failures).
    """
    app = application()
    if app is None:
        raise RuntimeError('apptainer/singularity not detected!')
    cmd = [app, 'exec']
    if enable_nv:
        cmd.append('--nv')
    if overlay is not None:
        cmd.extend(['--overlay', str(overlay)])
    cmd.extend([str(container), 'sh', '-c', script])
    logging.getLogger(__name__).debug(f'probing: \'{" ".join(cmd)}\'')
    proc = sp.run(cmd, capture_output=True, text=True,
                  timeout=_PROBE_TIMEOUT_S)
    return proc.returncode, (proc.stdout or '') + (proc.stderr or '')


def cuda_sonames(ldd_output: str) -> List[str]:
    """The CUDA sonames an `ldd` listing mentions, deduplicated and sorted."""
    return sorted(set(_CUDA_SONAME.findall(ldd_output)))


def gpu_report(device: Optional[str], linkage: Optional[Sequence[str]],
               binary: str = GPU_PROBE_BINARY) -> Tuple[int, str]:
    """Turn a GPU probe's two findings into one log level and one line.

    `device` is what `nvidia-smi` saw inside the container (None: nothing), and
    `linkage` the CUDA sonames `binary` resolves -- empty meaning it resolves none,
    None that the question could not be put. The two are separate because they fail
    for opposite reasons and take opposite fixes: no device is a submitter or node
    problem, no linkage is the wrong image.

    Split from the probe so the interpretation can be tested without a container.
    """
    if device is None:
        return (logging.WARNING,
                'gpu: no CUDA device visible inside the container despite '
                '--nv; this stage will run on CPU')
    if linkage is None:
        return (logging.INFO,
                f'gpu: {device}; could not determine whether {binary} links '
                f'CUDA')
    if not linkage:
        return (logging.WARNING,
                f'gpu: {device} is visible, but {binary} links no CUDA '
                f'runtime -- this image is a CPU-only build whatever its name '
                f'says, and this stage will run on CPU at several times its '
                f'sized wall time')
    return (logging.INFO,
            f'gpu: {device}; {binary} links {", ".join(linkage)}')


def log_gpu_context(container, overlay, logger) -> None:
    """Log, in one line, whether a GPU stage is actually going to get a GPU.

    Written after a batch of twelve reconstructions died on densify's wall clock: a
    CPU-only pgs-recon image had been saved under a `+cu128` name, and the only
    evidence was the *absence* of a CUDA banner, which is not something an operator
    reads a log looking for.

    Diagnostics only: a probe that cannot run, times out or throws leaves the line
    unlogged rather than taking the job with it.
    """
    # The device line is tagged rather than positional. apptainer writes its own
    # warnings to the stderr this captures ("WARNING: Could not find any nv
    # files...", which is itself a symptom worth keeping), and reading the first
    # non-empty line would report one of those as the GPU's name. `ldd` needs no
    # such guard: a warning cannot match a CUDA soname.
    try:
        _code, out = container_exec(
            'nvidia-smi --query-gpu=name,driver_version --format=csv,noheader'
            ' 2>/dev/null | head -1 | sed "s/^/DEVICE /"; '
            f'ldd "$(command -v {GPU_PROBE_BINARY} 2>/dev/null)" 2>/dev/null'
            ' | sed "s/^/LDD /"',
            container, overlay=overlay, enable_nv=True)
    except (OSError, RuntimeError, sp.SubprocessError) as exc:
        logger.info(f'gpu: not probed ({exc})')
        return

    lines = out.splitlines()
    device = next((line[len('DEVICE '):].strip() for line in lines
                   if line.startswith('DEVICE ') and line[len('DEVICE '):]
                   .strip()), None)
    if device:
        # "NVIDIA A100-SXM4-80GB, 550.54.15" -> "NVIDIA A100-SXM4-80GB
        # (driver 550.54.15)"
        name, _, driver = device.partition(',')
        device = f'{name.strip()} (driver {driver.strip()})' if driver.strip() \
            else name.strip()
    # No `ldd` output at all means the question could not be put -- the binary
    # is not on PATH, or the image has no `ldd` -- which is a different answer
    # from "it resolves no CUDA libraries", and `gpu_report` says so.
    ldd = '\n'.join(line for line in lines if line.startswith('LDD '))
    linkage = cuda_sonames(ldd) if ldd.strip() else None
    level, message = gpu_report(device, linkage)
    logger.log(level, message)


def exclusion_filter(exclude_list):
    if isinstance(exclude_list, str):
        exclude_list = [exclude_list]

    def f(record: logging.LogRecord):
        for e in exclude_list:
            if e in record.name:
                return False
        return True

    return f


def setup_logging(level=logging.INFO, exclude=None):
    msg_fmt = '[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s'
    dt_fmt = '%Y-%m-%d %H:%M:%S %Z'
    logging.basicConfig(level=level, format=msg_fmt, datefmt=dt_fmt)
    logging.getLogger().handlers[0].formatter.converter = time.gmtime

    if exclude is not None:
        logging.getLogger().handlers[0].addFilter(exclusion_filter(exclude))


def find_n(directory: Path, pattern, cnt=1) -> Tuple[
    Union[Path, List[Path], None], Optional[str]]:
    # Hidden names are excluded: `Path.glob` matches them where `glob.glob` and
    # the shell do not, and a macOS-staged copy carries an AppleDouble `._x.tif`
    # beside every `x.tif`, which doubles every count here.
    f = [q for q in directory.glob(pattern) if not q.name.startswith('.')]
    if len(f) != cnt:
        msg = f"Found {len(f)} file(s) matching pattern '{pattern}'"
        if len(f):
            msg += f': {f}'
        return None, msg
    if cnt == 1:
        f = f[0]
    return f, None


def require_n(directory: Path, pattern, cnt=1, logger=None):
    """`find_n`, but a miss is fatal -- which is what every caller wants.

    Every stage script looks up its inputs by glob and cannot continue without
    them, so each call was the same four lines: unpack the pair, log the message
    `find_n` composed, exit 1. This does that, and returns the path (or list of
    `cnt` paths) directly.
    """
    found, msg = find_n(directory, pattern, cnt)
    if found is None:
        (logger or logging.getLogger(__name__)).error(msg)
        sys.exit(1)
    return found


def publish(working_dir: Path, processed_dir: Path, logger,
            exclude: Sequence[str] = ()) -> None:
    """Move a finished dataset to its processed dir, then drop the working dir.

    The last two steps of every stage job. `exclude` is passed to rsync for
    working-directory bookkeeping that is no part of the dataset (recon's step
    markers); excluding rather than deleting first means a publish that is itself
    interrupted can be retried with the stage's resume guards still standing, which
    is also what the `exists()` check protects.
    """
    with step(logger, 'copying results to processed directory'):
        processed_dir.mkdir(exist_ok=True, parents=True)
        excludes = [a for e in exclude for a in ('--exclude', e)]
        local_run(['rsync', '-a', '--remove-source-files', *excludes,
                   str(working_dir) + '/', str(processed_dir) + '/'])

    if working_dir.exists():
        with step(logger, 'removing working directory'):
            shutil.rmtree(working_dir)


def save_config_file(path, pipeline_batch):
    with open(path, 'w', newline='') as jsonfile:
        json.dump(pipeline_batch, jsonfile)


def load_config_file(path):
    with open(path, newline='') as jsonfile:
        data = json.load(jsonfile)
    return data
