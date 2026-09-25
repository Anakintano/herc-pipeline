"""Tests for the frozen cluster profile and the layout derived from it.

A profile is a *value*: `cluster.load_profile()` reads one out of the TOML
config, resolves every path and default into it, and hands back something that
cannot subsequently be re-pointed at another cluster. `common.Layout` derives
this pipeline's absolute directories from one on access rather than copying them
into constants.

That shape exists to close a specific bug. The paths used to be module-level
constants in `common`, derived at *that module's* import from a mutable "active
profile" in `cluster`. Every driver then honoured `--cluster` by re-populating
the mutable half in `main()` -- long after the constants had been computed. So
`submit_uber_pipeline.py --cluster ecc` queued jobs on ecc's accounts and
partitions that read and wrote lcc's filesystem, and resolved containers out of
lcc's project directory. Nothing errored.

These tests pin the properties that make that unrepresentable rather than merely
fixed: two profiles coexist without interfering, a profile can't be mutated, the
optional keys are resolved by the loader rather than by each consumer, and
`export_cluster()` -- the one deliberate side effect, and the only channel a
submitter has to tell its stage jobs which cluster they are on -- actually
writes `$EL_CLUSTER`.

`cluster` is stdlib-only (tomllib/tomli), so unlike the other pipeline suites
this one needs no extras for most of its cases; the subprocess test does, and
skips on its own.
"""
import dataclasses
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

import cluster

pytestmark = pytest.mark.pipeline

REPO_ROOT = Path(__file__).resolve().parent.parent
PIPELINE_DIR = REPO_ROOT / 'pipeline'


@pytest.fixture(autouse=True)
def no_ambient_cluster(monkeypatch):
    """Resolve from arguments and config only.

    `$EL_CLUSTER` is set in a real deployment's shell, and `export_cluster()`
    writes it -- so without this a test would pass or fail depending on what
    ran before it and on who is running the suite.
    """
    monkeypatch.delenv('EL_CLUSTER', raising=False)


# --- two profiles, no shared state -----------------------------------------


def test_two_profiles_have_two_layouts_and_do_not_interfere():
    """The assertion the previous design could not satisfy.

    Under module-globals-plus-`set_active()`, loading the second profile
    re-pointed the first: there was only ever one active cluster in a process,
    and `common`'s path constants had already snapshotted whichever it was at
    import.
    """
    from common import Layout

    lcc, ecc = cluster.load_profile('lcc'), cluster.load_profile('ecc')
    lcc_layout, ecc_layout = Layout(lcc), Layout(ecc)

    assert lcc_layout.data_dir != ecc_layout.data_dir
    assert lcc.containers_dir != ecc.containers_dir
    assert lcc.cpu_partition != ecc.cpu_partition

    # Loading ecc (and building its layout) did not move lcc's.
    assert lcc_layout.data_dir == Layout(cluster.load_profile('lcc')).data_dir
    assert lcc.name == 'lcc'


def test_the_layout_derives_every_absolute_path_from_the_profiles_scratch_root():
    from common import Layout

    layout = Layout(dataclasses.replace(cluster.load_profile('lcc'),
                                        scratch_dir=Path('/scratch/proj')))
    assert layout.data_dir == Path('/scratch/proj/herculaneum')
    assert layout.working_dir == Path('/scratch/proj/herculaneum-processing')
    assert layout.log_dir == layout.working_dir / 'logs'
    assert layout.shared_dir == layout.working_dir / 'shared'
    assert layout.processed_dir('PGS') == \
        Path('/scratch/proj/herculaneum/Processed/PGS')


# --- precedence -------------------------------------------------------------


def test_an_explicit_name_beats_the_environment(monkeypatch):
    # This is the whole point of `--cluster`, and the half that used to reach
    # the Slurm values but not the paths.
    monkeypatch.setenv('EL_CLUSTER', 'lcc')
    assert cluster.load_profile('ecc').name == 'ecc'


def test_the_environment_beats_the_configs_active_key(monkeypatch):
    monkeypatch.setenv('EL_CLUSTER', 'ecc')
    assert cluster.load_profile().name == 'ecc'


def test_no_cluster_at_all_says_how_to_choose_one(monkeypatch):
    # The operator-facing message: it names all three ways in, so keep it.
    monkeypatch.setattr(cluster, '_load_toml',
                        lambda path: {'clusters': {'lcc': {}}})
    with pytest.raises(RuntimeError, match='--cluster'):
        cluster.load_profile()


def test_an_unknown_cluster_lists_the_ones_that_exist(monkeypatch):
    # Stubbed like the test above: read from the real config this fails on any
    # machine with an extra profile defined (an `ecc-test` sandbox, say).
    monkeypatch.setattr(cluster, '_load_toml',
                        lambda path: {'clusters': {'ecc': {}, 'lcc': {}}})
    with pytest.raises(RuntimeError, match='Available profiles: ecc, lcc'):
        cluster.load_profile('nope')


# --- resolved, not optional -------------------------------------------------


def _profile_with(monkeypatch, **keys):
    """Load a profile from a one-cluster config built from `keys`."""
    base = {'scratch_dir': '/scratch/proj', 'project_dir': '/project/proj',
            'cpu_account': 'cpu-acct', 'gpu_account': 'gpu-acct',
            'cpu_partition': 'cpu-part', 'gpu_partition': 'gpu-part',
            'gpu_gres': 'gpu:1', 'apptainer_modules': ['mod/1.0']}
    config = {'clusters': {'test': {**base, **keys}}}
    monkeypatch.setattr(cluster, '_load_toml', lambda path: config)
    return cluster.load_profile('test')


def test_the_project_subdirs_default_beneath_the_project_root(monkeypatch):
    # No consumer re-implements this fallback -- `_project_subdir` used to live
    # in `common`, so anything reading the raw override had to know about it.
    profile = _profile_with(monkeypatch)
    assert profile.containers_dir == Path('/project/proj/containers')
    assert profile.configs_dir == Path('/project/proj/herc-configs')


def test_an_override_relocates_a_project_subdir_and_expands_env_vars(
        monkeypatch):
    monkeypatch.setenv('CONTAINER_STORE', '/shared/sif')
    profile = _profile_with(monkeypatch,
                            containers_dir='$CONTAINER_STORE/herc',
                            configs_dir='~/herc-configs')
    assert profile.containers_dir == Path('/shared/sif/herc')
    assert profile.configs_dir == Path.home() / 'herc-configs'


def test_an_unset_overlay_dir_stays_the_jobs_working_directory(monkeypatch):
    # `Path()`, not a project subdir: an existing deployment has no such key and
    # must keep resolving overlays beside the directory it submits from.
    assert _profile_with(monkeypatch).overlay_dir == Path()
    assert _profile_with(monkeypatch, overlay_dir='/opt/overlays').overlay_dir \
        == Path('/opt/overlays')


def test_the_globus_endpoints_fall_back_to_the_shared_defaults(monkeypatch):
    profile = _profile_with(monkeypatch)
    assert profile.cluster_endpoint == 'herc-cluster'
    assert profile.archive_endpoint == 'herc-archive'
    named = _profile_with(monkeypatch, cluster_endpoint='other-cluster')
    assert named.cluster_endpoint == 'other-cluster'
    assert named.archive_endpoint == 'herc-archive'


def test_staging_reads_from_the_archive_unless_told_otherwise(monkeypatch):
    # A sandbox archives to its own tree but must still read raw data from the
    # real one, or staging looks for it in an empty collection.
    assert _profile_with(monkeypatch).stage_endpoint == 'herc-archive'
    assert _profile_with(monkeypatch,
                         archive_endpoint='other-archive').stage_endpoint \
        == 'other-archive'
    split = _profile_with(monkeypatch, archive_endpoint='sandbox-archive',
                          stage_endpoint='herc-archive')
    assert split.archive_endpoint == 'sandbox-archive'
    assert split.stage_endpoint == 'herc-archive'


def test_a_missing_required_key_names_what_is_missing(monkeypatch):
    config = {'clusters': {'test': {'scratch_dir': '/s'}}}
    monkeypatch.setattr(cluster, '_load_toml', lambda path: config)
    with pytest.raises(RuntimeError, match='missing required keys'):
        cluster.load_profile('test')


# --- frozenness -------------------------------------------------------------


def test_a_profile_cannot_be_reassigned():
    profile = cluster.load_profile('lcc')
    with pytest.raises(dataclasses.FrozenInstanceError):
        profile.scratch_dir = Path('/somewhere/else')


def test_apptainer_modules_is_a_tuple():
    # A frozen value holding a list is only shallowly frozen: `.append()` on it
    # would mutate a profile two callers share.
    assert isinstance(cluster.load_profile('lcc').apptainer_modules, tuple)


def test_a_layout_cannot_be_repointed_at_another_profile():
    from common import Layout

    layout = Layout(cluster.load_profile('lcc'))
    with pytest.raises(dataclasses.FrozenInstanceError):
        layout.profile = cluster.load_profile('ecc')


# --- the export contract ----------------------------------------------------


def test_loading_a_profile_has_no_side_effects(monkeypatch):
    # So a tool can resolve a profile just to print it. It is also what lets
    # `export_cluster()` be the single, greppable statement of the rule below.
    monkeypatch.setenv('EL_CLUSTER', 'lcc')
    cluster.load_profile('ecc')
    assert os.environ['EL_CLUSTER'] == 'lcc'


def test_export_cluster_pins_the_resolved_name_for_the_stage_jobs():
    # `sbatch --export=ALL` forwards this, and it is the *only* channel telling
    # a stage job which cluster it is on -- the jobs take no --cluster. Dropping
    # it fails silently: the jobs run against the config's `active` cluster.
    profile = cluster.load_profile('ecc')
    cluster.export_cluster(profile)
    assert os.environ['EL_CLUSTER'] == 'ecc'
    # And a job resolving from that environment gets the same cluster back.
    assert cluster.load_profile().name == 'ecc'


# --- the regression itself --------------------------------------------------


# Deliberately a subprocess. The bug was an import-order bug -- `common`
# computed its path constants when it was first imported -- so a test in a
# process that has already imported `common` cannot observe the staleness at
# all, whatever it asserts afterwards.
#
# The probe queues a real pipeline against a stubbed scheduler, in the order a
# driver runs: import the submitter (pulling in `common`, `pipeline_recon` and
# everything below them) while the environment names lcc, and only *then*
# resolve ecc, as `main()` does with `--cluster`. Every sbatch argument list it
# produces is printed for the assertions below.
#
# `--dry-run` would have been the tidier driver, per the plan, but it isn't
# reachable from a test: a submitter connects to hercdb and prompts for a tray
# before it queues anything, dry run or not.
_IMPORT_ORDER_PROBE = textwrap.dedent("""
    import sys
    sys.path.insert(0, sys.argv[1])

    # First, with $EL_CLUSTER naming lcc. This is the import that used to
    # freeze the paths for the rest of the process.
    import submit_uber_pipeline as uber
    import cluster
    from common import Layout

    calls = []

    def fake_sbatch(args):
        calls.append(list(args))
        return str(1000 + len(calls)), None

    uber.sbatch = fake_sbatch
    uber.resolve_container = \\
        lambda name, containers_dir: containers_dir / (name + '-9.9.9.sif')
    uber._record_pipeline = lambda *a: None

    # Then --cluster, exactly as main() honours it.
    profile = cluster.load_profile('ecc')
    cluster.export_cluster(profile)
    layout = Layout(profile)
    layout.log_dir.mkdir(parents=True, exist_ok=True)
    layout.shared_dir.mkdir(parents=True, exist_ok=True)

    uber.queue_pipeline(
        pipeline_name='PHerc0037Cr02', object_name='PHerc0037',
        pgs={'path': 'raw_pgs', 'complete': 'True'},
        spec={'path': 'raw_spec', 'complete': 'True'},
        group_title='P.Herc. 37', item_title='Cr. 2',
        uber_job_id='uber-probe', record=False, layout=layout)

    for args in calls:
        print(' '.join(str(a) for a in args))
""")


def test_a_cluster_chosen_after_import_reaches_the_queued_jobs_paths(tmp_path):
    """`--cluster ecc` must move the *paths*, not just the accounts.

    The half that worked reached the Slurm values, because the submitter read
    those off the `cluster` module late. The half that didn't is everything
    here: a job queued on ecc's partitions that reads and writes lcc's
    filesystem fails hours later, or -- worse -- succeeds against the wrong tree.
    """
    pytest.importorskip('prompt_toolkit',
                        reason='pipeline dependencies not installed')
    pytest.importorskip('educelab.hpc',
                        reason='pipeline dependencies not installed')

    probe = tmp_path / 'probe.py'
    probe.write_text(_IMPORT_ORDER_PROBE)
    # The reg stage refuses to queue without a deployed camera file, and the
    # point here is the paths, not the deployment: give the cluster the probe
    # actually picks one.
    ecc_configs = tmp_path / 'director_educelabstaff' / 'herc-configs'
    ecc_configs.mkdir(parents=True, exist_ok=True)
    (ecc_configs / 'spectral_camera.txt').write_text('fx 21700.2\n')
    # Both profiles' roots land under tmp_path, so the job dirs are writable and
    # the two clusters still differ by the subdirectory each profile names.
    env = {**os.environ, 'EL_CLUSTER': 'lcc',
           'PSCRATCH': str(tmp_path), 'PROJECT': str(tmp_path)}
    out = subprocess.run([sys.executable, str(probe), str(PIPELINE_DIR)],
                         capture_output=True, text=True, env=env,
                         cwd=str(REPO_ROOT))
    assert out.returncode == 0, out.stderr
    queued = out.stdout

    ecc, lcc = cluster.load_profile('ecc'), cluster.load_profile('lcc')
    ecc_scratch, lcc_scratch = 'cpa232_pherc', 'seales_uksr'
    assert ecc_scratch in str(ecc.scratch_dir)      # guards the two markers
    assert lcc_scratch in str(lcc.scratch_dir)      # against a profile edit

    # Not one path anywhere in the batch belongs to the cluster we didn't pick.
    assert lcc_scratch not in queued
    assert ecc.cpu_account in queued                # the half that always worked
    # ...and the half that didn't: inputs, outputs and the log destination.
    assert f'--output={tmp_path}/{ecc_scratch}/herculaneum-processing/logs' \
        in queued
    assert f'--processed-root {tmp_path}/{ecc_scratch}/herculaneum/Processed' \
        in queued
    assert f'-i {tmp_path}/{ecc_scratch}/herculaneum/Dailies' in queued
    # Containers come from ecc's project dir, not lcc's.
    assert f'{tmp_path}/director_educelabstaff/containers' in queued
