"""Shared pytest configuration for the acquisition-workflow test suite.

Home to `FakeSbatch` and `make_layout`, shared by the submitter test
modules. Nothing here imports the pipeline modules at module scope, so this file
stays importable when the pipeline extra isn't installed.
"""

from pathlib import Path

import pytest

# Job-name prefix the submitter fixtures queue under (`uber_job_id='uber-test'`).
UBER_JOB_ID = 'uber-test'


class FakeSbatch:
    """Stands in for `sbatch`, recording each submission and issuing an id.

    Returns the `(job_id, _)` pair the real one does, which is what
    `StageQueue.submit` unpacks. Shared so the two submitter suites cannot
    disagree about that signature -- note this is the *sbatch* seam; the
    `submit` callable `submit_recon_chain` takes returns a bare id, and
    test_recon_planner fakes that one separately.
    """

    def __init__(self):
        self.calls = []

    def __call__(self, args):
        self.calls.append(list(args))
        return f'{1000 + len(self.calls)}', None

    def by_job_name(self, suffix):
        for args in self.calls:
            if f'--job-name={UBER_JOB_ID}-{suffix}' in args:
                return args
        raise AssertionError(f'no job submitted for {suffix}: {self.calls}')

    def job_names(self):
        return [a.removeprefix(f'--job-name={UBER_JOB_ID}-')
                for args in self.calls for a in args
                if a.startswith('--job-name=')]


def requests_gpu(args):
    """Whether sbatch args ask for a GPU. A transfer job's `--gres=<name>:0`
    is an explicit request for none, so it doesn't count."""
    return any(a.startswith('--gres') and not a.endswith(':0') for a in args)


def make_layout(scratch_dir, name='lcc'):
    """A `common.Layout` over a real cluster profile rooted at `scratch_dir`.

    The submitters take a `Layout` rather than reading module constants, so the
    tests hand them one pointed at tmp_path -- which is also what makes the
    per-pipeline id log land somewhere writable (the shared dir is created
    here, as `main()` does for a real run).

    Built with `dataclasses.replace` off a shipped profile rather than by
    filling in fourteen fields: a new required field on `ClusterProfile` then
    shows up as a real cluster's value instead of breaking every fixture.

    The configs dir is pointed at `scratch_dir` and given the files a deployed
    cluster has: the shipped profile names a path on the real cluster, and the
    submitters refuse to queue a registration without `spectral_camera.txt`
    there. `test_registration_submitter.deploy_camera()` writes to the same
    directory, so it can still take the file away again.

    Imported lazily, like everything else here, so this module stays importable
    without the pipeline extra.
    """
    from dataclasses import replace

    import cluster
    from common import Layout

    configs = Path(scratch_dir) / 'herc-configs'
    configs.mkdir(parents=True, exist_ok=True)
    (configs / 'spectral_camera.txt').write_text('fx 21700.2\n')
    layout = Layout(replace(cluster.load_profile(name), scratch_dir=scratch_dir,
                            configs_dir=configs))
    layout.shared_dir.mkdir(parents=True, exist_ok=True)
    return layout

try:
    from prompt_toolkit.application import create_app_session
except ImportError:  # pragma: no cover - prompt_toolkit is a pipeline extra
    create_app_session = None


@pytest.fixture(autouse=True)
def fresh_prompt_toolkit_session():
    """Give each test its own prompt_toolkit AppSession.

    `print_formatted_text` (which the submit scripts use for every coloured
    warning and error) resolves its output through a process-global AppSession
    that caches an Output object bound to whatever `sys.stdout` was when it was
    first touched. pytest swaps stdout per test and closes the old one, so the
    first test to print through prompt_toolkit poisons every later one in the
    same process with `ValueError: I/O operation on closed file` -- a failure
    that only appears when the suite runs together, and in whichever test
    happens to come next rather than the one at fault.

    Scoping the session to the test makes the cache per-test too.
    """
    if create_app_session is None:
        yield
        return
    with create_app_session():
        yield


class FakeBackend:
    """The four hercdb calls a submitter's `main()` and `_record_pipeline()` make.

    `ok=False` makes every write miss the way the real backends do when an
    artifact UUID or an input dataset isn't there: returning None rather than
    raising, which `_record_pipeline()` turns into a warning and nothing else.

    Shared so the two submitter suites agree about that signature -- it is a
    hercdb-backend contract, and a change to it must break both at once rather
    than leaving one suite testing against a shape nothing implements. `version`
    is keyword-only in practice and defaults to None so a caller predating it
    still matches, which is exactly how hercdb>=0.3.8 takes it; the same goes
    for `output_dataset_uuid` from 0.3.9.
    """

    def __init__(self, ok=True):
        self.ok = ok
        self.pipelines = []
        self.pipeline_versions = []
        self.processes = []
        self.process_uuids = []

    def check(self):
        return True

    def initialize_pipeline(self, uber_job_id, artifact_uuid, start_iso,
                            version=None):
        self.pipelines.append(uber_job_id)
        self.pipeline_versions.append(version)
        return uber_job_id if self.ok else None

    def initialize_process(self, uber_job_id, proc_type, inputs, output,
                           slurm_id, start_iso, output_dataset_uuid=None):
        self.processes.append((uber_job_id, proc_type, slurm_id))
        self.process_uuids.append(output_dataset_uuid)
        return proc_type if self.ok else None


class FakeGlobusConfig:
    """Stands in for educelab-globus's config module: just the endpoint list.

    Needed wherever a test drives the Globus login seam, since the real one
    reads the operator's own config file.
    """

    @staticmethod
    def endpoint_uuids():
        return ['endpoint-uuid']
