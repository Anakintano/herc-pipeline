"""Tests that every pipeline's dataset record carries the shared pipeline version.

`software.pipeline.version` is what splits a corpus by output without reading
each record's git commit, so it is only worth anything if *every* pipeline
writes it. One builder (`metadata.initial_metadata`) puts it there, and these
tests are what keep a pipeline from quietly growing a record of its own.

`metadata.py` is pure stdlib and the rest is read as source, so these need none
of the pipeline extras.
"""
import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.pipeline

import metadata as pipeline_meta

PIPELINE_DIR = Path(__file__).resolve().parents[1] / 'pipeline'

# The pipelines that produce a processed dataset, and so must be found writing a
# record below. Named rather than discovered so the scan cannot pass by finding
# nothing -- a renamed module is then a failure here instead of silence.
RECORD_WRITERS = {'pipeline_recon', 'pipeline_spectral',
                  'pipeline_registration', 'pipeline_webify'}


def called_names(tree: ast.Module) -> set:
    """Every function name called in the module, attribute calls by their attr."""
    names = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Attribute):
            names.add(func.attr)
        elif isinstance(func, ast.Name):
            names.add(func.id)
    return names


@pytest.fixture(scope='module')
def pipeline_calls():
    return {path.stem: called_names(ast.parse(path.read_text()))
            for path in sorted(PIPELINE_DIR.glob('pipeline_*.py'))}


def test_every_record_carries_the_shared_pipeline_version():
    # One version across the pipelines, bumped when a change alters what they
    # produce: it is what splits a corpus by output, which the git commit is too
    # exact to answer. A record without it predates the field and is 2.0.0.
    record = pipeline_meta.initial_metadata(
        dataset_type='pgs_processed', pipeline_name='pipeline_recon',
        parents=[], sample={}, containers=[], processing_params={},
        invocation_argv=['pipeline_recon.py'], invocation_explicit=[],
        overrides=[], slurm_job_id='1', slurm_node='node1', uber_job_id=None)

    assert record['software']['pipeline']['version'] == '2.1.0'
    assert record['schema_version'] == pipeline_meta.SCHEMA_VERSION


def test_every_pipeline_that_writes_a_record_builds_it_here(pipeline_calls):
    # The version reaches a dataset only via initial_metadata. A pipeline that
    # writes a record without it would ship one missing the field entirely.
    writers = {name for name, calls in pipeline_calls.items()
               if 'write_metadata' in calls}
    assert RECORD_WRITERS <= writers

    hand_rolled = sorted(name for name in writers
                         if 'initial_metadata' not in pipeline_calls[name])
    assert hand_rolled == []


def test_no_pipeline_assembles_a_software_block_of_its_own(pipeline_calls):
    # The subtler version of the above: a record built here but then rewritten
    # in place would pass the call check and still lose the field.
    offenders = []
    for path in sorted(PIPELINE_DIR.glob('pipeline_*.py')):
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.Dict):
                continue
            keys = [k.value for k in node.keys
                    if isinstance(k, ast.Constant) and isinstance(k.value, str)]
            if 'software' in keys:
                offenders.append(f'{path.stem}:{node.lineno}')

    assert offenders == []


def test_the_pipelines_agree_on_one_version(pipeline_calls):
    # A pipeline defining its own PIPELINE_VERSION would be a second answer to
    # the question the field exists to answer.
    for path in sorted(PIPELINE_DIR.glob('pipeline_*.py')):
        assigned = {t.id for node in ast.walk(ast.parse(path.read_text()))
                    if isinstance(node, ast.Assign)
                    for t in node.targets if isinstance(t, ast.Name)}
        assert 'PIPELINE_VERSION' not in assigned, path.stem
