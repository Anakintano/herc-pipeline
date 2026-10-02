"""Tests that a processed dataset's UUID is the one its submitter sent to hercdb.

The submitter mints the UUID, records it with `initialize_process`, and passes it
to the stage job as `--dataset-uuid`. These cover the job's half: the record takes
the UUID it is handed, and every pipeline hands it over. The submitters' half is
in their own suites.

`metadata.py` is pure stdlib and the pipelines are read as source, so these need
none of the pipeline extras.
"""
import argparse
import ast
import uuid
from pathlib import Path

import pytest

pytestmark = pytest.mark.pipeline

import metadata as pipeline_meta

PIPELINE_DIR = Path(__file__).resolve().parents[1] / 'pipeline'

# Named rather than discovered, as in test_pipeline_version.
RECORD_WRITERS = ('pipeline_recon', 'pipeline_spectral',
                  'pipeline_registration', 'pipeline_webify')


def record(**kwargs):
    return pipeline_meta.initial_metadata(
        dataset_type='pgs_processed', pipeline_name='pipeline_recon',
        parents=[], sample={}, containers=[], processing_params={},
        invocation_argv=['pipeline_recon.py'], invocation_explicit=[],
        overrides=[], slurm_job_id='1', slurm_node='node1', uber_job_id=None,
        **kwargs)


def test_a_record_takes_the_uuid_it_is_handed():
    given = pipeline_meta.new_dataset_uuid()
    assert record(dataset_uuid=given)['uuid'] == given


def test_a_standalone_run_mints_its_own():
    first, second = record()['uuid'], record()['uuid']
    assert uuid.UUID(first) and uuid.UUID(second)
    assert first != second


def test_the_arg_is_stored_in_canonical_form():
    # hercdb canonicalizes what it is sent, so metadata.json has to match it.
    parser = argparse.ArgumentParser()
    pipeline_meta.add_dataset_uuid_arg(parser)
    given = uuid.uuid4()
    args = parser.parse_args(['--dataset-uuid', given.hex.upper()])
    assert args.dataset_uuid == str(given)
    assert parser.parse_args([]).dataset_uuid is None


def test_a_malformed_uuid_is_refused_at_the_command_line():
    parser = argparse.ArgumentParser()
    pipeline_meta.add_dataset_uuid_arg(parser)
    with pytest.raises(SystemExit):
        parser.parse_args(['--dataset-uuid', 'not-a-uuid'])


@pytest.mark.parametrize('name', RECORD_WRITERS)
def test_every_pipeline_passes_its_dataset_uuid_through(name):
    # A pipeline that registers the flag but builds its record without it would
    # mint a second UUID, and hercdb and metadata.json would disagree silently.
    tree = ast.parse((PIPELINE_DIR / f'{name}.py').read_text())
    calls = [node for node in ast.walk(tree)
             if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute)
             and node.func.attr in ('initial_metadata', 'add_dataset_uuid_arg')]
    by_name = {c.func.attr: c for c in calls}
    assert 'add_dataset_uuid_arg' in by_name
    keywords = {k.arg for k in by_name['initial_metadata'].keywords}
    assert 'dataset_uuid' in keywords
