"""Tests for the archive sweep: when it re-queues, when it gives up, and what
the backfill counts as a dataset.

Skipped when the pipeline extra isn't installed.
"""
import argparse
import json
import os
import time
from datetime import datetime as dt, timedelta, timezone as tz

import pytest

pytestmark = pytest.mark.pipeline

from conftest import FakeSbatch, make_layout

try:
    import archive_sweep as sw
    import submit_uber_pipeline
    from submit_pipeline import write_archive_record
except ImportError as e:  # pragma: no cover - depends on the installed extras
    pytest.skip(f'pipeline dependencies not installed: {e}',
                allow_module_level=True)

NOW = dt(2026, 10, 7, 12, tzinfo=tz.utc)
HOUR = timedelta(hours=1)
OUT = 'Processed/PHerc1/PGS/out_1'


def test_a_first_failure_is_requeued_at_once():
    assert sw.decide([], NOW, 3, HOUR) == 'requeue'


def test_a_recent_requeue_waits():
    assert sw.decide([NOW - HOUR / 2], NOW, 3, HOUR) == 'wait'


def test_it_gives_up_after_the_retry_limit():
    times = [NOW - 3 * HOUR, NOW - 2 * HOUR, NOW - HOUR * 1.5]
    assert sw.decide(times, NOW, 3, HOUR) == 'give-up'


def test_a_retry_reset_clears_the_history(tmp_path):
    path = tmp_path / 'ledger.jsonl'
    rows = [{'disposition': 'requeued', 'uber_job_id': 'uber-a',
             'time': NOW.isoformat()},
            {'disposition': 'gave-up', 'uber_job_id': 'uber-a',
             'time': NOW.isoformat()},
            {'disposition': 'retry-reset', 'uber_job_id': 'uber-a',
             'time': NOW.isoformat()},
            {'disposition': 'requeued', 'uber_job_id': 'uber-b',
             'time': NOW.isoformat()}]
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    history, gave_up = sw.requeue_history(path)
    assert history == {'uber-b': [NOW]}
    assert gave_up == set()


# --------------------------------------------------------------------------
# one tick
# --------------------------------------------------------------------------

class Backend:
    def __init__(self, stages):
        self.stages = stages

    def get_pipelines(self):
        return [{'pipeline_id': pid, 'status': 'archiving'}
                for pid in self.stages]

    def get_pipeline_stages(self, pid):
        return self.stages[pid]


def archiving(out=OUT):
    return [{'proc_type': 'PGS', 'status': 'archiving',
             'output_dataset_path': out, 'notes': 'archive attempt: exited 1'}]


@pytest.fixture
def tick(tmp_path, monkeypatch):
    layout = make_layout(tmp_path)
    layout.log_dir.mkdir(parents=True, exist_ok=True)
    fake = FakeSbatch()
    monkeypatch.setattr(submit_uber_pipeline, 'sbatch', fake)
    live = set()
    monkeypatch.setattr(sw, 'in_flight_pipeline_ids',
                        lambda include_stuck=False: live)

    def run(backend, **overrides):
        args = argparse.Namespace(retry=[], dry_run=False,
                                  max_retries=3, retry_spacing=0)
        vars(args).update(overrides)
        return sw.sweep(args, layout, backend)

    run.layout, run.fake, run.live = layout, fake, live
    return run


def test_an_archiving_pipeline_is_requeued_with_its_saved_command(tick):
    cmd = ['pipeline_transfer.py', '--report-archived', 'saved']
    write_archive_record(tick.layout.shared_dir, 'uber-test', proc_type='PGS',
                         label='Archive 3D reconstruction', out_path=OUT,
                         cmd=cmd)
    assert tick(Backend({'uber-test': archiving()})) == 0
    args = tick.fake.by_job_name('archive')
    assert args[-len(cmd):] == cmd
    assert (tick.layout.shared_dir / 'uber-test.id').read_text().strip()


def test_without_a_record_the_command_is_rebuilt_from_hercdb(tick):
    tick(Backend({'uber-test': archiving()}))
    args = tick.fake.by_job_name('archive')
    assert '--report-archived' in args
    assert args[args.index('--delete-after') + 1] == OUT
    assert args[-1] == OUT


def test_a_pipeline_still_in_squeue_is_left_alone(tick):
    tick.live.add('uber-test')
    tick(Backend({'uber-test': archiving()}))
    assert tick.fake.calls == []


def test_it_gives_up_once_then_stays_quiet(tick):
    backend = Backend({'uber-test': archiving()})
    for _ in range(3):
        assert tick(backend) == 0
    assert len(tick.fake.calls) == 3
    assert tick(backend) == 1           # newly given up: mail once
    assert tick(backend) == 0           # already reported
    assert len(tick.fake.calls) == 3
    stuck = (tick.layout.shared_dir / sw.NEEDS_ATTENTION_NAME).read_text()
    assert stuck.startswith('uber-test\tPGS\t' + OUT)


def test_a_retry_reset_requeues_a_pipeline_given_up_on(tick):
    backend = Backend({'uber-test': archiving()})
    for _ in range(4):
        tick(backend)
    tick(backend, retry=['uber-test'])
    assert len(tick.fake.calls) == 4


def test_a_dry_run_queues_and_records_nothing(tick):
    tick(Backend({'uber-test': archiving()}), dry_run=True)
    assert tick.fake.calls == []
    assert not (tick.layout.shared_dir / sw.LEDGER_NAME).exists()


# --------------------------------------------------------------------------
# backfill's idea of a dataset
# --------------------------------------------------------------------------

def test_dataset_dirs_are_found_at_each_root_s_depth(tmp_path):
    data = tmp_path / 'herculaneum'
    for rel in ('Processed/PHerc1/PGS/out_1', 'Dailies/20230222/ds_x',
                'Dailies/Spectral/20230301/spec_y'):
        (data / rel).mkdir(parents=True)
    old = time.time() - 2 * 86400
    for rel in ('Processed/PHerc1/PGS/out_1', 'Dailies/20230222/ds_x',
                'Dailies/Spectral/20230301/spec_y'):
        os.utime(data / rel, (old, old))
    found = [str(p) for p in sw.dataset_dirs(data, timedelta(hours=24))]
    assert found == ['Dailies/20230222/ds_x', 'Dailies/Spectral/20230301/spec_y',
                     'Processed/PHerc1/PGS/out_1']


def test_a_recently_modified_dataset_is_skipped(tmp_path):
    data = tmp_path / 'herculaneum'
    (data / 'Dailies/20230222/ds_x').mkdir(parents=True)
    assert sw.dataset_dirs(data, timedelta(hours=24)) == []
