"""Exercise the per-stage scrontab wrappers without a Slurm installation."""
import json
import os
from pathlib import Path
import subprocess

import pytest


PIPELINE = Path(__file__).resolve().parents[1] / 'pipeline'


@pytest.mark.parametrize('stage', ['recon', 'reg', 'spectral', 'web'])
@pytest.mark.parametrize('client_env', [
    {'SLURM_CONF_SERVER': 'controller.example:6817'},
    {'SLURM_CONF': '/etc/slurm/local.conf'},
    {},
])
def test_dispatch_preserves_only_slurm_client_settings(tmp_path, stage, client_env):
    pipeline = tmp_path / 'pipeline'
    pipeline.mkdir()
    (pipeline / f'{stage}_autoqueue.py').write_text(
        "import json, os\n"
        "print(json.dumps({k: v for k, v in os.environ.items() "
        "if k.startswith(('SLURM_', 'SBATCH_'))}))\n"
    )
    venv_bin = tmp_path / 'venv' / 'bin'
    venv_bin.mkdir(parents=True)
    (venv_bin / 'activate').touch()

    result = subprocess.run(
        ['bash', str(PIPELINE / f'{stage}_dispatch.sh')],
        env={'PATH': os.environ['PATH'], f'{stage.upper()}_REPO': str(tmp_path),
             'SLURM_JOB_ID': '23', 'SBATCH_PARTITION': 'old', **client_env},
        check=True, capture_output=True, text=True,
    )
    assert json.loads(result.stdout.splitlines()[-1]) == client_env
