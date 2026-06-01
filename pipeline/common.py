from __future__ import print_function

import json
import logging
import os
import subprocess as sp
import sys
import time
from datetime import timedelta as td
from pathlib import Path
from typing import List, Tuple, Union, Optional

PROJECT = Path(os.environ.get('PROJECT', '')) / 'seales_uksr'
PSCRATCH = Path(os.environ.get('PSCRATCH', '')) / 'seales_uksr'
SCRATCH = Path(os.environ.get('SCRATCH', ''))
SLURM_JOB_ID = os.environ.get('SLURM_JOB_ID', 'n/a')
SLURM_NODE_NAME = os.environ.get('SLURMD_NODENAME', 'n/a')
UBER_JOB_ID = os.environ.get('UBER_JOB_ID', None)

REL_PROCESSED_DIR = Path('Processed')
REL_PROCESSED_DIR_PGS = REL_PROCESSED_DIR / 'PGS'
REL_PROCESSED_DIR_SPEC = REL_PROCESSED_DIR / 'Spectral'
REL_PROCESSED_DIR_REG = REL_PROCESSED_DIR / 'Registration'
REL_PROCESSED_DIR_WEB = REL_PROCESSED_DIR / 'Web'

DATA_DIR = PSCRATCH / 'herculaneum'
WORKING_DIR = PSCRATCH / 'herculaneum-processing'
LOG_DIR = WORKING_DIR / 'logs'
SHARED_DIR = WORKING_DIR / 'shared'
PROCESSED_DIR = DATA_DIR / REL_PROCESSED_DIR
PROCESSED_DIR_PGS = DATA_DIR / REL_PROCESSED_DIR_PGS
PROCESSED_DIR_SPEC = DATA_DIR / REL_PROCESSED_DIR_SPEC
PROCESSED_DIR_REG = DATA_DIR / REL_PROCESSED_DIR_REG
PROCESSED_DIR_WEB = DATA_DIR / REL_PROCESSED_DIR_WEB
CONTAINERS_DIR = PROJECT / 'containers'
OVERLAY_DIR = Path()

CPU_ACCOUNT = 'col_seales_uksr'
GPU_ACCOUNT = 'gol_seales_uksr'

CPU_PARTITION = 'CAL48M192_L'
GPU_PARTITION = 'V4V32_SKY32M192_L'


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


def module(command, *arguments):
    """For loading lmod modules, e.g. 'module load ccs/singularity'"""
    proc = sp.Popen(
        ['/opt/ohpc/admin/lmod/lmod/libexec/lmod', 'python', command] + list(
            arguments), stdout=sp.PIPE, stderr=sp.PIPE)
    stdout, stderr = proc.communicate()
    err_out = sys.stderr
    if os.environ.get('LMOD_REDIRECT', 'yes') != 'no':
        err_out = sys.stdout

    print(stderr.decode(), file=err_out)
    exec(stdout.decode())


def timedelta_str(delta: td):
    days = delta.days
    hours, rem = divmod(delta.seconds, 3600)
    mins, secs = divmod(rem, 60)
    has_days = days > 0
    has_hours = has_days or hours > 0
    has_mins = has_hours or mins > 0

    dur_str = f'{secs}s'
    dur_str = f'{mins}m{dur_str}' if has_mins else dur_str
    dur_str = f'{hours}h{dur_str}' if has_hours else dur_str
    dur_str = f'{days}d{dur_str}' if has_days else dur_str
    return dur_str


def run(cmd: List[str], *a, **k):
    logger = logging.getLogger('pipeline-common')
    logger.debug(f'running command: \'{" ".join(cmd)}\'')
    try:
        return sp.run(cmd, check=True)
    except sp.SubprocessError as e:
        logger.exception('run failed', exc_info=e)
        sys.exit(f'{e.args}')


def sbatch(args: List[str], parsable=True):
    logger = logging.getLogger('pipeline-common')
    cmd = ['sbatch']
    if parsable:
        cmd.append('--parsable')
    cmd.extend(args)
    logger.debug(f'running command: \'{" ".join(cmd)}\'')
    try:
        res = sp.run(cmd, check=True, capture_output=True)
    except sp.CalledProcessError as e:
        logger.debug('stdout:\n%s', e.stdout.decode())
        logger.debug('stderr:\n%s', e.stderr.decode())
        logger.exception('run failed', exc_info=e)
        sys.exit(e.returncode)
    except sp.SubprocessError as e:
        logger.exception('sbatch failed', exc_info=e)
        sys.exit(f'{e.args}')
    if parsable:
        return res.stdout.decode().strip(), res.stderr.decode().strip()
    else:
        return res.stdout.decode(), res.stderr.decode()


def singularity_run(args: List[str], container, overlay=None, enable_nv=False, *a, **k):
    logger = logging.getLogger('pipeline-common')
    cmd = ['singularity', 'run']
    if overlay is not None:
        cmd.extend(['--overlay', str(overlay)])
    if enable_nv:
        cmd.append('--nv')
    cmd.append(str(container))
    cmd.extend(args)
    logger.debug(f'running command: \'{" ".join(cmd)}\'')
    try:
        sp.run(cmd, check=True)
    except sp.SubprocessError as e:
        logger.exception('singularity run failed', exc_info=e)
        sys.exit(f'{e.args}')


def find_n(directory: Path, pattern, cnt=1) -> Tuple[
    Union[Path, List[Path], None], Optional[str]]:
    f = list(directory.glob(pattern))
    if len(f) != cnt:
        msg = f"Found {len(f)} file(s) matching pattern '{pattern}'"
        if len(f):
            msg += f': {f}'
        return None, msg
    if cnt == 1:
        f = f[0]
    return f, None


def save_config_file(path, pipeline_batch):
    with open(path, 'w', newline='') as jsonfile:
        json.dump(pipeline_batch, jsonfile)


def load_config_file(path):
    with open(path, newline='') as jsonfile:
        data = json.load(jsonfile)
    return data
