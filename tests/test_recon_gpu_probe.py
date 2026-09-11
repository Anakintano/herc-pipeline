"""Tests for the GPU probe's interpretation of what it found in a container.

This exists because of a batch of twelve reconstructions that died on densify's
one-hour wall clock: a CPU-only pgs-recon image had been saved under a `+cu128`
name, densify ran ~3x its sized time on CPU, and no stage log said anything at
all -- the only evidence was a CUDA banner that never printed. The probe turns
that absence into an assertion in the job header.

Only the interpretation is tested. The probe's other half runs `nvidia-smi` and
`ldd` inside an image on a GPU node, which no test here can reach; what *can* be
pinned down is that each of the four findings maps to the right level and says
the right thing, and in particular that "links no CUDA runtime" and "could not
tell" stay distinguishable -- they take opposite fixes.

Skipped when the pipeline extra isn't installed (CI installs only the copytool
and test extras), since the modules under test import educelab-hpc and friends.
"""
import logging

import pytest

pytestmark = pytest.mark.pipeline

try:
    import common
except ImportError as e:  # pragma: no cover - depends on the installed extras
    pytest.skip(f'pipeline dependencies not installed: {e}',
                allow_module_level=True)


# A real `ldd` listing from a CUDA build, trimmed to the lines that matter.
CUDA_LDD = """\
\tlinux-vdso.so.1 (0x00007ffd8bdfe000)
\tlibcudart.so.12 => /usr/local/cuda/lib64/libcudart.so.12 (0x00007f0a0)
\tlibcuda.so.1 => /lib/x86_64-linux-gnu/libcuda.so.1 (0x00007f0a1)
\tlibstdc++.so.6 => /lib/x86_64-linux-gnu/libstdc++.so.6 (0x00007f0a2)
\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x00007f0a3)
"""

# The same binary out of the CPU-only image that caused the incident: every
# dependency resolves, none of them CUDA.
CPU_LDD = """\
\tlinux-vdso.so.1 (0x00007ffd8bdfe000)
\tlibstdc++.so.6 => /lib/x86_64-linux-gnu/libstdc++.so.6 (0x00007f0a2)
\tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x00007f0a3)
"""


# --------------------------------------------------------------------------
# soname extraction
# --------------------------------------------------------------------------

def test_cuda_sonames_finds_runtime_and_driver():
    assert common.cuda_sonames(CUDA_LDD) == ['libcuda.so.1', 'libcudart.so.12']


def test_cuda_sonames_empty_for_a_cpu_only_build():
    assert common.cuda_sonames(CPU_LDD) == []


def test_cuda_sonames_deduplicates():
    """`ldd` names a soname twice -- once as the need, once as the path."""
    doubled = '\tlibcudart.so.12 => /usr/local/cuda/lib64/libcudart.so.12 (0x0)'
    assert common.cuda_sonames(doubled) == ['libcudart.so.12']


def test_cuda_sonames_ignores_lookalike_libraries():
    """`libcurl` shares five characters with `libcuda` and is not CUDA."""
    assert common.cuda_sonames(
        '\tlibcurl.so.4 => /lib/x86_64-linux-gnu/libcurl.so.4 (0x0)') == []


def test_cuda_sonames_counts_the_wider_cuda_stack():
    """`libcudnn` is CUDA linkage too, and answers the same question."""
    assert common.cuda_sonames(
        '\tlibcudnn.so.8 => /usr/local/cuda/lib64/libcudnn.so.8 (0x0)') == [
        'libcudnn.so.8']


# --------------------------------------------------------------------------
# interpretation
# --------------------------------------------------------------------------

def test_device_and_linkage_is_the_healthy_case():
    level, message = common.gpu_report('NVIDIA A100 (driver 550.54.15)',
                                       ['libcuda.so.1', 'libcudart.so.12'])
    assert level == logging.INFO
    assert 'NVIDIA A100' in message
    assert 'libcudart.so.12' in message


def test_no_device_warns_without_blaming_the_image():
    """No device is a submitter or node problem, not the wrong image."""
    level, message = common.gpu_report(None, ['libcudart.so.12'])
    assert level == logging.WARNING
    assert 'no CUDA device' in message
    assert 'CPU-only build' not in message


def test_device_but_no_linkage_names_the_image_and_the_cost():
    """The incident this was written for: right node, wrong image.

    The message has to say both halves -- that the image is CPU-only, and that
    the stage will therefore blow through a wall clock sized for a GPU -- since
    the failure an operator actually sees is the timeout, hours later.
    """
    level, message = common.gpu_report('NVIDIA A100 (driver 550.54.15)', [])
    assert level == logging.WARNING
    assert 'CPU-only build' in message
    assert 'wall time' in message
    assert common.GPU_PROBE_BINARY in message


def test_unanswerable_linkage_is_not_reported_as_a_cpu_image():
    """No `ldd` and no CUDA are different answers with different fixes.

    A missing binary or a container without `ldd` must not print the CPU-only
    warning: that would send an operator to re-pull a perfectly good image.
    """
    level, message = common.gpu_report('NVIDIA A100 (driver 550.54.15)', None)
    assert level == logging.INFO
    assert 'CPU-only' not in message
    assert 'could not determine' in message


def test_report_names_the_probed_binary():
    _level, message = common.gpu_report('NVIDIA A100', [], binary='RefineMesh')
    assert 'RefineMesh' in message


# --------------------------------------------------------------------------
# parsing what the container actually said
# --------------------------------------------------------------------------

class Recorder:
    """Collects (level, message) instead of logging them."""

    def __init__(self):
        self.records = []

    def log(self, level, message):
        self.records.append((level, message))

    def info(self, message):
        self.records.append((logging.INFO, message))

    @property
    def only(self):
        assert len(self.records) == 1, self.records
        return self.records[0]


def probe(monkeypatch, output, exc=None):
    """Drive `log_gpu_context` over one canned container transcript."""
    def fake_exec(_script, _container, overlay=None, enable_nv=False):
        assert enable_nv, 'the probe must ask for --nv or it proves nothing'
        if exc is not None:
            raise exc
        return 0, output

    monkeypatch.setattr(common, 'container_exec', fake_exec)
    logger = Recorder()
    common.log_gpu_context('pgs-recon.sif', None, logger)
    return logger.only


HEALTHY = """\
DEVICE NVIDIA A100-SXM4-80GB, 550.54.15
LDD \tlibcudart.so.12 => /usr/local/cuda/lib64/libcudart.so.12 (0x0)
LDD \tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x0)
"""


def test_parses_device_name_and_driver(monkeypatch):
    level, message = probe(monkeypatch, HEALTHY)
    assert level == logging.INFO
    assert 'NVIDIA A100-SXM4-80GB (driver 550.54.15)' in message
    assert 'libcudart.so.12' in message


def test_apptainer_warnings_are_not_mistaken_for_a_device(monkeypatch):
    """The regression the tagged output exists to prevent.

    apptainer writes to the same stderr the probe captures, so an untagged
    parse reports its warning text as the GPU's name -- a healthy-looking line
    for the exact situation the probe is meant to catch.
    """
    noisy = 'WARNING: Could not find any nv files on this host!\n' + HEALTHY
    _level, message = probe(monkeypatch, noisy)
    assert 'WARNING' not in message
    assert 'NVIDIA A100-SXM4-80GB' in message


def test_no_device_line_reports_no_device(monkeypatch):
    """`nvidia-smi` missing or finding nothing leaves the tag unprinted."""
    level, message = probe(
        monkeypatch,
        'LDD \tlibcudart.so.12 => /usr/local/cuda/lib64/libcudart.so.12 (0x0)')
    assert level == logging.WARNING
    assert 'no CUDA device' in message


def test_cpu_only_image_on_a_gpu_node(monkeypatch):
    """The incident, end to end: device present, no CUDA in the binary."""
    level, message = probe(monkeypatch, """\
DEVICE NVIDIA A100-SXM4-80GB, 550.54.15
LDD \tlibstdc++.so.6 => /lib/x86_64-linux-gnu/libstdc++.so.6 (0x0)
LDD \tlibc.so.6 => /lib/x86_64-linux-gnu/libc.so.6 (0x0)
""")
    assert level == logging.WARNING
    assert 'CPU-only build' in message


def test_no_ldd_output_is_unknown_not_cpu_only(monkeypatch):
    level, message = probe(monkeypatch,
                           'DEVICE NVIDIA A100-SXM4-80GB, 550.54.15\n')
    assert level == logging.INFO
    assert 'could not determine' in message


def test_device_without_a_driver_field_still_reports(monkeypatch):
    _level, message = probe(monkeypatch, 'DEVICE NVIDIA A100-SXM4-80GB\nLDD x')
    assert 'NVIDIA A100-SXM4-80GB' in message
    assert 'driver' not in message


def test_a_failed_probe_never_takes_the_job_down(monkeypatch):
    """Diagnostics must not be the reason a stage dies."""
    level, message = probe(monkeypatch, '',
                           exc=RuntimeError('apptainer not detected!'))
    assert level == logging.INFO
    assert 'not probed' in message
