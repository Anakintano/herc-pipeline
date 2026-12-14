"""What each processing pipeline is, as data.

One frozen descriptor per pipeline, holding what the shared submitter spine
(`submit_pipeline.queue_one`) and the wrapper spine (`autoqueue`) need in order
to be pipeline-agnostic. This is the file a fifth pipeline is added to.

`proc_type` is the one string that crosses a boundary. It is hercdb's own
vocabulary -- `Process {stage: "PGS"}` in the Cypher, and the four branches
`initialize_process` accepts -- so the same spelling is what the work-list
methods take, what the transfers report (`--report-proc-type`), and what names
the failure sentinel. One field, one spelling, no per-layer translation.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

from common import (PROCESSED_TYPE_PGS, PROCESSED_TYPE_REG,
                    PROCESSED_TYPE_SPEC, PROCESSED_TYPE_WEB,
                    REL_RAW_DIR_PGS, REL_RAW_DIR_SPEC)


# hercdb's dataset-type vocabulary, the names `get_datasets_for_educelabid()`
# resolves on. Spelled here rather than imported from submit_uber_pipeline so
# this module keeps its one light dependency (`common`); the four processed
# names are the same strings that module defines, and
# `tests/test_worklist.py::test_our_descriptors_agree_with_the_submitters`
# fails if the two ever drift. `Registered` is the odd one -- hercdb names the
# registration output that way, not `RegistrationProcessed`.
DS_TYPE_PGS_RAW = 'PGSRaw'
DS_TYPE_SPEC_RAW = 'SpectralRaw'
DS_TYPE_PGS_PROCESSED = 'PGSProcessed'
DS_TYPE_SPEC_PROCESSED = 'SpectralProcessed'
DS_TYPE_REGISTERED = 'Registered'
DS_TYPE_WEB_PROCESSED = 'WebProcessed'


@dataclass(frozen=True)
class InputSpec:
    """One dataset a pipeline consumes."""
    key: str                       # config key: 'pgs' | 'spec' | 'reg'
    raw: bool                      # a *Raw dataset, re-rooted by the shim
    label: str                     # 'PGSRaw' | 'SpectralRaw', or the upstream
                                   # proc_type for a processed input
    ds_type: str = ''              # hercdb dataset type the picker asks for
    rel_raw_dir: Optional[Path] = None   # REL_RAW_DIR_*; None when raw=False


@dataclass(frozen=True)
class PipelineKind:
    """One processing pipeline, as the spine sees it."""
    key: str                       # config stage key
    proc_type: str                 # 'PGS' | 'SPEC' | 'REG' | 'WEB'
    processed_type: str            # common.PROCESSED_TYPE_*
    out_suffix: str                # 'recon' | 'spec' | 'reg' | 'webify'
    label: str                     # the plan-table row label
    archive_label: str             # the archive job's row and transfer label
    submitter: str                 # the script that queues one by hand
    inputs: Tuple[InputSpec, ...]
    containers: Tuple[str, ...]
    output_ds_type: str = ''       # hercdb dataset type its output is recorded
                                   # as; what worklist reads to tell done from
                                   # ready
    gpu: bool = False              # has a CUDA stage, so records use_gpu
    upstream: Tuple[str, ...] = ()  # proc_types that must be `completed` first


# `out_suffix` is here rather than in each submitter because reprocessing must
# land beside the dataset it replaces: `{pipeline_name}_{suffix}_{ts}` under the
# same Processed/<OBJECT>/<TYPE>/ root the old strategy used.

PGS = PipelineKind(
    key='pgs',
    proc_type='PGS',
    processed_type=PROCESSED_TYPE_PGS,
    out_suffix='recon',
    label='3D reconstruction',
    archive_label='Archive reconstruction',
    submitter='submit_recon_pipeline.py',
    inputs=(InputSpec(key='pgs', raw=True, label='PGSRaw',
                      ds_type=DS_TYPE_PGS_RAW,
                      rel_raw_dir=REL_RAW_DIR_PGS),),
    containers=('pgs-recon', 'registration-toolkit'),
    output_ds_type=DS_TYPE_PGS_PROCESSED,
    gpu=True,
)

SPEC = PipelineKind(
    key='spec',
    proc_type='SPEC',
    processed_type=PROCESSED_TYPE_SPEC,
    out_suffix='spec',
    label='Spectral enhancement',
    archive_label='Archive spectral enhancements',
    submitter='submit_spectral_pipeline.py',
    inputs=(InputSpec(key='spec', raw=True, label='SpectralRaw',
                      ds_type=DS_TYPE_SPEC_RAW,
                      rel_raw_dir=REL_RAW_DIR_SPEC),),
    containers=('spectral-analysis',),
    output_ds_type=DS_TYPE_SPEC_PROCESSED,
)

# Queued by hand through their own submitters, and unattended by
# `reg_autoqueue.py` / `web_autoqueue.py` -- which read `inputs` to build the
# config and `worklist.candidates()` checks hercdb's work-list rows against. Their
# `inputs` are therefore in `queue_pipeline()`'s own argument order, and carry
# the same hercdb types the submitters' private `_INPUTS` tables do.

REG = PipelineKind(
    key='reg',
    proc_type='REG',
    processed_type=PROCESSED_TYPE_REG,
    out_suffix='reg',
    label='Registration',
    archive_label='Archive registration',
    submitter='submit_registration_pipeline.py',
    inputs=(InputSpec(key='pgs', raw=False, label='PGS',
                      ds_type=DS_TYPE_PGS_PROCESSED),
            InputSpec(key='spec', raw=False, label='Spectral',
                      ds_type=DS_TYPE_SPEC_PROCESSED)),
    containers=('pgs-recon', 'registration-toolkit'),
    output_ds_type=DS_TYPE_REGISTERED,
    upstream=('PGS', 'SPEC'),
)

# `key='web'`, though uber's saved configs spell this stage `prep`. `web` matches
# WEB / PROCESSED_TYPE_WEB / webify and `prep` matches nothing, but a WEB
# submitter must accept `prep` as a legacy alias in its stages projection -- an
# uber config loaded without it finds no stages['web'], defaults the stage to
# enabled, and silently re-enables a stage the saved run had disabled.
WEB = PipelineKind(
    key='web',
    proc_type='WEB',
    processed_type=PROCESSED_TYPE_WEB,
    out_suffix='webify',
    label='Web prep',
    archive_label='Archive web prep',
    submitter='submit_webify_pipeline.py',
    # Three inputs, not just the registration: webify's mesh sources live in
    # three different published datasets, which is also why
    # `queue_pipeline(pipeline_name, pgs, spec, reg, ...)` takes all three.
    inputs=(InputSpec(key='pgs', raw=False, label='PGS',
                      ds_type=DS_TYPE_PGS_PROCESSED),
            InputSpec(key='spec', raw=False, label='Spectral',
                      ds_type=DS_TYPE_SPEC_PROCESSED),
            InputSpec(key='reg', raw=False, label='Registration',
                      ds_type=DS_TYPE_REGISTERED)),
    containers=('preppy',),
    output_ds_type=DS_TYPE_WEB_PROCESSED,
    upstream=('REG',),
)

KINDS = {kind.proc_type: kind for kind in (PGS, SPEC, REG, WEB)}
