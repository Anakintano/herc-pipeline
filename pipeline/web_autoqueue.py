#!/usr/bin/env python3
"""Submit web prep for every artifact whose registration is done.

The webify counterpart to `reg_autoqueue.py`, and the last link in the chain: PGS
and spectral feed registration, and all three feed this. It adds nothing to
`submit_webify_pipeline.py` and changes no line of it.

**Three inputs, not one.** Webify's mesh sources live in three different
published datasets, so an artifact qualifies only when usable `PGSProcessed`,
`SpectralProcessed` *and* `Registered` datasets all exist and no usable
`WebProcessed` does yet. That is also why `queue_pipeline()` takes `pgs`, `spec`
and `reg` rather than the registration alone.

**The retry cap is 1**, for the reason it is everywhere else here: `attempts`
counts every WEB Process whatever its status, so a hand-run in flight parks the
artifact rather than being duplicated.

**The throttle numbers are a starting point; set them from real ticks.** Web prep
is the cheapest pipeline in the campaign -- three jobs, with a `webify` stage
asking 16 CPUs over a 30-minute wall time -- so this can afford to run wider than
registration. Nothing has measured a real tick yet.
"""
import sys

from educelab.hpc.slurm import add_cwd_to_path

# add cwd to path so the local cluster/common modules import under slurm
add_cwd_to_path()
import pipelines
import processed_autoqueue
import submit_webify_pipeline as web

# Starting points, all overridable; see the module docstring.
DEFAULT_PER_TICK = 4
DEFAULT_MAX_IN_FLIGHT = 8

# Not a tuning knob. See the module docstring.
DEFAULT_RETRY_CAP = 1

LEDGER_NAME = 'web-autoqueue.jsonl'
HEARTBEAT_NAME = 'web-autoqueue.heartbeat'


def main():
    processed_autoqueue.main(
        pipelines.WEB, web.queue_pipeline,
        description='Submit web prep for artifacts whose registration has '
                    'published.',
        ledger_name=LEDGER_NAME, heartbeat_name=HEARTBEAT_NAME,
        per_tick=DEFAULT_PER_TICK, max_in_flight=DEFAULT_MAX_IN_FLIGHT,
        retry_cap=DEFAULT_RETRY_CAP)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print()
        print('Cancelled.')
        sys.exit(0)
