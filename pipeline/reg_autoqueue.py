#!/usr/bin/env python3
"""Submit a registration for every artifact whose PGS and spectral runs are done.

The registration counterpart to `recon_autoqueue.py`: a selection policy plus the
throttling that makes running it on a schedule safe. It adds nothing to
`submit_registration_pipeline.py` and changes no line of it.

**What makes an artifact ready** is `worklist.candidates()`, not a hercdb query:
REG consumes two *published* datasets, and hercdb's work-list walks raw scans. An
artifact qualifies when a usable `PGSProcessed` and a usable `SpectralProcessed`
both exist and no usable `Registered` does yet.

**The retry cap is 1, for the same second reason it is in recon.** `attempts`
counts every REG Process whatever its status, so a registration someone launched
by hand -- sitting at `submitted` while its job runs -- reads 1 here and parks
the artifact instead of buying a duplicate. Raising the cap reopens that, so it
is a design change rather than a throttle adjustment.

**The throttle is deliberately small, because REG cannot outrun recon.** It eats
recon's output: 20 reconstructions in flight over ~4.4 hours complete ~4.5
datasets/hour, while one registration at ~12 minutes (Seth's figure) does 5/hour
by itself. A single concurrent run therefore keeps pace with everything recon can
feed it, and once the backlog is gone this dispatcher idles most of the time.

So these caps only decide how fast the one-off backlog drains, and draining it
faster is paid for in reconstructions: recon is the bottleneck and is already at
ECC's ceiling (~19 concurrent by CPU, per `recon_autoqueue`'s arithmetic). A pool
of 4 holds ~64 cores at peak against recon's ~330. Raising it buys a backlog
cleared a day sooner and costs the thing that actually gates the campaign.

The ~12 minutes is Seth's figure for the pipeline, not a tick this dispatcher has
timed; the first day's ledger is what to set these from.

**Nothing here reclaims scratch.** Registration outputs are small and the archive
transfer to Seagate runs as the pipeline's own last stage; if scratch does fill,
the reclaim pass in `autoqueue` is what to reach for.
"""
import sys

from educelab.hpc.slurm import add_cwd_to_path

# add cwd to path so the local cluster/common modules import under slurm
add_cwd_to_path()
import pipelines
import processed_autoqueue
import submit_registration_pipeline as reg

# A trickle, on purpose; see the module docstring.
DEFAULT_PER_TICK = 2
DEFAULT_MAX_IN_FLIGHT = 4

# Not a tuning knob. See the module docstring.
DEFAULT_RETRY_CAP = 1

LEDGER_NAME = 'reg-autoqueue.jsonl'
HEARTBEAT_NAME = 'reg-autoqueue.heartbeat'


def main():
    processed_autoqueue.main(
        pipelines.REG, reg.queue_pipeline,
        description='Submit registrations for artifacts whose PGS and '
                    'spectral pipelines have both published.',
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
