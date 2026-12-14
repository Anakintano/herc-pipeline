#!/bin/bash -l
#
# One scrontab tick that runs every dispatcher: the archive sweep, then PGS,
# spectral, registration and web, in that order. Each keeps its own ledger,
# work-list and in-flight cap; this only turns them on and off together.
#
# REG and WEB pick up an input only once its producing Process is `completed`,
# and a Process reaches `completed` only after its archive copy is verified and
# its scratch copies deleted (submit_pipeline.queue_archive). So nothing here
# has to check inputs itself.
#
# The faucet handle is a file, not the scrontab:
#
#   touch <shared>/PAUSED   # close: ticks log and exit 0
#   rm <shared>/PAUSED      # open
#
# where <shared> is $PSCRATCH/cpa232_pherc/herculaneum-processing/shared on ECC.
#
# Install with `scrontab -e`, replacing the per-type dispatcher entries:
#
#   #SCRON --job-name=dispatch-all
#   #SCRON --account=<account>
#   #SCRON --partition=<partition>
#   #SCRON --time=00:08:00
#   #SCRON --ntasks=1
#   #SCRON --mem=2G
#   #SCRON --output=/home/<user>/logs/dispatch-all.log
#   #SCRON --open-mode=append
#   #SCRON --dependency=singleton
#   */10 * * * * /home/<user>/acquisition-workflow/pipeline/dispatch_all.sh
#
# The notes in recon_dispatch.sh on absolute paths, the log directory, --time
# and cancelling a cron job all apply here. --time is four ticks' worth of the
# per-type entries' five minutes, since this runs five of them in a row.
#
# deploy_dispatch.sh keeps its own entry: publishing the web catalog is not one
# of the four processing streams and runs on its own schedule.
set -uo pipefail

# Per-dispatcher flags. The caps are each dispatcher's own; see its *_dispatch.sh
# for how they were chosen.
SWEEP_ARGS=()
RECON_ARGS=(--limit 4 --max-in-flight 16)
SPECTRAL_ARGS=(--limit 6 --max-in-flight 8)
# --retry-cap 2 drains REG/WEB datasets that failed staging when pscratch filled
# (Oct 2026); drop it once they are through.
REG_ARGS=(--limit 4 --max-in-flight 6 --retry-cap 2)
WEB_ARGS=(--limit 4 --max-in-flight 8 --retry-cap 2)

# See deploy_dispatch.sh: sbatch reads SLURM_*/SBATCH_* as defaults, except the
# two that tell the client where slurm.conf is.
slurm_conf="${SLURM_CONF:-}"
slurm_conf_server="${SLURM_CONF_SERVER:-}"
unset ${!SLURM_@} 2>/dev/null || true
unset ${!SBATCH_@} 2>/dev/null || true
if [ -n "$slurm_conf" ]; then
    export SLURM_CONF="$slurm_conf"
fi
if [ -n "$slurm_conf_server" ]; then
    export SLURM_CONF_SERVER="$slurm_conf_server"
fi

REPO="${DISPATCH_REPO:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$REPO" || { echo "ERROR: no repo at $REPO" >&2; exit 1; }

VENV=''
for candidate in "${DISPATCH_VENV:-}" "$REPO/venv" "$REPO/pipeline/venv" "$REPO/.venv"; do
    if [ -n "$candidate" ] && [ -f "$candidate/bin/activate" ]; then
        VENV="$candidate"
        break
    fi
done
if [ -z "$VENV" ]; then
    echo "ERROR: no venv found (tried \$DISPATCH_VENV, $REPO/venv," \
         "$REPO/pipeline/venv, $REPO/.venv)" >&2
    exit 1
fi
# shellcheck source=/dev/null
source "$VENV/bin/activate"

export EL_CLUSTER="${EL_CLUSTER:-ecc}"
cd pipeline || exit 1

echo "=== dispatch-all tick $(date -uIseconds) on $(hostname -s) ==="

SHARED="$(python3 -c '
import cluster
from common import Layout
print(Layout(cluster.load_profile()).shared_dir)')"
if [ -z "${SHARED:-}" ]; then
    echo "ERROR: could not resolve the cluster profile" >&2
    exit 1
fi

if [ -e "$SHARED/PAUSED" ]; then
    echo "paused ($SHARED/PAUSED exists); nothing to do."
    exit 0
fi

rc=0
run() {
    echo "--- $1"
    python3 "$@" || { echo "--- $1 exited $?"; rc=1; }
}

run archive_sweep.py ${SWEEP_ARGS[@]+"${SWEEP_ARGS[@]}"}
run recon_autoqueue.py "${RECON_ARGS[@]}"
run spectral_autoqueue.py "${SPECTRAL_ARGS[@]}"
run reg_autoqueue.py "${REG_ARGS[@]}"
run web_autoqueue.py "${WEB_ARGS[@]}"

exit "$rc"
