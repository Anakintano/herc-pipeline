#!/bin/bash -l
#
# Wrapper for the scrontab entry that drives the catalog deploy dispatcher.
#
# Exists because a scrontab entry runs in an environment that is wrong for
# submitting jobs in three specific ways, each silent when unhandled:
#
#   1. It IS a Slurm allocation, and sbatch reads many SLURM_*/SBATCH_* variables
#      as *input defaults* -- which beat #SBATCH directives in the child. An
#      inherited SLURM_MEM_PER_CPU or SLURM_CPUS_PER_TASK would be applied to
#      every pipeline job the tick submits, and SLURM_JOB_NAME would collide with
#      the `<uber job id>-<stage>` naming the cancel path depends on.
#   2. It is not a login shell and does not source ~/.bashrc, so `module` may be
#      undefined and nothing is on PATH that you did not put there. Hence
#      `#!/bin/bash -l`.
#   3. Its working directory is $HOME, not the repo, and the pipeline modules
#      import each other flat -- they only work when run from pipeline/.
#
# Install with `scrontab -e`:
#
#   #SCRON --job-name=deploy-dispatcher
#   #SCRON --account=<account>
#   #SCRON --partition=<partition>
#   #SCRON --time=00:05:00
#   #SCRON --ntasks=1
#   #SCRON --mem=2G
#   #SCRON --output=/home/<user>/logs/deploy-dispatcher.log
#   #SCRON --open-mode=append
#   #SCRON --dependency=singleton
#   0 */3 * * * /home/<user>/source/acquisition-workflow/pipeline/deploy_dispatch.sh
#
# Both paths must be absolute and written out in full: scrontab ignores user
# environment variables when expanding a line, so $HOME will not resolve there.
# The script finds its checkout from its own path, so the repo can live anywhere;
# $DEPLOY_REPO overrides that.
# The --output directory has to exist already: Slurm will not create it, and a
# job that cannot open its log fails with no log to say why.
#
# --time and --mem size the *tick*, not the work it queues: a tick reads the
# work-list, calls sbatch, and exits without waiting for anything. The work-list
# is one hercdb lookup per artifact (~25s for 3,500 artifacts at the time of
# writing), so watch the first ticks and raise --time if they crowd five
# minutes. Keep --time under the cron interval, so a tick that does hang cannot
# eat its successor's slot.
#
# There is no pool to size: one deploy chain runs at a time, and a tick that
# finds one still queued or running does nothing. Each tick syncs everything
# that changed since the last one; `--limit` caps that if a backlog ever needs
# spreading out.
#
# Every three hours, on the hour from midnight (00:00, 03:00, ... 21:00): a
# publish is not urgent, and a chain -- a Globus stage, then an rsync of every
# changed object -- is sized in common.STAGE_RESOURCES to finish well inside
# the interval.
#
# <account> and <partition> are the values of the profile this script pins below
# ($EL_CLUSTER, default `ecc`) -- the scron job is charged for the same cluster it
# submits pipelines to. Print them with that profile named explicitly:
#
#   cd /home/<user>/source/acquisition-workflow/pipeline && EL_CLUSTER=ecc python3 -c \
#     "import cluster; p=cluster.load_profile(); print(p.cpu_account, p.cpu_partition)"
#
# Both halves matter: the modules import flat, so this only runs from pipeline/,
# and without EL_CLUSTER `load_profile()` falls back to the `active` key, which
# ships as "lcc" -- printing another cluster's account into an ECC entry. Left as
# placeholders here so this file stays a template, not one site's configuration.
#
# Cron lines are interpreted in the controller's timezone, which on ECC is UTC.
# `--open-mode=append` is required because every recurrence shares one JobID, so
# %j does not rotate and the default would truncate the log each tick.
# `--dependency=singleton` stops a slow tick overlapping its successor.
#
# To stop it: comment the entry out with `scrontab -e`. Cancelling a running tick
# also comments the entry out, prefixed `#DISABLED:` -- and where the site sets
# ScronParameters=explicit_scancel, plain `scancel` refuses a cron job and wants
# `scancel --cron` instead (`scontrol show config | grep -i scron` says which).
set -uo pipefail

# ${!PREFIX@} expands to the *names* of every set variable starting with PREFIX,
# which is what unset takes. The `@` form (not `*`) because it expands to one
# word per name whether or not it is quoted -- `"${!SLURM_*}"` would join them
# into a single invalid name.
#
# `|| true` is only insurance against a readonly SLURM_* variable, whose unset
# would fail; with no `set -e` here it changes nothing today, and 2>/dev/null
# just keeps that complaint out of the tick log.
#
# SLURM_CONF and SLURM_CONF_SERVER are carried across: they are inputs to the
# *client* rather than context describing this job, and tell squeue and sbatch
# where to find slurm.conf (ECC's login nodes are configless and set only
# SLURM_CONF_SERVER). Sweeping them would make every tick skip on an unreadable
# queue. Each is a no-op where it was never set.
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

REPO="${DEPLOY_REPO:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$REPO" || { echo "ERROR: no repo at $REPO" >&2; exit 1; }

# Find the venv rather than assume where it is: `pipeline/README.md` documents
# `python3 -m venv venv` without pinning the directory it is run from, so real
# checkouts have it both at the top level and inside pipeline/. Guessing wrong
# here fails at `source` with nothing useful in the log, an hour after the last
# tick. $DEPLOY_VENV overrides the search entirely.
VENV=''
for candidate in "${DEPLOY_VENV:-}" "$REPO/venv" "$REPO/pipeline/venv" "$REPO/.venv"; do
    if [ -n "$candidate" ] && [ -f "$candidate/bin/activate" ]; then
        VENV="$candidate"
        break
    fi
done
if [ -z "$VENV" ]; then
    echo "ERROR: no venv found (tried \$DEPLOY_VENV, $REPO/venv," \
         "$REPO/pipeline/venv, $REPO/.venv)" >&2
    exit 1
fi
# shellcheck source=/dev/null
source "$VENV/bin/activate"
echo "venv: $VENV"

export EL_CLUSTER="${EL_CLUSTER:-ecc}"

# One header per tick: all recurrences append to the same file, so without this
# a week of ticks is an undelimited wall of text.
echo "=== deploy-dispatch tick $(date -uIseconds) on $(hostname -s) ==="

cd pipeline || exit 1
# exec so the tick's exit status is the dispatcher's -- a skipped tick (e.g.
# squeue unreadable) must surface as a failed job, not a successful no-op.
exec python3 deploy_autoqueue.py "$@"
