#!/bin/bash -l
#
# Wrapper for the scrontab entry that drives the recon dispatcher.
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
#   #SCRON --job-name=recon-dispatcher
#   #SCRON --account=<account>
#   #SCRON --partition=<partition>
#   #SCRON --time=00:05:00
#   #SCRON --ntasks=1
#   #SCRON --mem=2G
#   #SCRON --output=/home/<user>/logs/recon-dispatcher.log
#   #SCRON --open-mode=append
#   #SCRON --dependency=singleton
#   */10 * * * * /home/<user>/herc-pipeline/pipeline/recon_dispatch.sh --limit 2 --max-in-flight 8
#
# Both paths must be absolute and written out in full: scrontab ignores user
# environment variables when expanding a line, so $HOME will not resolve there.
# The script finds its checkout from its own path; $RECON_REPO overrides that.
# The --output directory has to exist already: Slurm will not create it, and a
# job that cannot open its log fails with no log to say why.
#
# --time and --mem size the *tick*, not the work it queues: a tick reads the
# work-list, calls sbatch, and exits without waiting for anything, so a run is
# seconds regardless of how long a pipeline takes. Measured over a day on ECC,
# ticks ran 14-40s and peaked around 100MB -- hence five minutes and 2G, both
# already generous. Oversizing them is not free: this job queues on the same
# contended partition as the pipelines, and a 25-minute request needs a
# 25-minute hole that backfill may not find, while scrontab does not re-run an
# interval it missed. Keep --time under the cron interval, so a tick that does
# hang cannot eat its successor's slot.
#
# The two caps cap different things: `--max-in-flight` is the ceiling on
# pipelines alive at once, and is what governs load, while `--limit` caps only
# what one tick may *add*. A tick submits
# `min(--limit, --max-in-flight - in flight)`.
#
# Unlike the spectral entry's 8/8, --limit sits *below* --max-in-flight here, and
# deliberately. Filling the pool in one tick would march those pipelines through
# the chain in lockstep -- several `calibrate` jobs on 32 CPUs at once, then the
# same number of `refine` jobs contending for a GPU and 224G apiece two hours
# later. A low per-tick cap de-phases them, which is what spreads the GPU and
# big-memory demand. At 2 per tick a pool of 8 fills over 40 minutes against a
# pipeline that runs for four and a half hours.
#
# --max-in-flight is really a GPU cap: each pipeline holds a GPU for ~2.4 of its
# ~4.4 hours, so a pool of N has roughly 0.5N GPU jobs resident. Pick N from the
# GPU concurrency the allocation allows, then invert.
#
# A tick tops that pool up rather than dispatching a fixed batch: pipelines still
# running are Slurm's problem already and are never re-submitted, so a tick that
# finds 6 of 8 finished tops the pool back up over the next few ticks and leaves
# the other 2 alone. The
# interval is therefore a utilisation knob rather than a throughput one -- a slot
# that frees a minute after a tick idles until the next one, which is why this is
# ten-minutely and not hourly. Steady-state throughput is set by how long a
# pipeline takes, not by how often the tick fires; the interval only decides how
# much of a freed slot is wasted, so it wants to be a fraction of a pipeline's
# end-to-end time. Against ~4.4 hours a ten-minute tick costs ~1.5% utilisation,
# hourly ~8%; neither is where the thinking goes, which is the argument for
# simply matching what already runs.
#
# <account> and <partition> are the values of the profile this script pins below
# ($EL_CLUSTER, default `ecc`) -- the scron job is charged for the same cluster it
# submits pipelines to. Print them with that profile named explicitly:
#
#   cd /home/<user>/herc-pipeline/pipeline && EL_CLUSTER=ecc python3 -c \
#     "import cluster; p=cluster.load_profile(); print(p.cpu_account, p.cpu_partition)"
#
# Both halves matter: the modules import flat, so this only runs from pipeline/,
# and without EL_CLUSTER `load_profile()` falls back to the `active` key, which
# ships as "lcc" -- printing another cluster's account into an ECC entry. Left as
# placeholders here so this file stays a template, not one site's configuration.
#
# Cron lines are interpreted in the controller's timezone, which on ECC is UTC.
# `--open-mode=append` is required because every recurrence shares one JobID, so
# %j does not rotate and the default would truncate the log each hour.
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

REPO="${RECON_REPO:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$REPO" || { echo "ERROR: no repo at $REPO" >&2; exit 1; }

# Find the venv rather than assume where it is: `README.md` documents
# `python3 -m venv venv` without pinning the directory it is run from, so real
# checkouts have it both at the top level and inside pipeline/. Guessing wrong
# here fails at `source` with nothing useful in the log, an hour after the last
# tick. $RECON_VENV overrides the search entirely.
VENV=''
for candidate in "${RECON_VENV:-}" "$REPO/venv" "$REPO/pipeline/venv" "$REPO/.venv"; do
    if [ -n "$candidate" ] && [ -f "$candidate/bin/activate" ]; then
        VENV="$candidate"
        break
    fi
done
if [ -z "$VENV" ]; then
    echo "ERROR: no venv found (tried \$RECON_VENV, $REPO/venv," \
         "$REPO/pipeline/venv, $REPO/.venv)" >&2
    exit 1
fi
# shellcheck source=/dev/null
source "$VENV/bin/activate"
echo "venv: $VENV"

export EL_CLUSTER="${EL_CLUSTER:-ecc}"

# One header per tick: all recurrences append to the same file, so without this
# a week of ticks is an undelimited wall of text.
echo "=== recon-dispatch tick $(date -uIseconds) on $(hostname -s) ==="

cd pipeline || exit 1
# exec so the tick's exit status is the dispatcher's -- a skipped tick (e.g.
# squeue unreadable) must surface as a failed job, not a successful no-op.
exec python3 recon_autoqueue.py "$@"
