#!/bin/bash -l
#
# Wrapper for the scrontab entry that drives the registration dispatcher.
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
#   #SCRON --job-name=reg-dispatcher
#   #SCRON --account=<account>
#   #SCRON --partition=<partition>
#   #SCRON --time=00:05:00
#   #SCRON --ntasks=1
#   #SCRON --mem=2G
#   #SCRON --output=/home/<user>/logs/reg-dispatcher.log
#   #SCRON --open-mode=append
#   #SCRON --dependency=singleton
#   */10 * * * * /home/<user>/herc-pipeline/pipeline/reg_dispatch.sh --limit 2 --max-in-flight 4
#
# Both paths must be absolute and written out in full: scrontab ignores user
# environment variables when expanding a line, so $HOME will not resolve there.
# The script finds its checkout from its own path; $REG_REPO overrides that.
# The --output directory has to exist already: Slurm will not create it, and a
# job that cannot open its log fails with no log to say why.
#
# --time and --mem size the *tick*, not the work it queues: a tick reads the
# work-list, calls sbatch, and exits without waiting for anything. Sized from the
# recon dispatcher's measured ticks (14-40s, ~100MB) because this one does the
# same shape of work: since hercdb 0.3.12 the REG work-list is one hercdb query
# too. (Until then it was built client-side, one lookup per artifact, and that
# filled the hercdb server's disk on 2026-10-23.) Keep --time under the cron
# interval, so a tick that does hang cannot
# eat its successor's slot.
#
# The two caps cap different things: `--max-in-flight` is the ceiling on
# pipelines alive at once, and is what governs load, while `--limit` caps only
# what one tick may *add*. A tick submits
# `min(--limit, --max-in-flight - in flight)`.
#
# **These are deliberately small, and steady state needs even less.** REG eats
# recon's output and cannot get ahead of it: 20 reconstructions in flight over
# ~4.4 hours complete ~4.5 datasets/hour, while one registration at ~12 minutes
# (an estimate) does 5/hour on its own. So a *single* concurrent registration
# already outruns everything recon can feed it, and once the backlog is gone this
# dispatcher idles most of the time.
#
# The caps therefore decide only how fast the one-off backlog drains, which is
# not worth much compute: a pool of 2 clears ~400 in under two days holding ~32
# cores, a pool of 8 does it in ~10 hours but holds ~128 -- a ~40% tax on the
# recon campaign, which is the actual bottleneck. Recon is already at ECC's
# ceiling (its own arithmetic puts the cluster at ~19 concurrent by CPU), so the
# registration that finishes a day sooner costs reconstructions that do not.
#
# Ten-minutely, matching the other two entries. The interval decides how much of
# a freed slot is wasted, and at ~12 minutes a pipeline a twenty-minute tick
# wastes more than the pipeline takes to run. It is also the floor: --time is
# five minutes and has to stay under the interval. A tick tops the pool up rather
# than dispatching a fixed batch -- pipelines still running are Slurm's problem
# already and are never re-submitted.
#
# Unmeasured here: the ~12 minutes is an estimate for the pipeline, not a tick
# this dispatcher has timed. `time reg_autoqueue.py --dry-run` is what sets
# --time; the first day's ledger is what sets these two.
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

REPO="${REG_REPO:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$REPO" || { echo "ERROR: no repo at $REPO" >&2; exit 1; }

# Find the venv rather than assume where it is: `README.md` documents
# `python3 -m venv venv` without pinning the directory it is run from, so real
# checkouts have it both at the top level and inside pipeline/. Guessing wrong
# here fails at `source` with nothing useful in the log, an hour after the last
# tick. $REG_VENV overrides the search entirely.
VENV=''
for candidate in "${REG_VENV:-}" "$REPO/venv" "$REPO/pipeline/venv" "$REPO/.venv"; do
    if [ -n "$candidate" ] && [ -f "$candidate/bin/activate" ]; then
        VENV="$candidate"
        break
    fi
done
if [ -z "$VENV" ]; then
    echo "ERROR: no venv found (tried \$REG_VENV, $REPO/venv," \
         "$REPO/pipeline/venv, $REPO/.venv)" >&2
    exit 1
fi
# shellcheck source=/dev/null
source "$VENV/bin/activate"
echo "venv: $VENV"

export EL_CLUSTER="${EL_CLUSTER:-ecc}"

# One header per tick: all recurrences append to the same file, so without this
# a week of ticks is an undelimited wall of text.
echo "=== reg-dispatch tick $(date -uIseconds) on $(hostname -s) ==="

cd pipeline || exit 1
# exec so the tick's exit status is the dispatcher's -- a skipped tick (e.g.
# squeue unreadable) must surface as a failed job, not a successful no-op.
exec python3 reg_autoqueue.py "$@"
