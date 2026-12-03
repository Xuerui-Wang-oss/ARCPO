#!/usr/bin/env bash
# One worker of the camera-ready sweep: every method on every environment for every seed, through
# scripts/run_benchmark.sh (which holds the configuration; read its header for what is shared).
#
# Start the workers; they share the queue and never run the same job twice. Each run takes 30%
# of its GPU's memory (XLA_PYTHON_CLIENT_MEM_FRACTION), so two workers per GPU is safe, e.g. on
# a machine with two GPUs:
#   DEVICE=0 bash scripts/run_sweep.sh      # twice
#   DEVICE=1 bash scripts/run_sweep.sh      # twice
# To keep them running after you log out, start each detached on its own line:
#   setsid nohup bash -c "DEVICE=0 bash scripts/run_sweep.sh" > sweep_gpu0.log 2>&1 < /dev/null &
#
# Order: seeds outermost, then methods (ARC-PO first), then environments. So the sweep yields a
# complete single-seed table first and one more seed of everything after that, and it can be
# stopped at any point with whole seeds in hand.
#
# A job is claimed by creating sweep_claims/<tag>_<env>_seed<seed>; delete that directory (and
# the run's log in arcpo_results/) to have a job run again. Progress: sweep_gpu<N>.log, and
#   python scripts/collect_results.py
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

ENVS=${ENVS:-"simple_big_maze pusher_hard cheetah pusher_easy"}
SEEDS=${SEEDS:-"0 1 2 3"}
DEVICE=${DEVICE:?set DEVICE to the card this worker runs on}
# default to this folder's uv environment (.venv) when it exists
if [ -x .venv/bin/python ]; then PYTHON=${PYTHON:-.venv/bin/python}; else PYTHON=${PYTHON:-python}; fi
CLAIMS=${CLAIMS:-sweep_claims}
# tag | agent | extra agent options
METHODS=${METHODS:-"arcpo|arcpo| crl|crl| sac|sac| sac_her|sac|--use-her td3|td3| td3_her|td3|--use-her ppo|ppo|"}

mkdir -p "$CLAIMS"
echo "[$(date '+%F %T')] worker on device $DEVICE: envs [$ENVS] seeds [$SEEDS]"
for seed in $SEEDS; do
    for spec in $METHODS; do
        IFS='|' read -r tag agent agent_args <<< "$spec"
        for env in $ENVS; do
            name="${tag}_${env}_seed${seed}"
            # mkdir is atomic: exactly one worker gets each job
            mkdir "$CLAIMS/$name" 2> /dev/null || continue
            METHOD=$agent TAG=$tag AGENT_ARGS=$agent_args ENVS=$env SEEDS=$seed \
                DEVICE=$DEVICE PYTHON=$PYTHON bash scripts/run_benchmark.sh
        done
    done
done
echo "[$(date '+%F %T')] worker on device $DEVICE: queue empty"
