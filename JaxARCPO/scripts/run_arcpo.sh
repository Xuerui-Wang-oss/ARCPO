#!/usr/bin/env bash
# ARC-PO on the eight environments of the JaxGCRL paper's benchmark (Figure 3):
#   Reacher, Pusher Hard, Humanoid, Ant, Ant U-Maze, Ant Big Maze, Ant Soccer (ant_ball), Ant Push.
#
# The defaults are the paper's benchmark configuration (ICLR 2025, Table 2):
#   50M env steps, 1024 envs (512 for humanoid), episode length 1000, batch 256, discount 0.99,
#   unroll 62, replay 1000/10000 per env, policy_lr 6e-4, critic_lr 3e-4, [256, 256] hidden
#   layers, representation dim 64, action repeat 1, 1 SGD step per actor step (UTD 1:16).
# One deliberate deviation: min_replay_size (the prefill) is 2100 rather than 1000, because ARC
# scores whole episodes and so samples windows of two episode lengths, which the prefill has to
# cover. max_replay_size, and every other value above, are the paper's.
# ARC-PO's own parts (lambda schedule, InfoNCE temperature, HER ratio, exploration noise) keep
# the defaults of `python run.py arcpo --help`, which follow the PyTorch ARC-PO.
#
# Usage (from the JaxARCPO folder), e.g.
#   bash scripts/run_arcpo.sh                                     # all 8 envs, seeds 0-4
#   ENVS="ant ant_u_maze" SEEDS="0 1 2" bash scripts/run_arcpo.sh
#   METHOD=crl bash scripts/run_arcpo.sh                          # the CRL baseline, same settings
#   METHOD=td3 AGENT_ARGS="--use-her" bash scripts/run_arcpo.sh   # a baseline without policy_lr/critic_lr
#   DEVICE=1 bash scripts/run_arcpo.sh                            # run on the second GPU
#   AGENT_ARGS="--lambda-max 10 --infonce-weight 0.5" bash scripts/run_arcpo.sh
#
# Needs a GPU: 50M steps at 1024 envs is hours per run on an accelerator and far longer on CPU.
# Lower NUM_ENVS if the GPU runs out of memory; NUM_ENVS * (EPISODE_LENGTH - 1) must stay
# divisible by the batch size (256).
#
# Each run writes
#   arcpo_results/<method>_<env>_seed<seed>.log        full training log
#   runs/run_<method>_<env>_s_<seed>/metrics.csv       one row per evaluation (success, losses, lambda, ...)
#   runs/run_<method>_<env>_s_<seed>/ckpt/final        final parameters
# An existing log is never overwritten: that run is skipped (move the log away to re-run).
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

METHOD=${METHOD:-arcpo}
ENVS=${ENVS:-"reacher pusher_hard humanoid ant ant_u_maze ant_big_maze ant_ball ant_push"}
SEEDS=${SEEDS:-"0 1 2 3 4"}          # the paper reports the IQM over 10 seeds
NUM_ENVS=${NUM_ENVS:-1024}
HUMANOID_NUM_ENVS=${HUMANOID_NUM_ENVS:-512}   # Table 2: humanoid uses half as many envs
TOTAL_ENV_STEPS=${TOTAL_ENV_STEPS:-50000000}
EPISODE_LENGTH=${EPISODE_LENGTH:-1001}        # 1000 transitions per episode
NUM_EVALS=${NUM_EVALS:-50}
NUM_EVAL_ENVS=${NUM_EVAL_ENVS:-256}
POLICY_LR=${POLICY_LR:-6e-4}
CRITIC_LR=${CRITIC_LR:-3e-4}
DISCOUNTING=${DISCOUNTING:-0.99}
BATCH_SIZE=${BATCH_SIZE:-256}
UNROLL_LENGTH=${UNROLL_LENGTH:-62}
MIN_REPLAY_SIZE=${MIN_REPLAY_SIZE:-2100}   # see below: ARC needs a longer prefill than the paper's 1000
MAX_REPLAY_SIZE=${MAX_REPLAY_SIZE:-10000}
LOG_WANDB=${LOG_WANDB:-0}         # 1: also log to wandb (needs `wandb login`)
LOG_DIR=${LOG_DIR:-arcpo_results}
# default to this folder's uv environment (.venv) when it exists
if [ -x .venv/bin/python ]; then PYTHON=${PYTHON:-.venv/bin/python}; else PYTHON=${PYTHON:-python}; fi
DEVICE=${DEVICE:-}                # GPU index to run on; empty: let JAX choose
RUN_ARGS=${RUN_ARGS:-}            # extra run options, e.g. "--visualization-interval 10"
AGENT_ARGS=${AGENT_ARGS:-}        # extra options of the agent, see `python run.py arcpo --help`

for v in NUM_ENVS HUMANOID_NUM_ENVS TOTAL_ENV_STEPS EPISODE_LENGTH NUM_EVALS BATCH_SIZE; do
    case ${!v} in
        ''|*[!0-9]*|0) echo "$v must be a positive integer (got '${!v}')" >&2; exit 2 ;;
    esac
done

wandb_flag=--no-log-wandb
if [ "$LOG_WANDB" = 1 ]; then
    wandb_flag=--log-wandb
fi

# Only the contrastive agents take these; the Brax baselines name their options differently.
lr_args=()
case $METHOD in
    arcpo|crl) lr_args=(--policy-lr "$POLICY_LR" --critic-lr "$CRITIC_LR") ;;
esac

# Several runs can share one GPU: each takes a bounded slice instead of JAX's default 75% of the
# card. Raise it (e.g. .9) when a run has the GPU to itself.
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-.3}
if [ -n "$DEVICE" ]; then
    export CUDA_VISIBLE_DEVICES=$DEVICE
fi
# MUJOCO_GL is deliberately not set: the trajectory videos use brax's HTML renderer, which needs
# no GL, and importing mujoco with MUJOCO_GL=egl fails on nodes without an EGL driver.

mkdir -p "$LOG_DIR"

# seeds outermost: every environment gets its first seed before any gets a second one, so a
# sweep that is stopped early still covers the whole benchmark
failed=0
for seed in $SEEDS; do
    for env in $ENVS; do
        num_envs=$NUM_ENVS
        if [ "$env" = humanoid ]; then
            num_envs=$HUMANOID_NUM_ENVS
        fi
        name="${METHOD}_${env}_seed${seed}"
        log="$LOG_DIR/${name}.log"
        if [ -e "$log" ]; then
            echo "[$(date '+%F %T')] skip  $name: $log exists (move it away to re-run)"
            continue
        fi
        # run options go before the agent name, the agent's own options after it
        # shellcheck disable=SC2206  # PYTHON / RUN_ARGS / AGENT_ARGS may hold several words
        cmd=($PYTHON -u run.py --env "$env" --seed "$seed" --exp-name "${METHOD}_${env}"
             --num-envs "$num_envs" --num-eval-envs "$NUM_EVAL_ENVS"
             --total-env-steps "$TOTAL_ENV_STEPS" --num-evals "$NUM_EVALS"
             --episode-length "$EPISODE_LENGTH" "$wandb_flag" $RUN_ARGS
             "$METHOD" ${lr_args[@]+"${lr_args[@]}"}
             --discounting "$DISCOUNTING" --batch-size "$BATCH_SIZE"
             --unroll-length "$UNROLL_LENGTH" --min-replay-size "$MIN_REPLAY_SIZE"
             --max-replay-size "$MAX_REPLAY_SIZE" $AGENT_ARGS)
        echo "[$(date '+%F %T')] start $name -> $log"
        {
            echo "[run] $(date '+%F %T') $name | device: ${CUDA_VISIBLE_DEVICES:-default} | code: $(git rev-parse --short HEAD 2>/dev/null)$(git diff --quiet 2>/dev/null || echo '+changes')"
            echo "[run] command: ${cmd[*]}"
        } > "$log"
        if "${cmd[@]}" >> "$log" 2>&1; then
            echo "[$(date '+%F %T')] done   $name"
        else
            echo "[$(date '+%F %T')] FAILED $name (see $log)"
            failed=1
        fi
    done
done
exit "$failed"
