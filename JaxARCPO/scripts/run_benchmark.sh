#!/usr/bin/env bash
# ARC-PO and the JaxGCRL baselines (CRL, SAC, SAC+HER, TD3, TD3+HER, PPO) under one
# configuration on one machine, for the camera-ready comparison.
#
# What is identical for every method: the environment, the seeds, 50M environment steps, 256
# evaluation environments, episode length 1001 (1000 transitions), 50 evaluations, discounting
# 0.99. SAC, TD3 and PPO default to discounting 0.9, so it is always passed explicitly: with
# 1000-step episodes that default would cripple them. The six off-policy methods also share 1024
# training environments; PPO uses 512, the largest its own hyperparameters admit (see its case
# below) -- the budget of 50M environment steps is the same either way.
# What is identical for the six off-policy runs: batch 256, unroll 62, replay capacity 10000,
# train_step_multiplier 1 -- hence the same update-to-data ratio, 1001 / (256 * 62) = 0.063 --
# and [256, 256] networks. SAC and TD3 default to unroll 50 and no prefill; both are overridden.
# These run-level values are upstream scripts/sweep.yml, the authors' own 50M-step setup, except
# episode_length 1001 for 1000 and 50 evaluations for 500 (same training, fewer pauses).
#
# What differs, and has to:
#   * Each method keeps the learning rates and method-specific constants its own authors give
#     (arcpo: policy 6e-4, critic 3e-4, from the PyTorch ARC-PO; crl: 3e-4 / 3e-4; sac: 1e-4;
#     td3: 3e-4; ppo: 1e-4). They are parameterized differently and each was tuned at its own.
#   * min_replay_size is 2100 for arcpo and 1000 for crl/sac/td3. ARC scores whole episodes, so
#     it samples windows of two episode lengths and the prefill has to cover one. This costs
#     ARC-PO about 1.1M of its 50M steps before the first gradient step.
#   * PPO is on-policy: it shares the environment, budget and evaluation only (see the ppo case).
# Every method trains for at least 50M steps; rounding up to whole epochs ends the runs at
# 50.9M (sac, td3), 51.9M (crl) and 52.9M (arcpo, whose longer prefill is included).
#
# Usage (from the JaxARCPO folder):
#   METHOD=arcpo                                 bash scripts/run_benchmark.sh
#   METHOD=crl                                   bash scripts/run_benchmark.sh
#   METHOD=sac                                   bash scripts/run_benchmark.sh
#   METHOD=sac TAG=sac_her AGENT_ARGS=--use-her  bash scripts/run_benchmark.sh
#   METHOD=td3                                   bash scripts/run_benchmark.sh
#   METHOD=td3 TAG=td3_her AGENT_ARGS=--use-her  bash scripts/run_benchmark.sh
#   METHOD=ppo                                   bash scripts/run_benchmark.sh
# TAG must differ whenever the same METHOD runs twice with different flags, or the second run
# finds the first one's log and skips itself. Other knobs, e.g.
#   ENVS="pusher_easy simple_big_maze" SEEDS="0 1" DEVICE=1 bash scripts/run_benchmark.sh
#
# Each run writes, relative to the repository root:
#   arcpo_results/<tag>_<env>_seed<seed>.log          the full training log
#   runs/run_<tag>_<env>_s_<seed>/metrics.csv         one row per evaluation
#   runs/run_<tag>_<env>_s_<seed>/ckpt/final          the trained parameters
#   runs/run_<tag>_<env>_s_<seed>/args.pkl            the configuration the run used
#   runs/run_<tag>_<env>_s_<seed>/<tag>_<env>_<step>.html   videos of the policy during training
# scripts/collect_results.py turns the metrics.csv files into the comparison table, and
# scripts/demo_arcpo.py replays an ARC-PO run from its ckpt/final.
# An existing log is never overwritten: that run is skipped (move the log away to re-run).
# Seeds are the outer loop, so a sweep stopped early still covers every environment.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

METHOD=${METHOD:-arcpo}
# Name the runs with: SAC and SAC+HER are the same agent with a different flag, so without a
# separate tag they would write to the same log and the second one would be skipped.
#   METHOD=sac TAG=sac_her AGENT_ARGS=--use-her
TAG=${TAG:-$METHOD}
SHARE_BATCH_UNROLL=1              # pass the shared batch_size / unroll_length (see the ppo case)
ENVS=${ENVS:-"simple_big_maze pusher_hard cheetah pusher_easy"}
SEEDS=${SEEDS:-"0 1 2 3"}          # the paper reports the IQM over 10 seeds
NUM_ENVS=${NUM_ENVS:-1024}
HUMANOID_NUM_ENVS=${HUMANOID_NUM_ENVS:-512}   # only relevant if humanoid is in ENVS
TOTAL_ENV_STEPS=${TOTAL_ENV_STEPS:-50000000}
EPISODE_LENGTH=${EPISODE_LENGTH:-1001}
NUM_EVALS=${NUM_EVALS:-50}
NUM_EVAL_ENVS=${NUM_EVAL_ENVS:-256}
# Every VIS_INTERVAL-th evaluation also writes an HTML video of the current policy into the run
# directory. Rendering is a 5000-step single-environment rollout outside the training loop (own
# random key, no effect on the results) and costs 0.5-2.5 minutes each, so the upstream default
# of 5 (ten videos) is 25 minutes of a 100-minute pusher run. 24 keeps three: the start, the
# middle and evaluation 48, which is the final policy for SAC/TD3/PPO (their evaluations are
# numbered 0-48 after an initial one at step 0) and the one before last for ARC-PO/CRL (0-49),
# whose final policy is saved in ckpt/final either way.
VIS_INTERVAL=${VIS_INTERVAL:-24}
DISCOUNTING=${DISCOUNTING:-0.99}
BATCH_SIZE=${BATCH_SIZE:-256}
UNROLL_LENGTH=${UNROLL_LENGTH:-62}
MAX_REPLAY_SIZE=${MAX_REPLAY_SIZE:-10000}
LOG_DIR=${LOG_DIR:-arcpo_results}
# default to this folder's uv environment (.venv) when it exists
if [ -x .venv/bin/python ]; then PYTHON=${PYTHON:-.venv/bin/python}; else PYTHON=${PYTHON:-python}; fi
DEVICE=${DEVICE:-}                 # GPU index; empty: let JAX choose
RUN_ARGS=${RUN_ARGS:-}             # extra run options, e.g. "--visualization-interval 10"
AGENT_ARGS=${AGENT_ARGS:-}         # extra agent options, see `python run.py <method> --help`

# per-method defaults: ARC-PO needs the longer prefill and carries its own learning rates;
# every baseline is left on its released defaults so we are comparing against the real method
case $METHOD in
    arcpo)
        MIN_REPLAY_SIZE=${MIN_REPLAY_SIZE:-2100}
        method_args=(--policy-lr "${POLICY_LR:-6e-4}" --critic-lr "${CRITIC_LR:-3e-4}")
        ;;
    crl|sac|td3)
        MIN_REPLAY_SIZE=${MIN_REPLAY_SIZE:-1000}
        method_args=()
        ;;
    ppo)
        # On-policy, so it shares the environment, budget and evaluation protocol but not the
        # algorithm-level configuration: it has no replay buffer, its `batch_size` is a minibatch
        # leading dimension rather than a sampled batch, its `unroll_length` sets the horizon the
        # PPO loss is computed over, and its networks come from brax's make_ppo_networks instead
        # of the [256, 256] used by the others. Forcing those three to the off-policy values would
        # be a change we cannot justify or validate, so PPO keeps its own defaults for them.
        MIN_REPLAY_SIZE=
        SHARE_BATCH_UNROLL=0
        method_args=()
        # PPO also cannot use 1024 parallel environments. One PPO iteration consumes exactly the
        # rollout it just collected, so brax asserts batch_size * num_minibatches % num_envs == 0
        # (ppo.py:141) and reshapes the rollout into batch_size * num_minibatches // num_envs
        # chunks (ppo.py:311). The authors' PPO defaults are batch_size 32 and num_minibatches 16,
        # i.e. 512 trajectories per iteration, so num_envs must divide 512: at 1024 the assertion
        # fails before training starts. 512 keeps every PPO hyperparameter at the authors' value
        # (it is also what the repo's own scripts/train.sh uses) and leaves the comparison where it
        # belongs, on the 50M environment-step budget, which is unchanged. The alternative, 1024
        # envs with num_minibatches 32, would double PPO's data per update (its UTD ratio goes from
        # 5120 to 10240 environment steps) -- a change to a tuned hyperparameter of the baseline.
        NUM_ENVS=${PPO_NUM_ENVS:-512}
        ;;
    *)
        echo "unknown METHOD '$METHOD' (expected arcpo, crl, sac, td3 or ppo)" >&2; exit 2 ;;
esac

for v in NUM_ENVS TOTAL_ENV_STEPS EPISODE_LENGTH NUM_EVALS BATCH_SIZE; do
    case ${!v} in
        ''|*[!0-9]*|0) echo "$v must be a positive integer (got '${!v}')" >&2; exit 2 ;;
    esac
done

# Several runs can share one GPU: each takes a bounded slice instead of JAX's default 75% of the
# card. Raise it (e.g. .9) when a run has the GPU to itself.
export XLA_PYTHON_CLIENT_MEM_FRACTION=${XLA_PYTHON_CLIENT_MEM_FRACTION:-.3}
if [ -n "$DEVICE" ]; then
    export CUDA_VISIBLE_DEVICES=$DEVICE
fi
# MUJOCO_GL is deliberately not set: the trajectory videos use brax's HTML renderer, which needs
# no GL, and importing mujoco with MUJOCO_GL=egl fails on nodes without an EGL driver.

mkdir -p "$LOG_DIR"

failed=0
for seed in $SEEDS; do
    for env in $ENVS; do
        num_envs=$NUM_ENVS
        if [ "$env" = humanoid ]; then
            num_envs=$HUMANOID_NUM_ENVS
        fi
        name="${TAG}_${env}_seed${seed}"
        log="$LOG_DIR/${name}.log"
        if [ -e "$log" ]; then
            echo "[$(date '+%F %T')] skip  $name: $log exists (move it away to re-run)"
            continue
        fi
        episode_length=$EPISODE_LENGTH
        batch_size=$BATCH_SIZE
        unroll_length=$UNROLL_LENGTH
        total_env_steps=$TOTAL_ENV_STEPS
        min_replay_size=$MIN_REPLAY_SIZE
        env_agent_args=()
        case $env in
            arm_*)
                # The robot-arm environments cannot use the 1000-step settings: their episodes
                # are 100 or 150 steps (the observation carries a timestep built on that length),
                # and their authors report that they need far more gradient steps per sample
                # (jaxgcrl/envs/manipulation/environment_descriptions.md). These are the authors'
                # settings, applied to every method alike: unroll = episode length, layer norm,
                # and batch 256 / train_step_multiplier 16 (UTD 1:16) for reach, batch 128 /
                # multiplier 64 (UTD 1:2) for the others. At UTD 1:2 a run costs about eight
                # times the gradient work per environment step, so the default budget is 20M
                # steps (ARM_TOTAL_ENV_STEPS), which is already past where the authors' own
                # curves have separated.
                case $env in
                    arm_reach|arm_grasp) episode_length=101 ;;
                    *)                   episode_length=151 ;;
                esac
                unroll_length=$episode_length
                total_env_steps=${ARM_TOTAL_ENV_STEPS:-20000000}
                case $env in
                    arm_reach) batch_size=256; arm_multiplier=16 ;;
                    *)         batch_size=128; arm_multiplier=64 ;;
                esac
                case $METHOD in
                    arcpo|crl|sac) env_agent_args=(--train-step-multiplier "$arm_multiplier" --use-ln) ;;
                    td3)           env_agent_args=(--train-step-multiplier "$arm_multiplier") ;;  # no layer-norm option
                esac
                if [ "$METHOD" = arcpo ]; then
                    # ARC samples windows of two episodes; the prefill has to cover one
                    min_replay_size=$(( 2 * episode_length + 8 ))
                fi
                ;;
        esac
        replay_args=()
        if [ -n "$min_replay_size" ]; then
            replay_args=(--min-replay-size "$min_replay_size" --max-replay-size "$MAX_REPLAY_SIZE")
        fi
        batch_unroll_args=()
        if [ "$SHARE_BATCH_UNROLL" = 1 ]; then
            batch_unroll_args=(--batch-size "$batch_size" --unroll-length "$unroll_length")
        fi
        # run options go before the method name, the method's own options after it
        # shellcheck disable=SC2206  # PYTHON / RUN_ARGS / AGENT_ARGS may hold several words
        cmd=($PYTHON -u run.py --env "$env" --seed "$seed" --exp-name "${TAG}_${env}"
             --num-envs "$num_envs" --num-eval-envs "$NUM_EVAL_ENVS"
             --total-env-steps "$total_env_steps" --num-evals "$NUM_EVALS"
             --episode-length "$episode_length" --visualization-interval "$VIS_INTERVAL"
             --no-log-wandb $RUN_ARGS
             "$METHOD" ${method_args[@]+"${method_args[@]}"}
             --discounting "$DISCOUNTING" ${batch_unroll_args[@]+"${batch_unroll_args[@]}"}
             ${replay_args[@]+"${replay_args[@]}"}
             ${env_agent_args[@]+"${env_agent_args[@]}"}
             $AGENT_ARGS)
        echo "[$(date '+%F %T')] start $name -> $log"
        {
            echo "[run] $(date '+%F %T') $name | device: ${CUDA_VISIBLE_DEVICES:-default} | code: $(git rev-parse --short HEAD 2>/dev/null)$(git diff --quiet 2>/dev/null || echo '+changes')"
            echo "[run] command: ${cmd[*]}"
            if [ ${#method_args[@]} -eq 0 ]; then
                echo "[run] agent hyperparameters left at $METHOD's released defaults (no overrides)"
            fi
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
