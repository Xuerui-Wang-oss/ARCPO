set -uo pipefail
cd "$(dirname "$0")" || exit 1

NP=${NP:-8}                       # MPI workers per run
SEEDS=${SEEDS:-"0"}
ENVS=${ENVS:-"FetchReach-v4 FetchPush-v4 FetchPickAndPlace-v4 FetchSlide-v4
              HandManipulateBlockRotateZ-v1 HandManipulateBlockRotateXYZ-v1 HandManipulateEggRotate-v1 HandManipulatePenRotate-v1
              PointMaze_UMaze-v3 PointMaze_Medium-v3 PointMaze_Medium_Diverse_G-v3 PointMaze_Large-v3"}
N_EPOCHS=${N_EPOCHS:-200}
MAX_PARALLEL=${MAX_PARALLEL:-1}   # runs at once; each uses NP processes (1 on a 10-core Mac)
RUN_NAME=${RUN_NAME:-arc_po}      # prefix of log and checkpoint names
LOG_DIR=${LOG_DIR:-arc_po_results}
SAVE_ROOT=${SAVE_ROOT:-saved_models_arc_po}
# default to the interpreter and mpirun of this folder's uv environment (.venv) when it exists
if [ -x .venv/bin/python ]; then PYTHON=${PYTHON:-.venv/bin/python}; else PYTHON=${PYTHON:-python}; fi
if [ -x .venv/bin/mpirun ]; then MPIRUN=${MPIRUN:-.venv/bin/mpirun}; else MPIRUN=${MPIRUN:-mpirun}; fi
EXTRA_ARGS=${EXTRA_ARGS:-}

for v in NP N_EPOCHS MAX_PARALLEL; do
    case ${!v} in
        ''|*[!0-9]*|0) echo "$v must be a positive integer (got '${!v}')" >&2; exit 2 ;;
    esac
done
case $RUN_NAME in
    ''|*[!A-Za-z0-9_.-]*) echo "RUN_NAME may only contain letters, digits, '_', '.', '-' (got '$RUN_NAME')" >&2; exit 2 ;;
esac

# Each mpirun binds its ranks to cores 0..NP-1 on Linux, unaware of the other jobs; let the
# OS place concurrent jobs instead (no effect on macOS, which has no binding).
bind=()
if [ "$MAX_PARALLEL" -gt 1 ]; then
    bind=(--bind-to none)
fi

# one thread per MPI worker, set before python starts so numpy's BLAS picks it up too
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1

mkdir -p "$LOG_DIR"

short_name() {
    case "$1" in
        FetchReach-*) echo "fetch_reach" ;;
        FetchPush-*) echo "fetch_push" ;;
        FetchPickAndPlace-*) echo "fetch_pick" ;;
        FetchSlide-*) echo "fetch_slide" ;;
        HandManipulateBlockRotateZ-*) echo "hand_block_z" ;;
        HandManipulateBlockRotateXYZ-*) echo "hand_block_xyz" ;;
        HandManipulateEggRotate-*) echo "hand_egg_rotate" ;;
        HandManipulatePenRotate-*) echo "hand_pen_rotate" ;;
        PointMaze_UMaze-*) echo "pointmaze_umaze" ;;
        PointMaze_Medium_Diverse_G-*) echo "pointmaze_medium_diverse_g" ;;
        PointMaze_Medium-*) echo "pointmaze_medium" ;;
        PointMaze_Large-*) echo "pointmaze_large" ;;
        *) echo "$1" ;;
    esac
}

if command -v shasum > /dev/null 2>&1; then SHA1=shasum; else SHA1=sha1sum; fi
# short sha1 over the files train.py runs, written into every log so it can be matched to its code
code_sha1() {
    find train.py arguments.py rl_modules her_modules mpi_utils -name '*.py' \
        | LC_ALL=C sort | xargs "$SHA1" | "$SHA1" | cut -c1-12
}

pids=()
names=()
for env in $ENVS; do
    for seed in $SEEDS; do
        name="${RUN_NAME}_$(short_name "$env")_seed${seed}"
        log="$LOG_DIR/${name}.log"
        if [ -e "$log" ]; then
            echo "[$(date '+%F %T')] skip  $name: $log exists (move it away to re-run)"
            continue
        fi
        # throttle: wait for a free slot
        while [ "$(jobs -rp | wc -l)" -ge "$MAX_PARALLEL" ]; do
            sleep 30
        done
        # train.py makes only the <env> level below save_dir; the trailing / is what demo.py expects
        save_dir="$SAVE_ROOT/${RUN_NAME}_np${NP}_seed${seed}/"
        mkdir -p "$save_dir"
        # -m mpi4py: an exception on any rank aborts the whole job instead of hanging it.
        # shellcheck disable=SC2206  # MPIRUN / PYTHON / EXTRA_ARGS may hold several words
        cmd=($MPIRUN ${bind[@]+"${bind[@]}"} -np "$NP" $PYTHON -u -m mpi4py train.py
             --env-name "$env" --seed "$seed" --n-epochs "$N_EPOCHS" --save-dir "$save_dir" $EXTRA_ARGS)
        echo "[$(date '+%F %T')] start $name -> $log"
        {
            echo "[run] $(date '+%F %T') $name | workers: $NP | code sha1: $(code_sha1)"
            echo "[run] command: ${cmd[*]}"
        } > "$log"
        "${cmd[@]}" >> "$log" 2>&1 &
        pids+=("$!")
        names+=("$name")
    done
done

failed=0
for i in "${!pids[@]}"; do
    if wait "${pids[$i]}"; then
        echo "[$(date '+%F %T')] done   ${names[$i]}"
    else
        echo "[$(date '+%F %T')] FAILED ${names[$i]} (see $LOG_DIR/${names[$i]}.log)"
        failed=1
    fi
done
exit "$failed"
