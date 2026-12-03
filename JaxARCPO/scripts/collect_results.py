"""Collect the per-run metrics.csv files into one table, and optionally plot them.

Each run writes runs/run_<method>_<env>_s_<seed>/metrics.csv (one row per evaluation).
This gathers them into a long CSV with columns method, env, seed, step, walltime_min and the
metrics, and prints the final success rate per (env, method): each seed's mean over its last few
evaluations, then mean +/- standard error over seeds, plus the interquartile mean (IQM) the
JaxGCRL paper reports (with fewer than four seeds the IQM is just the mean). Runs that have not
finished are left out of the table and named next to it.

    python scripts/collect_results.py                      # every run under ./runs
    python scripts/collect_results.py --plot figure.png    # success rate vs. minutes, one panel per env
"""

import argparse
import csv
import glob
import os
import re
from collections import defaultdict

import numpy as np

RUN_RE = re.compile(r"run_(?P<name>.+)_s_(?P<seed>\d+)$")
# the metric the paper plots: "whether the agent reached the goal at least once during the episode"
SUCCESS = "eval/episode_success_any"
# the second metric of the paper: number of steps of the episode spent at the goal
TIME_NEAR = "eval/episode_success"
# Environment names (jaxgcrl.utils.env.legal_envs, kept here so this script needs no JAX). Both
# the method tag and the environment contain underscores ("sac_her", "pusher_hard"), so a run
# name can only be split by knowing where the environment name starts.
ENVS = (
    "ant", "ant_random_start", "ant_ball", "ant_push", "humanoid", "reacher", "cheetah",
    "pusher_easy", "pusher_hard", "pusher_reacher", "pusher2",
    "arm_reach", "arm_grasp", "arm_push_easy", "arm_push_hard", "arm_binpick_easy", "arm_binpick_hard",
    "ant_ball_maze", "ant_u_maze", "ant_big_maze", "ant_hardest_maze",
    "humanoid_u_maze", "humanoid_big_maze", "humanoid_hardest_maze",
    "simple_u_maze", "simple_big_maze", "simple_hardest_maze",
)  # fmt: skip


def parse_run_dir(path):
    """method, env, seed from a run directory name (exp_name is '<method>_<env>')."""
    match = RUN_RE.match(os.path.basename(path.rstrip("/")))
    if not match:
        return None
    name, seed = match.group("name"), int(match.group("seed"))
    # longest environment name first: "arcpo_ant_big_maze" is ant_big_maze, not big_maze or maze
    for env in sorted(ENVS, key=len, reverse=True):
        if name.endswith("_" + env):
            return name[: -len(env) - 1], env, seed
    return None


def read_runs(runs_dir):
    rows = []
    for run_dir in sorted(glob.glob(os.path.join(runs_dir, "run_*_s_*"))):
        parsed = parse_run_dir(run_dir)
        csv_path = os.path.join(run_dir, "metrics.csv")
        if parsed is None or not os.path.exists(csv_path):
            continue
        method, env, seed = parsed
        with open(csv_path) as f:
            for row in csv.DictReader(f):
                record = {"method": method, "env": env, "seed": seed, "step": int(row["step"])}
                record["walltime_min"] = float(row.get("training/walltime", "nan") or "nan") / 60
                for key, value in row.items():
                    if key.startswith(("eval/", "training/")):
                        record[key] = float(value) if value not in ("", None) else float("nan")
                rows.append(record)
    return rows


def iqm(values):
    """Interquartile mean: the mean of the middle 50% of the values."""
    values = np.sort(np.asarray(values, dtype=float))
    if values.size < 4:
        return float(np.mean(values))
    low, high = int(np.floor(values.size * 0.25)), int(np.ceil(values.size * 0.75))
    return float(np.mean(values[low:high]))


def normalized_auc(steps, values, upto):
    """Area under the success-rate curve from step 0 to `upto`, divided by `upto` (so 0..1).

    The curve starts at (0, 0) unless the run evaluated at step 0 itself, is linear between
    evaluations, and is cut at `upto` by interpolation, so runs that end at slightly different
    step counts (the methods round up to whole epochs differently) are compared on one range.
    A run that stops before `upto` is extended with its last value.
    """
    xs, ys = list(steps), list(values)
    if xs[0] > 0:
        xs, ys = [0] + xs, [0.0] + ys
    if xs[-1] < upto:
        xs, ys = xs + [upto], ys + [ys[-1]]
    area = 0.0
    for (x0, y0), (x1, y1) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
        if x0 >= upto:
            break
        if x1 > upto:  # cut the last segment at `upto`
            y1 = y0 + (y1 - y0) * (upto - x0) / (x1 - x0)
            x1 = upto
        area += (x1 - x0) * (y0 + y1) / 2
    return area / upto


def summarize(rows, last, expected_evals, auc_steps):
    """Final performance per (method, env): each seed's mean over its last `last` evaluations.

    One evaluation is 256 episodes, so a single point of a 0.2 success rate has a standard error
    of about 0.025 and two evaluations of the same policy easily differ by 0.1. Averaging the
    last few evaluations of each seed removes that evaluation noise; the spread that is then
    reported (standard error over seeds) is the one between training runs. The same rule is
    applied to every method.
    """
    curves = defaultdict(lambda: defaultdict(list))  # (env, method) -> seed -> [(step, success, time near)]
    for row in rows:
        if SUCCESS in row:
            curves[(row["env"], row["method"])][row["seed"]].append(
                (row["step"], row[SUCCESS], row.get(TIME_NEAR, float("nan")), row["walltime_min"])
            )
    print(f"\n{SUCCESS}: mean of each seed's last {last} evaluations, then mean +/- standard error over seeds")
    print(f"AUC: area under that curve over the first {auc_steps / 1e6:g}M steps, normalized to 0..1, mean +/- stderr over seeds")
    print(f"{'env':18s} {'method':10s} {'seeds':>5s} {'success':>8s} {'stderr':>7s} {'IQM':>7s} "
          f"{'AUC':>7s} {'stderr':>7s} {'time near':>9s} {'minutes':>8s}  note")
    previous_env = None
    for (env, method), per_seed in sorted(curves.items()):
        if previous_env not in (None, env):
            print()
        previous_env = env
        values, near, minutes, aucs, unfinished = [], [], [], [], []
        for seed, curve in sorted(per_seed.items()):
            curve.sort()
            if expected_evals and len(curve) < expected_evals:
                unfinished.append(f"seed {seed}: {len(curve)}/{expected_evals}")
                continue  # a run that has not finished is not a final result
            tail = curve[-last:]
            values.append(np.mean([p[1] for p in tail]))
            near.append(np.mean([p[2] for p in tail]))
            minutes.append(curve[-1][3])
            aucs.append(normalized_auc([p[0] for p in curve], [p[1] for p in curve], auc_steps))
        note = ("unfinished, left out: " + ", ".join(unfinished)) if unfinished else ""
        if not values:
            print(f"{env:18s} {method:10s} {0:5d} {'-':>8s} {'-':>7s} {'-':>7s} {'-':>7s} {'-':>7s} {'-':>9s} {'-':>8s}  {note}")
            continue
        spread = lambda x: float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")
        print(f"{env:18s} {method:10s} {len(values):5d} {np.mean(values):8.3f} {spread(values):7.3f} {iqm(values):7.3f} "
              f"{np.mean(aucs):7.3f} {spread(aucs):7.3f} {np.nanmean(near):9.1f} {np.nanmean(minutes):8.1f}  {note}")


def plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    envs = sorted({row["env"] for row in rows})
    methods = sorted({row["method"] for row in rows})
    columns = min(4, len(envs))
    figure, axes = plt.subplots(
        -(-len(envs) // columns), columns, figsize=(3.2 * columns, 2.6 * -(-len(envs) // columns)), squeeze=False
    )
    for index, env in enumerate(envs):
        ax = axes[index // columns][index % columns]
        for method in methods:
            # one curve per seed -> mean and standard error at each evaluation
            per_seed = defaultdict(list)
            for row in rows:
                if row["env"] == env and row["method"] == method and SUCCESS in row:
                    per_seed[row["seed"]].append((row["walltime_min"], row[SUCCESS]))
            if not per_seed:
                continue
            length = min(len(v) for v in per_seed.values())
            curves = np.array([[value for _, value in sorted(v)[:length]] for v in per_seed.values()])
            minutes = np.mean([[t for t, _ in sorted(v)[:length]] for v in per_seed.values()], axis=0)
            mean = curves.mean(axis=0)
            stderr = curves.std(axis=0, ddof=1) / np.sqrt(len(curves)) if len(curves) > 1 else np.zeros(length)
            line, = ax.plot(minutes, mean, label=method)
            ax.fill_between(minutes, mean - stderr, mean + stderr, alpha=0.2, color=line.get_color())
        ax.set_title(env)
        ax.set_xlabel("Time in minutes")
        ax.set_ylabel("Success rate")
        ax.set_ylim(-0.02, 1.02)
    for index in range(len(envs), len(axes) * columns):
        axes[index // columns][index % columns].axis("off")
    axes[0][0].legend()
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    print("wrote", path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs-dir", default="runs", help="directory of run_* folders (default: %(default)s)")
    parser.add_argument("-o", "--out", default="results.csv", help="output CSV (default: %(default)s)")
    parser.add_argument("--plot", help="also write a success-rate figure to this path")
    parser.add_argument("--last", type=int, default=5,
                        help="evaluations averaged per seed for the final number (default: %(default)s, the last 10%% of a run)")
    parser.add_argument("--expected-evals", type=int, default=50,
                        help="evaluations of a finished run; shorter runs are left out of the table "
                             "(default: %(default)s, 0 to include everything)")
    parser.add_argument("--auc-steps", type=float, default=50e6,
                        help="the AUC is taken over the first this many environment steps (default: 50M)")
    args = parser.parse_args()

    rows = read_runs(args.runs_dir)
    if not rows:
        print("no metrics.csv found under", args.runs_dir)
        return
    fields = ["method", "env", "seed", "step", "walltime_min"]
    fields += sorted({k for row in rows for k in row} - set(fields))
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows from {len({(r['method'], r['env'], r['seed']) for r in rows})} runs to {args.out}")
    summarize(rows, args.last, args.expected_evals, args.auc_steps)
    if args.plot:
        plot(rows, args.plot)


if __name__ == "__main__":
    main()
