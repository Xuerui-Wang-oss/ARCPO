"""Render a trained ARC-PO policy to an MP4 and a GIF you can put in a README.

`demo_arcpo.py` writes brax's interactive HTML viewer, which needs a browser and a network
connection (it pulls two scripts from unpkg). This writes plain video files instead:

    uv run python scripts/render_arcpo_video.py pretrained/pusher_hard
    uv run python scripts/render_arcpo_video.py pretrained/cheetah --rollouts 3 --width 640

MuJoCo's offscreen renderer draws the frames, so no browser is involved. On a Mac this runs on
the CPU and takes a couple of minutes per environment.

The camera matters more than anything else here: `pusher_easy` and `pusher_hard` define no
camera at all, and the MuJoCo default sits far away and points at the origin, which renders the
arm as a few pixels in the distance. CAMERAS below fixes one view per environment.
"""

import argparse
import os
import pickle
import sys

import jax
import mujoco
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from demo_arcpo import build_actor, load_run  # noqa: E402

from jaxgcrl.utils.env import create_env  # noqa: E402

# Per environment: either the name of a camera defined in the model, or an explicit free camera
# (distance in metres, elevation and azimuth in degrees, lookat in world coordinates).
#
# A "track" entry follows a body: the model's own `track` camera on cheetah sits about a metre
# from the torso and fills the frame with it, so the free camera is re-aimed every frame instead.
# simple_big_maze is 28 m across, which needs a view from well above it, or only one corridor is
# visible. The pushers have no camera in the model at all.
CAMERAS = {
    "cheetah": {"track": "torso", "distance": 5.0, "elevation": -12.0, "azimuth": 90.0},
    "simple_big_maze": {"distance": 44.0, "elevation": -72.0, "azimuth": 90.0, "lookat": (14.0, 14.0, 0.0)},
    "pusher_easy": {"distance": 2.6, "elevation": -30.0, "azimuth": 135.0, "lookat": (0.3, -0.1, -0.15)},
    "pusher_hard": {"distance": 2.6, "elevation": -30.0, "azimuth": 135.0, "lookat": (0.3, -0.1, -0.15)},
}
DEFAULT_CAMERA = {"distance": 6.0, "elevation": -25.0, "azimuth": 120.0, "lookat": (0.0, 0.0, 0.5)}


# Environments whose agent is the same grey as the floor and the goal, and so is impossible to
# follow in a small video: the maze agent is a ball a few pixels across in a 28 m maze, and the
# cheetah sits inside the goal sphere.
HIGHLIGHT_AGENT = {"simple_big_maze", "cheetah"}
GOAL_GEOMS = ("target", "goal", "goal_geom", "target_geom")


def recolor(model, env_name):
    """Translucent red goal, and a blue agent where it would otherwise be invisible.

    On cheetah the `target` geom is a sphere of radius 0.9 while the whole cheetah is about 1 m
    long, drawn in the same opaque grey, so the default render is a plain grey dome with the
    agent hidden inside it. This only changes colours in the renderer's copy of the model -- the
    physics, the policy and the recorded states are untouched.
    """
    for index in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, index)
        if name in GOAL_GEOMS:
            model.geom_rgba[index] = (0.85, 0.15, 0.15, 0.22)
        elif env_name in HIGHLIGHT_AGENT and model.geom_bodyid[index] != 0:
            # body 0 is the world: the maze walls and the floor hang off it, the agent's own
            # links do not, so this colours the agent and nothing else
            model.geom_rgba[index] = (0.15, 0.40, 0.90, 1.0)


def make_camera(model, spec):
    """A free mjvCamera from a CAMERAS entry, and the body id it follows (None if fixed)."""
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.distance = spec["distance"]
    camera.elevation = spec["elevation"]
    camera.azimuth = spec["azimuth"]
    tracked = None
    if "track" in spec:
        tracked = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, spec["track"])
        if tracked < 0:
            raise SystemExit(f"the model has no body named {spec['track']!r}")
    else:
        camera.lookat[:] = spec["lookat"]
    return camera, tracked


def rollout(env, act, params, episode_length, rollouts, seed, stride, attempts, hold):
    """Physics states of `rollouts` episodes, every `stride`-th step.

    Two things would otherwise ruin the video. First, the policy does not succeed in every
    episode (ARC-PO's success rate is 0.68 on pusher_hard), and an episode where the goal is
    never reached makes a confusing demo, so up to `attempts` episodes are run and the
    successful ones kept in order; if too few succeed, failures fill the rest and the caller is
    told. Second, these are goal-reaching tasks: the agent arrives after 150-250 of the 1001
    steps and then stands still on the goal for the remaining 750, which would be 80% of the
    clip as a frozen frame. Recording therefore stops `hold` steps after the goal is first
    reached. Nothing is cut from the evaluation -- the success rates in the paper are over the
    full 1001-step episodes -- only from what the video shows.
    """
    reset, step, jit_act = jax.jit(env.reset), jax.jit(env.step), jax.jit(act)
    good, bad = [], []
    for index in range(attempts):
        state = reset(jax.random.PRNGKey(seed + index))
        frames, since_hit = [], None
        for frame in range(episode_length):
            if frame % stride == 0:
                frames.append(state.pipeline_state)
            state = step(state, jit_act(params, state.obs))
            if bool(state.metrics["success"] > 0) and since_hit is None:
                since_hit = frame
            if since_hit is not None and frame - since_hit >= hold:
                break
        (good if since_hit is not None else bad).append(frames)
        print(f"  episode {index}: "
              + (f"reached the goal at step {since_hit}, {len(frames)} frames"
                 if since_hit is not None else f"did not reach the goal in {episode_length} steps"))
        if len(good) >= rollouts:
            break
    chosen = (good + bad)[:rollouts]
    return [state for episode in chosen for state in episode], len(good[:rollouts]), len(chosen)


def render(model, states, camera, tracked, width, height):
    renderer = mujoco.Renderer(model, height=height, width=width)
    data = mujoco.MjData(model)
    frames = []
    for state in states:
        data.qpos, data.qvel = np.asarray(state.q), np.asarray(state.qd)
        if hasattr(state, "mocap_pos") and hasattr(state, "mocap_quat"):
            data.mocap_pos, data.mocap_quat = np.asarray(state.mocap_pos), np.asarray(state.mocap_quat)
        mujoco.mj_forward(model, data)
        if tracked is not None:  # keep the agent centred as it moves
            camera.lookat[:] = data.xpos[tracked]
        renderer.update_scene(data, camera=camera)
        frames.append(renderer.render().copy())
    renderer.close()
    return frames


def write_mp4(frames, path, fps):
    try:
        import imageio.v2 as imageio
    except ImportError:
        print(f"  (skipping {path}: pip install imageio imageio-ffmpeg)")
        return
    # yuv420p and even dimensions, or the file will not play in a browser or on GitHub
    height, width = frames[0].shape[:2]
    cropped = [f[: height - height % 2, : width - width % 2] for f in frames]
    imageio.mimwrite(path, cropped, fps=fps, codec="libx264", quality=8,
                     output_params=["-pix_fmt", "yuv420p"])
    print(f"  wrote {path} ({os.path.getsize(path) / 1e6:.1f} MB)")


def write_gif(frames, path, fps, width, every, colors=96):
    """A smaller, shorter GIF from the same frames -- a README embeds a GIF, not an MP4."""
    frames = frames[::every]
    height = int(frames[0].shape[0] * width / frames[0].shape[1])
    images = [
        Image.fromarray(f).resize((width, height), Image.LANCZOS).quantize(colors=colors, method=Image.MEDIANCUT)
        for f in frames
    ]
    images[0].save(path, save_all=True, append_images=images[1:],
                   duration=int(1000 * every / fps), loop=0, optimize=True)
    print(f"  wrote {path} ({os.path.getsize(path) / 1e6:.1f} MB, {len(images)} frames)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", help="a directory holding args.pkl and ckpt/final")
    parser.add_argument("-o", "--out-dir", default=None, help="where to write (default: the run dir)")
    parser.add_argument("--rollouts", type=int, default=2, help="episodes to show (default: %(default)s)")
    parser.add_argument("--attempts", type=int, default=6,
                        help="episodes to run while looking for successful ones (default: %(default)s)")
    parser.add_argument("--episode-length", type=int, default=None, help="steps per episode (default: the run's)")
    parser.add_argument("--stride", type=int, default=2, help="keep every Nth physics step (default: %(default)s)")
    parser.add_argument("--hold", type=int, default=60,
                        help="steps to keep recording after the goal is reached (default: %(default)s)")
    parser.add_argument("--width", type=int, default=480)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--fps", type=int, default=25)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-gif", action="store_true")
    parser.add_argument("--gif-width", type=int, default=400, help="GIF width in pixels (default: %(default)s)")
    parser.add_argument("--gif-every", type=int, default=2, help="keep every Nth frame in the GIF (default: %(default)s)")
    parser.add_argument("--frames-only", type=str, default=None,
                        help="write single PNG frames to this prefix instead of a video (camera tuning)")
    args = parser.parse_args()

    config, actor_params = load_run(args.run_dir)
    run = config["run"]
    episode_length = args.episode_length or run.episode_length
    env = create_env(env_name=run.env, backend=run.backend)
    act = build_actor(config["agent"], env)
    model = env.sys.mj_model
    recolor(model, run.env)
    camera, tracked = make_camera(model, CAMERAS.get(run.env, DEFAULT_CAMERA))

    print(f"{run.env}: up to {args.rollouts} x {episode_length} steps, every {args.stride}th frame")
    states, succeeded, shown = rollout(env, act, actor_params, episode_length, args.rollouts,
                                       args.seed, args.stride, args.attempts, args.hold)
    print(f"  showing {shown} episode(s), {succeeded} of which reach the goal; {len(states)} frames")
    frames = render(model, states, camera, tracked, args.width, args.height)

    out_dir = args.out_dir or args.run_dir
    os.makedirs(out_dir, exist_ok=True)
    if args.frames_only:
        for index in (0, len(frames) // 3, 2 * len(frames) // 3, len(frames) - 1):
            path = f"{args.frames_only}_{run.env}_{index}.png"
            Image.fromarray(frames[index]).save(path)
            print(f"  wrote {path}")
        return
    write_mp4(frames, os.path.join(out_dir, f"arcpo_{run.env}.mp4"), args.fps)
    if not args.no_gif:
        write_gif(frames, os.path.join(out_dir, f"arcpo_{run.env}.gif"),
                  args.fps, args.gif_width, args.gif_every)


if __name__ == "__main__":
    main()
