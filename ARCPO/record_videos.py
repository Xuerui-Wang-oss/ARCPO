"""
Record MP4 videos of trained ARC-PO actors (<model-dir>/<EnvId>/model.pt).

Run from this folder:
    uv run python record_videos.py                                   # all 12 envs, pretrained models
    uv run python record_videos.py FetchPush-v4 --episodes 3
    uv run python record_videos.py PointMaze_Large-v3 --scan --episodes 50   # which seeds succeed
    uv run python record_videos.py PointMaze_Large-v3 --seeds 4 5 6 7 8
    uv run python record_videos.py FetchPush-v4 --model-dir saved_models_arc_po/arc_po_np8_seed0

Each video plays N episodes of the deterministic policy, back to back, with a short
pause after each one. Episodes are not cherry-picked: seeds 0..N-1, outcome printed.
"""
import argparse
import os
import sys

import imageio.v2 as imageio
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from rl_modules.gym_compat import make_compat_env  # noqa: E402
from rl_modules.models import actor  # noqa: E402

CLIP_OBS, CLIP_RANGE = 200.0, 5.0  # training defaults (arguments.py)
ENVS = ['FetchReach-v4', 'FetchPush-v4', 'FetchPickAndPlace-v4', 'FetchSlide-v4',
        'HandManipulateBlockRotateZ-v1', 'HandManipulateBlockRotateXYZ-v1',
        'HandManipulateEggRotate-v1', 'HandManipulatePenRotate-v1',
        'PointMaze_UMaze-v3', 'PointMaze_Medium-v3', 'PointMaze_Medium_Diverse_G-v3', 'PointMaze_Large-v3']


def preprocess(o, g, o_mean, o_std, g_mean, g_std):
    o = np.clip(o, -CLIP_OBS, CLIP_OBS)
    g = np.clip(g, -CLIP_OBS, CLIP_OBS)
    o = np.clip((o - o_mean) / o_std, -CLIP_RANGE, CLIP_RANGE)
    g = np.clip((g - g_mean) / g_std, -CLIP_RANGE, CLIP_RANGE)
    return torch.tensor(np.concatenate([o, g]), dtype=torch.float32).unsqueeze(0)


def record(env_name, seeds, out_dir, size, model_dir, scan=False):
    o_mean, o_std, g_mean, g_std, state = torch.load(
        os.path.join(model_dir, env_name, 'model.pt'), map_location='cpu', weights_only=False)
    kw = {} if scan else dict(render_mode='rgb_array', width=size, height=size)
    env = make_compat_env(env_name, **kw)
    raw = env.env
    fps = int(raw.metadata.get('render_fps', 25))
    # maze envs run at 100+ Hz: show every k-th frame so the video plays at ~real time at <=50 fps
    stride = max(1, round(fps / 50))
    out_fps = max(1, round(fps / stride))

    env.seed(0)
    first = env.reset()
    net = actor({'obs': first['observation'].shape[0], 'goal': first['desired_goal'].shape[0],
                 'action': env.action_space.shape[0], 'action_max': float(env.action_space.high[0])})
    net.load_state_dict(state)
    net.eval()

    path = os.path.join(out_dir, f'arcpo_{env_name}.mp4')
    writer = None if scan else imageio.get_writer(path, fps=out_fps, codec='libx264', quality=8,
                                                  macro_block_size=8, ffmpeg_log_level='error')
    put = (lambda f: None) if scan else writer.append_data
    render = (lambda: None) if scan else raw.render
    results = []
    for ep in seeds:
        env.seed(ep)
        obs = env.reset()
        reached = 0.0
        frame = render()
        put(frame)
        for t in range(env._max_episode_steps):
            with torch.no_grad():
                a = net(preprocess(obs['observation'], obs['desired_goal'],
                                   o_mean, o_std, g_mean, g_std)).numpy().squeeze(0)
            obs, _, done, info = env.step(a)
            reached = max(reached, float(info['is_success']))
            frame = render()
            if t % stride == 0:
                put(frame)
            if done:
                break
        for _ in range(out_fps // 2):  # half-second pause between episodes
            put(frame)
        results.append(reached)
    env.close()
    if scan:
        print(f'{env_name}: success {int(sum(results))}/{len(seeds)}')
        print('  succeeded seeds:', [s for s, r in zip(seeds, results) if r])
        print('  failed seeds:   ', [s for s, r in zip(seeds, results) if not r])
        return results
    writer.close()
    print(f'{env_name:32s} seeds {list(seeds)} success {int(sum(results))}/{len(seeds)}  -> {path}', flush=True)
    return results


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('envs', nargs='*', default=ENVS)
    p.add_argument('--episodes', type=int, default=5, help='seeds 0..N-1 (unless --seeds)')
    p.add_argument('--seeds', type=int, nargs='+', help='explicit episode seeds to record')
    p.add_argument('--scan', action='store_true', help='no video: print which seeds succeed')
    p.add_argument('--size', type=int, default=480)
    p.add_argument('--model-dir', default=os.path.join(HERE, 'pretrained'))
    p.add_argument('--out-dir', default=os.path.join(HERE, 'videos'))
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    for e in a.envs:
        record(e, a.seeds or list(range(a.episodes)), a.out_dir, a.size, a.model_dir, scan=a.scan)
