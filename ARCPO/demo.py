import torch
import numpy as np
from arguments import get_args
from rl_modules.models import actor
from rl_modules.gym_compat import make_compat_env

"""
Watch a trained actor play. Loads <save-dir>/<env>/model.pt (o/g normalizer
stats + actor weights) and rolls out the deterministic policy with rendering.

Run (from this folder):
    uv run python demo.py --env-name FetchPush-v4 --save-dir pretrained/ --demo-length 10
    uv run python demo.py --env-name PointMaze_UMaze-v3 --save-dir saved_models_arc_po/arc_po_np8_seed0/

Headless remote (no display): set render_mode='rgb_array' below and dump frames,
or run on a machine with a display / virtual framebuffer (xvfb-run).
"""

# normalize an (obs, goal) pair with the saved stats, exactly as in training
def process_inputs(o, g, o_mean, o_std, g_mean, g_std, args):
    o = np.clip(o, -args.clip_obs, args.clip_obs)
    g = np.clip(g, -args.clip_obs, args.clip_obs)
    o_norm = np.clip((o - o_mean) / o_std, -args.clip_range, args.clip_range)
    g_norm = np.clip((g - g_mean) / g_std, -args.clip_range, args.clip_range)
    inputs = np.concatenate([o_norm, g_norm])
    return torch.tensor(inputs, dtype=torch.float32).unsqueeze(0)


if __name__ == '__main__':
    args = get_args()

    # load normalizer stats + actor weights
    model_path = args.save_dir + args.env_name + '/model.pt'
    o_mean, o_std, g_mean, g_std, actor_state = torch.load(
        model_path, map_location=lambda storage, loc: storage, weights_only=False)

    # render_mode='human' opens the viewer; the compat shim also forces maze envs to
    # continuing_task=False + sparse reward and normalizes info['success'] -> ['is_success'].
    env = make_compat_env(args.env_name, render_mode='human')

    observation = env.reset()
    env_params = {'obs': observation['observation'].shape[0],
                  'goal': observation['desired_goal'].shape[0],
                  'action': env.action_space.shape[0],
                  'action_max': env.action_space.high[0]}

    actor_network = actor(env_params)
    actor_network.load_state_dict(actor_state)
    actor_network.eval()

    successes = []
    for i in range(args.demo_length):
        observation = env.reset()
        obs, g = observation['observation'], observation['desired_goal']
        reached = 0.0
        for _ in range(env._max_episode_steps):
            inputs = process_inputs(obs, g, o_mean, o_std, g_mean, g_std, args)
            with torch.no_grad():
                action = actor_network(inputs).numpy().squeeze()
            observation, _, _, info = env.step(action)  # render_mode='human' auto-renders here
            obs = observation['observation']
            # "reached at any point in the episode" (matches the training eval metric)
            reached = max(reached, float(info.get('is_success', info.get('success', 0.0))))
        successes.append(reached)
        print('episode {:2d} | success: {:.0f}'.format(i, reached))

    print('success rate over {} episodes: {:.3f}'.format(len(successes), float(np.mean(successes))))
    env.close()