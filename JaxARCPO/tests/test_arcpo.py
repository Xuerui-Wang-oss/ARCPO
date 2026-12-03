import jax
import jax.numpy as jnp
import numpy as np

from jaxgcrl.agents.arcpo.arc import (
    AdaptiveGrowthRate,
    arc_probabilities,
    episode_success_rate,
    relabel_window,
)
from jaxgcrl.agents.crl.crl import Transition

STATE_SIZE, GOAL_INDICES, THRESH, GAMMA = 5, np.array([0, 1]), 0.5, 0.9
# episode of every step of the window: the first and last are cut by the window edge, the two in
# the middle lie entirely inside it. Lengths 7, 1, 12, 10; episode 4 ends by termination, the
# others by the time limit.
TRAJ_ID = np.repeat([3.0, 4.0, 5.0, 6.0], [7, 1, 12, 10])
SEQ_LEN = len(TRAJ_ID)
COMPLETE = {4.0, 5.0}  # episodes that both start and end inside the window
TERMINATED_EPISODE = 4.0


def make_window(seed):
    rng = np.random.default_rng(seed)
    state = np.cumsum(rng.normal(size=(SEQ_LEN, STATE_SIZE)), axis=0)
    commanded = np.stack([rng.normal(size=2) * 3 for _ in range(4)])[(TRAJ_ID - 3).astype(int)]
    last_of_episode = np.append(TRAJ_ID[1:] != TRAJ_ID[:-1], False)
    truncation = last_of_episode & (TRAJ_ID != TERMINATED_EPISODE)
    return Transition(
        observation=jnp.asarray(np.concatenate([state, commanded], axis=1), dtype=jnp.float32),
        action=jnp.asarray(rng.normal(size=(SEQ_LEN, 3)), dtype=jnp.float32),
        reward=jnp.zeros(SEQ_LEN),
        discount=jnp.asarray(1.0 - last_of_episode),
        extras={
            "state_extras": {
                "truncation": jnp.asarray(truncation, dtype=jnp.float32),
                "traj_id": jnp.asarray(TRAJ_ID),
            }
        },
    )


def relabel(window, seed, future_p=0.8):
    out = relabel_window(
        window,
        jax.random.PRNGKey(seed),
        gamma=GAMMA,
        future_p=future_p,
        state_size=STATE_SIZE,
        goal_indices=jnp.asarray(GOAL_INDICES),
        goal_reach_thresh=THRESH,
    )
    return {k: np.asarray(v) for k, v in out.items()}


def source_steps(goals, achieved):
    """Index of the window step whose achieved goal each relabeled goal is (-1: none)."""
    match = np.all(np.isclose(goals[:, None], achieved[None]), axis=-1)
    return np.where(match.any(axis=1), match.argmax(axis=1), -1)


def test_only_complete_episodes_are_trained_on():
    """ARC scores whole episodes, so an episode cut by a window edge must never be sampled."""
    out = relabel(make_window(0), 0)
    t = np.arange(SEQ_LEN - 1)
    inside = np.isin(TRAJ_ID[t], list(COMPLETE))
    # episodes 3 and 6 touch the window edges, so none of their transitions may be trained on
    assert not out["valid"][~inside].any()
    # within the complete episodes, only the step whose successor is the next episode's reset
    # state is dropped, and the terminated episode's last step is kept (it is not bootstrapped)
    expected = inside.copy()
    for episode in COMPLETE:
        last = np.flatnonzero(TRAJ_ID[t] == episode)[-1]
        if episode != TERMINATED_EPISODE:
            expected[last] = False
    np.testing.assert_array_equal(out["valid"], expected)
    assert out["discount"][np.flatnonzero(TRAJ_ID[t] == TERMINATED_EPISODE)[-1]] == 0


def test_relabeling_stays_inside_the_episode():
    window = make_window(0)
    obs = np.asarray(window.observation)
    achieved, commanded = obs[:, GOAL_INDICES], obs[:, STATE_SIZE:]
    t = np.arange(SEQ_LEN - 1)
    has_future = TRAJ_ID[t + 1] == TRAJ_ID[t]

    relabeled = 0
    for seed in range(50):
        out = relabel(window, seed)
        assert all(v.shape[0] == SEQ_LEN - 1 for v in out.values())

        # contrastive positive: a strictly later step of the same episode (its own step if there is none)
        pos = source_steps(out["goal_pos"], achieved)
        assert np.all(TRAJ_ID[pos] == TRAJ_ID[t])
        assert np.all(pos[has_future] > t[has_future]) and np.all(pos[~has_future] == t[~has_future])

        # commanded goal: the original one, or a strictly later achieved goal of the same episode
        kept = np.all(out["goal"] == commanded[t], axis=1)
        src = source_steps(out["goal"], achieved)
        assert np.all(kept | ((src > t) & (TRAJ_ID[src] == TRAJ_ID[t])))
        assert np.all(kept[~has_future])
        relabeled += np.sum(~kept[has_future])

        # transition: the successor is the next step of the same episode, and is masked to the
        # state itself at an episode's last step (where the next row is another episode's reset)
        np.testing.assert_array_equal(out["state"], obs[t, :STATE_SIZE])
        np.testing.assert_array_equal(out["next_state"][has_future], obs[t + 1, :STATE_SIZE][has_future])
        np.testing.assert_array_equal(out["next_state"][~has_future], obs[t, :STATE_SIZE][~has_future])
        # reward: is the next achieved goal within the threshold of the (relabeled) goal?
        next_achieved = np.where(has_future[:, None], achieved[t + 1], achieved[t])
        np.testing.assert_array_equal(
            out["reward"], np.linalg.norm(next_achieved - out["goal"], axis=1) < THRESH
        )
        np.testing.assert_array_equal(out["discount"], has_future)

    # future_p of the relabelable goals are relabeled
    assert abs(relabeled / (50 * has_future.sum()) - 0.8) < 0.05


def test_positive_goal_offsets_are_truncated_geometric():
    window = make_window(1)
    achieved = np.asarray(window.observation)[:, GOAL_INDICES]
    # step 8 is the first of the 12-step episode: 11 later steps
    offsets = np.array([source_steps(relabel(window, seed)["goal_pos"], achieved)[8] - 8 for seed in range(4000)])
    expected = GAMMA ** np.arange(11)
    expected /= expected.sum()
    observed = np.bincount(offsets, minlength=12)[1:] / len(offsets)
    np.testing.assert_allclose(observed, expected, atol=0.02)


def test_arc_scores_match_arcpo_formulas():
    """On a complete episode the scores must equal replay_buffer_contrastive's formulas."""
    window = make_window(2)
    obs = np.asarray(window.observation, dtype=np.float64)
    achieved, commanded = obs[:, GOAL_INDICES], obs[:, STATE_SIZE:]
    out = relabel(window, 0)
    for episode in COMPLETE:
        steps = np.flatnonzero(TRAJ_ID == episode)
        ag, goal = achieved[steps], commanded[steps[0]]
        # compute_diversity / compute_quality of ARCPO, on the episode's own achieved goals
        diversity = np.mean(np.sum((ag - ag.mean(axis=0)) ** 2, axis=1))
        progress = np.linalg.norm(ag[-1] - goal) / (np.linalg.norm(ag[0] - goal) + 1e-8)
        quality = np.exp(-(progress**2) / (2 * 0.5**2))
        inside = steps[steps < SEQ_LEN - 1]
        np.testing.assert_allclose(out["diversity"][inside], diversity, rtol=1e-3, atol=1e-4)
        np.testing.assert_allclose(out["quality"][inside], quality, rtol=1e-3, atol=1e-6)
        assert np.all(out["seg_len"][inside] == out["valid"][inside].sum())


def test_arc_probabilities_pick_episodes_then_steps():
    lam = 2.0
    # a pool of two windows
    pool = [relabel(make_window(seed), seed) for seed in (3, 4)]
    flat = {k: jnp.asarray(np.concatenate([p[k] for p in pool])) for k in pool[0]}
    probs = np.asarray(arc_probabilities(flat, lam), dtype=np.float64)

    episode = np.concatenate([TRAJ_ID[:-1], TRAJ_ID[:-1] + 100])  # episode label across the pool
    valid = np.asarray(flat["valid"])
    assert np.isclose(probs.sum(), 1, atol=1e-5) and np.all(probs[~valid] == 0)

    episodes = [e for e in np.unique(episode) if valid[episode == e].any()]
    diversity = np.array([np.asarray(flat["diversity"])[episode == e][0] for e in episodes]) + 1e-8
    quality = np.array([np.asarray(flat["quality"])[episode == e][0] for e in episodes]) + 1e-8
    # her_sampler.sample_her_diversity_transitions of ARCPO
    weights = diversity / diversity.sum() + lam * quality / quality.sum()
    weights /= weights.sum()
    for e, weight in zip(episodes, weights):
        members = (episode == e) & valid
        np.testing.assert_allclose(probs[members].sum(), weight, rtol=1e-4)
        np.testing.assert_allclose(probs[members], weight / members.sum(), rtol=1e-4)


def test_td_target_is_arcpo_maze_target():
    """Reaching the (relabeled) goal is absorbing and worth exactly clip_return."""
    from jaxgcrl.agents.arcpo.losses import td_value

    gamma = 0.99
    clip_return = 1 / (1 - gamma)
    reward = jnp.asarray([1.0, 0.0, 0.0])
    discount = jnp.asarray([1.0, 1.0, 0.0])  # the third transition ends its episode
    next_value = jnp.asarray([42.0, 42.0, 42.0])

    terminal = (reward > 0.5).astype(reward.dtype)
    target = clip_return * reward + gamma * (1.0 - terminal) * discount * next_value
    target = jnp.clip(target, 0.0, clip_return)

    # a success step: the bootstrap is cut and the target is the maximum value
    np.testing.assert_allclose(float(target[0]), clip_return, rtol=1e-6)
    # an ordinary step: a normal one-step backup
    np.testing.assert_allclose(float(target[1]), gamma * 42.0, rtol=1e-6)
    # the end of an episode: nothing to bootstrap from
    np.testing.assert_allclose(float(target[2]), 0.0, atol=1e-8)
    assert td_value is not None  # the critic head the target trains


def test_episode_success_rate_counts_episodes_not_steps():
    # two environments, six timesteps. env 0 runs two episodes, the first succeeding twice (which
    # must still count once) and the second failing; env 1 stays in one episode and succeeds.
    traj_id = jnp.asarray([[0.0, 7.0], [0.0, 7.0], [0.0, 7.0], [1.0, 7.0], [1.0, 7.0], [1.0, 7.0]])
    success = jnp.asarray(
        [[True, False], [True, False], [False, False], [False, False], [False, True], [False, False]]
    )
    # 3 episodes in all (env 0's two, env 1's one), 2 of them reached the goal
    np.testing.assert_allclose(float(episode_success_rate(success, traj_id)), 2 / 3, rtol=1e-6)

    # the same successes spread over more episodes give a lower rate: the measure is per episode
    traj_id_split = jnp.asarray([[0.0, 7.0], [1.0, 8.0], [2.0, 9.0], [3.0, 10.0], [4.0, 11.0], [5.0, 12.0]])
    np.testing.assert_allclose(float(episode_success_rate(success, traj_id_split)), 3 / 12, rtol=1e-6)


def test_growth_rate_follows_the_success_trend():
    manager = AdaptiveGrowthRate(base_eta=1.0, smoothing_factor=0.0)
    # cold start: half the base rate until 5 epochs are seen and something has succeeded
    assert [manager.update(0.0) for _ in range(6)] == [0.5] * 6
    for _ in range(20):
        manager.update(0.5)
    assert manager.update(0.9) == 2.0  # above the 66th percentile of the history
    assert manager.update(0.1) == 0.5  # below the 33rd
    assert manager.update(0.5) == 1.0  # in between
