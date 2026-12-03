"""PO: the policy-optimization part of ARC-PO (ARCPO/rl_modules/ddpg_agent_contrastive.py).

The critic has two heads on one pair of encoders f(s, a) and phi(g):
  * head 1, InfoNCE: logits = <f, phi(g_pos)> / temperature on L2-normalized embeddings, symmetric
    cross-entropy over the BxB matrix; it trains the encoders with discounted future goals;
  * head 2, TD: V(s, a, g) = MLP([f, phi(g)]) with a 1-step target from the target networks, on
    the commanded (possibly HER-relabeled) goal.
The deterministic actor maximizes head 2.
"""

import flax.linen as nn
import jax
import jax.numpy as jnp
import optax


def _normalize(x):
    return x / jnp.maximum(jnp.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def policy_action(networks, actor_params, state, goal):
    return nn.tanh(networks["actor"].apply(actor_params, jnp.concatenate([state, goal], axis=-1)))


def encode(networks, critic_params, state, action, goal):
    sa_repr = networks["sa_encoder"].apply(critic_params["sa_encoder"], jnp.concatenate([state, action], axis=-1))
    g_repr = networks["g_encoder"].apply(critic_params["g_encoder"], goal)
    return _normalize(sa_repr), _normalize(g_repr)


def td_value(networks, critic_params, state, action, goal):
    sa_repr, g_repr = encode(networks, critic_params, state, action, goal)
    value = networks["v_head"].apply(critic_params["v_head"], jnp.concatenate([sa_repr, g_repr], axis=-1))
    return jnp.squeeze(value, axis=-1)


def update_networks(config, networks, transitions, training_state):
    """One gradient step on the critic and on the actor, then a soft update of both targets."""
    state, action, goal = transitions["state"], transitions["action"], transitions["goal"]
    clip_return = 1 / (1 - config["discounting"])

    def critic_loss(critic_params):
        # head 1: symmetric InfoNCE
        sa_repr, pos_repr = encode(networks, critic_params, state, action, transitions["goal_pos"])
        logits = jnp.matmul(sa_repr, pos_repr.T) / config["temperature"]
        labels = jnp.arange(logits.shape[0])
        infonce_loss = 0.5 * (
            jnp.mean(optax.softmax_cross_entropy_with_integer_labels(logits, labels))
            + jnp.mean(optax.softmax_cross_entropy_with_integer_labels(logits.T, labels))
        )

        # head 2: 1-step TD on the commanded goal, the maze target of ARC-PO
        # (ddpg_agent_contrastive._compute_td_target): reaching the (possibly relabeled) goal is
        # absorbing, so a success step's target is exactly clip_return and nothing is bootstrapped
        # past it. JaxGCRL's rewards are 0/1 like the maze ones, but its environments do not end on
        # reaching the goal, so the termination comes from the reward rather than from `done`.
        # `discount` additionally stops the bootstrap at a genuine end of episode.
        next_state = transitions["next_state"]
        next_action = policy_action(networks, training_state.target_actor_params, next_state, goal)
        next_value = td_value(networks, training_state.target_critic_params, next_state, next_action, goal)
        reward = transitions["reward"]
        terminal = (reward > 0.5).astype(reward.dtype)
        target = clip_return * reward + config["discounting"] * (1.0 - terminal) * transitions[
            "discount"
        ] * next_value
        target = jax.lax.stop_gradient(jnp.clip(target, 0.0, clip_return))
        value = td_value(networks, critic_params, state, action, goal)
        td_loss = jnp.mean((target - value) ** 2)

        loss = config["infonce_weight"] * infonce_loss + td_loss
        accuracy = jnp.mean(jnp.argmax(logits, axis=1) == labels)
        return loss, (infonce_loss, td_loss, jnp.mean(value), accuracy)

    def actor_loss(actor_params):
        new_action = policy_action(networks, actor_params, state, goal)
        value = td_value(networks, training_state.critic_state.params, state, new_action, goal)
        return -jnp.mean(value) + config["action_l2"] * jnp.mean(new_action**2)

    (c_loss, (infonce_loss, td_loss, value_mean, accuracy)), critic_grad = jax.value_and_grad(
        critic_loss, has_aux=True
    )(training_state.critic_state.params)
    a_loss, actor_grad = jax.value_and_grad(actor_loss)(training_state.actor_state.params)

    actor_state = training_state.actor_state.apply_gradients(grads=actor_grad)
    critic_state = training_state.critic_state.apply_gradients(grads=critic_grad)

    def soft_update(target, online):
        return jax.tree_util.tree_map(lambda t, o: (1 - config["tau"]) * t + config["tau"] * o, target, online)

    training_state = training_state.replace(
        actor_state=actor_state,
        critic_state=critic_state,
        target_actor_params=soft_update(training_state.target_actor_params, actor_state.params),
        target_critic_params=soft_update(training_state.target_critic_params, critic_state.params),
        gradient_steps=training_state.gradient_steps + 1,
    )
    metrics = {
        "critic_loss": c_loss,
        "infonce_loss": infonce_loss,
        "td_loss": td_loss,
        "actor_loss": a_loss,
        "value": value_mean,
        "categorical_accuracy": accuracy,
    }
    return training_state, metrics
