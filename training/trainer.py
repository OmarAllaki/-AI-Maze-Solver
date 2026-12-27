"""Boucle d'entraînement unifiée pour Q-Learning et DQN sur MazeGym."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np

from agents.base_agent import BaseAgent
from evaluation.evaluator import evaluate_agent, get_agent_state


def train_agent(
    env: Any,
    agent: BaseAgent,
    num_episodes: int,
    max_steps: int | None = None,
    callback: Callable[[int, dict[str, Any]], None] | None = None,
    stop_flag: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Entraîne un agent RL sur `env` pendant `num_episodes` épisodes.

    Paramètres:
        env: Environnement MazeGymWrapper.
        agent: Instance de QLearningAgent ou DQNAgent.
        num_episodes: Nombre maximal d'épisodes d'entraînement.
        max_steps: Limite optionnelle de pas par épisode.
        callback: Fonction `callback(episode, metrics_snapshot)` pour mise à jour live.
        stop_flag: Fonction retournant True pour interrompre proprement l'entraînement.

    Retourne:
        Un dictionnaire contenant l'historique des métriques et les évaluations avant/après.
    """
    step_limit = (
        int(max_steps)
        if max_steps is not None
        else int(getattr(env, "max_steps", env.height * env.width * 4))
    )

    eval_episodes_before = min(10, max(5, num_episodes // 10))
    eval_before = evaluate_agent(
        env, agent, num_episodes=eval_episodes_before, max_steps=step_limit
    )

    episode_rewards: list[float] = []
    episode_steps: list[int] = []
    success_history: list[int] = []
    epsilon_history: list[float] = []
    loss_history: list[float] = []
    best_path: list[tuple[int, int]] = []
    best_reward = float("-inf")

    is_dqn = hasattr(agent, "store_transition") and hasattr(agent, "train_step")
    is_on_policy = bool(getattr(agent, "is_on_policy", False)) and hasattr(
        agent, "update_sarsa"
    )
    start_time = time.perf_counter()

    for episode in range(1, int(num_episodes) + 1):
        if stop_flag is not None and stop_flag():
            break

        env.reset()
        ep_reward = 0.0
        ep_steps = 0
        ep_losses: list[float] = []
        path: list[tuple[int, int]] = [tuple(env.agent_pos)]
        terminated = False

        if is_on_policy:
            state = get_agent_state(env, agent)
            valid_moves = getattr(env, "valid_moves", None)
            action = agent.select_action(state, valid_moves=valid_moves, training=True)

        for _step in range(step_limit):
            if not is_on_policy:
                state = get_agent_state(env, agent)
                valid_moves = getattr(env, "valid_moves", None)
                action = agent.select_action(
                    state, valid_moves=valid_moves, training=True
                )

            _, reward, terminated, truncated, _ = env.step(action)
            next_state = get_agent_state(env, agent)
            done = bool(terminated or truncated)

            if is_dqn:
                agent.store_transition(state, action, reward, next_state, terminated)
                loss = agent.train_step()
                if loss is not None:
                    ep_losses.append(float(loss))
            elif is_on_policy:
                next_valid = getattr(env, "valid_moves", None)
                next_action = (
                    0
                    if done
                    else agent.select_action(
                        next_state, valid_moves=next_valid, training=True
                    )
                )
                agent.update_sarsa(
                    state, action, reward, next_state, next_action, terminated
                )
                state = next_state
                action = next_action
            else:
                agent.update(state, action, reward, next_state, terminated)

            ep_reward += float(reward)
            ep_steps += 1
            path.append(tuple(env.agent_pos))

            if terminated or truncated:
                break

        agent.decay_epsilon()

        success = 1 if terminated else 0
        avg_ep_loss = float(np.mean(ep_losses)) if ep_losses else 0.0

        episode_rewards.append(ep_reward)
        episode_steps.append(ep_steps)
        success_history.append(success)
        epsilon_history.append(float(agent.epsilon))
        loss_history.append(avg_ep_loss)

        if terminated and ep_reward > best_reward:
            best_reward = ep_reward
            best_path = path

        if callback is not None:
            snapshot = {
                "episode": episode,
                "num_episodes": int(num_episodes),
                "reward": ep_reward,
                "steps": ep_steps,
                "success": success,
                "epsilon": float(agent.epsilon),
                "loss": avg_ep_loss,
                "episode_rewards": episode_rewards,
                "episode_steps": episode_steps,
                "success_history": success_history,
                "epsilon_history": epsilon_history,
                "loss_history": loss_history,
                "elapsed_time": time.perf_counter() - start_time,
                "best_path": best_path,
            }
            callback(episode, snapshot)

    training_time = time.perf_counter() - start_time
    eval_episodes_after = min(20, max(5, num_episodes // 5))
    eval_after = evaluate_agent(
        env, agent, num_episodes=eval_episodes_after, max_steps=step_limit
    )

    return {
        "episode_rewards": episode_rewards,
        "episode_steps": episode_steps,
        "success_history": success_history,
        "epsilon_history": epsilon_history,
        "loss_history": loss_history,
        "training_time": training_time,
        "best_path": best_path,
        "eval_before": eval_before,
        "eval_after": eval_after,
    }
