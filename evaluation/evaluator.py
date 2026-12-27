"""Évaluation gloutonne (sans exploration) des agents RL sur MazeGym."""

from __future__ import annotations

from typing import Any

import numpy as np

from agents.base_agent import BaseAgent


def get_agent_state(env: Any, agent: BaseAgent) -> Any:
    """Extrait l'état adapté au type d'agent (vecteur de features pour DQN, position pour Q-Learning)."""
    if getattr(agent, "uses_feature_state", False):
        return env.get_state_features()
    return env.agent_pos


def evaluate_agent(
    env: Any,
    agent: BaseAgent,
    num_episodes: int = 20,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Évalue un agent en mode glouton (training=False) sur num_episodes épisodes."""
    rewards: list[float] = []
    steps_list: list[int] = []
    successes: list[int] = []
    best_sample_path: list[tuple[int, int]] = []
    best_sample_reward = float("-inf")
    last_path: list[tuple[int, int]] = []

    step_limit = (
        int(max_steps)
        if max_steps is not None
        else int(getattr(env, "max_steps", env.height * env.width * 4))
    )

    for _ in range(int(num_episodes)):
        env.reset()
        ep_reward = 0.0
        ep_steps = 0
        path: list[tuple[int, int]] = [tuple(env.agent_pos)]
        terminated = False

        for _step in range(step_limit):
            state = get_agent_state(env, agent)
            valid_moves = getattr(env, "valid_moves", None)
            action = agent.select_action(state, valid_moves=valid_moves, training=False)
            _, reward, terminated, truncated, _ = env.step(action)
            ep_reward += float(reward)
            ep_steps += 1
            path.append(tuple(env.agent_pos))
            if terminated or truncated:
                break

        rewards.append(ep_reward)
        steps_list.append(ep_steps)
        successes.append(1 if terminated else 0)
        last_path = path

        if terminated and ep_reward > best_sample_reward:
            best_sample_reward = ep_reward
            best_sample_path = path

    sample_path = best_sample_path if best_sample_path else last_path
    success_rate = float(np.mean(successes)) if successes else 0.0

    return {
        "num_episodes": int(num_episodes),
        "success_rate": success_rate,
        "success_rate_pct": success_rate * 100.0,
        "avg_reward": float(np.mean(rewards)) if rewards else 0.0,
        "avg_steps": float(np.mean(steps_list)) if steps_list else 0.0,
        "sample_path": sample_path,
        "rewards": rewards,
        "steps": steps_list,
    }
