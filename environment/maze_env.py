"""Gymnasium wrapper around mazegym.MazeEnvironment with custom rewards and state features."""

from __future__ import annotations

import random
import warnings
from typing import Any

import gymnasium as gym
import mazegym  # noqa: F401 - registers fixed maze environments
import numpy as np
from mazegym import MazeEnvironment

ACTION_NAMES: dict[int, str] = {
    0: "HAUT",
    1: "DROITE",
    2: "BAS",
    3: "GAUCHE",
}

ACTION_DELTAS: dict[int, tuple[int, int]] = {
    0: (-1, 0),
    1: (0, 1),
    2: (1, 0),
    3: (0, -1),
}

CELL_FREE: int = 0
CELL_WALL: int = 1
CELL_AGENT: int = 2
CELL_GOAL: int = 3

DIFFICULTY_LEVELS: list[str] = [
    "Corridor (3x7 Fixe)",
    "Facile (5x5 Fixe)",
    "Moyen (9x9 Aléatoire)",
    "Difficile (15x15 Aléatoire)",
    "Expert (21x21 Aléatoire)",
]

_FIXED_ENV_IDS: dict[str, str] = {
    "Corridor (3x7 Fixe)": "Maze3x7Fixed-v0",
    "Facile (5x5 Fixe)": "Maze5x5Fixed-v0",
}

_RANDOM_ENV_SIZES: dict[str, tuple[int, int]] = {
    "Moyen (9x9 Aléatoire)": (9, 9),
    "Difficile (15x15 Aléatoire)": (15, 15),
    "Expert (21x21 Aléatoire)": (21, 21),
}


class MazeGymWrapper(gym.Wrapper):
    """Wrapper around mazegym.MazeEnvironment exposing clean state, rewards, and features.

    Reward structure per step:
    - Base step cost: -1.0
    - Wall collision (action not in valid_moves / no movement): -10.0
    - Revisit penalty (moving to an already-visited non-goal cell): -3.0
    - Progress bonus (moving to a new unvisited cell strictly closer to goal): +2.0
    - Goal reached (terminated): +100.0
    - Timeout penalty (truncated and not terminated): -20.0
    """

    STEP_COST: float = -1.0
    WALL_PENALTY: float = -10.0
    REVISIT_PENALTY: float = -3.0
    CLOSER_BONUS: float = 2.0
    GOAL_REWARD: float = 100.0
    TIMEOUT_PENALTY: float = -20.0

    def __init__(self, env: MazeEnvironment) -> None:
        super().__init__(env)

    @property
    def agent_pos(self) -> tuple[int, int]:
        """Return current agent (row, col) position."""
        row, col = self.env._agent_pos
        return (int(row), int(col))

    @property
    def goal_pos(self) -> tuple[int, int]:
        """Return goal (row, col) position."""
        row, col = self.env._goal_pos
        return (int(row), int(col))

    @property
    def grid(self) -> np.ndarray:
        """Return a 2D int8 copy of the current maze grid."""
        return np.array(self.env._maze, dtype=np.int8, copy=True)

    @property
    def height(self) -> int:
        """Return maze height (number of rows)."""
        return int(self.env._height)

    @property
    def width(self) -> int:
        """Return maze width (number of columns)."""
        return int(self.env._width)

    @property
    def max_steps(self) -> int:
        """Return maximum steps allowed per episode."""
        return int(self.env._max_steps)

    @property
    def steps_taken(self) -> int:
        """Return number of steps taken in the current episode."""
        return int(self.env._steps_taken)

    @property
    def visited_positions(self) -> set[tuple[int, int]]:
        """Return a copy of visited (row, col) positions in the current episode."""
        return {(int(r), int(c)) for r, c in self.env._visited_positions}

    @property
    def valid_moves(self) -> list[int]:
        """Return list of valid action indices from the current agent position."""
        return [int(a) for a in self.env._get_valid_moves(self.env._agent_pos)]

    @staticmethod
    def _manhattan_distance(pos_a: tuple[int, int], pos_b: tuple[int, int]) -> int:
        return abs(pos_a[0] - pos_b[0]) + abs(pos_a[1] - pos_b[1])

    def get_state_features(self) -> np.ndarray:
        """Return a normalized 14-dimensional float32 feature vector for DQN."""
        row, col = self.agent_pos
        goal_r, goal_c = self.goal_pos
        h_denom = float(max(self.height - 1, 1))
        w_denom = float(max(self.width - 1, 1))

        valid_set = set(self.valid_moves)
        visited = self.env._visited_positions

        neighbor_free: list[float] = []
        neighbor_visited: list[float] = []
        for action in range(4):
            dr, dc = ACTION_DELTAS[action]
            nr, nc = row + dr, col + dc
            neighbor_free.append(1.0 if action in valid_set else 0.0)
            neighbor_visited.append(1.0 if (nr, nc) in visited else 0.0)

        features = [
            row / h_denom,
            col / w_denom,
            goal_r / h_denom,
            goal_c / w_denom,
            (goal_r - row) / h_denom,
            (goal_c - col) / w_denom,
            *neighbor_free,
            *neighbor_visited,
        ]
        return np.asarray(features, dtype=np.float32)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Reset the maze environment and return initial observation and enriched info."""
        obs, info = self.env.reset(seed=seed, options=options)
        enriched_info = dict(info)
        enriched_info.update(
            {
                "agent_pos": self.agent_pos,
                "goal_pos": self.goal_pos,
                "valid_moves": self.valid_moves,
                "steps_taken": self.steps_taken,
            }
        )
        return np.asarray(obs, dtype=np.int8), enriched_info

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        """Execute an action and compute shaped rewards with detailed breakdown."""
        action = int(action)
        old_pos = self.agent_pos
        old_dist = self._manhattan_distance(old_pos, self.goal_pos)
        prev_visited = set(self.env._visited_positions)

        obs, _raw_reward, terminated, truncated, info = self.env.step(action)

        new_pos = self.agent_pos
        hit_wall = new_pos == old_pos
        revisited = (not hit_wall) and (new_pos in prev_visited) and (not terminated)
        new_dist = self._manhattan_distance(new_pos, self.goal_pos)
        closer_to_goal = (not hit_wall) and (not revisited) and (new_dist < old_dist)

        reward_breakdown = {
            "pas": self.STEP_COST,
            "mur": self.WALL_PENALTY if hit_wall else 0.0,
            "revisite": self.REVISIT_PENALTY if revisited else 0.0,
            "rapprochement": self.CLOSER_BONUS if closer_to_goal else 0.0,
            "sortie": self.GOAL_REWARD if terminated else 0.0,
            "temps_depasse": self.TIMEOUT_PENALTY if (truncated and not terminated) else 0.0,
        }
        total_reward = float(sum(reward_breakdown.values()))

        enriched_info = dict(info)
        enriched_info.update(
            {
                "agent_pos": new_pos,
                "goal_pos": self.goal_pos,
                "valid_moves": self.valid_moves,
                "hit_wall": hit_wall,
                "revisited": revisited,
                "closer_to_goal": closer_to_goal,
                "reward_breakdown": reward_breakdown,
                "steps_taken": self.steps_taken,
            }
        )
        return np.asarray(obs, dtype=np.int8), total_reward, bool(terminated), bool(truncated), enriched_info


def create_maze_env(difficulty: str, seed: int | None = None) -> MazeGymWrapper:
    """Create a wrapped MazeEnvironment for the requested difficulty level."""
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    if difficulty in _FIXED_ENV_IDS:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            base_env = gym.make(_FIXED_ENV_IDS[difficulty]).unwrapped
    elif difficulty in _RANDOM_ENV_SIZES:
        size = _RANDOM_ENV_SIZES[difficulty]
        base_env = MazeEnvironment(size=size)
    else:
        supported = ", ".join(DIFFICULTY_LEVELS)
        raise ValueError(f"Difficulté inconnue '{difficulty}'. Choix possibles : {supported}")

    wrapped = MazeGymWrapper(base_env)
    wrapped.reset(seed=seed)
    return wrapped
