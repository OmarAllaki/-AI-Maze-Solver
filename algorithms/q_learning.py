"""Agent Q-Learning tabulaire avec politique Epsilon-Greedy et mise à jour de Bellman."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from agents.base_agent import ACTION_NAMES, BaseAgent


class QLearningAgent(BaseAgent):
    """Agent Q-Learning utilisant une table Q indexée par position (row, col)."""

    uses_feature_state: bool = False

    def __init__(
        self,
        alpha: float = 0.1,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        action_dim: int = 4,
        seed: int | None = None,
    ) -> None:
        super().__init__(
            action_dim=action_dim,
            alpha=alpha,
            gamma=gamma,
            epsilon=epsilon,
            epsilon_min=epsilon_min,
            epsilon_decay=epsilon_decay,
        )
        self.q_table: dict[tuple[int, int], np.ndarray] = {}
        self.rng = np.random.default_rng(seed)

    @staticmethod
    def _to_state_key(state: Any) -> tuple[int, int]:
        if isinstance(state, tuple) and len(state) == 2:
            return (int(state[0]), int(state[1]))
        arr = np.asarray(state).ravel()
        if arr.size < 2:
            raise ValueError(f"État invalide pour QLearningAgent : {state!r}")
        return (int(arr[0]), int(arr[1]))

    def _ensure_state(self, state_key: tuple[int, int]) -> np.ndarray:
        if state_key not in self.q_table:
            self.q_table[state_key] = np.zeros(self.action_dim, dtype=np.float64)
        return self.q_table[state_key]

    def get_q_values(self, state: Any) -> np.ndarray:
        key = self._to_state_key(state)
        if key not in self.q_table:
            return np.zeros(self.action_dim, dtype=np.float64)
        return self.q_table[key].copy()

    def select_action(
        self,
        state: Any,
        valid_moves: list[int] | None = None,
        training: bool = True,
    ) -> int:
        key = self._to_state_key(state)
        q_values = self._ensure_state(key)
        candidates = (
            list(valid_moves)
            if valid_moves is not None and len(valid_moves) > 0
            else list(range(self.action_dim))
        )

        if training and self.rng.random() < self.epsilon:
            self.last_was_exploration = True
            return int(self.rng.choice(candidates))

        self.last_was_exploration = False
        candidate_q = np.array([q_values[a] for a in candidates], dtype=np.float64)
        max_q = float(np.max(candidate_q))
        best_indices = np.flatnonzero(np.isclose(candidate_q, max_q, atol=1e-9))
        chosen_idx = int(self.rng.choice(best_indices))
        return int(candidates[chosen_idx])

    def update(
        self,
        state: Any,
        action: int,
        reward: float,
        next_state: Any,
        done: bool,
    ) -> float:
        """Applique Q(s,a) <- Q(s,a) + alpha * (r + gamma * max_a' Q(s',a') - Q(s,a))."""
        s_key = self._to_state_key(state)
        ns_key = self._to_state_key(next_state)

        q_s = self._ensure_state(s_key)
        q_ns = self._ensure_state(ns_key)

        best_next_q = 0.0 if done else float(np.max(q_ns))
        target = float(reward) + self.gamma * best_next_q
        td_error = target - float(q_s[action])
        q_s[action] += self.alpha * td_error
        return abs(td_error)

    def get_q_table_df(self) -> pd.DataFrame:
        """Retourne la Q-Table sous forme de DataFrame pandas pour visualisation."""
        rows: list[dict[str, Any]] = []
        for state_key in sorted(self.q_table.keys()):
            q_vals = self.q_table[state_key]
            best_action = int(np.argmax(q_vals))
            rows.append(
                {
                    "État": f"({state_key[0]}, {state_key[1]})",
                    "HAUT (0)": round(float(q_vals[0]), 3),
                    "DROITE (1)": round(float(q_vals[1]), 3),
                    "BAS (2)": round(float(q_vals[2]), 3),
                    "GAUCHE (3)": round(float(q_vals[3]), 3),
                    "Meilleure action": ACTION_NAMES.get(best_action, str(best_action)),
                    "Q max": round(float(np.max(q_vals)), 3),
                }
            )
        return pd.DataFrame(rows)

    def get_q_matrix(self, height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
        """Retourne (max_q_grid, best_action_grid) de dimension (height, width)."""
        max_q_grid = np.full((height, width), np.nan, dtype=np.float64)
        best_action_grid = np.full((height, width), -1, dtype=np.int32)

        for (r, c), q_vals in self.q_table.items():
            if 0 <= r < height and 0 <= c < width:
                max_q_grid[r, c] = float(np.max(q_vals))
                best_action_grid[r, c] = int(np.argmax(q_vals))

        return max_q_grid, best_action_grid

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "alpha": self.alpha,
            "gamma": self.gamma,
            "epsilon": self.epsilon,
            "epsilon_min": self.epsilon_min,
            "epsilon_decay": self.epsilon_decay,
            "action_dim": self.action_dim,
            "q_table": {
                f"{r},{c}": q_vals.tolist() for (r, c), q_vals in self.q_table.items()
            },
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load(self, path: str | Path) -> None:
        source = Path(path)
        payload = json.loads(source.read_text(encoding="utf-8"))
        self.alpha = float(payload["alpha"])
        self.gamma = float(payload["gamma"])
        self.epsilon = float(payload["epsilon"])
        self.epsilon_min = float(payload["epsilon_min"])
        self.epsilon_decay = float(payload["epsilon_decay"])
        self.action_dim = int(payload["action_dim"])
        self.q_table = {
            tuple(int(x) for x in key.split(",")): np.array(vals, dtype=np.float64)
            for key, vals in payload["q_table"].items()
        }
