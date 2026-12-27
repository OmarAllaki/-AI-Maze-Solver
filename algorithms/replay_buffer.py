"""Tampon de relecture d'expérience (Experience Replay) basé sur collections.deque."""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np


class ReplayBuffer:
    """Stocke les transitions (s, a, r, s', done) et échantillonne des mini-lots."""

    def __init__(self, capacity: int = 10000, seed: int | None = None) -> None:
        if capacity <= 0:
            raise ValueError("La capacité du ReplayBuffer doit être strictement positive.")
        self.capacity = int(capacity)
        self.buffer: deque[tuple[np.ndarray, int, float, np.ndarray, bool]] = deque(
            maxlen=self.capacity
        )
        self.rng = np.random.default_rng(seed)

    def push(
        self,
        state: Any,
        action: int,
        reward: float,
        next_state: Any,
        done: bool,
    ) -> None:
        s = np.asarray(state, dtype=np.float32)
        ns = np.asarray(next_state, dtype=np.float32)
        self.buffer.append((s, int(action), float(reward), ns, bool(done)))

    def sample(
        self,
        batch_size: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if batch_size > len(self.buffer):
            raise ValueError(
                f"Impossible d'échantillonner {batch_size} éléments "
                f"(taille actuelle : {len(self.buffer)})."
            )
        indices = self.rng.choice(len(self.buffer), size=batch_size, replace=False)
        batch = [self.buffer[int(idx)] for idx in indices]

        states = np.stack([item[0] for item in batch]).astype(np.float32)
        actions = np.array([item[1] for item in batch], dtype=np.int64)
        rewards = np.array([item[2] for item in batch], dtype=np.float32)
        next_states = np.stack([item[3] for item in batch]).astype(np.float32)
        dones = np.array([item[4] for item in batch], dtype=np.float32)
        return states, actions, rewards, next_states, dones

    def clear(self) -> None:
        self.buffer.clear()

    def __len__(self) -> int:
        return len(self.buffer)
