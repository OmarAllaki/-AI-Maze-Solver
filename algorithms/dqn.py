"""Deep Q-Network (DQN) avec PyTorch, ReplayBuffer et Target Network."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from agents.base_agent import BaseAgent
from algorithms.replay_buffer import ReplayBuffer


class DQNNetwork(nn.Module):
    """Réseau de neurones MLP : input_dim -> 128 -> 128 -> output_dim."""

    def __init__(
        self,
        input_dim: int = 14,
        output_dim: int = 4,
        hidden_dim: int = 128,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DQNAgent(BaseAgent):
    """Agent Deep Q-Learning avec réseau en ligne, réseau cible et Experience Replay."""

    uses_feature_state: bool = True

    def __init__(
        self,
        state_dim: int = 14,
        alpha: float = 1e-3,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        action_dim: int = 4,
        buffer_capacity: int = 10000,
        batch_size: int = 64,
        target_update_freq: int = 100,
        hidden_dim: int = 128,
        loss_type: str = "smooth_l1",
        double_dqn: bool = True,
        device: str | None = None,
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
        if seed is not None:
            torch.manual_seed(seed)

        self.state_dim = int(state_dim)
        self.batch_size = int(batch_size)
        self.target_update_freq = int(target_update_freq)
        self.hidden_dim = int(hidden_dim)
        self.loss_type = loss_type
        self.double_dqn = bool(double_dqn)
        self.rng = np.random.default_rng(seed)

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.online_net = DQNNetwork(
            input_dim=self.state_dim,
            output_dim=self.action_dim,
            hidden_dim=self.hidden_dim,
        ).to(self.device)
        self.target_net = DQNNetwork(
            input_dim=self.state_dim,
            output_dim=self.action_dim,
            hidden_dim=self.hidden_dim,
        ).to(self.device)
        self.sync_target_network()
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.online_net.parameters(), lr=self.alpha)
        self.loss_fn: nn.Module = (
            nn.MSELoss() if loss_type == "mse" else nn.SmoothL1Loss()
        )
        self.replay_buffer = ReplayBuffer(capacity=buffer_capacity, seed=seed)
        self.loss_history: list[float] = []
        self.learn_steps: int = 0

    def sync_target_network(self) -> None:
        """Copie les poids du réseau en ligne vers le réseau cible."""
        self.target_net.load_state_dict(self.online_net.state_dict())

    def get_q_values(self, state: Any) -> np.ndarray:
        state_arr = np.asarray(state, dtype=np.float32)
        tensor = torch.as_tensor(state_arr, dtype=torch.float32, device=self.device)
        if tensor.ndim == 1:
            tensor = tensor.unsqueeze(0)
        self.online_net.eval()
        with torch.no_grad():
            q_vals = self.online_net(tensor).squeeze(0).cpu().numpy()
        return q_vals.astype(np.float64)

    def select_action(
        self,
        state: Any,
        valid_moves: list[int] | None = None,
        training: bool = True,
    ) -> int:
        candidates = (
            list(valid_moves)
            if valid_moves is not None and len(valid_moves) > 0
            else list(range(self.action_dim))
        )

        if training and self.rng.random() < self.epsilon:
            self.last_was_exploration = True
            return int(self.rng.choice(candidates))

        self.last_was_exploration = False
        q_values = self.get_q_values(state)
        candidate_q = np.array([q_values[a] for a in candidates], dtype=np.float64)
        max_q = float(np.max(candidate_q))
        best_indices = np.flatnonzero(np.isclose(candidate_q, max_q, atol=1e-9))
        chosen_idx = int(self.rng.choice(best_indices))
        return int(candidates[chosen_idx])

    def store_transition(
        self,
        state: Any,
        action: int,
        reward: float,
        next_state: Any,
        done: bool,
    ) -> None:
        self.replay_buffer.push(state, action, reward, next_state, done)

    def train_step(self) -> float | None:
        """Effectue une étape de descente de gradient sur un mini-lot."""
        if len(self.replay_buffer) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(
            self.batch_size
        )

        states_t = torch.as_tensor(states, dtype=torch.float32, device=self.device)
        actions_t = torch.as_tensor(actions, dtype=torch.int64, device=self.device)
        rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=self.device)
        next_states_t = torch.as_tensor(
            next_states, dtype=torch.float32, device=self.device
        )
        dones_t = torch.as_tensor(dones, dtype=torch.float32, device=self.device)

        self.online_net.train()
        q_pred = (
            self.online_net(states_t).gather(1, actions_t.unsqueeze(1)).squeeze(1)
        )

        with torch.no_grad():
            if self.double_dqn:
                next_actions = self.online_net(next_states_t).argmax(dim=1, keepdim=True)
                max_next_q = self.target_net(next_states_t).gather(1, next_actions).squeeze(1)
            else:
                max_next_q = self.target_net(next_states_t).max(dim=1).values
            q_target = rewards_t + self.gamma * max_next_q * (1.0 - dones_t)

        loss = self.loss_fn(q_pred, q_target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        self.learn_steps += 1
        if self.learn_steps % self.target_update_freq == 0:
            self.sync_target_network()

        loss_val = float(loss.item())
        self.loss_history.append(loss_val)
        return loss_val

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "online_state_dict": self.online_net.state_dict(),
                "target_state_dict": self.target_net.state_dict(),
                "epsilon": self.epsilon,
                "learn_steps": self.learn_steps,
                "state_dim": self.state_dim,
                "action_dim": self.action_dim,
                "hidden_dim": self.hidden_dim,
                "double_dqn": self.double_dqn,
            },
            target,
        )

    def load(self, path: str | Path) -> None:
        source = Path(path)
        checkpoint = torch.load(source, map_location=self.device, weights_only=True)
        self.online_net.load_state_dict(checkpoint["online_state_dict"])
        self.target_net.load_state_dict(checkpoint["target_state_dict"])
        self.epsilon = float(checkpoint["epsilon"])
        self.learn_steps = int(checkpoint["learn_steps"])
        self.double_dqn = bool(checkpoint.get("double_dqn", self.double_dqn))
