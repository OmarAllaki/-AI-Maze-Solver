"""Classe de base abstraite pour tous les agents d'apprentissage par renforcement."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import numpy as np

ACTION_NAMES: dict[int, str] = {
    0: "HAUT",
    1: "DROITE",
    2: "BAS",
    3: "GAUCHE",
}


class BaseAgent(ABC):
    """Interface commune pour les agents RL (Q-Learning, DQN, etc.)."""

    uses_feature_state: bool = False

    def __init__(
        self,
        action_dim: int = 4,
        alpha: float = 0.1,
        gamma: float = 0.99,
        epsilon: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
    ) -> None:
        self.action_dim = action_dim
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.epsilon = float(epsilon)
        self.epsilon_min = float(epsilon_min)
        self.epsilon_decay = float(epsilon_decay)
        self.last_was_exploration: bool = False

    @abstractmethod
    def select_action(
        self,
        state: Any,
        valid_moves: list[int] | None = None,
        training: bool = True,
    ) -> int:
        """Sélectionne une action selon la politique de l'agent."""

    @abstractmethod
    def get_q_values(self, state: Any) -> np.ndarray:
        """Retourne un vecteur numpy de forme (action_dim,) avec les valeurs Q."""

    def explain_decision(
        self,
        state: Any,
        action: int,
        was_exploration: bool,
    ) -> str:
        """Génère une explication claire en français de la décision prise."""
        q_values = self.get_q_values(state)
        action_name = ACTION_NAMES.get(int(action), str(action))
        q_str = ", ".join(
            f"{ACTION_NAMES.get(i, str(i))}: {q_values[i]:.2f}"
            for i in range(len(q_values))
        )

        if was_exploration:
            return (
                f"Mode Exploration (ε = {self.epsilon:.3f}) : l'agent a choisi "
                f"aléatoirement l'action {action_name} afin de découvrir de nouvelles "
                f"cases du labyrinthe. Valeurs Q actuelles -> [{q_str}]."
            )

        best_q = float(q_values[int(action)])
        return (
            f"Mode Exploitation (ε = {self.epsilon:.3f}) : l'agent a sélectionné "
            f"l'action optimale {action_name} avec la plus grande valeur Q estimée "
            f"(Q = {best_q:.2f}). Valeurs Q actuelles -> [{q_str}]."
        )

    def decay_epsilon(self) -> float:
        """Applique la décroissance exponentielle d'epsilon jusqu'à epsilon_min."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        return self.epsilon

    @abstractmethod
    def save(self, path: str | Path) -> None:
        """Sauvegarde les paramètres/poids de l'agent sur disque."""

    @abstractmethod
    def load(self, path: str | Path) -> None:
        """Charge les paramètres/poids de l'agent depuis le disque."""
