"""Agent SARSA tabulaire (On-Policy TD Control) avec politique Epsilon-Greedy."""

from __future__ import annotations

from typing import Any

from algorithms.q_learning import QLearningAgent


class SARSAAgent(QLearningAgent):
    """Agent SARSA utilisant la mise à jour On-Policy sur le quintuplet (s, a, r, s', a')."""

    uses_feature_state: bool = False
    is_on_policy: bool = True

    def update_sarsa(
        self,
        state: Any,
        action: int,
        reward: float,
        next_state: Any,
        next_action: int,
        done: bool,
    ) -> float:
        """Applique Q(s,a) <- Q(s,a) + alpha * (r + gamma * Q(s',a') - Q(s,a))."""
        s_key = self._to_state_key(state)
        ns_key = self._to_state_key(next_state)

        q_s = self._ensure_state(s_key)
        q_ns = self._ensure_state(ns_key)

        next_q = 0.0 if done else float(q_ns[int(next_action)])
        target = float(reward) + self.gamma * next_q
        td_error = target - float(q_s[int(action)])
        q_s[int(action)] += self.alpha * td_error
        return abs(td_error)
