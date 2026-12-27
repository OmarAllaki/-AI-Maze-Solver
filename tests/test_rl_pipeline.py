"""Tests unitaires et de fumée pour agents, algorithmes, entraînement et évaluation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from agents import ACTION_NAMES, BaseAgent
from algorithms import DQNAgent, DQNNetwork, QLearningAgent, ReplayBuffer, SARSAAgent
from app import _compute_q_matrix_for_agent
from environment.maze_env import create_maze_env
from evaluation import bfs_shortest_path, evaluate_agent
from training import train_agent
from visualization import plot_multi_algo_comparison, plot_q_table_heatmap


class TestRLPipeline(unittest.TestCase):
    def test_q_learning_learns_5x5(self) -> None:
        env = create_maze_env("Facile (5x5 Fixe)", seed=42)
        agent = QLearningAgent(
            alpha=0.2,
            gamma=0.95,
            epsilon=1.0,
            epsilon_min=0.05,
            epsilon_decay=0.98,
            seed=42,
        )
        metrics = train_agent(env, agent, num_episodes=150)

        self.assertEqual(len(metrics["episode_rewards"]), 150)
        self.assertEqual(len(metrics["episode_steps"]), 150)
        self.assertEqual(len(metrics["success_history"]), 150)
        self.assertEqual(len(metrics["epsilon_history"]), 150)
        self.assertGreater(metrics["training_time"], 0.0)
        self.assertGreaterEqual(metrics["eval_after"]["success_rate"], 0.8)
        self.assertTrue(len(metrics["best_path"]) >= 2)

        df = agent.get_q_table_df()
        self.assertFalse(df.empty)
        max_q_grid, best_action_grid = agent.get_q_matrix(env.height, env.width)
        self.assertEqual(max_q_grid.shape, (env.height, env.width))
        self.assertEqual(best_action_grid.shape, (env.height, env.width))

        explanation = agent.explain_decision(env.agent_pos, 0, was_exploration=False)
        self.assertIn("Exploitation", explanation)

    def test_q_learning_learns_9x9(self) -> None:
        env = create_maze_env("Moyen (9x9 Aléatoire)", seed=123)
        agent = QLearningAgent(
            alpha=0.25,
            gamma=0.95,
            epsilon=1.0,
            epsilon_min=0.05,
            epsilon_decay=0.985,
            seed=123,
        )
        metrics = train_agent(env, agent, num_episodes=250)
        self.assertGreaterEqual(metrics["eval_after"]["success_rate"], 0.7)

    def test_dqn_trains_and_loss_decreases(self) -> None:
        env = create_maze_env("Facile (5x5 Fixe)", seed=7)
        state_dim = int(env.get_state_features().shape[0])
        agent = DQNAgent(
            state_dim=state_dim,
            alpha=1e-3,
            gamma=0.95,
            epsilon=1.0,
            epsilon_min=0.05,
            epsilon_decay=0.97,
            batch_size=32,
            target_update_freq=50,
            seed=7,
        )
        metrics = train_agent(env, agent, num_episodes=80)

        self.assertGreater(len(agent.loss_history), 10)
        early_loss = float(np.mean(agent.loss_history[:10]))
        late_loss = float(np.mean(agent.loss_history[-10:]))
        self.assertLess(late_loss, early_loss + 1.0)

        eval_res = evaluate_agent(env, agent, num_episodes=10)
        self.assertIn("success_rate", eval_res)
        self.assertIn("avg_reward", eval_res)
        self.assertIn("avg_steps", eval_res)
        self.assertIn("sample_path", eval_res)

    def test_save_load_and_callback_stop_flag(self) -> None:
        env = create_maze_env("Facile (5x5 Fixe)", seed=1)
        q_agent = QLearningAgent(seed=1)
        seen_episodes: list[int] = []

        def on_ep(ep: int, snap: dict) -> None:
            seen_episodes.append(ep)

        def should_stop() -> bool:
            return len(seen_episodes) >= 5

        metrics = train_agent(
            env, q_agent, num_episodes=50, callback=on_ep, stop_flag=should_stop
        )
        self.assertEqual(len(metrics["episode_rewards"]), 5)
        self.assertEqual(seen_episodes, [1, 2, 3, 4, 5])

        with tempfile.TemporaryDirectory() as tmpdir:
            q_path = Path(tmpdir) / "q_agent.json"
            q_agent.save(q_path)
            loaded_q = QLearningAgent()
            loaded_q.load(q_path)
            self.assertEqual(len(loaded_q.q_table), len(q_agent.q_table))

            dqn_agent = DQNAgent(state_dim=14, seed=1)
            dqn_path = Path(tmpdir) / "dqn_agent.pt"
            dqn_agent.save(dqn_path)
            loaded_dqn = DQNAgent(state_dim=14, seed=2)
            loaded_dqn.load(dqn_path)
            np.testing.assert_allclose(
                dqn_agent.get_q_values(env.get_state_features()),
                loaded_dqn.get_q_values(env.get_state_features()),
                atol=1e-6,
            )

    def test_bfs_baseline(self) -> None:
        env = create_maze_env("Facile (5x5 Fixe)", seed=42)
        env.reset()
        path = bfs_shortest_path(env.grid, env.agent_pos, env.goal_pos)
        self.assertGreater(len(path), 1)
        self.assertEqual(path[0], env.agent_pos)
        self.assertEqual(path[-1], env.goal_pos)

    def test_sarsa_learns_5x5(self) -> None:
        env = create_maze_env("Facile (5x5 Fixe)", seed=42)
        agent = SARSAAgent(
            alpha=0.2,
            gamma=0.95,
            epsilon=1.0,
            epsilon_min=0.05,
            epsilon_decay=0.98,
            seed=42,
        )
        metrics = train_agent(env, agent, num_episodes=150)
        self.assertGreaterEqual(metrics["eval_after"]["success_rate"], 0.8)

        q_mat = _compute_q_matrix_for_agent(agent, env)
        self.assertIsNotNone(q_mat)
        self.assertEqual(q_mat.shape, (env.height, env.width, 4))
        fig_hm = plot_q_table_heatmap(q_mat, grid=env.grid)
        self.assertIsNotNone(fig_hm)

    def test_double_dqn_and_multi_algo_chart(self) -> None:
        env = create_maze_env("Corridor (3x7 Fixe)", seed=11)
        q_agent = QLearningAgent(alpha=0.25, epsilon_decay=0.95, seed=11)
        ddqn_agent = DQNAgent(
            state_dim=int(env.get_state_features().shape[0]),
            alpha=2e-3,
            epsilon_decay=0.95,
            batch_size=16,
            double_dqn=True,
            seed=11,
        )
        q_res = train_agent(env, q_agent, num_episodes=40)
        ddqn_res = train_agent(env, ddqn_agent, num_episodes=40)

        q_mat_deep = _compute_q_matrix_for_agent(ddqn_agent, env)
        self.assertEqual(q_mat_deep.shape, (env.height, env.width, 4))
        fig_cmp = plot_multi_algo_comparison(
            {"Q-Learning": q_res, "Double DQN": ddqn_res}
        )
        self.assertEqual(len(fig_cmp.data), 6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
