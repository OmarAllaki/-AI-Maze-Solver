"""Application Streamlit — Solveur de Labyrinthe par Apprentissage par Renforcement."""

from __future__ import annotations

from pathlib import Path
import re
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st

from algorithms.dqn import DQNAgent
from algorithms.q_learning import QLearningAgent
from algorithms.sarsa import SARSAAgent
from environment.maze_env import ACTION_NAMES, DIFFICULTY_LEVELS, create_maze_env
from evaluation.baselines import bfs_shortest_path
from training.trainer import train_agent
from visualization.charts import (
    plot_action_q_values,
    plot_before_after_comparison,
    plot_dqn_loss,
    plot_epsilon_and_time,
    plot_multi_algo_comparison,
    plot_q_table_heatmap,
    plot_rewards_history,
    plot_steps_history,
    plot_success_rate_history,
)
from visualization.maze_renderer import render_maze


ALGO_OPTIONS: List[str] = ["Q-Learning", "SARSA", "Double DQN", "DQN"]
MODELS_DIR = Path(__file__).resolve().parent / "models"


st.set_page_config(
    page_title="AI Maze Solver — Apprentissage par Renforcement",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .main-header {
            background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 55%, #0EA5E9 100%);
            padding: 1.35rem 1.6rem;
            border-radius: 14px;
            color: #FFFFFF;
            margin-bottom: 1.2rem;
            box-shadow: 0 8px 24px rgba(37, 99, 235, 0.16);
        }
        .main-header h1 {
            margin: 0;
            font-size: 1.8rem;
            font-weight: 700;
        }
        .main-header p {
            margin: 0.35rem 0 0 0;
            opacity: 0.94;
            font-size: 0.98rem;
        }
        .status-badge {
            display: inline-block;
            padding: 0.25rem 0.7rem;
            border-radius: 999px;
            font-size: 0.82rem;
            font-weight: 600;
        }
        .badge-idle { background-color: #E2E8F0; color: #334155; }
        .badge-running { background-color: #DBEAFE; color: #1D4ED8; }
        .badge-done { background-color: #DCFCE7; color: #15803D; }
        .badge-stopped { background-color: #FEF3C7; color: #B45309; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _init_session_state() -> None:
    default_diff = (
        list(DIFFICULTY_LEVELS.keys())[0]
        if isinstance(DIFFICULTY_LEVELS, dict)
        else DIFFICULTY_LEVELS[0]
    )
    defaults: Dict[str, Any] = {
        "difficulty": default_diff,
        "seed": 42,
        "algo_name": "Q-Learning",
        "training_status": "Non entraîné",
        "env": None,
        "start_pos": (0, 0),
        "agent": None,
        "results": None,
        "results_by_algo": {},
        "agents_by_algo": {},
        "anim_frames": [],
        "anim_step": 0,
        "inspect_env": None,
        "inspect_last_step": None,
        "inspect_path": [],
        "train_thread": None,
        "train_stop_event": None,
        "train_shared": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    if st.session_state.env is None:
        env = create_maze_env(st.session_state.difficulty, seed=st.session_state.seed)
        env.reset(seed=st.session_state.seed)
        st.session_state.env = env
        st.session_state.start_pos = env.agent_pos

    if st.session_state.inspect_env is None:
        ins_env = create_maze_env(st.session_state.difficulty, seed=st.session_state.seed)
        ins_env.reset(seed=st.session_state.seed)
        st.session_state.inspect_env = ins_env
        st.session_state.inspect_path = [ins_env.agent_pos]


def _sync_background_training() -> None:
    """Récupère proprement les résultats si un thread d'entraînement s'est terminé entre deux reruns."""
    shared = st.session_state.train_shared
    thread = st.session_state.train_thread
    if shared is None:
        return
    if shared.get("done") and not shared.get("synced"):
        shared["synced"] = True
        if shared.get("results") is not None:
            algo = shared.get("algo_name", st.session_state.algo_name)
            agent = shared.get("agent", st.session_state.agent)
            st.session_state.results = shared["results"]
            st.session_state.results_by_algo[algo] = shared["results"]
            if agent is not None:
                st.session_state.agents_by_algo[algo] = agent
            stop_ev = st.session_state.train_stop_event
            was_stopped = stop_ev is not None and stop_ev.is_set()
            st.session_state.training_status = "Arrêté" if was_stopped else "Terminé"
            if st.session_state.env is not None:
                st.session_state.env.reset(seed=st.session_state.seed)
                st.session_state.start_pos = st.session_state.env.agent_pos
    elif thread is not None and not thread.is_alive() and st.session_state.training_status == "En cours":
        st.session_state.training_status = "Arrêté"


def _get_state_for_agent(env: Any, agent: Any) -> Any:
    if getattr(agent, "uses_feature_state", False) or isinstance(agent, DQNAgent):
        return env.get_state_features()
    return env.agent_pos


def _create_agent(
    algo_name: str,
    env: Any,
    alpha: float,
    gamma: float,
    epsilon: float,
    epsilon_min: float,
    epsilon_decay: float,
    seed: Optional[int] = None,
) -> Any:
    if algo_name == "Q-Learning":
        return QLearningAgent(
            alpha=alpha,
            gamma=gamma,
            epsilon=epsilon,
            epsilon_min=epsilon_min,
            epsilon_decay=epsilon_decay,
            seed=seed,
        )
    if algo_name == "SARSA":
        return SARSAAgent(
            alpha=alpha,
            gamma=gamma,
            epsilon=epsilon,
            epsilon_min=epsilon_min,
            epsilon_decay=epsilon_decay,
            seed=seed,
        )
    state_dim = len(env.get_state_features())
    is_double = algo_name == "Double DQN"
    return DQNAgent(
        state_dim=state_dim,
        alpha=alpha,
        gamma=gamma,
        epsilon=epsilon,
        epsilon_min=epsilon_min,
        epsilon_decay=epsilon_decay,
        double_dqn=is_double,
        seed=seed,
    )


def _reset_environment(difficulty: str, seed: Optional[int], clear_comparisons: bool = False) -> None:
    changed_maze = (difficulty != st.session_state.difficulty) or (seed != st.session_state.seed)
    st.session_state.difficulty = difficulty
    st.session_state.seed = seed
    env = create_maze_env(difficulty, seed=seed)
    env.reset(seed=seed)
    st.session_state.env = env
    st.session_state.start_pos = env.agent_pos

    ins_env = create_maze_env(difficulty, seed=seed)
    ins_env.reset(seed=seed)
    st.session_state.inspect_env = ins_env
    st.session_state.inspect_path = [ins_env.agent_pos]
    st.session_state.inspect_last_step = None
    st.session_state.anim_frames = []
    st.session_state.anim_step = 0

    if clear_comparisons or changed_maze:
        st.session_state.results_by_algo = {}
        st.session_state.agents_by_algo = {}


def _get_optimal_bfs_path(env: Any) -> List[tuple[int, int]]:
    start = st.session_state.get("start_pos") or env.agent_pos
    return bfs_shortest_path(env.grid, start, env.goal_pos)


def _compute_q_matrix_for_agent(agent: Any, env: Any) -> Optional[np.ndarray]:
    """Retourne un tenseur 3D (height, width, 4) des valeurs Q(s, a) pour tout type d'agent."""
    if agent is None:
        return None

    q_mat = np.zeros((env.height, env.width, 4), dtype=float)
    base_grid = env.grid

    if not getattr(agent, "uses_feature_state", False):
        for r in range(env.height):
            for c in range(env.width):
                if int(base_grid[r, c]) == 1:
                    continue
                q_mat[r, c] = np.asarray(agent.get_q_values((r, c)), dtype=float)
        return q_mat

    goal_r, goal_c = env.goal_pos
    h_denom = float(max(env.height - 1, 1))
    w_denom = float(max(env.width - 1, 1))
    deltas = ((-1, 0), (0, 1), (1, 0), (0, -1))
    for r in range(env.height):
        for c in range(env.width):
            if int(base_grid[r, c]) == 1:
                continue
            neighbor_free = []
            for dr, dc in deltas:
                nr, nc = r + dr, c + dc
                is_free = (
                    0 <= nr < env.height
                    and 0 <= nc < env.width
                    and int(base_grid[nr, nc]) != 1
                )
                neighbor_free.append(1.0 if is_free else 0.0)
            features = np.asarray(
                [
                    r / h_denom,
                    c / w_denom,
                    goal_r / h_denom,
                    goal_c / w_denom,
                    (goal_r - r) / h_denom,
                    (goal_c - c) / w_denom,
                    *neighbor_free,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                ],
                dtype=np.float32,
            )
            q_mat[r, c] = np.asarray(agent.get_q_values(features), dtype=float)
    return q_mat


def _run_episode_for_animation(
    env: Any,
    agent: Optional[Any],
    greedy: bool = True,
) -> List[Dict[str, Any]]:
    env.reset(seed=st.session_state.seed)
    st.session_state.start_pos = env.agent_pos
    frames: List[Dict[str, Any]] = [
        {
            "grid": env.grid.copy(),
            "agent_pos": env.agent_pos,
            "goal_pos": env.goal_pos,
            "visited": set(env.visited_positions),
            "path": [env.agent_pos],
            "action": "Départ",
            "reward": 0.0,
        }
    ]
    path = [env.agent_pos]
    done = False
    max_steps = getattr(env, "max_steps", env.height * env.width * 3)

    for _ in range(max_steps):
        if done:
            break
        valid_moves = getattr(env, "valid_moves", None)
        if agent is not None:
            state = _get_state_for_agent(env, agent)
            action = int(
                agent.select_action(state, valid_moves=valid_moves, training=not greedy)
            )
        else:
            choices = valid_moves if valid_moves else [0, 1, 2, 3]
            action = int(np.random.choice(choices))

        _, reward, terminated, truncated, _ = env.step(action)
        done = bool(terminated or truncated)
        path.append(env.agent_pos)
        frames.append(
            {
                "grid": env.grid.copy(),
                "agent_pos": env.agent_pos,
                "goal_pos": env.goal_pos,
                "visited": set(env.visited_positions),
                "path": list(path),
                "action": ACTION_NAMES.get(action, str(action)),
                "reward": float(reward),
            }
        )

    env.reset(seed=st.session_state.seed)
    return frames


def _build_metrics_csv(res: Dict[str, Any]) -> bytes:
    n = len(res.get("episode_rewards", []))
    df = pd.DataFrame(
        {
            "episode": list(range(1, n + 1)),
            "reward": res.get("episode_rewards", []),
            "steps": res.get("episode_steps", []),
            "success": res.get("success_history", []),
            "epsilon": res.get("epsilon_history", []),
            "loss": res.get("loss_history", [0.0] * n),
        }
    )
    return df.to_csv(index=False).encode("utf-8")


def _slugify(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", value).strip("_").lower()


def _render_sidebar() -> None:
    with st.sidebar:
        st.markdown("## 🧭 AI Maze Solver")
        st.caption("Apprentissage par Renforcement avec MazeGym & Gymnasium")
        st.divider()

        status = st.session_state.training_status
        badge_cls = {
            "Non entraîné": "badge-idle",
            "En cours": "badge-running",
            "Terminé": "badge-done",
            "Arrêté": "badge-stopped",
        }.get(status, "badge-idle")

        st.markdown(
            f"**État :** <span class='status-badge {badge_cls}'>{status}</span>",
            unsafe_allow_html=True,
        )
        st.markdown(f"**Algorithme actif :** `{st.session_state.algo_name}`")
        st.markdown(f"**Difficulté :** `{st.session_state.difficulty}`")

        if len(st.session_state.agents_by_algo) > 1:
            trained_names = list(st.session_state.agents_by_algo.keys())
            curr_idx = (
                trained_names.index(st.session_state.algo_name)
                if st.session_state.algo_name in trained_names
                else 0
            )
            chosen_active = st.selectbox(
                "Basculer d'agent entraîné",
                options=trained_names,
                index=curr_idx,
                key="sidebar_switch_agent",
            )
            if chosen_active != st.session_state.algo_name:
                st.session_state.algo_name = chosen_active
                st.session_state.agent = st.session_state.agents_by_algo[chosen_active]
                st.session_state.results = st.session_state.results_by_algo.get(chosen_active)
                st.rerun()

        res = st.session_state.results
        if res:
            n_ep = len(res.get("episode_rewards", []))
            eval_after = res.get("eval_after", {})
            sr = (
                eval_after.get("success_rate", 0.0) * 100.0
                if eval_after
                else (float(np.mean(res.get("success_history", [0])) * 100.0) if n_ep else 0.0)
            )
            avg_r = (
                eval_after.get("avg_reward", 0.0)
                if eval_after
                else (float(np.mean(res.get("episode_rewards", [0]))) if n_ep else 0.0)
            )
            st.metric("Épisodes complétés", n_ep)
            st.metric("Taux de réussite (éval.)", f"{sr:.1f} %")
            st.metric("Récompense moyenne", f"{avg_r:.1f}")

            st.download_button(
                "📥 Exporter métriques (CSV)",
                data=_build_metrics_csv(res),
                file_name=f"metrics_{_slugify(st.session_state.algo_name)}_{_slugify(st.session_state.difficulty)}.csv",
                mime="text/csv",
                width="stretch",
                key="sidebar_download_csv",
            )

        st.divider()
        st.markdown("### 💾 Sauvegarde & Modèles")
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        if st.session_state.agent is not None:
            if st.button("💾 Sauvegarder l'agent actif", width="stretch", key="sidebar_save_model"):
                is_deep = getattr(st.session_state.agent, "uses_feature_state", False)
                ext = "pt" if is_deep else "json"
                fname = f"{_slugify(st.session_state.algo_name)}_{_slugify(st.session_state.difficulty)}_s{st.session_state.seed}.{ext}"
                save_path = MODELS_DIR / fname
                st.session_state.agent.save(save_path)
                st.success(f"Modèle sauvegardé : `models/{fname}`")

        saved_files = sorted(
            [p.name for p in MODELS_DIR.iterdir() if p.suffix in {".json", ".pt"}]
        )
        if saved_files:
            sel_model = st.selectbox("Modèles disponibles (`models/`)", options=saved_files, key="sidebar_model_select")
            if st.button("📂 Charger ce modèle", width="stretch", key="sidebar_load_model"):
                mpath = MODELS_DIR / sel_model
                env = st.session_state.env
                if mpath.suffix == ".pt":
                    loaded_algo = "Double DQN" if sel_model.startswith("double_dqn") else "DQN"
                    loaded_agent: Any = DQNAgent(
                        state_dim=len(env.get_state_features()),
                        double_dqn=(loaded_algo == "Double DQN"),
                    )
                else:
                    loaded_algo = "SARSA" if sel_model.startswith("sarsa") else "Q-Learning"
                    loaded_agent = SARSAAgent() if loaded_algo == "SARSA" else QLearningAgent()
                loaded_agent.load(mpath)
                loaded_agent.epsilon = loaded_agent.epsilon_min
                st.session_state.algo_name = loaded_algo
                st.session_state.agent = loaded_agent
                st.session_state.agents_by_algo[loaded_algo] = loaded_agent
                st.session_state.training_status = "Terminé"
                st.success(f"Modèle `{sel_model}` chargé !")

        st.divider()
        st.markdown("### Légende du labyrinthe")
        st.markdown(
            "- ⬛ **Noir** : Mur\n"
            "- ⬜ **Blanc** : Case libre\n"
            "- 🟦 **Bleu** : Agent RL\n"
            "- 🟩 **Vert** : Sortie (Objectif)\n"
            "- 🔹 **Bleu clair** : Cases visitées\n"
            "- 🟠 **Pointillés orange** : Plus court chemin BFS"
        )


def _tab_dashboard() -> None:
    st.subheader("📊 A. Tableau de bord")
    st.markdown(
        """
        Ce projet met en œuvre **quatre variantes d'Apprentissage par Renforcement (RL)** —
        **Q-Learning** (tabulaire *Off-Policy*), **SARSA** (tabulaire *On-Policy*),
        **DQN** et **Double DQN** (réseaux de neurones profonds PyTorch) — pour résoudre de manière autonome
        les labyrinthes de l'environnement **MazeGym** (`EvalVis/MazeGym`) compatible **Gymnasium**.
        """
    )

    env = st.session_state.env
    bfs_path = _get_optimal_bfs_path(env)
    optimal_steps = max(0, len(bfs_path) - 1) if bfs_path else 0

    res = st.session_state.results
    n_ep = len(res.get("episode_rewards", [])) if res else 0
    eval_after = res.get("eval_after", {}) if res else {}
    success_rate = (
        eval_after.get("success_rate", 0.0) * 100.0
        if eval_after
        else (
            float(np.mean(res["success_history"]) * 100.0)
            if res and res.get("success_history")
            else 0.0
        )
    )
    avg_reward = (
        eval_after.get("avg_reward", 0.0)
        if eval_after
        else (
            float(np.mean(res["episode_rewards"]))
            if res and res.get("episode_rewards")
            else 0.0
        )
    )

    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Algorithme actif", st.session_state.algo_name)
    c2.metric("État", st.session_state.training_status)
    c3.metric("Épisodes", n_ep)
    c4.metric("Taux de réussite", f"{success_rate:.1f} %")
    c5.metric("Récompense moy.", f"{avg_reward:.1f}")
    c6.metric("Optimal théorique (BFS)", f"{optimal_steps} pas")

    st.divider()
    col_left, col_right = st.columns([1.2, 1])

    with col_left:
        best_path = res.get("best_path") if res else None
        start_pos = st.session_state.get("start_pos") or env.agent_pos
        fig = render_maze(
            env.grid,
            agent_pos=start_pos,
            goal_pos=env.goal_pos,
            visited_positions=set(best_path) if best_path else None,
            path=best_path,
            bfs_path=bfs_path if best_path else None,
            title=f"Aperçu du labyrinthe — {st.session_state.difficulty} ({env.height}×{env.width})",
            height=460,
        )
        st.plotly_chart(fig, width="stretch", key="dashboard_maze_preview")

    with col_right:
        st.markdown("#### Résumé de la session")
        if res:
            st.success(
                f"Entraînement **{st.session_state.algo_name}** disponible ({n_ep} épisodes)."
            )
            st.write(f"- **Temps d'entraînement :** `{res.get('training_time', 0.0):.2f} s`")
            if eval_after:
                st.write(
                    f"- **Pas moyens (évaluation gloutonne) :** `{eval_after.get('avg_steps', 0.0):.1f}` pas"
                )
            if res.get("best_path"):
                agent_best_steps = len(res["best_path"]) - 1
                eff_pct = (
                    min(100.0, (optimal_steps / agent_best_steps) * 100.0)
                    if agent_best_steps > 0 and optimal_steps > 0
                    else 100.0
                )
                st.write(
                    f"- **Meilleur chemin de l'agent :** `{agent_best_steps}` pas "
                    f"(optimal BFS : `{optimal_steps}` pas — optimalité : `{eff_pct:.1f} %`)"
                )
        else:
            st.info(
                "Aucun entraînement lancé pour le moment. Rendez-vous dans l'onglet "
                "**C. Centre d'entraînement** pour entraîner un agent ou lancer un benchmark multi-algorithmes."
            )

        trained_algos = list(st.session_state.results_by_algo.keys())
        st.write(
            f"- **Algorithmes entraînés sur ce labyrinthe :** "
            f"{', '.join(trained_algos) if trained_algos else 'Aucun'}"
        )


def _tab_environment() -> None:
    st.subheader("🗺️ B. Environnement du labyrinthe")
    env = st.session_state.env

    ctrl1, ctrl2, ctrl3, ctrl4 = st.columns([1.3, 1.1, 1.1, 1.2])
    with ctrl1:
        show_bfs = st.checkbox("Afficher le plus court chemin BFS (référence)", value=True)
    with ctrl2:
        use_trained = st.checkbox(
            "Utiliser l'agent entraîné",
            value=st.session_state.agent is not None,
        )
    with ctrl3:
        anim_speed = st.slider("Vitesse d'animation (s/pas)", 0.05, 0.80, 0.16, 0.05)
    with ctrl4:
        if st.button("🎬 Générer un épisode", width="stretch"):
            agent_to_use = st.session_state.agent if use_trained else None
            st.session_state.anim_frames = _run_episode_for_animation(
                env, agent_to_use, greedy=True
            )
            st.session_state.anim_step = 0

    frames = st.session_state.anim_frames
    bfs_path = _get_optimal_bfs_path(env) if show_bfs else None

    if frames:
        b1, b2, b3, b4 = st.columns([1, 1, 1, 3])
        with b1:
            if st.button("⏮️ Précédent", width="stretch"):
                st.session_state.anim_step = max(0, st.session_state.anim_step - 1)
        with b2:
            if st.button("⏭️ Suivant", width="stretch"):
                st.session_state.anim_step = min(
                    len(frames) - 1, st.session_state.anim_step + 1
                )
        with b3:
            play_clicked = st.button("▶️ Lecture auto", width="stretch")
        with b4:
            step_idx = st.slider(
                "Étape de l'épisode",
                min_value=0,
                max_value=len(frames) - 1,
                value=st.session_state.anim_step,
                key="anim_slider",
            )
            st.session_state.anim_step = step_idx

        maze_placeholder = st.empty()
        info_placeholder = st.empty()

        if play_clicked:
            for i in range(st.session_state.anim_step, len(frames)):
                st.session_state.anim_step = i
                fr = frames[i]
                fig = render_maze(
                    fr["grid"],
                    agent_pos=fr["agent_pos"],
                    goal_pos=fr["goal_pos"],
                    visited_positions=fr["visited"],
                    path=fr["path"],
                    bfs_path=bfs_path,
                    title=f"Animation — Étape {i}/{len(frames) - 1} ({fr['action']})",
                    height=520,
                )
                maze_placeholder.plotly_chart(
                    fig,
                    width="stretch",
                    key=f"env_anim_maze_{i}",
                )
                info_placeholder.info(
                    f"**Étape {i}** | Position : `{fr['agent_pos']}` | Action : `{fr['action']}` | "
                    f"Récompense : `{fr['reward']:+.1f}`"
                )
                time.sleep(anim_speed)
        else:
            fr = frames[st.session_state.anim_step]
            fig = render_maze(
                fr["grid"],
                agent_pos=fr["agent_pos"],
                goal_pos=fr["goal_pos"],
                visited_positions=fr["visited"],
                path=fr["path"],
                bfs_path=bfs_path,
                title=f"Labyrinthe MazeGym — Étape {st.session_state.anim_step}/{len(frames) - 1}",
                height=520,
            )
            maze_placeholder.plotly_chart(
                fig, width="stretch", key="env_step_maze"
            )
            info_placeholder.info(
                f"**Étape {st.session_state.anim_step}** | Position : `{fr['agent_pos']}` | "
                f"Action : `{fr['action']}` | Récompense : `{fr['reward']:+.1f}` | "
                f"Longueur du chemin : `{len(fr['path']) - 1}` pas"
                + (
                    f" | Référence BFS optimale : `{len(bfs_path) - 1}` pas"
                    if bfs_path
                    else ""
                )
            )
    else:
        start_pos = st.session_state.get("start_pos") or env.agent_pos
        fig = render_maze(
            env.grid,
            agent_pos=start_pos,
            goal_pos=env.goal_pos,
            bfs_path=bfs_path,
            title=f"Labyrinthe MazeGym ({env.height}×{env.width})",
            height=520,
        )
        st.plotly_chart(fig, width="stretch", key="env_static_maze")
        st.caption(
            "Cliquez sur **🎬 Générer un épisode** pour animer les déplacements pas à pas."
        )


def _tab_training() -> None:
    st.subheader("🏋️ C. Centre d'entraînement")

    col_cfg, col_live = st.columns([1.05, 1.35])

    with col_cfg:
        diff_options = (
            list(DIFFICULTY_LEVELS.keys())
            if isinstance(DIFFICULTY_LEVELS, dict)
            else list(DIFFICULTY_LEVELS)
        )
        difficulty = st.selectbox(
            "Difficulté du labyrinthe",
            options=diff_options,
            index=(
                diff_options.index(st.session_state.difficulty)
                if st.session_state.difficulty in diff_options
                else 0
            ),
        )
        seed_val = st.number_input(
            "Graine aléatoire (Seed)",
            min_value=0,
            max_value=99999,
            value=int(st.session_state.seed),
        )
        algo_idx = (
            ALGO_OPTIONS.index(st.session_state.algo_name)
            if st.session_state.algo_name in ALGO_OPTIONS
            else 0
        )
        algo_name = st.radio(
            "Algorithme d'apprentissage",
            options=ALGO_OPTIONS,
            index=algo_idx,
            horizontal=True,
        )

        is_tabular = algo_name in {"Q-Learning", "SARSA"}
        alpha_default = 0.20 if is_tabular else 0.001
        alpha = st.slider(
            "Alpha (Taux d'apprentissage α)",
            0.0005,
            0.9000,
            alpha_default,
            step=0.0005,
            format="%.4f",
        )
        gamma = st.slider(
            "Gamma (Facteur d'actualisation γ)", 0.50, 0.99, 0.95, step=0.01
        )
        epsilon = st.slider("Epsilon initial (ε₀)", 0.10, 1.00, 1.00, step=0.05)
        epsilon_min = st.slider("Epsilon minimal (ε_min)", 0.01, 0.20, 0.05, step=0.01)
        epsilon_decay = st.slider(
            "Décroissance d'Epsilon (decay)",
            0.900,
            0.999,
            0.985,
            step=0.001,
            format="%.3f",
        )
        num_episodes = st.slider("Nombre d'épisodes", 20, 1000, 200, step=10)

        b1, b2, b3 = st.columns(3)
        start_clicked = b1.button("▶️ Démarrer", type="primary", width="stretch")
        stop_clicked = b2.button("⏹️ Arrêter", width="stretch")
        reset_clicked = b3.button("🔄 Réinitialiser", width="stretch")

        benchmark_clicked = st.button(
            "⚡ Benchmark : Comparer Q-Learning, SARSA & Double DQN",
            width="stretch",
            help="Entraîne successivement Q-Learning, SARSA et Double DQN sur ce même labyrinthe pour les comparer dans l'onglet E.",
        )

    with col_live:
        progress_bar = st.progress(0.0)
        status_text = st.empty()
        live_metrics_ph = st.empty()
        live_chart_ph = st.empty()

        if reset_clicked:
            if st.session_state.train_stop_event is not None:
                st.session_state.train_stop_event.set()
            _reset_environment(difficulty, int(seed_val), clear_comparisons=True)
            st.session_state.agent = None
            st.session_state.results = None
            st.session_state.training_status = "Non entraîné"
            st.success("Environnement et agents réinitialisés.")

        if stop_clicked and st.session_state.train_stop_event is not None:
            st.session_state.train_stop_event.set()
            st.session_state.training_status = "Arrêté"
            status_text.warning("Arrêt demandé — sauvegarde des progrès acquis...")

        if benchmark_clicked:
            _reset_environment(difficulty, int(seed_val), clear_comparisons=True)
            env = st.session_state.env
            bench_algos = [
                ("Q-Learning", 0.20),
                ("SARSA", 0.20),
                ("Double DQN", 0.0015),
            ]
            bench_tick = 0
            for idx_a, (b_algo, b_alpha) in enumerate(bench_algos):
                b_agent = _create_agent(
                    b_algo,
                    env,
                    b_alpha,
                    gamma,
                    epsilon,
                    epsilon_min,
                    epsilon_decay,
                    seed=int(seed_val),
                )
                status_text.info(
                    f"Benchmark ({idx_a + 1}/{len(bench_algos)}) : entraînement de **{b_algo}** ({num_episodes} épisodes)..."
                )
                res = train_agent(env=env, agent=b_agent, num_episodes=num_episodes)
                st.session_state.results_by_algo[b_algo] = res
                st.session_state.agents_by_algo[b_algo] = b_agent
                st.session_state.algo_name = b_algo
                st.session_state.agent = b_agent
                st.session_state.results = res
                progress_bar.progress((idx_a + 1) / len(bench_algos))
                bench_tick += 1
                live_chart_ph.plotly_chart(
                    plot_multi_algo_comparison(st.session_state.results_by_algo),
                    width="stretch",
                    key=f"bench_live_chart_{bench_tick}",
                )

            env.reset(seed=int(seed_val))
            st.session_state.start_pos = env.agent_pos
            st.session_state.training_status = "Terminé"
            st.session_state.anim_frames = _run_episode_for_animation(
                env, st.session_state.agent, greedy=True
            )
            st.session_state.anim_step = 0
            status_text.success(
                "Benchmark terminé ! Consultez l'onglet **E. Analyse des performances** pour le tableau comparatif complet."
            )

        elif start_clicked:
            _reset_environment(difficulty, int(seed_val), clear_comparisons=False)
            env = st.session_state.env
            agent = _create_agent(
                algo_name,
                env,
                alpha,
                gamma,
                epsilon,
                epsilon_min,
                epsilon_decay,
                seed=int(seed_val),
            )
            st.session_state.algo_name = algo_name
            st.session_state.agent = agent
            st.session_state.training_status = "En cours"

            stop_event = threading.Event()
            st.session_state.train_stop_event = stop_event

            shared: Dict[str, Any] = {
                "algo_name": algo_name,
                "agent": agent,
                "episode": 0,
                "total": num_episodes,
                "rewards": [],
                "success": [],
                "steps": [],
                "epsilon": epsilon,
                "done": False,
                "synced": False,
                "results": None,
                "error": None,
            }
            st.session_state.train_shared = shared

            def _cb(ep: int, snap: Dict[str, Any]) -> None:
                shared["episode"] = ep
                shared["rewards"].append(float(snap.get("reward", 0.0)))
                shared["success"].append(int(snap.get("success", 0)))
                shared["steps"].append(int(snap.get("steps", 0)))
                shared["epsilon"] = float(snap.get("epsilon", agent.epsilon))

            def _worker() -> None:
                try:
                    res = train_agent(
                        env=env,
                        agent=agent,
                        num_episodes=num_episodes,
                        callback=_cb,
                        stop_flag=stop_event.is_set,
                    )
                    shared["results"] = res
                except Exception as exc:
                    shared["error"] = str(exc)
                finally:
                    shared["done"] = True

            worker_thread = threading.Thread(target=_worker, daemon=True)
            st.session_state.train_thread = worker_thread
            worker_thread.start()

            live_tick = 0
            while worker_thread.is_alive():
                live_tick += 1
                ep = shared["episode"]
                pct = min(1.0, ep / max(1, num_episodes))
                progress_bar.progress(pct)
                recent_sr = (
                    float(np.mean(shared["success"][-20:]) * 100.0)
                    if shared["success"]
                    else 0.0
                )
                recent_rew = (
                    float(np.mean(shared["rewards"][-20:]))
                    if shared["rewards"]
                    else 0.0
                )
                status_text.info(
                    f"Entraînement **{algo_name}** en cours — Épisode **{ep}/{num_episodes}** "
                    f"| ε = `{shared['epsilon']:.3f}`"
                )
                with live_metrics_ph.container():
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Épisode", f"{ep}/{num_episodes}")
                    m2.metric("Réussite (20 derniers)", f"{recent_sr:.1f} %")
                    m3.metric("Récompense moy. (20 dern.)", f"{recent_rew:.1f}")

                if len(shared["rewards"]) >= 2:
                    live_chart_ph.plotly_chart(
                        plot_rewards_history(shared["rewards"], window=20),
                        width="stretch",
                        key=f"train_live_rewards_{live_tick}",
                    )
                time.sleep(0.25)

            worker_thread.join(timeout=2.0)
            shared["synced"] = True

            if shared["error"]:
                st.error(f"Erreur pendant l'entraînement : {shared['error']}")
                st.session_state.training_status = "Arrêté"
            elif shared["results"] is not None:
                st.session_state.results = shared["results"]
                st.session_state.results_by_algo[algo_name] = shared["results"]
                st.session_state.agents_by_algo[algo_name] = agent
                st.session_state.training_status = (
                    "Arrêté" if stop_event.is_set() else "Terminé"
                )
                progress_bar.progress(
                    1.0
                    if not stop_event.is_set()
                    else min(1.0, shared["episode"] / max(1, num_episodes))
                )
                status_text.success(
                    f"Entraînement {st.session_state.training_status.lower()} en "
                    f"`{shared['results'].get('training_time', 0.0):.2f} s` !"
                )
                if len(shared["results"].get("episode_rewards", [])) >= 2:
                    live_chart_ph.plotly_chart(
                        plot_rewards_history(
                            shared["results"]["episode_rewards"], window=20
                        ),
                        width="stretch",
                        key=f"train_done_rewards_{live_tick + 1}",
                    )
                env.reset(seed=int(seed_val))
                st.session_state.start_pos = env.agent_pos
                st.session_state.anim_frames = _run_episode_for_animation(
                    env, agent, greedy=True
                )
                st.session_state.anim_step = 0
        else:
            if st.session_state.results is not None:
                progress_bar.progress(1.0)
                status_text.success(
                    f"Dernier entraînement ({st.session_state.algo_name}) : "
                    f"{len(st.session_state.results.get('episode_rewards', []))} épisodes."
                )
                live_chart_ph.plotly_chart(
                    plot_rewards_history(
                        st.session_state.results["episode_rewards"], window=20
                    ),
                    width="stretch",
                    key="train_final_rewards",
                )
            else:
                status_text.info(
                    "Configurez les hyperparamètres à gauche puis cliquez sur **▶️ Démarrer** ou **⚡ Benchmark**."
                )


def _tab_decision_center() -> None:
    st.subheader("🧠 D. Centre de décision de l'agent")
    ins_env = st.session_state.inspect_env
    agent = st.session_state.agent

    if agent is None:
        st.warning(
            "Aucun agent n'est encore instancié. Lancez un entraînement dans l'onglet "
            "**C. Centre d'entraînement** ou créez un agent non entraîné ci-dessous pour observer ses décisions."
        )
        if st.button("Créer un agent Q-Learning initial (non entraîné)"):
            st.session_state.agent = _create_agent(
                "Q-Learning", ins_env, 0.1, 0.95, 1.0, 0.05, 0.99, seed=st.session_state.seed
            )
            st.rerun()
        return

    c1, c2, c3 = st.columns([1.2, 1.2, 1.5])
    with c1:
        step_btn = st.button(
            "👣 Exécuter 1 pas (Décision)", type="primary", width="stretch"
        )
    with c2:
        reset_btn = st.button("🔄 Réinitialiser l'inspection", width="stretch")
    with c3:
        allow_explore = st.checkbox("Autoriser l'exploration (ε-greedy)", value=False)

    if reset_btn:
        ins_env.reset(seed=st.session_state.seed)
        st.session_state.inspect_path = [ins_env.agent_pos]
        st.session_state.inspect_last_step = None

    if step_btn:
        state_before = _get_state_for_agent(ins_env, agent)
        pos_before = ins_env.agent_pos
        valid_moves = list(getattr(ins_env, "valid_moves", [0, 1, 2, 3]))
        q_vals = np.asarray(agent.get_q_values(state_before), dtype=float)

        rng_explore = allow_explore and (
            np.random.random() < getattr(agent, "epsilon", 0.0)
        )
        if rng_explore:
            action = int(
                np.random.choice(valid_moves if valid_moves else [0, 1, 2, 3])
            )
            was_exploration = True
        else:
            action = int(
                agent.select_action(
                    state_before, valid_moves=valid_moves, training=False
                )
            )
            was_exploration = False

        _, reward, terminated, truncated, info = ins_env.step(action)
        pos_after = ins_env.agent_pos
        st.session_state.inspect_path.append(pos_after)

        explanation = (
            agent.explain_decision(state_before, action, was_exploration)
            if hasattr(agent, "explain_decision")
            else f"Action {ACTION_NAMES.get(action, action)} choisie."
        )

        st.session_state.inspect_last_step = {
            "pos_before": pos_before,
            "pos_after": pos_after,
            "valid_moves": valid_moves,
            "action": action,
            "reward": float(reward),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "q_values": q_vals,
            "was_exploration": was_exploration,
            "explanation": explanation,
            "breakdown": info.get("reward_breakdown", {}),
        }

    col_maze, col_info = st.columns([1.05, 1.25])
    with col_maze:
        fig = render_maze(
            ins_env.grid,
            agent_pos=ins_env.agent_pos,
            goal_pos=ins_env.goal_pos,
            visited_positions=ins_env.visited_positions,
            path=st.session_state.inspect_path,
            title="État actuel de l'agent dans le labyrinthe",
            height=460,
        )
        st.plotly_chart(fig, width="stretch", key="decision_maze_view")

    with col_info:
        last = st.session_state.inspect_last_step
        st.markdown(
            f"**Agent inspecté :** `{st.session_state.algo_name}` | "
            f"**Position :** `{ins_env.agent_pos}` | **Sortie :** `{ins_env.goal_pos}`"
        )
        valid_now = getattr(ins_env, "valid_moves", [0, 1, 2, 3])
        st.markdown(
            "**Actions disponibles :** "
            + ", ".join(f"`{ACTION_NAMES.get(a, a)}`" for a in valid_now)
        )

        if last:
            m1, m2, m3 = st.columns(3)
            m1.metric(
                "Action sélectionnée",
                ACTION_NAMES.get(last["action"], str(last["action"])),
            )
            m2.metric("Récompense reçue", f"{last['reward']:+.1f}")
            m3.metric("Nouvel état", f"{last['pos_after']}")

            st.info(f"**Explication de la décision :** {last['explanation']}")

            if last["breakdown"]:
                st.markdown("**Détail de la récompense :**")
                st.json(last["breakdown"])

            st.plotly_chart(
                plot_action_q_values(
                    last["q_values"],
                    selected_action=last["action"],
                    valid_moves=last["valid_moves"],
                ),
                width="stretch",
                key="decision_q_values_last",
            )

            df_q = pd.DataFrame(
                {
                    "Action": [ACTION_NAMES[i] for i in range(4)],
                    "Disponible": [
                        "Oui" if i in last["valid_moves"] else "Mur" for i in range(4)
                    ],
                    "Valeur Q": [round(float(last["q_values"][i]), 4) for i in range(4)],
                    "Choisie": ["✅" if i == last["action"] else "" for i in range(4)],
                }
            )
            st.dataframe(df_q, width="stretch", hide_index=True)

            if last["terminated"]:
                st.success(
                    "🎉 Sortie atteinte ! Cliquez sur **Réinitialiser l'inspection** pour recommencer."
                )
            elif last["truncated"]:
                st.warning("⏱️ Nombre maximal de pas atteint.")
        else:
            state_now = _get_state_for_agent(ins_env, agent)
            q_now = np.asarray(agent.get_q_values(state_now), dtype=float)
            st.plotly_chart(
                plot_action_q_values(q_now, valid_moves=valid_now),
                width="stretch",
                key="decision_q_values_now",
            )
            st.caption(
                "Cliquez sur **👣 Exécuter 1 pas** pour inspecter une transition complète."
            )


def _tab_analytics() -> None:
    st.subheader("📈 E. Analyse des performances")
    res = st.session_state.results

    if not res:
        st.info(
            "Entraînez d'abord un agent dans l'onglet **C. Centre d'entraînement** pour afficher les graphiques."
        )
        return

    r1_c1, r1_c2 = st.columns(2)
    with r1_c1:
        st.plotly_chart(
            plot_rewards_history(res["episode_rewards"]),
            width="stretch",
            key="analytics_rewards",
        )
    with r1_c2:
        st.plotly_chart(
            plot_success_rate_history(res["success_history"]),
            width="stretch",
            key="analytics_success",
        )

    r2_c1, r2_c2 = st.columns(2)
    with r2_c1:
        st.plotly_chart(
            plot_steps_history(res["episode_steps"]),
            width="stretch",
            key="analytics_steps",
        )
    with r2_c2:
        st.plotly_chart(
            plot_epsilon_and_time(
                res["epsilon_history"], training_time=res.get("training_time")
            ),
            width="stretch",
            key="analytics_epsilon_time",
        )

    if res.get("eval_before") and res.get("eval_after"):
        st.plotly_chart(
            plot_before_after_comparison(res["eval_before"], res["eval_after"]),
            width="stretch",
            key="analytics_before_after",
        )

    r3_c1, r3_c2 = st.columns(2)
    with r3_c1:
        q_mat = _compute_q_matrix_for_agent(
            st.session_state.agent, st.session_state.env
        )
        if q_mat is not None:
            st.plotly_chart(
                plot_q_table_heatmap(
                    q_mat,
                    grid=st.session_state.env.grid,
                    title=f"Politique apprise & Max Q(s, a) — {st.session_state.algo_name}",
                ),
                width="stretch",
                key="analytics_q_heatmap",
            )
    with r3_c2:
        agent_losses = getattr(st.session_state.agent, "loss_history", [])
        ep_losses = [v for v in res.get("loss_history", []) if v > 0]
        loss_hist = agent_losses if agent_losses else ep_losses
        if loss_hist:
            st.plotly_chart(
                plot_dqn_loss(loss_hist),
                width="stretch",
                key="analytics_dqn_loss",
            )
        else:
            st.info(
                "La courbe de perte (Loss) s'affiche lorsqu'un réseau **DQN / Double DQN** est entraîné "
                "(les méthodes tabulaires Q-Learning et SARSA mettent à jour directement la Q-Table)."
            )

    if hasattr(st.session_state.agent, "get_q_table_df"):
        q_df = st.session_state.agent.get_q_table_df()
        if not q_df.empty:
            with st.expander(f"📋 Inspecter la Q-Table tabulaire ({len(q_df)} états visités)"):
                st.dataframe(q_df, width="stretch", hide_index=True)

    st.divider()
    st.markdown("### ⚔️ Comparaison Multi-Algorithmes RL")
    by_algo = st.session_state.results_by_algo
    if len(by_algo) >= 2:
        st.plotly_chart(
            plot_multi_algo_comparison(by_algo),
            width="stretch",
            key="analytics_multi_algo",
        )
        bfs_path = _get_optimal_bfs_path(st.session_state.env)
        opt_steps = max(0, len(bfs_path) - 1) if bfs_path else 0
        rows = []
        for name, a_res in by_algo.items():
            a_after = a_res.get("eval_after", {})
            best_p = a_res.get("best_path", [])
            best_steps = (len(best_p) - 1) if len(best_p) >= 2 else None
            rows.append(
                {
                    "Algorithme": name,
                    "Épisodes": len(a_res.get("episode_rewards", [])),
                    "Temps (s)": round(a_res.get("training_time", 0.0), 2),
                    "Réussite éval (%)": round(
                        a_after.get("success_rate", 0.0) * 100.0, 1
                    ),
                    "Récompense éval": round(a_after.get("avg_reward", 0.0), 2),
                    "Pas moyens éval": round(a_after.get("avg_steps", 0.0), 1),
                    "Meilleur chemin (pas)": best_steps if best_steps is not None else "—",
                    "Optimal BFS (pas)": opt_steps,
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    else:
        st.info(
            "Entraînez au moins **deux algorithmes** sur ce labyrinthe (ou utilisez le bouton "
            "**⚡ Benchmark** dans l'onglet **C. Centre d'entraînement**) pour afficher le comparatif."
        )


def _tab_theory() -> None:
    st.subheader("🎓 F. Théorie & Exigences universitaires")

    st.markdown("### 1. Boucle Agent – Environnement (MDP)")
    st.graphviz_chart(
        """
        digraph RL {
            rankdir=LR;
            node [shape=box, style="rounded,filled", fontname="Arial", fontsize=11];
            Agent [label="Agent RL\\n(Q-Learning / SARSA / Double DQN)", fillcolor="#DBEAFE", color="#2563EB"];
            Env [label="Environnement\\nMazeGym", fillcolor="#DCFCE7", color="#16A34A"];
            Agent -> Env [label=" Action a_t ∈ {HAUT, DROITE, BAS, GAUCHE} "];
            Env -> Agent [label=" Nouvel état s_{t+1}, Récompense r_{t+1} "];
        }
        """
    )

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### 2. Méthodes Tabulaires : Q-Learning vs SARSA")
        st.markdown(
            "- **Q-Learning (*Off-Policy*)** met à jour $Q(s, a)$ vers la meilleure action future possible :"
        )
        st.latex(
            r"Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \Big[ r_{t+1} + \gamma \max_{a'} Q(s_{t+1}, a') - Q(s_t, a_t) \Big]"
        )
        st.markdown(
            "- **SARSA (*On-Policy*)** met à jour $Q(s, a)$ selon l'action $a_{t+1}$ effectivement choisie par la politique $\\varepsilon$-greedy :"
        )
        st.latex(
            r"Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \Big[ r_{t+1} + \gamma Q(s_{t+1}, a_{t+1}) - Q(s_t, a_t) \Big]"
        )

    with c2:
        st.markdown("### 3. Deep RL : DQN & Double DQN")
        st.markdown(
            "Un réseau de neurones PyTorch approxime $Q(s, a ; \\theta)$ à partir d'un vecteur d'état de **14 caractéristiques** :\n"
            "- **Couches cachées** : 2 couches `Linear(128)` + activation **ReLU**\n"
            "- **Experience Replay** : mini-lots tirés aléatoirement pour casser la corrélation temporelle\n"
            "- **DQN classique** : $y_t = r_{t+1} + \\gamma \\max_{a'} Q(s_{t+1}, a'; \\theta^-)$\n"
            "- **Double DQN** (Van Hasselt et al., 2016) : découple la sélection et l'évaluation pour réduire le biais de surestimation :"
        )
        st.latex(
            r"y_t^{\text{DDQN}} = r_{t+1} + \gamma \, Q\!\left(s_{t+1}, \arg\max_{a'} Q(s_{t+1}, a'; \theta); \theta^-\right)"
        )

    st.markdown("### 4. Système de récompenses et pénalités")
    rewards_df = pd.DataFrame(
        [
            {
                "Événement": "Sortie atteinte",
                "Récompense": "+100",
                "Justification pédagogique": "Objectif principal de l'épisode",
            },
            {
                "Événement": "Rapprochement de la sortie (nouvelle case)",
                "Récompense": "+2",
                "Justification pédagogique": "Guidage progressif via distance de Manhattan",
            },
            {
                "Événement": "Coût de déplacement (par pas)",
                "Récompense": "-1",
                "Justification pédagogique": "Encourage le chemin le plus court",
            },
            {
                "Événement": "Case déjà visitée",
                "Récompense": "-3",
                "Justification pédagogique": "Décourage les boucles inutiles",
            },
            {
                "Événement": "Collision avec un mur",
                "Récompense": "-10",
                "Justification pédagogique": "Pénalise les actions invalides",
            },
            {
                "Événement": "Dépassement du nombre max de pas",
                "Récompense": "-20",
                "Justification pédagogique": "Évite la stagnation infinie",
            },
        ]
    )
    st.dataframe(rewards_df, width="stretch", hide_index=True)

    c3, c4 = st.columns(2)
    with c3:
        st.markdown("### 5. Exploration vs Exploitation (ε-greedy)")
        st.markdown(
            "À chaque étape, l'agent choisit :\n"
            "- Avec probabilité $\\varepsilon$ : une action **aléatoire** (**Exploration**) pour découvrir de nouveaux chemins.\n"
            "- Avec probabilité $1 - \\varepsilon$ : l'action $\\arg\\max_a Q(s, a)$ (**Exploitation**) pour maximiser le gain.\n"
            "La valeur $\\varepsilon$ décroît progressivement (`epsilon_decay`) jusqu'à `epsilon_min`."
        )

    with c4:
        st.markdown("### 6. Synthèse comparative des algorithmes")
        comp_theory = pd.DataFrame(
            [
                {
                    "Critère": "Politique d'apprentissage",
                    "Q-Learning": "Off-Policy (gloutonne)",
                    "SARSA": "On-Policy (prudente)",
                    "DQN / Double DQN": "Off-Policy neuronal",
                },
                {
                    "Critère": "Représentation",
                    "Q-Learning": "Table Q(s, a)",
                    "SARSA": "Table Q(s, a)",
                    "DQN / Double DQN": "MLP PyTorch (14 → 128 → 128 → 4)",
                },
                {
                    "Critère": "Généralisation",
                    "Q-Learning": "Aucune",
                    "SARSA": "Aucune",
                    "DQN / Double DQN": "Forte (vecteur normalisé)",
                },
                {
                    "Critère": "Biais de surestimation",
                    "Q-Learning": "Possible sur max Q",
                    "SARSA": "Faible",
                    "DQN / Double DQN": "Réduit par Double DQN",
                },
            ]
        )
        st.dataframe(comp_theory, width="stretch", hide_index=True)


def main() -> None:
    _inject_custom_css()
    _init_session_state()
    _sync_background_training()
    _render_sidebar()

    st.markdown(
        """
        <div class="main-header">
            <h1>🧭 AI Maze Solver — Apprentissage par Renforcement</h1>
            <p>Résolution interactive de labyrinthes MazeGym par Q-Learning, SARSA, DQN &amp; Double DQN</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tabs = st.tabs(
        [
            "A. Tableau de bord",
            "B. Environnement du labyrinthe",
            "C. Centre d'entraînement",
            "D. Centre de décision",
            "E. Analyse des performances",
            "F. Théorie & Exigences",
        ]
    )

    with tabs[0]:
        _tab_dashboard()
    with tabs[1]:
        _tab_environment()
    with tabs[2]:
        _tab_training()
    with tabs[3]:
        _tab_decision_center()
    with tabs[4]:
        _tab_analytics()
    with tabs[5]:
        _tab_theory()


if __name__ == "__main__":
    main()
