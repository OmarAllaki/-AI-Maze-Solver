"""Graphiques analytiques Plotly (en français) pour l'évaluation RL."""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


ACTION_LABELS = ["HAUT (↑)", "DROITE (→)", "BAS (↓)", "GAUCHE (←)"]
ACTION_ARROWS = {0: "↑", 1: "→", 2: "↓", 3: "←"}


def _moving_average(values: Sequence[float], window: int) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return arr
    w = max(1, min(window, len(arr)))
    cumsum = np.cumsum(np.insert(arr, 0, 0.0))
    ma = np.empty_like(arr)
    for i in range(len(arr)):
        start = max(0, i - w + 1)
        ma[i] = (cumsum[i + 1] - cumsum[start]) / (i - start + 1)
    return ma


def _base_layout(fig: go.Figure, title: str, x_title: str, y_title: str, height: int = 380) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#0F172A")),
        xaxis_title=x_title,
        yaxis_title=y_title,
        height=height,
        template="plotly_white",
        margin=dict(l=45, r=25, t=50, b=45),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    )
    return fig


def plot_rewards_history(episode_rewards: Sequence[float], window: int = 20) -> go.Figure:
    """Récompense totale par épisode avec moyenne mobile."""
    episodes = list(range(1, len(episode_rewards) + 1))
    ma = _moving_average(episode_rewards, window)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=episodes,
            y=list(episode_rewards),
            mode="lines",
            name="Récompense brute",
            line=dict(color="rgba(37, 99, 235, 0.28)", width=1.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=episodes,
            y=ma,
            mode="lines",
            name=f"Moyenne mobile ({min(window, max(1, len(episodes)))} ép.)",
            line=dict(color="#2563EB", width=2.8),
        )
    )
    return _base_layout(fig, "Récompense par épisode", "Épisode", "Récompense totale")


def plot_success_rate_history(success_history: Sequence[int | float], window: int = 20) -> go.Figure:
    """Évolution du taux de réussite (%) glissant et cumulé."""
    episodes = list(range(1, len(success_history) + 1))
    arr = np.asarray(success_history, dtype=float) * 100.0
    rolling = _moving_average(arr, window)
    cumulative = np.cumsum(arr) / np.arange(1, len(arr) + 1) if len(arr) > 0 else arr

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=episodes,
            y=rolling,
            mode="lines",
            name=f"Taux glissant ({min(window, max(1, len(episodes)))} ép.)",
            line=dict(color="#16A34A", width=2.8),
            fill="tozeroy",
            fillcolor="rgba(22, 163, 74, 0.12)",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=episodes,
            y=cumulative,
            mode="lines",
            name="Taux cumulé",
            line=dict(color="#0F766E", width=2, dash="dash"),
        )
    )
    fig.update_yaxes(range=[0, 105])
    return _base_layout(fig, "Évolution du taux de réussite (%)", "Épisode", "Taux de réussite (%)")


def plot_steps_history(episode_steps: Sequence[int | float], window: int = 20) -> go.Figure:
    """Nombre de déplacements par épisode et moyenne glissante."""
    episodes = list(range(1, len(episode_steps) + 1))
    ma = _moving_average(episode_steps, window)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=episodes,
            y=list(episode_steps),
            mode="lines",
            name="Déplacements par épisode",
            line=dict(color="rgba(245, 158, 11, 0.35)", width=1.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=episodes,
            y=ma,
            mode="lines",
            name=f"Moyenne mobile ({min(window, max(1, len(episodes)))} ép.)",
            line=dict(color="#D97706", width=2.8),
        )
    )
    return _base_layout(fig, "Nombre moyen de déplacements par épisode", "Épisode", "Nombre de pas")


def plot_epsilon_and_time(
    epsilon_history: Sequence[float],
    training_time: Optional[float] = None,
) -> go.Figure:
    """Décroissance du taux d'exploration Epsilon au fil des épisodes."""
    episodes = list(range(1, len(epsilon_history) + 1))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=episodes,
            y=list(epsilon_history),
            mode="lines",
            name="Epsilon (ε)",
            line=dict(color="#7C3AED", width=2.8),
            fill="tozeroy",
            fillcolor="rgba(124, 58, 237, 0.12)",
        )
    )
    subtitle = f" (Durée totale : {training_time:.2f} s)" if training_time is not None else ""
    fig.update_yaxes(range=[0, 1.05])
    return _base_layout(
        fig,
        f"Décroissance d'Epsilon (Exploration → Exploitation){subtitle}",
        "Épisode",
        "Valeur d'Epsilon (ε)",
    )


def plot_q_table_heatmap(
    q_matrix: np.ndarray,
    grid: Optional[np.ndarray] = None,
    title: str = "Visualisation de la Q-Table (Max Q & Meilleure action)",
    height: int = 500,
) -> go.Figure:
    """Affiche la heatmap des valeurs max_a Q(s, a) avec les flèches de politique optimale."""
    q_arr = np.asarray(q_matrix, dtype=float)
    rows, cols, _ = q_arr.shape
    max_q = np.max(q_arr, axis=2)
    best_a = np.argmax(q_arr, axis=2)

    z_vals = max_q.copy()
    text_matrix = [["" for _ in range(cols)] for _ in range(rows)]
    hover_matrix = [["" for _ in range(cols)] for _ in range(rows)]

    for r in range(rows):
        for c in range(cols):
            if grid is not None and int(grid[r, c]) == 1:
                z_vals[r, c] = np.nan
                text_matrix[r][c] = "■"
                hover_matrix[r][c] = f"({r}, {c}) — Mur"
            elif grid is not None and int(grid[r, c]) == 3:
                text_matrix[r][c] = "★"
                hover_matrix[r][c] = f"({r}, {c}) — Sortie | Max Q = {max_q[r, c]:.2f}"
            else:
                q_cell = q_arr[r, c]
                if np.allclose(q_cell, 0.0):
                    text_matrix[r][c] = "·"
                else:
                    text_matrix[r][c] = ACTION_ARROWS[int(best_a[r, c])]
                hover_matrix[r][c] = (
                    f"({r}, {c}) — Meilleure action : {ACTION_LABELS[int(best_a[r, c])]}<br>"
                    f"Max Q = {max_q[r, c]:.2f}<br>"
                    f"H:{q_cell[0]:.2f} | D:{q_cell[1]:.2f} | B:{q_cell[2]:.2f} | G:{q_cell[3]:.2f}"
                )

    fig = go.Figure(
        data=go.Heatmap(
            z=z_vals,
            colorscale="Blues",
            text=text_matrix,
            texttemplate="%{text}",
            textfont=dict(size=max(11, min(20, 240 // max(rows, cols)))),
            hovertext=hover_matrix,
            hoverinfo="text",
            xgap=1.5,
            ygap=1.5,
            colorbar=dict(title="Max Q(s, a)"),
        )
    )

    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#0F172A")),
        height=height,
        template="plotly_white",
        plot_bgcolor="#111827",
        margin=dict(l=30, r=30, t=50, b=30),
        yaxis=dict(autorange="reversed", scaleanchor="x", scaleratio=1, dtick=1 if rows <= 15 else 2),
        xaxis=dict(dtick=1 if cols <= 15 else 2, constrain="domain"),
    )
    return fig


def plot_dqn_loss(loss_history: Sequence[float], window: int = 25) -> go.Figure:
    """Courbe de perte (Loss) du réseau de neurones DQN."""
    steps = list(range(1, len(loss_history) + 1))
    ma = _moving_average(loss_history, window)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=list(loss_history),
            mode="lines",
            name="Perte brute (Loss)",
            line=dict(color="rgba(220, 38, 38, 0.28)", width=1.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=steps,
            y=ma,
            mode="lines",
            name=f"Moyenne mobile ({min(window, max(1, len(steps)))})",
            line=dict(color="#DC2626", width=2.5),
        )
    )
    return _base_layout(fig, "Perte d'entraînement du réseau DQN (Loss)", "Mise à jour (batch)", "Perte (Loss)")


def plot_before_after_comparison(eval_before: Dict[str, Any], eval_after: Dict[str, Any]) -> go.Figure:
    """Compare les performances de l'agent avant et après entraînement."""
    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=("Taux de réussite (%)", "Récompense moyenne", "Pas moyens par épisode"),
    )

    labels = ["Avant entraînement", "Après entraînement"]
    colors = ["#94A3B8", "#2563EB"]

    fig.add_trace(
        go.Bar(
            x=labels,
            y=[eval_before.get("success_rate", 0.0) * 100.0, eval_after.get("success_rate", 0.0) * 100.0],
            marker_color=colors,
            text=[
                f"{eval_before.get('success_rate', 0.0) * 100:.1f}%",
                f"{eval_after.get('success_rate', 0.0) * 100:.1f}%",
            ],
            textposition="auto",
            showlegend=False,
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Bar(
            x=labels,
            y=[eval_before.get("avg_reward", 0.0), eval_after.get("avg_reward", 0.0)],
            marker_color=colors,
            text=[f"{eval_before.get('avg_reward', 0.0):.1f}", f"{eval_after.get('avg_reward', 0.0):.1f}"],
            textposition="auto",
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    fig.add_trace(
        go.Bar(
            x=labels,
            y=[eval_before.get("avg_steps", 0.0), eval_after.get("avg_steps", 0.0)],
            marker_color=colors,
            text=[f"{eval_before.get('avg_steps', 0.0):.1f}", f"{eval_after.get('avg_steps', 0.0):.1f}"],
            textposition="auto",
            showlegend=False,
        ),
        row=1,
        col=3,
    )

    fig.update_layout(
        title=dict(text="Comparaison Avant vs Après entraînement", font=dict(size=15, color="#0F172A")),
        height=360,
        template="plotly_white",
        margin=dict(l=35, r=25, t=65, b=40),
    )
    return fig


def plot_q_vs_dqn_comparison(q_results: Dict[str, Any], dqn_results: Dict[str, Any]) -> go.Figure:
    """Compare Q-Learning et DQN sur la récompense et le taux de réussite."""
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Récompense moyenne glissante", "Taux de réussite glissant (%)"),
    )

    q_rew = _moving_average(q_results.get("episode_rewards", []), 20)
    d_rew = _moving_average(dqn_results.get("episode_rewards", []), 20)
    q_suc = _moving_average(np.asarray(q_results.get("success_history", []), dtype=float) * 100.0, 20)
    d_suc = _moving_average(np.asarray(dqn_results.get("success_history", []), dtype=float) * 100.0, 20)

    fig.add_trace(
        go.Scatter(
            x=list(range(1, len(q_rew) + 1)),
            y=q_rew,
            mode="lines",
            name="Q-Learning",
            line=dict(color="#2563EB", width=2.5),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=list(range(1, len(d_rew) + 1)),
            y=d_rew,
            mode="lines",
            name="DQN",
            line=dict(color="#16A34A", width=2.5),
        ),
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=list(range(1, len(q_suc) + 1)),
            y=q_suc,
            mode="lines",
            name="Q-Learning",
            line=dict(color="#2563EB", width=2.5),
            showlegend=False,
        ),
        row=1,
        col=2,
    )
    fig.add_trace(
        go.Scatter(
            x=list(range(1, len(d_suc) + 1)),
            y=d_suc,
            mode="lines",
            name="DQN",
            line=dict(color="#16A34A", width=2.5),
            showlegend=False,
        ),
        row=1,
        col=2,
    )

    fig.update_xaxes(title_text="Épisode", row=1, col=1)
    fig.update_xaxes(title_text="Épisode", row=1, col=2)
    fig.update_yaxes(title_text="Récompense", row=1, col=1)
    fig.update_yaxes(title_text="Réussite (%)", range=[0, 105], row=1, col=2)

    fig.update_layout(
        title=dict(text="Comparaison Q-Learning vs DQN", font=dict(size=15, color="#0F172A")),
        height=400,
        template="plotly_white",
        margin=dict(l=40, r=25, t=65, b=45),
        legend=dict(orientation="h", yanchor="bottom", y=1.08, xanchor="right", x=1.0),
    )
    return fig


ALGO_PALETTE: Dict[str, str] = {
    "Q-Learning": "#2563EB",
    "SARSA": "#D97706",
    "DQN": "#16A34A",
    "Double DQN": "#7C3AED",
}


def plot_multi_algo_comparison(
    results_by_algo: Dict[str, Dict[str, Any]],
    window: int = 20,
) -> go.Figure:
    """Compare plusieurs algorithmes RL (Q-Learning, SARSA, DQN, Double DQN)."""
    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=(
            "Récompense moyenne glissante",
            "Taux de réussite glissant (%)",
            "Pas moyens glissants",
        ),
    )

    fallback_colors = ["#2563EB", "#D97706", "#16A34A", "#7C3AED", "#DC2626"]
    for idx, (algo_name, res) in enumerate(results_by_algo.items()):
        color = ALGO_PALETTE.get(algo_name, fallback_colors[idx % len(fallback_colors)])
        rew_ma = _moving_average(res.get("episode_rewards", []), window)
        suc_ma = _moving_average(
            np.asarray(res.get("success_history", []), dtype=float) * 100.0, window
        )
        stp_ma = _moving_average(res.get("episode_steps", []), window)

        fig.add_trace(
            go.Scatter(
                x=list(range(1, len(rew_ma) + 1)),
                y=rew_ma,
                mode="lines",
                name=algo_name,
                line=dict(color=color, width=2.5),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=list(range(1, len(suc_ma) + 1)),
                y=suc_ma,
                mode="lines",
                name=algo_name,
                line=dict(color=color, width=2.5),
                showlegend=False,
            ),
            row=1,
            col=2,
        )
        fig.add_trace(
            go.Scatter(
                x=list(range(1, len(stp_ma) + 1)),
                y=stp_ma,
                mode="lines",
                name=algo_name,
                line=dict(color=color, width=2.5),
                showlegend=False,
            ),
            row=1,
            col=3,
        )

    for col_idx in (1, 2, 3):
        fig.update_xaxes(title_text="Épisode", row=1, col=col_idx)
    fig.update_yaxes(title_text="Récompense", row=1, col=1)
    fig.update_yaxes(title_text="Réussite (%)", range=[0, 105], row=1, col=2)
    fig.update_yaxes(title_text="Nombre de pas", row=1, col=3)

    fig.update_layout(
        title=dict(
            text="Comparaison Multi-Algorithmes RL",
            font=dict(size=15, color="#0F172A"),
        ),
        height=410,
        template="plotly_white",
        margin=dict(l=40, r=25, t=68, b=45),
        legend=dict(orientation="h", yanchor="bottom", y=1.10, xanchor="right", x=1.0),
    )
    return fig


def plot_action_q_values(
    q_values: Sequence[float],
    selected_action: Optional[int] = None,
    valid_moves: Optional[Iterable[int]] = None,
) -> go.Figure:
    """Diagramme en barres des valeurs Q pour les 4 actions possibles."""
    valid_set = set(valid_moves) if valid_moves is not None else {0, 1, 2, 3}
    colors = []
    for idx in range(4):
        if selected_action is not None and idx == selected_action:
            colors.append("#2563EB")
        elif idx not in valid_set:
            colors.append("#CBD5E1")
        else:
            colors.append("#60A5FA")

    fig = go.Figure(
        data=go.Bar(
            x=ACTION_LABELS,
            y=list(q_values),
            marker_color=colors,
            text=[f"{v:.3f}" for v in q_values],
            textposition="auto",
        )
    )
    return _base_layout(
        fig,
        "Valeurs Q estimées pour chaque action",
        "Action",
        "Valeur Q(s, a)",
        height=320,
    )
