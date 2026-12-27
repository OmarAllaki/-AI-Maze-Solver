"""Rendu graphique du labyrinthe MazeGym avec Plotly."""

from __future__ import annotations

from typing import Iterable, Optional, Sequence, Tuple
import numpy as np
import plotly.graph_objects as go


Position = Tuple[int, int]

# Palette imposée pour la lisibilité pédagogique
COLOR_FREE = "#FFFFFF"
COLOR_WALL = "#111827"
COLOR_AGENT = "#2563EB"
COLOR_GOAL = "#16A34A"
COLOR_VISITED = "#DBEAFE"
COLOR_PATH = "#1D4ED8"
COLOR_BFS = "#F59E0B"
COLOR_GRID_BORDER = "#CBD5E1"


def render_maze(
    grid: np.ndarray,
    agent_pos: Optional[Position] = None,
    goal_pos: Optional[Position] = None,
    visited_positions: Optional[Iterable[Position]] = None,
    path: Optional[Sequence[Position]] = None,
    bfs_path: Optional[Sequence[Position]] = None,
    title: str = "Labyrinthe MazeGym",
    height: int = 520,
) -> go.Figure:
    """Construit une figure Plotly interactive représentant le labyrinthe réel.

    Conventions des valeurs de grille :
    - 0 : Case libre (blanc)
    - 1 : Mur (noir)
    - 2 : Agent (bleu)
    - 3 : Sortie (vert)
    """
    grid_arr = np.asarray(grid)
    rows, cols = grid_arr.shape

    # Détection automatique de l'agent et de la sortie si non fournis explicitement
    if agent_pos is None:
        agent_locs = np.argwhere(grid_arr == 2)
        if len(agent_locs) > 0:
            agent_pos = (int(agent_locs[0][0]), int(agent_locs[0][1]))

    if goal_pos is None:
        goal_locs = np.argwhere(grid_arr == 3)
        if len(goal_locs) > 0:
            goal_pos = (int(goal_locs[0][0]), int(goal_locs[0][1]))

    visited_set = set(visited_positions) if visited_positions is not None else set()
    if path is not None:
        visited_set.update(path)

    # Matrice d'affichage :
    # 0 = Libre, 1 = Visité, 2 = Mur, 3 = Sortie, 4 = Agent
    display_matrix = np.zeros((rows, cols), dtype=int)
    hover_text = [["" for _ in range(cols)] for _ in range(rows)]

    for r in range(rows):
        for c in range(cols):
            val = int(grid_arr[r, c])
            if val == 1:
                display_matrix[r, c] = 2
                hover_text[r][c] = f"({r}, {c}) — Mur"
            elif (r, c) in visited_set:
                display_matrix[r, c] = 1
                hover_text[r][c] = f"({r}, {c}) — Case visitée"
            else:
                display_matrix[r, c] = 0
                hover_text[r][c] = f"({r}, {c}) — Case libre"

    if goal_pos is not None:
        gr, gc = goal_pos
        if 0 <= gr < rows and 0 <= gc < cols:
            display_matrix[gr, gc] = 3
            hover_text[gr][gc] = f"({gr}, {gc}) — Sortie (Objectif)"

    if agent_pos is not None:
        ar, ac = agent_pos
        if 0 <= ar < rows and 0 <= ac < cols:
            display_matrix[ar, ac] = 4
            hover_text[ar][ac] = f"({ar}, {ac}) — Agent RL"

    # Colorscale discrète exacte pour les valeurs 0..4
    colorscale = [
        [0.00, COLOR_FREE],
        [0.20, COLOR_FREE],
        [0.20, COLOR_VISITED],
        [0.40, COLOR_VISITED],
        [0.40, COLOR_WALL],
        [0.60, COLOR_WALL],
        [0.60, COLOR_GOAL],
        [0.80, COLOR_GOAL],
        [0.80, COLOR_AGENT],
        [1.00, COLOR_AGENT],
    ]

    fig = go.Figure()

    fig.add_trace(
        go.Heatmap(
            z=display_matrix,
            colorscale=colorscale,
            zmin=0,
            zmax=4,
            showscale=False,
            xgap=1.5,
            ygap=1.5,
            text=hover_text,
            hoverinfo="text",
        )
    )

    # Tracé optionnel du plus court chemin BFS de référence
    if bfs_path and len(bfs_path) > 1:
        bfs_y = [p[0] for p in bfs_path]
        bfs_x = [p[1] for p in bfs_path]
        fig.add_trace(
            go.Scatter(
                x=bfs_x,
                y=bfs_y,
                mode="lines",
                name="Référence BFS (optimal)",
                line=dict(color=COLOR_BFS, width=3, dash="dot"),
                hoverinfo="name",
            )
        )

    # Tracé du chemin parcouru par l'agent
    if path and len(path) > 1:
        path_y = [p[0] for p in path]
        path_x = [p[1] for p in path]
        fig.add_trace(
            go.Scatter(
                x=path_x,
                y=path_y,
                mode="lines+markers",
                name="Chemin de l'agent",
                line=dict(color=COLOR_PATH, width=3),
                marker=dict(size=6, color=COLOR_PATH),
                hoverinfo="name",
            )
        )

    # Marqueurs explicites pour Sortie et Agent afin d'apparaître dans la légende
    if goal_pos is not None:
        fig.add_trace(
            go.Scatter(
                x=[goal_pos[1]],
                y=[goal_pos[0]],
                mode="markers+text",
                name="Sortie",
                text=["★"],
                textfont=dict(color="#FFFFFF", size=max(12, min(22, 260 // max(rows, cols)))),
                marker=dict(size=max(14, min(28, 320 // max(rows, cols))), color=COLOR_GOAL, symbol="square"),
                hoverinfo="skip",
            )
        )

    if agent_pos is not None:
        fig.add_trace(
            go.Scatter(
                x=[agent_pos[1]],
                y=[agent_pos[0]],
                mode="markers+text",
                name="Agent",
                text=["A"],
                textfont=dict(color="#FFFFFF", size=max(11, min(18, 220 // max(rows, cols)))),
                marker=dict(size=max(14, min(26, 300 // max(rows, cols))), color=COLOR_AGENT, symbol="circle"),
                hoverinfo="skip",
            )
        )

    fig.update_layout(
        title=dict(text=title, x=0.02, font=dict(size=16, color="#0F172A")),
        height=height,
        margin=dict(l=20, r=20, t=48, b=20),
        plot_bgcolor=COLOR_GRID_BORDER,
        paper_bgcolor="#FFFFFF",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="right",
            x=1.0,
            font=dict(size=12),
        ),
        xaxis=dict(
            showgrid=False,
            zeroline=False,
            tickmode="linear",
            dtick=1 if cols <= 15 else 2,
            range=[-0.5, cols - 0.5],
            constrain="domain",
        ),
        yaxis=dict(
            showgrid=False,
            zeroline=False,
            autorange="reversed",
            tickmode="linear",
            dtick=1 if rows <= 15 else 2,
            range=[rows - 0.5, -0.5],
            scaleanchor="x",
            scaleratio=1,
        ),
    )

    return fig
