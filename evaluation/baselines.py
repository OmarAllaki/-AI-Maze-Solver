"""Référence algorithmique optionnelle : plus court chemin par BFS.

IMPORTANT : Ce module sert UNIQUEMENT de référence théorique (longueur optimale)
pour l'analyse pédagogique dans l'interface. Il n'est JAMAIS utilisé par les
agents d'apprentissage par renforcement (Q-Learning / DQN) pour naviguer.
"""

from __future__ import annotations

from collections import deque

import numpy as np


def bfs_shortest_path(
    grid: np.ndarray,
    start: tuple[int, int],
    goal: tuple[int, int],
) -> list[tuple[int, int]]:
    """Calcule le plus court chemin (référence uniquement) sur une grille 2D.

    Les murs sont représentés par la valeur 1 dans `grid`.
    Retourne une liste de coordonnées `(row, col)` de `start` à `goal`,
    ou une liste vide si aucun chemin n'existe.
    """
    height, width = grid.shape
    start_pos = (int(start[0]), int(start[1]))
    goal_pos = (int(goal[0]), int(goal[1]))

    if start_pos == goal_pos:
        return [start_pos]

    queue: deque[tuple[int, int]] = deque([start_pos])
    parents: dict[tuple[int, int], tuple[int, int] | None] = {start_pos: None}
    directions = [(-1, 0), (0, 1), (1, 0), (0, -1)]

    while queue:
        r, c = queue.popleft()
        for dr, dc in directions:
            nr, nc = r + dr, c + dc
            if not (0 <= nr < height and 0 <= nc < width):
                continue
            if int(grid[nr, nc]) == 1 or (nr, nc) in parents:
                continue
            parents[(nr, nc)] = (r, c)
            if (nr, nc) == goal_pos:
                path: list[tuple[int, int]] = []
                cur: tuple[int, int] | None = goal_pos
                while cur is not None:
                    path.append(cur)
                    cur = parents[cur]
                path.reverse()
                return path
            queue.append((nr, nc))

    return []
