# 🧭 AI Maze Solver — Résolution de Labyrinthes par Apprentissage par Renforcement

![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)
![Gymnasium](https://img.shields.io/badge/Gymnasium-1.x-green.svg)
![MazeGym](https://img.shields.io/badge/MazeGym-EvalVis%2FMazeGym-orange.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-DQN%20%2F%20Double%20DQN-red.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-Interface%20Interactive-ff4b4b.svg)

## 1. Présentation du projet

**AI Maze Solver** est une application pédagogique et interactive d'**Apprentissage par Renforcement (*Reinforcement Learning — RL*)** dédiée à la résolution autonome de labyrinthes. L'agent apprend à naviguer depuis une position de départ jusqu'à la sortie uniquement par essais-erreurs et signaux de récompense, sans connaissance préalable de la carte ni recours à des algorithmes de recherche de chemin classiques (BFS, DFS ou A*) pour sa prise de décision.

Le projet s'appuie sur :
- **[MazeGym](https://github.com/EvalVis/MazeGym)** (`EvalVis/MazeGym`) : environnement de labyrinthe conforme à l'API **Gymnasium**, proposant des grilles fixes et générées aléatoirement de difficultés croissantes.
- **Q-Learning Tabulaire (*Off-Policy*)** : table de valeurs $Q(s, a)$ mise à jour selon l'équation d'optimalité de Bellman.
- **SARSA Tabulaire (*On-Policy*)** : mise à jour par différence temporelle suivant la politique réellement exécutée $(s, a, r, s', a')$.
- **Deep Q-Network (DQN) & Double DQN** : approximation neuronale PyTorch $Q(s, a; \theta)$ avec *Experience Replay*, *Target Network* et réduction du biais de surestimation (Van Hasselt et al., 2016).
- **Tableau de bord interactif Streamlit & Plotly** : entraînement en temps réel, benchmark multi-algorithmes en un clic, animation pas-à-pas, comparaison avec la référence optimale théorique BFS, inspection des décisions, sauvegarde/chargement de modèles et export CSV.

---

## 2. Architecture du projet

```text
AI-Maze-Solver/
├── app.py                      # Application web interactive Streamlit (6 onglets analytiques)
├── requirements.txt            # Dépendances Python du projet
├── LICENSE                     # Licence MIT
├── README.md                   # Documentation complète du projet
├── environment/
│   ├── __init__.py
│   └── maze_env.py             # Wrapper Gymnasium autour de MazeGym, récompenses & features 14D
├── agents/
│   ├── __init__.py
│   └── base_agent.py           # Classe abstraite BaseAgent (interface commune des agents RL)
├── algorithms/
│   ├── __init__.py
│   ├── q_learning.py           # Agent Q-Learning tabulaire (Off-Policy)
│   ├── sarsa.py                # Agent SARSA tabulaire (On-Policy)
│   ├── replay_buffer.py        # Tampon circulaire Experience Replay
│   └── dqn.py                  # Réseau PyTorch (DQNNetwork) et agent DQN / Double DQN
├── training/
│   ├── __init__.py
│   └── trainer.py              # Boucle d'entraînement unifiée, callbacks temps réel & métriques
├── evaluation/
│   ├── __init__.py
│   ├── evaluator.py            # Évaluation en politique gloutonne (greedy) sans exploration
│   └── baselines.py            # Plus court chemin BFS (référence théorique d'optimalité)
├── visualization/
│   ├── __init__.py
│   ├── maze_renderer.py        # Rendu interactif du labyrinthe (murs, agent, sortie, chemin, BFS)
│   └── charts.py               # Graphiques Plotly (récompenses, réussite, perte, heatmap Q, benchmark)
├── models/                     # Sauvegarde & rechargement des modèles entraînés (.json / .pt)
├── results/                    # Export des résultats d'expérimentation
└── tests/
    └── test_rl_pipeline.py     # Suite de tests unitaires et d'intégration du pipeline RL
```

---

## 3. Concepts fondamentaux du Reinforcement Learning

L'apprentissage par renforcement modélise la prise de décision séquentielle sous la forme d'un **Processus de Décision Markovien (MDP)** défini par le quintuplet $(S, A, P, R, \gamma)$ :

| Concept | Définition dans le projet |
| :--- | :--- |
| **Agent** | Le décideur autonome (`QLearningAgent`, `SARSAAgent` ou `DQNAgent`) qui observe l'état du labyrinthe et choisit une action. |
| **Environnement** | Le labyrinthe `MazeGymWrapper` construit sur `mazegym.MazeEnvironment` et `gymnasium.Env`. |
| **État ($s \in S$)** | Pour Q-Learning / SARSA : la position discrète $(ligne, colonne)$. Pour DQN / Double DQN : un vecteur normalisé de **14 caractéristiques** (position relative, cible, vecteur directionnel, ouverture et historique de visite des 4 voisins). |
| **Actions ($a \in A$)** | Espace discret `Discrete(4)` : `0` = **HAUT**, `1` = **DROITE**, `2` = **BAS**, `3` = **GAUCHE**. |
| **Politique ($\pi$)** | Stratégie $\varepsilon$-greedy durant l'entraînement et politique gloutonne ($\varepsilon = 0$) durant l'évaluation. |

---

## 4. Système de récompenses et pénalités

| Événement | Récompense / Pénalité | Justification pédagogique |
| :--- | :---: | :--- |
| **Pas de déplacement standard** | `-1` | Incite l'agent à trouver le chemin le plus court possible. |
| **Collision avec un mur** | `-10` | Sanctionne fortement les actions invalides menant contre un obstacle. |
| **Revisite d'une case déjà parcourue** | `-3` | Décourage les allers-retours et les cycles inutiles. |
| **Rapprochement vers la sortie** (distance de Manhattan réduite sur une nouvelle case) | `+2` | Signal de guidage (*reward shaping*) sans boucle de gain infinie. |
| **Atteinte de la sortie** | `+100` | Récompense terminale majeure validant la résolution du labyrinthe. |
| **Dépassement du nombre maximal de pas** | `-20` | Pénalité d'échec lorsque l'épisode est tronqué (`truncated`). |

---

## 5. Algorithmes implémentés

### A. Q-Learning Tabulaire (*Off-Policy*, Watkins 1989)
$$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \left[ r_{t+1} + \gamma \max_{a'} Q(s_{t+1}, a') - Q(s_t, a_t) \right]$$

### B. SARSA Tabulaire (*On-Policy*, Rummery & Niranjan 1994)
$$Q(s_t, a_t) \leftarrow Q(s_t, a_t) + \alpha \left[ r_{t+1} + \gamma Q(s_{t+1}, a_{t+1}) - Q(s_t, a_t) \right]$$

### C. Deep Q-Network (DQN, Mnih et al. 2015) & Double DQN (Van Hasselt et al. 2016)
- **Réseau `DQNNetwork`** : `Linear(14, 128) → ReLU → Linear(128, 128) → ReLU → Linear(128, 4)`
- **Cible Double DQN** (découplage sélection / évaluation pour éviter la surestimation des valeurs $Q$) :
  $$y_t^{\text{DDQN}} = r_{t+1} + \gamma \, Q\!\left(s_{t+1}, \arg\max_{a'} Q(s_{t+1}, a'; \theta); \theta^-\right) \cdot (1 - \text{done}_t)$$
- **Stabilisation** : `ReplayBuffer` circulaire, `Target Network` synchronisé périodiquement, perte *Smooth L1 (Huber)* et gradient clipping.

---

## 6. Fonctionnalités clés de l'interface Streamlit

1. **A. Tableau de bord** : KPI globaux, longueur du chemin optimal théorique BFS, indice d'optimalité (%) du meilleur chemin trouvé par l'agent.
2. **B. Environnement du labyrinthe** : animation interactive image par image ou lecture automatique, superposition du chemin de l'agent et de la référence optimale BFS.
3. **C. Centre d'entraînement** : suivi temps réel de la récompense et du taux de réussite, arrêt propre à tout moment, et bouton **⚡ Benchmark** entraînant automatiquement **Q-Learning**, **SARSA** et **Double DQN** sur le même labyrinthe.
4. **D. Centre de décision** : exécution pas-à-pas explicable (valeurs $Q(s,a)$ des 4 directions, décomposition exacte de la récompense, mode exploration vs exploitation).
5. **E. Analyse des performances** : courbes lissées, comparaison avant/après entraînement, heatmap des valeurs $\max_a Q(s,a)$ avec flèches directionnelles de la politique (`↑ → ↓ ←`), inspection de la Q-Table complète et comparatif multi-algorithmes.
6. **Sauvegarde & Export** : enregistrement/rechargement en 1 clic des modèles dans `models/` (`.json` / `.pt`) et export CSV de l'historique d'entraînement.

---

## 7. Installation, tests et lancement

### Prérequis
- Python **3.10+**

### Installation des dépendances

```bash
pip install -r requirements.txt
```

### Exécution des tests unitaires

```bash
python -m unittest discover -s tests -v
```

### Lancement de l'application Streamlit

```bash
streamlit run app.py --server.port 8501
```

Ouvrez ensuite `http://localhost:8501` dans votre navigateur.

---

## 8. Licence

Distribué sous licence **MIT** — voir le fichier [LICENSE](LICENSE).
