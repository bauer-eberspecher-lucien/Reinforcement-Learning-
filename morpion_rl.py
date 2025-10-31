"""
=================================================================================
PROJET REINFORCEMENT LEARNING - MORPION (TIC-TAC-TOE)
=================================================================================

Ce programme implémente et compare deux algorithmes de RL model-free :
1. Monte Carlo (première visite)
2. Q-Learning (off-policy TD)

Tous les résultats (graphiques, statistiques, agents entraînés) sont 
automatiquement exportés dans le dossier spécifié.

Auteur: Projet RL - Morpion
Date: 2025
=================================================================================
"""

import numpy as np
import pickle
import random
import os
from collections import defaultdict
import matplotlib.pyplot as plt
from datetime import datetime
import json

# Configuration du dossier de sortie
OUTPUT_DIR = r"C:\Users\bauer\OneDrive\Bureau\Reinforcement learning"

# Créer le dossier s'il n'existe pas
os.makedirs(OUTPUT_DIR, exist_ok=True)

print(f"📁 Dossier de sortie : {OUTPUT_DIR}\n")

# =============================================================================
# PARTIE 1 : ENVIRONNEMENT DU MORPION (MDP)
# =============================================================================
"""
Formalisation MDP :
- États (S) : Configurations du plateau 3×3 (3^9 = 19683 états théoriques)
- Actions (A) : 9 positions possibles sur le plateau
- Récompenses (R) : +1 victoire, -1 défaite, +0.5 match nul, -10 mouvement invalide
- Transitions (P) : Déterministes selon les règles du morpion
"""

class TicTacToe:
    """
    Environnement du jeu de morpion formalisé comme un MDP.
    
    États: Représentés par un tuple de 9 valeurs (0=vide, 1=X, 2=O)
    Actions: Positions (i,j) avec i,j ∈ {0,1,2}
    """
    
    def __init__(self):
        self.board = np.zeros((3, 3), dtype=int)
        self.current_player = 1
        
    def reset(self):
        """Réinitialise le plateau et retourne l'état initial"""
        self.board = np.zeros((3, 3), dtype=int)
        self.current_player = 1
        return self.get_state()
    
    def get_state(self):
        """Retourne l'état actuel sous forme de tuple immuable"""
        return tuple(self.board.flatten())
    
    def get_available_actions(self):
        """Retourne l'ensemble des actions légales A(s)"""
        return [(i, j) for i in range(3) for j in range(3) if self.board[i, j] == 0]
    
    def make_move(self, action):
        """
        Effectue une transition s -> s' avec action a
        
        Returns:
            next_state: Nouvel état s'
            reward: Récompense R(s,a,s')
            done: Indicateur de terminal state
        """
        row, col = action
        
        # Vérifier validité du mouvement
        if self.board[row, col] != 0:
            return self.get_state(), -10, True
        
        self.board[row, col] = self.current_player
        
        # Vérifier conditions de terminaison
        if self.check_winner(self.current_player):
            return self.get_state(), 1, True
        
        if len(self.get_available_actions()) == 0:
            return self.get_state(), 0.5, True
        
        # Transition vers le prochain joueur
        self.current_player = 3 - self.current_player
        return self.get_state(), 0, False
    
    def check_winner(self, player):
        """Vérifie la condition de victoire"""
        # Lignes et colonnes
        for i in range(3):
            if np.all(self.board[i, :] == player) or np.all(self.board[:, i] == player):
                return True
        # Diagonales
        if np.all(np.diag(self.board) == player) or np.all(np.diag(np.fliplr(self.board)) == player):
            return True
        return False
    
    def render(self):
        """Affichage visuel du plateau"""
        symbols = {0: '.', 1: 'X', 2: 'O'}
        print("\n")
        for row in self.board:
            print(" ".join([symbols[cell] for cell in row]))
        print()


# =============================================================================
# PARTIE 2 : AGENTS ADVERSAIRES (POUR L'ENTRAÎNEMENT)
# =============================================================================

class RandomAgent:
    """Agent jouant aléatoirement - politique uniforme π(a|s) = 1/|A(s)|"""
    
    def get_action(self, state, available_actions, training=True):
        return random.choice(available_actions)


class CornerAgent:
    """
    Agent avec stratégie heuristique :
    - Privilégie les coins (meilleure stratégie au morpion)
    - Puis le centre
    - Puis aléatoire
    """
    
    def get_action(self, state, available_actions, training=True):
        corners = [(0, 0), (0, 2), (2, 0), (2, 2)]
        center = [(1, 1)]
        
        corner_actions = [a for a in available_actions if a in corners]
        if corner_actions:
            return random.choice(corner_actions)
        
        center_actions = [a for a in available_actions if a in center]
        if center_actions:
            return center_actions[0]
        
        return random.choice(available_actions)


# =============================================================================
# PARTIE 3 : ALGORITHME MONTE CARLO (PREMIÈRE VISITE)
# =============================================================================
"""
Monte Carlo Control avec première visite :
- Génère des épisodes complets
- Met à jour Q(s,a) = moyenne des retours G observés après première visite de (s,a)
- Politique ε-greedy pour exploration
"""

class MonteCarloAgent:
    """
    Agent utilisant Monte Carlo Control (première visite).
    
    Mise à jour :
    Q(s,a) ← Q(s,a) + α[G - Q(s,a)]
    où G est le retour cumulé depuis la première visite de (s,a)
    """
    
    def __init__(self, epsilon=0.3, alpha=0.1, gamma=0.9):
        self.q_table = defaultdict(lambda: defaultdict(float))
        self.returns = defaultdict(lambda: defaultdict(list))  # Pour stocker les retours
        self.epsilon = epsilon  # Paramètre d'exploration
        self.alpha = alpha      # Taux d'apprentissage
        self.gamma = gamma      # Facteur d'actualisation
        
    def get_action(self, state, available_actions, training=True):
        """
        Politique ε-greedy :
        π(a|s) = {1-ε+ε/|A(s)| si a = argmax Q(s,a)
                 {ε/|A(s)|       sinon
        """
        if training and random.random() < self.epsilon:
            return random.choice(available_actions)
        else:
            q_values = {action: self.q_table[state][action] for action in available_actions}
            max_q = max(q_values.values()) if q_values else 0
            best_actions = [action for action, q in q_values.items() if q == max_q]
            return random.choice(best_actions)
    
    def update_from_episode(self, episode):
        """
        Mise à jour Monte Carlo après un épisode complet.
        
        Args:
            episode: Liste de (state, action, reward)
        """
        # Calculer les retours G_t pour chaque étape
        G = 0
        visited = set()
        
        # Parcourir l'épisode en ordre inverse
        for t in range(len(episode) - 1, -1, -1):
            state, action, reward = episode[t]
            G = self.gamma * G + reward
            
            # Première visite uniquement
            if (state, action) not in visited:
                visited.add((state, action))
                
                # Mettre à jour Q(s,a) avec moyenne incrémentale
                self.returns[state][action].append(G)
                old_q = self.q_table[state][action]
                self.q_table[state][action] = old_q + self.alpha * (G - old_q)
    
    def save(self, filename):
        """Sauvegarde l'agent entraîné"""
        with open(filename, 'wb') as f:
            pickle.dump({
                'q_table': dict(self.q_table),
                'returns': dict(self.returns)
            }, f)
    
    def load(self, filename):
        """Charge un agent pré-entraîné"""
        with open(filename, 'rb') as f:
            data = pickle.load(f)
            self.q_table = defaultdict(lambda: defaultdict(float), data['q_table'])
            self.returns = defaultdict(lambda: defaultdict(list), data.get('returns', {}))


# =============================================================================
# PARTIE 4 : ALGORITHME Q-LEARNING (TD OFF-POLICY)
# =============================================================================
"""
Q-Learning :
- Apprentissage par différence temporelle (TD)
- Off-policy : apprend la politique optimale π* tout en suivant π comportementale
- Équation de mise à jour :
  Q(s,a) ← Q(s,a) + α[R + γ max_a' Q(s',a') - Q(s,a)]
"""

class QLearningAgent:
    """
    Agent utilisant Q-Learning (TD off-policy).
    
    Mise à jour incrémentale à chaque pas de temps :
    Q(s,a) ← Q(s,a) + α[r + γ max_a' Q(s',a') - Q(s,a)]
    """
    
    def __init__(self, epsilon=0.3, alpha=0.5, gamma=0.9):
        self.q_table = defaultdict(lambda: defaultdict(float))
        self.epsilon = epsilon  # Exploration rate
        self.alpha = alpha      # Learning rate
        self.gamma = gamma      # Discount factor
        
    def get_action(self, state, available_actions, training=True):
        """Politique ε-greedy identique à Monte Carlo"""
        if training and random.random() < self.epsilon:
            return random.choice(available_actions)
        else:
            q_values = {action: self.q_table[state][action] for action in available_actions}
            max_q = max(q_values.values()) if q_values else 0
            best_actions = [action for action, q in q_values.items() if q == max_q]
            return random.choice(best_actions)
    
    def update(self, state, action, reward, next_state, next_actions):
        """
        Mise à jour Q-Learning (équation de Bellman).
        
        TD Error : δ = R + γ max_a' Q(s',a') - Q(s,a)
        """
        current_q = self.q_table[state][action]
        
        if next_actions:
            max_next_q = max([self.q_table[next_state][a] for a in next_actions])
        else:
            max_next_q = 0
        
        # Équation de mise à jour Q-Learning
        new_q = current_q + self.alpha * (reward + self.gamma * max_next_q - current_q)
        self.q_table[state][action] = new_q
    
    def save(self, filename):
        """Sauvegarde l'agent"""
        with open(filename, 'wb') as f:
            pickle.dump(dict(self.q_table), f)
    
    def load(self, filename):
        """Charge un agent"""
        with open(filename, 'rb') as f:
            self.q_table = defaultdict(lambda: defaultdict(float), pickle.load(f))


# =============================================================================
# PARTIE 5 : ENTRAÎNEMENT ET ÉVALUATION
# =============================================================================

def train_agent_mc(episodes=50000, verbose_every=5000):
    """
    Entraîne un agent Monte Carlo contre divers adversaires.
    
    Retourne les métriques d'apprentissage pour analyse.
    """
    env = TicTacToe()
    agent = MonteCarloAgent(epsilon=0.3, alpha=0.1, gamma=0.9)
    
    opponents = [RandomAgent(), CornerAgent()]
    
    # Métriques pour tracer les courbes
    metrics = {
        'episodes': [],
        'win_rate': [],
        'draw_rate': [],
        'loss_rate': [],
        'epsilon': [],
        'q_table_size': []
    }
    
    wins = {1: 0, 2: 0, 'draw': 0}
    
    print("=" * 80)
    print("ENTRAÎNEMENT MONTE CARLO (PREMIÈRE VISITE)")
    print("=" * 80)
    
    for episode in range(episodes):
        # Décroissance epsilon : ε_t = ε_0 * (1 - t/T)
        agent.epsilon = max(0.05, 0.3 * (1 - episode / episodes))
        
        opponent = random.choice(opponents)
        state = env.reset()
        done = False
        
        # Stocker l'épisode pour Monte Carlo
        episode_player1 = []
        episode_player2 = []
        
        while not done:
            current_player = env.current_player
            current_agent = agent if current_player == 1 else opponent
            
            available_actions = env.get_available_actions()
            action = current_agent.get_action(state, available_actions, training=True)
            
            next_state, reward, done = env.make_move(action)
            
            # Stocker la transition
            if current_player == 1:
                episode_player1.append((state, action, reward))
            
            if done:
                if reward == 1:
                    wins[current_player] += 1
                    # Attribution des récompenses finales
                    if current_player == 1:
                        episode_player1[-1] = (episode_player1[-1][0], episode_player1[-1][1], 1)
                        for i in range(len(episode_player1) - 1):
                            s, a, _ = episode_player1[i]
                            episode_player1[i] = (s, a, 0)
                    else:
                        for i in range(len(episode_player1)):
                            s, a, _ = episode_player1[i]
                            episode_player1[i] = (s, a, -1)
                
                elif reward == 0.5:
                    wins['draw'] += 1
                    for i in range(len(episode_player1)):
                        s, a, _ = episode_player1[i]
                        episode_player1[i] = (s, a, 0.5)
            
            state = next_state
        
        # Mise à jour Monte Carlo après l'épisode complet
        if episode_player1:
            agent.update_from_episode(episode_player1)
        
        # Enregistrer les métriques
        if (episode + 1) % verbose_every == 0:
            total = wins[1] + wins[2] + wins['draw']
            if total > 0:
                metrics['episodes'].append(episode + 1)
                metrics['win_rate'].append(wins[1] / total * 100)
                metrics['draw_rate'].append(wins['draw'] / total * 100)
                metrics['loss_rate'].append(wins[2] / total * 100)
                metrics['epsilon'].append(agent.epsilon)
                metrics['q_table_size'].append(len(agent.q_table))
                
                print(f"\nÉpisode {episode + 1}/{episodes}")
                print(f"  Epsilon: {agent.epsilon:.4f}")
                print(f"  Victoires: {wins[1]/total*100:.1f}%")
                print(f"  Matchs nuls: {wins['draw']/total*100:.1f}%")
                print(f"  Défaites: {wins[2]/total*100:.1f}%")
                print(f"  Taille Q-table: {len(agent.q_table)} états")
                
                wins = {1: 0, 2: 0, 'draw': 0}
    
    return agent, metrics


def train_agent_qlearning(episodes=50000, verbose_every=5000):
    """
    Entraîne un agent Q-Learning contre divers adversaires.
    
    Retourne les métriques d'apprentissage pour analyse.
    """
    env = TicTacToe()
    agent = QLearningAgent(epsilon=0.3, alpha=0.5, gamma=0.9)
    
    opponents = [RandomAgent(), CornerAgent()]
    
    metrics = {
        'episodes': [],
        'win_rate': [],
        'draw_rate': [],
        'loss_rate': [],
        'epsilon': [],
        'q_table_size': []
    }
    
    wins = {1: 0, 2: 0, 'draw': 0}
    
    print("=" * 80)
    print("ENTRAÎNEMENT Q-LEARNING (TD OFF-POLICY)")
    print("=" * 80)
    
    for episode in range(episodes):
        agent.epsilon = max(0.05, 0.3 * (1 - episode / episodes))
        
        opponent = random.choice(opponents)
        state = env.reset()
        done = False
        
        states_actions = {1: [], 2: []}
        
        while not done:
            current_player = env.current_player
            current_agent = agent if current_player == 1 else opponent
            
            available_actions = env.get_available_actions()
            action = current_agent.get_action(state, available_actions, training=True)
            
            states_actions[current_player].append((state, action))
            
            next_state, reward, done = env.make_move(action)
            next_actions = env.get_available_actions()
            
            # Mise à jour Q-Learning immédiate
            if current_player == 1:
                agent.update(state, action, reward, next_state, next_actions)
            
            if done:
                if reward == 1:
                    wins[current_player] += 1
                    winner = current_player
                    loser = 3 - current_player
                    
                    # Propager les récompenses
                    for s, a in states_actions[winner]:
                        if winner == 1:
                            agent.update(s, a, 1, next_state, [])
                    
                    for s, a in states_actions[loser]:
                        if loser == 1:
                            agent.update(s, a, -1, next_state, [])
                
                elif reward == 0.5:
                    wins['draw'] += 1
                    for s, a in states_actions[1]:
                        agent.update(s, a, 0.5, next_state, [])
            
            state = next_state
        
        if (episode + 1) % verbose_every == 0:
            total = wins[1] + wins[2] + wins['draw']
            if total > 0:
                metrics['episodes'].append(episode + 1)
                metrics['win_rate'].append(wins[1] / total * 100)
                metrics['draw_rate'].append(wins['draw'] / total * 100)
                metrics['loss_rate'].append(wins[2] / total * 100)
                metrics['epsilon'].append(agent.epsilon)
                metrics['q_table_size'].append(len(agent.q_table))
                
                print(f"\nÉpisode {episode + 1}/{episodes}")
                print(f"  Epsilon: {agent.epsilon:.4f}")
                print(f"  Victoires: {wins[1]/total*100:.1f}%")
                print(f"  Matchs nuls: {wins['draw']/total*100:.1f}%")
                print(f"  Défaites: {wins[2]/total*100:.1f}%")
                print(f"  Taille Q-table: {len(agent.q_table)} états")
                
                wins = {1: 0, 2: 0, 'draw': 0}
    
    return agent, metrics


# =============================================================================
# PARTIE 6 : ÉVALUATION COMPARÉE DES AGENTS
# =============================================================================

def evaluate_agent(agent, opponent_type='random', n_games=1000):
    """
    Évalue un agent sur n parties contre un adversaire spécifique.
    
    Retourne le taux de victoire, de match nul et de défaite.
    """
    env = TicTacToe()
    
    if opponent_type == 'random':
        opponent = RandomAgent()
    elif opponent_type == 'corner':
        opponent = CornerAgent()
    else:
        raise ValueError("Type d'adversaire inconnu")
    
    wins = {1: 0, 2: 0, 'draw': 0}
    
    for _ in range(n_games):
        state = env.reset()
        done = False
        
        while not done:
            current_player = env.current_player
            current_agent = agent if current_player == 1 else opponent
            
            available_actions = env.get_available_actions()
            action = current_agent.get_action(state, available_actions, training=False)
            
            state, reward, done = env.make_move(action)
            
            if done:
                if reward == 1:
                    wins[current_player] += 1
                elif reward == 0.5:
                    wins['draw'] += 1
    
    total = n_games
    return {
        'win_rate': wins[1] / total * 100,
        'draw_rate': wins['draw'] / total * 100,
        'loss_rate': wins[2] / total * 100
    }


# =============================================================================
# PARTIE 7 : GÉNÉRATION DES GRAPHIQUES
# =============================================================================

def plot_learning_curves(metrics_mc, metrics_ql, output_dir):
    """
    Génère les courbes d'apprentissage comparatives.
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Graphique 1 : Taux de victoire
    axes[0, 0].plot(metrics_mc['episodes'], metrics_mc['win_rate'], 
                    label='Monte Carlo', linewidth=2, color='blue', marker='o', markersize=4)
    axes[0, 0].plot(metrics_ql['episodes'], metrics_ql['win_rate'], 
                    label='Q-Learning', linewidth=2, color='red', marker='s', markersize=4)
    axes[0, 0].set_xlabel('Épisodes', fontsize=12)
    axes[0, 0].set_ylabel('Taux de victoire (%)', fontsize=12)
    axes[0, 0].set_title('Convergence : Taux de victoire vs Épisodes', fontsize=14, fontweight='bold')
    axes[0, 0].legend(fontsize=11)
    axes[0, 0].grid(True, alpha=0.3)
    
    # Graphique 2 : Epsilon (exploration)
    axes[0, 1].plot(metrics_mc['episodes'], metrics_mc['epsilon'], 
                    label='Monte Carlo', linewidth=2, color='blue', marker='o', markersize=4)
    axes[0, 1].plot(metrics_ql['episodes'], metrics_ql['epsilon'], 
                    label='Q-Learning', linewidth=2, color='red', marker='s', markersize=4)
    axes[0, 1].set_xlabel('Épisodes', fontsize=12)
    axes[0, 1].set_ylabel('Epsilon (ε)', fontsize=12)
    axes[0, 1].set_title('Stratégie d\'exploration : Décroissance ε-greedy', fontsize=14, fontweight='bold')
    axes[0, 1].legend(fontsize=11)
    axes[0, 1].grid(True, alpha=0.3)
    
    # Graphique 3 : Matchs nuls
    axes[1, 0].plot(metrics_mc['episodes'], metrics_mc['draw_rate'], 
                    label='Monte Carlo', linewidth=2, color='blue', marker='o', markersize=4)
    axes[1, 0].plot(metrics_ql['episodes'], metrics_ql['draw_rate'], 
                    label='Q-Learning', linewidth=2, color='red', marker='s', markersize=4)
    axes[1, 0].set_xlabel('Épisodes', fontsize=12)
    axes[1, 0].set_ylabel('Taux de match nul (%)', fontsize=12)
    axes[1, 0].set_title('Stabilité de jeu : Taux de match nul', fontsize=14, fontweight='bold')
    axes[1, 0].legend(fontsize=11)
    axes[1, 0].grid(True, alpha=0.3)
    
    # Graphique 4 : Taille de la Q-table
    axes[1, 1].plot(metrics_mc['episodes'], metrics_mc['q_table_size'], 
                    label='Monte Carlo', linewidth=2, color='blue', marker='o', markersize=4)
    axes[1, 1].plot(metrics_ql['episodes'], metrics_ql['q_table_size'], 
                    label='Q-Learning', linewidth=2, color='red', marker='s', markersize=4)
    axes[1, 1].set_xlabel('Épisodes', fontsize=12)
    axes[1, 1].set_ylabel('Nombre d\'états explorés', fontsize=12)
    axes[1, 1].set_title('Exploration de l\'espace d\'états', fontsize=14, fontweight='bold')
    axes[1, 1].legend(fontsize=11)
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, 'learning_curves.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Graphique sauvegardé : {output_path}")
    plt.close()


def plot_evaluation_comparison(eval_mc, eval_ql, output_dir):
    """
    Génère un graphique comparatif des performances finales.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    categories = ['Victoires', 'Matchs nuls', 'Défaites']
    
    # Contre adversaire aléatoire
    mc_random = [eval_mc['random']['win_rate'], eval_mc['random']['draw_rate'], 
                 eval_mc['random']['loss_rate']]
    ql_random = [eval_ql['random']['win_rate'], eval_ql['random']['draw_rate'], 
                 eval_ql['random']['loss_rate']]
    
    x = np.arange(len(categories))
    width = 0.35
    
    axes[0].bar(x - width/2, mc_random, width, label='Monte Carlo', color='blue', alpha=0.8)
    axes[0].bar(x + width/2, ql_random, width, label='Q-Learning', color='red', alpha=0.8)
    axes[0].set_ylabel('Pourcentage (%)', fontsize=12)
    axes[0].set_title('Performance vs Adversaire Aléatoire', fontsize=14, fontweight='bold')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(categories)
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3, axis='y')
    
    # Contre adversaire corner
    mc_corner = [eval_mc['corner']['win_rate'], eval_mc['corner']['draw_rate'], 
                 eval_mc['corner']['loss_rate']]
    ql_corner = [eval_ql['corner']['win_rate'], eval_ql['corner']['draw_rate'], 
                 eval_ql['corner']['loss_rate']]
    
    axes[1].bar(x - width/2, mc_corner, width, label='Monte Carlo', color='blue', alpha=0.8)
    axes[1].bar(x + width/2, ql_corner, width, label='Q-Learning', color='red', alpha=0.8)
    axes[1].set_ylabel('Pourcentage (%)', fontsize=12)
    axes[1].set_title('Performance vs Adversaire Corner', fontsize=14, fontweight='bold')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(categories)
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    output_path = os.path.join(output_dir, 'evaluation_comparison.png')
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✅ Graphique sauvegardé : {output_path}")
    plt.close()


# =============================================================================
# PARTIE 8 : PROGRAMME PRINCIPAL
# =============================================================================

def main():
    """
    Programme principal : entraînement, évaluation et export des résultats.
    """
    print("\n" + "=" * 80)
    print(" " * 20 + "PROJET REINFORCEMENT LEARNING - MORPION")
    print("=" * 80 + "\n")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # -------------------------------------------------------------------------
    # ENTRAÎNEMENT DES AGENTS
    # -------------------------------------------------------------------------
    
    print("\n🎯 Phase 1 : Entraînement des agents\n")
    
    # Monte Carlo
    agent_mc, metrics_mc = train_agent_mc(episodes=50000, verbose_every=5000)
    agent_mc_path = os.path.join(OUTPUT_DIR, f'agent_montecarlo_{timestamp}.pkl')
    agent_mc.save(agent_mc_path)
    print(f"\n✅ Agent Monte Carlo sauvegardé : {agent_mc_path}")
    
    print("\n" + "-" * 80 + "\n")
    
    # Q-Learning
    agent_ql, metrics_ql = train_agent_qlearning(episodes=50000, verbose_every=5000)
    agent_ql_path = os.path.join(OUTPUT_DIR, f'agent_qlearning_{timestamp}.pkl')
    agent_ql.save(agent_ql_path)
    print(f"\n✅ Agent Q-Learning sauvegardé : {agent_ql_path}")
    
    # -------------------------------------------------------------------------
    # ÉVALUATION DES AGENTS
    # -------------------------------------------------------------------------
    
    print("\n" + "=" * 80)
    print("🎯 Phase 2 : Évaluation des agents entraînés")
    print("=" * 80 + "\n")
    
    print("Évaluation sur 1000 parties contre chaque adversaire...\n")
    
    eval_mc = {
        'random': evaluate_agent(agent_mc, 'random', 1000),
        'corner': evaluate_agent(agent_mc, 'corner', 1000)
    }
    
    eval_ql = {
        'random': evaluate_agent(agent_ql, 'random', 1000),
        'corner': evaluate_agent(agent_ql, 'corner', 1000)
    }
    
    print("📊 RÉSULTATS MONTE CARLO :")
    print(f"  vs Random : Victoires {eval_mc['random']['win_rate']:.1f}%, "
          f"Nuls {eval_mc['random']['draw_rate']:.1f}%, "
          f"Défaites {eval_mc['random']['loss_rate']:.1f}%")
    print(f"  vs Corner : Victoires {eval_mc['corner']['win_rate']:.1f}%, "
          f"Nuls {eval_mc['corner']['draw_rate']:.1f}%, "
          f"Défaites {eval_mc['corner']['loss_rate']:.1f}%")
    
    print("\n📊 RÉSULTATS Q-LEARNING :")
    print(f"  vs Random : Victoires {eval_ql['random']['win_rate']:.1f}%, "
          f"Nuls {eval_ql['random']['draw_rate']:.1f}%, "
          f"Défaites {eval_ql['random']['loss_rate']:.1f}%")
    print(f"  vs Corner : Victoires {eval_ql['corner']['win_rate']:.1f}%, "
          f"Nuls {eval_ql['corner']['draw_rate']:.1f}%, "
          f"Défaites {eval_ql['corner']['loss_rate']:.1f}%")
    
    # -------------------------------------------------------------------------
    # GÉNÉRATION DES GRAPHIQUES
    # -------------------------------------------------------------------------
    
    print("\n" + "=" * 80)
    print("📈 Phase 3 : Génération des graphiques")
    print("=" * 80 + "\n")
    
    plot_learning_curves(metrics_mc, metrics_ql, OUTPUT_DIR)
    plot_evaluation_comparison(eval_mc, eval_ql, OUTPUT_DIR)
    
    # -------------------------------------------------------------------------
    # EXPORT DES STATISTIQUES
    # -------------------------------------------------------------------------
    
    print("\n" + "=" * 80)
    print("💾 Phase 4 : Export des statistiques")
    print("=" * 80 + "\n")
    
    stats = {
        'timestamp': timestamp,
        'monte_carlo': {
            'q_table_size': len(agent_mc.q_table),
            'final_epsilon': metrics_mc['epsilon'][-1],
            'evaluation': eval_mc
        },
        'q_learning': {
            'q_table_size': len(agent_ql.q_table),
            'final_epsilon': metrics_ql['epsilon'][-1],
            'evaluation': eval_ql
        },
        'training_parameters': {
            'episodes': 50000,
            'initial_epsilon': 0.3,
            'final_epsilon': 0.05,
            'gamma': 0.9,
            'mc_alpha': 0.1,
            'ql_alpha': 0.5
        }
    }
    
    stats_path = os.path.join(OUTPUT_DIR, f'statistics_{timestamp}.json')
    with open(stats_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(f"✅ Statistiques exportées : {stats_path}")
    
    # Export des métriques brutes
    metrics_path = os.path.join(OUTPUT_DIR, f'metrics_{timestamp}.pkl')
    with open(metrics_path, 'wb') as f:
        pickle.dump({
            'monte_carlo': metrics_mc,
            'q_learning': metrics_ql
        }, f)
    print(f"✅ Métriques brutes exportées : {metrics_path}")
    
    # -------------------------------------------------------------------------
    # RÉSUMÉ FINAL
    # -------------------------------------------------------------------------
    
    print("\n" + "=" * 80)
    print("✅ ENTRAÎNEMENT ET ÉVALUATION TERMINÉS")
    print("=" * 80)
    
    print(f"\n📁 Tous les fichiers ont été exportés dans :")
    print(f"   {OUTPUT_DIR}\n")
    
    print("📦 Fichiers générés :")
    print(f"   • agent_montecarlo_{timestamp}.pkl - Agent Monte Carlo entraîné")
    print(f"   • agent_qlearning_{timestamp}.pkl - Agent Q-Learning entraîné")
    print(f"   • learning_curves.png - Courbes d'apprentissage comparatives")
    print(f"   • evaluation_comparison.png - Comparaison des performances")
    print(f"   • statistics_{timestamp}.json - Statistiques détaillées")
    print(f"   • metrics_{timestamp}.pkl - Métriques brutes d'entraînement")
    
    print("\n🎓 Résumé des performances finales :")
    print("\nMonte Carlo :")
    print(f"   Taille Q-table : {len(agent_mc.q_table)} états")
    print(f"   Victoires (vs Random) : {eval_mc['random']['win_rate']:.1f}%")
    print(f"   Victoires (vs Corner) : {eval_mc['corner']['win_rate']:.1f}%")
    
    print("\nQ-Learning :")
    print(f"   Taille Q-table : {len(agent_ql.q_table)} états")
    print(f"   Victoires (vs Random) : {eval_ql['random']['win_rate']:.1f}%")
    print(f"   Victoires (vs Corner) : {eval_ql['corner']['win_rate']:.1f}%")
    
    print("\n" + "=" * 80)
    print("🚀 Vous pouvez maintenant utiliser ces résultats pour votre rapport !")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
