"""
=============================================================================
 monte_carlo_bot.py — POMCP MCTS Attacker
=============================================================================
Plans ahead by building a search tree of possible shot sequences. 
Samples configurations from the belief state and traverses using UCT.
"""

import math
import time
import numpy as np
from typing import Tuple, List, Dict
import settings
from core_logic.bitwise_board import BitGame, random_layout

BOARD = settings.BOARD_SIZE

class MCTSNode:
    """A node in the Monte Carlo Search Tree representing a game state."""
    __slots__ = ['visits', 'value', 'children', 'untried_actions']
    
    def __init__(self, valid_actions: List[Tuple[int, int]]):
        self.visits = 0
        self.value = 0.0
        self.children: Dict[Tuple[int, int], 'MCTSNode'] = {}
        self.untried_actions = valid_actions.copy()
        np.random.shuffle(self.untried_actions)

class MonteCarloAttacker:
    """
    Strongest attacker for stress-testing layouts. 
    Uses UCT (Upper Confidence Bound applied to Trees) for exploration vs exploitation.
    """
    
    def __init__(self, n_iterations: int = 300, time_budget_ms: int = 200, exploration_constant: float = 1.414):
        self.n_iterations = n_iterations
        self.time_budget_sec = time_budget_ms / 1000.0
        self.c_puct = exploration_constant

    def _sample_belief_state(self, game: BitGame) -> int:
        """
        Samples a random valid layout that is consistent with the current observations.
        (A true POMCP belief state particle filter).
        """
        # For performance, we generate a random layout and ensure it doesn't conflict
        # with known hits or misses. In a full production scenario, this caches valid boards.
        for _ in range(1000):
            layout_bits, _ = random_layout()
            # Must contain all hits, must not contain any misses
            if (layout_bits & game.hit_bits) == game.hit_bits and (layout_bits & game.miss_bits) == 0:
                return layout_bits
        return game.alive_bits # Fallback

    def get_optimal_shot(self, game: BitGame) -> Tuple[int, int]:
        """Runs the MCTS loop and returns the best action based on visit counts."""
        valid_actions = game.valid_shots()
        if len(valid_actions) == 1:
            return valid_actions[0]

        root = MCTSNode(valid_actions)
        start_time = time.time()

        for _ in range(self.n_iterations):
            if time.time() - start_time > self.time_budget_sec:
                break
                
            # 1. Sample a configuration from the belief state
            sim_layout_bits = self._sample_belief_state(game)
            sim_game = BitGame(sim_layout_bits, []) # Mock game for rollout
            sim_game.shots_bits = game.shots_bits
            sim_game.hit_bits = game.hit_bits
            
            node = root
            path = []
            
            # 2. Selection
            while not node.untried_actions and node.children:
                best_action, best_child = max(
                    node.children.items(),
                    key=lambda item: (item[1].value / item[1].visits) + 
                                     self.c_puct * math.sqrt(math.log(node.visits) / item[1].visits)
                )
                path.append((node, best_action))
                node = best_child
                sim_game.shoot(*best_action)

            # 3. Expansion
            if node.untried_actions:
                action = node.untried_actions.pop()
                sim_game.shoot(*action)
                child_node = MCTSNode(sim_game.valid_shots())
                node.children[action] = child_node
                path.append((node, action))
                node = child_node

            # 4. Rollout (Random/Heuristic Playout)
            rollout_turns = 0
            while not sim_game.done and rollout_turns < 50:
                shots = sim_game.valid_shots()
                if not shots:
                    break
                # Fast random rollout
                sim_game.shoot(*shots[np.random.randint(len(shots))])
                rollout_turns += 1

            # 5. Backpropagation
            # Reward is negative turns taken (fewer turns = higher reward)
            reward = -sim_game.turns 
            for n, a in path:
                n.visits += 1
                n.value += reward
            node.visits += 1
            node.value += reward

        # Return the action with the highest visit count (most robust)
        return max(root.children.items(), key=lambda item: item[1].visits)[0]