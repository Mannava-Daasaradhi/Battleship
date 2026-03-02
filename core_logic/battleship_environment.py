"""
=============================================================================
 battleship_environment.py — Matrix-based Environment Simulation
=============================================================================
Provides the standard Reinforcement Learning interface (NumPy based) 
for the attacker bots and batched tensor evaluations on the GPU.
"""

import numpy as np
from typing import List, Tuple, Set, FrozenSet
import settings

BOARD = settings.BOARD_SIZE
SHIPS = settings.SHIPS

def get_ship_cells(grid: np.ndarray) -> List[FrozenSet[Tuple[int, int]]]:
    """Identifies connected components (ships) using standard Flood-Fill."""
    visited = np.zeros_like(grid, dtype=bool)
    ships = []

    for r in range(BOARD):
        for c in range(BOARD):
            if grid[r, c] == 1 and not visited[r, c]:
                cells = []
                q = [(r, c)]
                visited[r, c] = True
                while q:
                    cr, cc = q.pop()
                    cells.append((cr, cc))
                    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                        nr, nc = cr + dr, cc + dc
                        if 0 <= nr < BOARD and 0 <= nc < BOARD:
                            if grid[nr, nc] == 1 and not visited[nr, nc]:
                                visited[nr, nc] = True
                                q.append((nr, nc))
                ships.append(frozenset(cells))
    return ships

class BattleshipGame:
    """
    Standard matrix-based environment for Deep RL training.
    """
    def __init__(self, defender_layout: np.ndarray):
        self.layout = defender_layout
        self.ship_cells = get_ship_cells(defender_layout)
        self.ship_sunk = [False] * len(self.ship_cells)
        self.board = np.zeros((BOARD, BOARD), dtype=np.float32)
        self.shots_fired: Set[Tuple[int, int]] = set()
        self.turns = 0
        self.done = False
        self.total_ship_cells = int(defender_layout.sum())
        self.hits_so_far = 0

    def state(self) -> np.ndarray:
        """Returns legacy (3, 10, 10) tensor. (Unknown, Hits, Misses)"""
        unknown = (self.board == 0).astype(np.float32)
        hits    = (self.board == 1).astype(np.float32)
        misses  = (self.board == -1).astype(np.float32)
        return np.stack([unknown, hits, misses], axis=0)

    def shoot(self, row: int, col: int) -> Tuple[bool, bool, bool, float]:
        """Fires a shot. Returns (is_hit, did_sink, is_done, reward)."""
        assert (row, col) not in self.shots_fired, f"Cell ({row}, {col}) already shot!"
        
        self.shots_fired.add((row, col))
        self.turns += 1
        hit = bool(self.layout[row, col] == 1)

        if hit:
            self.board[row, col] = 1
            self.hits_so_far += 1
            sunk = False
            
            for i, ship in enumerate(self.ship_cells):
                if not self.ship_sunk[i] and (row, col) in ship:
                    if all(self.board[r, c] == 1 for r, c in ship):
                        self.ship_sunk[i] = True
                        sunk = True

            if self.hits_so_far == self.total_ship_cells:
                self.done = True

            reward = 1.0 if sunk else 0.3
        else:
            self.board[row, col] = -1
            reward = -0.1

        return hit, any(self.ship_sunk), self.done, reward

    def valid_shots(self) -> List[Tuple[int, int]]:
        """List of coordinates not yet shot."""
        return [(r, c) for r in range(BOARD) for c in range(BOARD) if (r, c) not in self.shots_fired]

    def valid_shot_mask(self) -> np.ndarray:
        """1D boolean mask of valid shots."""
        mask = np.ones(BOARD * BOARD, dtype=bool)
        for r, c in self.shots_fired:
            mask[r * BOARD + c] = False
        return mask

def score_layouts_batch(layouts: np.ndarray, model, device: str, n_games: int = 20) -> np.ndarray:
    """GPU-accelerated validation scoring against the model."""
    import torch
    
    N = len(layouts)
    total_turns = np.zeros(N, dtype=np.float32)

    for _ in range(n_games):
        for i, layout in enumerate(layouts):
            game = BattleshipGame(layout)
            while not game.done:
                state = game.state()
                mask = game.valid_shot_mask()
                
                with torch.no_grad():
                    t = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
                    probs = model(t).squeeze(0).cpu().numpy()
                
                probs[~mask] = 0
                if probs.sum() == 0:
                    probs = mask.astype(np.float32)
                probs /= probs.sum()
                
                action = np.random.choice(BOARD * BOARD, p=probs)
                r, c = divmod(action, BOARD)
                game.shoot(r, c)
                
            total_turns[i] += game.turns

    return total_turns / n_games