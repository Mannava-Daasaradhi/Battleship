"""
=============================================================================
 probabilistic_attacker.py — Advanced PDF Bot
=============================================================================
Computes the marginal probability of ship placements using the Bayesian 
belief state approximation. Implements Parity Filtering and Directional Inference.
"""

import numpy as np
from typing import Tuple, List, Optional
import settings
from core_logic.bitwise_board import BitGame, ship_bits, cell_bit

BOARD = settings.BOARD_SIZE

class ProbabilisticAttacker:
    """
    Enterprise-grade implementation of the PDF Bot algorithm.
    Evaluates the board state and returns the mathematically optimal next shot.
    """
    
    def __init__(self, use_parity: bool = True, directional_beta: float = settings.PDF_DIRECTIONAL_BETA):
        self.use_parity = use_parity
        self.beta = directional_beta
        
        # Precompute checkerboard parity masks for all possible minimum ship lengths
        self._parity_masks = {}
        for k in settings.SHIPS:
            mask = np.zeros((BOARD, BOARD), dtype=bool)
            for r in range(BOARD):
                for c in range(BOARD):
                    if (r + c) % k == 0:
                        mask[r, c] = True
            self._parity_masks[k] = mask

    def _analyze_hit_clusters(self, unsunk_hit_bits: int) -> Optional[str]:
        """
        Directional Inference Lemma: Determines if current hits dictate an orientation.
        Returns 'H' (horizontal), 'V' (vertical), or None.
        """
        if unsunk_hit_bits == 0 or bin(unsunk_hit_bits).count('1') < 2:
            return None

        # Extract coordinates of hits
        hits = []
        tmp = unsunk_hit_bits
        while tmp:
            lsb = tmp & (-tmp)
            idx = lsb.bit_length() - 1
            hits.append(divmod(idx, BOARD))
            tmp &= tmp - 1

        # Check alignment
        rows = set(r for r, c in hits)
        cols = set(c for r, c in hits)
        
        if len(rows) == 1:
            return 'H'
        elif len(cols) == 1:
            return 'V'
        return None

    def get_optimal_shot(self, game: BitGame, unsunk_ships: List[int]) -> Tuple[int, int]:
        """
        Calculates the PDF heatmap and returns the (row, col) with the highest probability.
        """
        unsunk_hits = game.unsunk_hit_bits()
        blocked = game.miss_bits | game.excluded_bits
        orientation_constraint = self._analyze_hit_clusters(unsunk_hits)
        
        heatmap = np.zeros(BOARD * BOARD, dtype=np.float32)
        
        # 1. Marginal Probability Accumulation
        for length in unsunk_ships:
            for r in range(BOARD):
                for c in range(BOARD):
                    for is_horizontal in (True, False):
                        # Apply directional inference constraints
                        if orientation_constraint == 'H' and not is_horizontal:
                            continue
                        if orientation_constraint == 'V' and is_horizontal:
                            continue
                            
                        b = ship_bits(r, c, length, is_horizontal)
                        if b == 0:
                            continue # Out of bounds
                            
                        # If placement hits a blocked cell, it's invalid
                        if b & blocked:
                            continue
                            
                        # If in TARGET mode, the placement MUST cover known unsunk hits
                        if unsunk_hits and not (b & unsunk_hits):
                            continue
                            
                        # Calculate Bayesian weight (Boost factor for covering multiple hits)
                        overlap_count = bin(b & unsunk_hits).count('1')
                        weight = 1.0 + (self.beta - 1.0) * overlap_count
                        
                        # Add probability mass to the heatmap
                        tmp = b
                        while tmp:
                            lsb = tmp & (-tmp)
                            idx = lsb.bit_length() - 1
                            heatmap[idx] += weight
                            tmp &= tmp - 1

        heatmap = heatmap.reshape(BOARD, BOARD)

        # 2. Parity Coverage Theorem (HUNT Mode Only)
        if self.use_parity and unsunk_hits == 0 and unsunk_ships:
            min_len = min(unsunk_ships)
            parity_mask = self._parity_masks[min_len]
            masked_heatmap = heatmap * parity_mask
            
            # Fallback to standard heatmap if masked is completely zero (edge case)
            if masked_heatmap.max() > 0:
                heatmap = masked_heatmap

        # 3. Mask out invalid actions and break ties with microscopic noise
        invalid_mask = game.shots_bits | game.excluded_bits
        for i in range(BOARD * BOARD):
            if invalid_mask & (1 << i):
                heatmap.flat[i] = -1.0  # Impossible shot
                
        # Add tie-breaking noise to valid cells
        heatmap += np.random.uniform(0, 1e-8, size=(BOARD, BOARD))
        
        flat_idx = int(np.argmax(heatmap))
        return divmod(flat_idx, BOARD)