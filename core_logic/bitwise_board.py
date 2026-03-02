"""
=============================================================================
 bitwise_board.py — Ultra-fast Bitboard Operations
=============================================================================
Handles the mathematical grid using 100-bit integers.
Optimized with O(1) precomputed adjacency masks for lightning-fast speeds.
"""

import numpy as np
from typing import List, Tuple, Optional
import settings

BOARD = settings.BOARD_SIZE
SHIPS = settings.SHIPS
TOTAL = BOARD * BOARD
_FULL_MASK = (1 << TOTAL) - 1

# ── O(1) Adjacency Precomputation ───────────────────────────────────────────
def _precompute_adjacency() -> Tuple[int, ...]:
    """Precomputes the orthogonal neighbors for all 100 cells."""
    masks = [0] * TOTAL
    for r in range(BOARD):
        for c in range(BOARD):
            idx = r * BOARD + c
            adj_mask = 0
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if 0 <= nr < BOARD and 0 <= nc < BOARD:
                    adj_mask |= (1 << (nr * BOARD + nc))
            masks[idx] = adj_mask
    return tuple(masks)

_ADJACENCY_MASKS = _precompute_adjacency()

# ── Core Bit Operations ─────────────────────────────────────────────────────
def cell_bit(row: int, col: int) -> int:
    return 1 << (row * BOARD + col)

def ship_bits(row: int, col: int, length: int, horizontal: bool) -> int:
    """Returns bitmask for a ship placement, or 0 if out of bounds."""
    bits = 0
    for i in range(length):
        r = row if horizontal else row + i
        c = col + i if horizontal else col
        if r >= BOARD or c >= BOARD:
            return 0
        bits |= cell_bit(r, c)
    return bits

def adjacency_bits(ship_cell_bits: int) -> int:
    """O(1) lookup: Returns bitmask of all cells orthogonally adjacent to the ship."""
    adj = 0
    tmp = ship_cell_bits
    while tmp:
        lsb = tmp & (-tmp)
        idx = lsb.bit_length() - 1
        adj |= _ADJACENCY_MASKS[idx]
        tmp &= tmp - 1
    return adj & ~ship_cell_bits

# ── Conversions ─────────────────────────────────────────────────────────────
def bits_to_grid(bits: int) -> np.ndarray:
    """Convert 100-bit int ➔ (10,10) float32 numpy array."""
    grid = np.zeros(TOTAL, dtype=np.float32)
    for i in range(TOTAL):
        if bits & (1 << i):
            grid[i] = 1.0
    return grid.reshape(BOARD, BOARD)

def grid_to_bits(grid: np.ndarray) -> int:
    """Convert (10,10) numpy array ➔ 100-bit int."""
    flat = grid.flatten().astype(int)
    bits = 0
    for i, v in enumerate(flat):
        if v:
            bits |= (1 << i)
    return bits

# ── Game Simulation Engine ──────────────────────────────────────────────────
class BitGame:
    """
    High-performance bitwise simulator.
    Tracks sunk_bits and excluded_bits for perfect AI inference.
    """
    __slots__ = [
        'ship_bits_list', 'alive_bits', 'full_bits', 'hit_bits', 'miss_bits',
        'shots_bits', 'excluded_bits', 'sunk_bits', 'sunk_ship_bits',
        'turns', 'done', 'total_cells'
    ]

    def __init__(self, layout_bits: int, ship_placements: List[Tuple[int, int, int, bool]]):
        self.ship_bits_list = [ship_bits(r, c, l, h) for r, c, l, h in ship_placements]
        self.alive_bits     = layout_bits
        self.full_bits      = layout_bits
        self.hit_bits       = 0
        self.miss_bits      = 0
        self.shots_bits     = 0
        self.excluded_bits  = 0
        self.sunk_bits      = 0
        self.sunk_ship_bits = []
        self.turns          = 0
        self.done           = False
        self.total_cells    = bin(layout_bits).count('1')

    def shoot(self, row: int, col: int) -> Tuple[bool, int, bool]:
        """Fire at (row, col). Returns (hit, sunk_len, done)."""
        b = cell_bit(row, col)
        if self.shots_bits & b:
            return False, 0, False
        
        self.shots_bits |= b
        self.turns += 1

        if self.full_bits & b:
            self.hit_bits |= b
            self.alive_bits &= ~b

            # Check if any ship just sank
            for sb in self.ship_bits_list:
                if (sb & b) and not (self.alive_bits & sb):
                    sunk_len = bin(sb).count('1')
                    self.excluded_bits |= adjacency_bits(sb) & ~self.shots_bits
                    self.sunk_bits |= sb
                    self.sunk_ship_bits.append(sb)
                    
                    if not self.alive_bits:
                        self.done = True
                    return True, sunk_len, self.done
            return True, 0, self.done
        
        self.miss_bits |= b
        return False, 0, False

    def unknown_bits(self) -> int:
        return (~self.shots_bits & ~self.excluded_bits) & _FULL_MASK

    def board_state_rich(self) -> np.ndarray:
        """Returns (5, 10, 10) state tensor for advanced RL architectures."""
        unknown  = np.zeros(TOTAL, dtype=np.float32)
        hits     = np.zeros(TOTAL, dtype=np.float32)
        misses   = np.zeros(TOTAL, dtype=np.float32)
        excluded = np.zeros(TOTAL, dtype=np.float32)

        for i in range(TOTAL):
            b = 1 << i
            if self.excluded_bits & b and not (self.shots_bits & b):
                excluded[i] = 1.0
            elif self.shots_bits & b:
                if self.hit_bits & b and not (self.sunk_bits & b):
                    hits[i] = 1.0
                elif not (self.hit_bits & b):
                    misses[i] = 1.0
            else:
                unknown[i] = 1.0

        turn_norm = np.full(TOTAL, min(self.turns / TOTAL, 1.0), dtype=np.float32)

        return np.stack([
            unknown.reshape(BOARD, BOARD),
            hits.reshape(BOARD, BOARD),
            misses.reshape(BOARD, BOARD),
            excluded.reshape(BOARD, BOARD),
            turn_norm.reshape(BOARD, BOARD),
        ], axis=0)