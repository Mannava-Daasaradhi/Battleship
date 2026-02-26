# ============================================================
#  bitboard.py  —  IMPROVED
#  Ultra-fast Battleship board operations using Python integers
#  as 100-bit bitboards.
#
#  NEW in this version:
#    adjacency_bits()  — cells adjacent to a ship (for sunk exclusion)
#    BitGame.board_state_rich()  — 5-channel state for improved RL model
#    BitGame now tracks sunk ships separately for proper PDF integration
# ============================================================

import numpy as np
import config

BOARD  = config.BOARD_SIZE
SHIPS  = config.SHIPS
TOTAL  = BOARD * BOARD   # 100 cells
_FULL_MASK = (1 << TOTAL) - 1


# ── Bit helpers ──────────────────────────────────────────────
def cell_bit(row, col):
    return 1 << (row * BOARD + col)


def ship_bits(row, col, length, horizontal):
    """
    Return bitmask for a ship placement, or 0 if out of bounds.
    """
    bits = 0
    for i in range(length):
        r = row if horizontal else row + i
        c = col + i if horizontal else col
        if r >= BOARD or c >= BOARD:
            return 0
        bits |= cell_bit(r, c)
    return bits


def adjacency_bits(ship_cell_bits):
    """
    NEW: Returns bitmask of all cells orthogonally adjacent to the
    given ship cells but NOT overlapping the ship itself.
    Used for sunk-ship exclusion (game rule: ships cannot touch).
    """
    adj = 0
    tmp = ship_cell_bits
    while tmp:
        lsb = tmp & (-tmp)
        idx = lsb.bit_length() - 1
        r, c = divmod(idx, BOARD)
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            if 0 <= nr < BOARD and 0 <= nc < BOARD:
                adj |= (1 << (nr * BOARD + nc))
        tmp &= tmp - 1
    return adj & ~ship_cell_bits


def bits_to_grid(bits):
    """Convert 100-bit int → (10,10) float32 numpy array."""
    grid = np.zeros(TOTAL, dtype=np.float32)
    for i in range(TOTAL):
        if bits & (1 << i):
            grid[i] = 1.0
    return grid.reshape(BOARD, BOARD)


def grid_to_bits(grid):
    """Convert (10,10) numpy array → 100-bit int."""
    flat = grid.flatten().astype(int)
    bits = 0
    for i, v in enumerate(flat):
        if v:
            bits |= (1 << i)
    return bits


# ── Ship encoding ─────────────────────────────────────────────
def encode_layout(ship_placements):
    """
    ship_placements: list of (row, col, length, horizontal)
    Returns (bits, placements) or None if any ship is invalid/overlapping.
    """
    combined = 0
    for row, col, length, horizontal in ship_placements:
        b = ship_bits(row, col, length, horizontal)
        if b == 0:
            return None
        if combined & b:
            return None  # overlap
        combined |= b
    return combined, ship_placements


def random_layout():
    """
    Generate one random valid layout.
    Returns (bits, placements).
    """
    for _attempt in range(10_000):
        combined   = 0
        placements = []
        ok = True

        for length in SHIPS:
            placed = False
            for _inner in range(200):
                row   = np.random.randint(0, BOARD)
                col   = np.random.randint(0, BOARD)
                horiz = bool(np.random.randint(0, 2))
                b     = ship_bits(row, col, length, horiz)
                if b and not (combined & b):
                    combined  |= b
                    placements.append((row, col, length, horiz))
                    placed = True
                    break
            if not placed:
                ok = False
                break

        if ok:
            return combined, placements

    raise RuntimeError("Failed to generate random layout after 10K attempts")


def layout_to_grid(bits):
    """100-bit int → (10,10) float32 array."""
    return bits_to_grid(bits)


# ── Fast game simulation (bitboard-based) ───────────────────
class BitGame:
    """
    Simulates one Battleship game using bitboard operations.

    IMPROVED in this version:
      - Tracks sunk ship bits list for adjacency exclusion
      - Exposes excluded_bits (cells known empty by sunk-adjacency rule)
      - board_state_rich() returns 5-channel state for better RL signal
      - sunk_bits tracks the union of all sunk ship cells
    """

    __slots__ = ['ship_bits_list', 'alive_bits', 'full_bits',
                 'hit_bits', 'miss_bits', 'shots_bits',
                 'excluded_bits', 'sunk_bits',
                 'turns', 'done', 'total_cells',
                 'sunk_ship_bits']

    def __init__(self, layout_bits, ship_placements):
        self.ship_bits_list = []
        for row, col, length, horiz in ship_placements:
            self.ship_bits_list.append(ship_bits(row, col, length, horiz))

        self.alive_bits    = layout_bits       # remaining un-sunk ship cells
        self.full_bits     = layout_bits       # all ship cells (constant)
        self.hit_bits      = 0
        self.miss_bits     = 0
        self.shots_bits    = 0
        self.excluded_bits = 0                 # NEW: cells excluded by sunk-adjacency
        self.sunk_bits     = 0                 # NEW: union of all sunk ship cells
        self.sunk_ship_bits = []               # NEW: bits of each sunk ship
        self.turns         = 0
        self.done          = False
        self.total_cells   = bin(layout_bits).count('1')

    def shoot(self, row, col):
        """
        Fire at (row, col).
        Returns (hit: bool, sunk_ship_len: int, done: bool).

        IMPROVED: On sunk, sets excluded_bits around that ship.
        """
        b = cell_bit(row, col)
        if self.shots_bits & b:
            return False, 0, False  # already shot
        self.shots_bits |= b
        self.turns      += 1

        if self.full_bits & b:
            self.hit_bits   |= b
            self.alive_bits &= ~b

            # Check if a ship sunk
            sunk_len = 0
            for sb in self.ship_bits_list:
                if (sb & b) and not (self.alive_bits & sb):
                    sunk_len = bin(sb).count('1')
                    # NEW: mark adjacency of this sunk ship as excluded
                    adj = adjacency_bits(sb)
                    self.excluded_bits |= adj & ~self.shots_bits
                    self.sunk_bits     |= sb
                    self.sunk_ship_bits.append(sb)
                    break

            if not self.alive_bits:
                self.done = True

            return True, sunk_len, self.done
        else:
            self.miss_bits |= b
            return False, 0, False

    def unknown_bits(self):
        """Bitmask of cells not yet shot and not excluded."""
        return (~self.shots_bits & ~self.excluded_bits) & _FULL_MASK

    def board_state(self):
        """
        Returns (3, 10, 10) float32 for neural network (legacy 3-channel):
          ch0: unknown cells
          ch1: hits
          ch2: misses
        """
        unknown = np.zeros(TOTAL, dtype=np.float32)
        hits    = np.zeros(TOTAL, dtype=np.float32)
        misses  = np.zeros(TOTAL, dtype=np.float32)
        for i in range(TOTAL):
            b = 1 << i
            if self.shots_bits & b:
                if self.hit_bits & b:
                    hits[i] = 1.0
                else:
                    misses[i] = 1.0
            else:
                unknown[i] = 1.0
        return np.stack([
            unknown.reshape(BOARD, BOARD),
            hits.reshape(BOARD, BOARD),
            misses.reshape(BOARD, BOARD),
        ], axis=0)

    def board_state_rich(self):
        """
        NEW: Returns (5, 10, 10) float32 — richer features for RL:
          ch0: unknown (not shot, not excluded)
          ch1: hits (unsunk)
          ch2: misses
          ch3: excluded by sunk-adjacency (known empty without shooting)
          ch4: turn progress (scalar broadcast to all cells, 0→1 over 100 turns)
        """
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

    def valid_shots(self):
        """List of (row, col) not yet shot and not excluded."""
        shots = []
        avail = self.unknown_bits()
        tmp   = avail
        while tmp:
            lsb = tmp & (-tmp)
            idx = lsb.bit_length() - 1
            shots.append(divmod(idx, BOARD))
            tmp &= tmp - 1
        return shots

    def unsunk_hit_bits(self):
        """Bits of hit cells that belong to ships still alive."""
        return self.hit_bits & ~self.sunk_bits
