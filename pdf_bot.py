# ============================================================
#  pdf_bot.py  —  ULTIMATE VERSION
#
#  Integrates all three layers for near-perfect Battleship attack:
#
#  LAYER 1 — Exact Joint PDF (exact_pdf.py)
#    ≤3 ships : always exact  (~ms)
#    4 ships  : exact with 80ms budget, fallback to approximate
#    5 ships  : approximate (per-ship independent with constraints)
#
#  LAYER 2 — Information-Theoretic Lookahead (lookahead.py)
#    For top-K candidates, simulate both outcomes and pick the
#    shot that minimizes expected remaining configurations.
#    ~5-40ms overhead. Used when ≤4 ships remain.
#
#  LAYER 3 — Heuristic Refinements (this file)
#    Parity filtering (hunt mode)
#    Sunk-adjacency exclusion (via bitboard.py)
#    Hit-chain directional inference (target mode)
#    Beta-boost along confirmed hit axis
#
#  MODE SELECTION (automatic):
#    5 ships + HUNT mode  -> approximate PDF + parity filter
#    5 ships + TARGET mode -> approximate PDF + directional inference
#    <=4 ships             -> exact PDF + lookahead
#    <=2 ships             -> exact PDF + lookahead (trivially fast)
# ============================================================

import numpy as np
import config
from bitboard import ship_bits, TOTAL, BOARD, SHIPS
from exact_pdf import compute_exact_heatmap


# ── Parity mask ───────────────────────────────────────────────
def compute_parity_mask(remaining_ship_lens, shots_bits, excluded_bits=0):
    """
    Theorem (parity coverage): every valid ship placement of length L >= k
    intersects at least one cell where (r+c) % k == 0.
    Therefore in HUNT mode, restricting shots to parity cells loses
    zero information. With k=2, halves expected hunt-mode shots.
    """
    if not remaining_ship_lens:
        return np.ones((BOARD, BOARD), dtype=bool)

    k = min(remaining_ship_lens)
    mask    = np.zeros((BOARD, BOARD), dtype=bool)
    blocked = shots_bits | excluded_bits

    for r in range(BOARD):
        for c in range(BOARD):
            if not (blocked & (1 << (r * BOARD + c))) and (r + c) % k == 0:
                mask[r, c] = True
    return mask


# ── Hit cluster analysis ──────────────────────────────────────
def analyse_hit_clusters(unsunk_hit_bits):
    """
    Connected components of unsunk hit cells.
    Determines orientation (H/V/unknown) for directional inference.
    """
    if unsunk_hit_bits == 0:
        return []

    hit_cells = []
    tmp = unsunk_hit_bits
    while tmp:
        lsb = tmp & (-tmp)
        hit_cells.append(divmod(lsb.bit_length() - 1, BOARD))
        tmp &= tmp - 1

    visited  = set()
    clusters = []
    cell_set = set(hit_cells)

    for start in hit_cells:
        if start in visited:
            continue
        component = []
        queue = [start]
        visited.add(start)
        while queue:
            r, c = queue.pop()
            component.append((r, c))
            for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                nb = (r+dr, c+dc)
                if nb in cell_set and nb not in visited:
                    visited.add(nb)
                    queue.append(nb)

        rows = [r for r, _ in component]
        cols = [c for _, c in component]

        orientation = 'unknown'
        if len(component) >= 2:
            if min(rows) == max(rows):
                orientation = 'H'
            elif min(cols) == max(cols):
                orientation = 'V'

        clusters.append({'cells': component, 'orientation': orientation})

    return clusters


# ── Approximate heatmap (5-ship fallback) ────────────────────
def compute_heatmap(hit_bits, miss_bits, shots_bits, excluded_bits,
                    remaining_ship_lens, unsunk_hit_bits,
                    directional_beta=None):
    """
    Per-ship independent approximation with directional inference.
    Used when exact enumeration is too expensive (5 ships remaining).
    """
    if directional_beta is None:
        directional_beta = getattr(config, 'PDF_DIRECTIONAL_BETA', 2.0)

    heatmap   = np.zeros(TOTAL, dtype=np.float32)
    blocked   = miss_bits | excluded_bits | (shots_bits & ~hit_bits)
    available = (~shots_bits & ~excluded_bits) & ((1 << TOTAL) - 1)

    # Build directional constraints from hit clusters
    clusters        = analyse_hit_clusters(unsunk_hit_bits)
    dir_constraints = {}
    for cl in clusters:
        if cl['orientation'] in ('H', 'V'):
            for r, c in cl['cells']:
                dir_constraints[(r, c)] = cl['orientation']

    for length in remaining_ship_lens:
        for row in range(BOARD):
            for col in range(BOARD):
                for horiz in (True, False):
                    b = ship_bits(row, col, length, horiz)
                    if not b or (b & blocked):
                        continue
                    if b & ~(available | unsunk_hit_bits):
                        continue

                    # Check directional constraint
                    mismatch = False
                    tmp = b
                    while tmp and not mismatch:
                        lsb = tmp & (-tmp)
                        pr, pc = divmod(lsb.bit_length() - 1, BOARD)
                        con = dir_constraints.get((pr, pc))
                        if con and con != ('H' if horiz else 'V'):
                            mismatch = True
                        tmp &= tmp - 1
                    if mismatch:
                        continue

                    hits_cov = bin(b & unsunk_hit_bits).count('1')
                    weight   = 1.0 + (directional_beta - 1.0) * hits_cov

                    tmp = b
                    while tmp:
                        lsb = tmp & (-tmp)
                        heatmap[lsb.bit_length() - 1] += weight
                        tmp &= tmp - 1

    # Zero out shot/excluded cells
    for i in range(TOTAL):
        if (shots_bits | excluded_bits) & (1 << i):
            heatmap[i] = 0.0

    return heatmap.reshape(BOARD, BOARD)


# ── Ultimate PDF Bot ──────────────────────────────────────────
class PDFBot:
    """
    Near-perfect Battleship attacker combining:
      - Exact joint PDF for <=4 ships
      - Approximate PDF with directional inference for 5 ships
      - Information-theoretic lookahead for <=4 ships
      - Parity filtering in hunt mode
      - Sunk-adjacency exclusion (tracked by BitGame)
    """

    def __init__(self, layout_bits, ship_placements):
        from bitboard import BitGame
        self.game            = BitGame(layout_bits, ship_placements)
        self.ship_placements = ship_placements
        self.unsunk_lengths  = list(SHIPS)

    @property
    def in_target_mode(self):
        return self.game.unsunk_hit_bits() != 0

    def step(self):
        if self.game.done:
            return

        unsunk_hits = self.game.unsunk_hit_bits()
        n_ships     = len(self.unsunk_lengths)
        use_exact   = (n_ships <= 4)

        # ── Compute probability heatmap ────────────────────────
        if use_exact:
            heatmap, exact, n_configs = compute_exact_heatmap(
                hit_bits            = self.game.hit_bits,
                miss_bits           = self.game.miss_bits,
                shots_bits          = self.game.shots_bits,
                excluded_bits       = self.game.excluded_bits,
                remaining_ship_lens = self.unsunk_lengths,
                unsunk_hit_bits     = unsunk_hits,
            )
        else:
            heatmap = compute_heatmap(
                hit_bits            = self.game.hit_bits,
                miss_bits           = self.game.miss_bits,
                shots_bits          = self.game.shots_bits,
                excluded_bits       = self.game.excluded_bits,
                remaining_ship_lens = self.unsunk_lengths,
                unsunk_hit_bits     = unsunk_hits,
            )
            n_configs = 0

        # ── Parity filter (hunt mode only) ─────────────────────
        if not self.in_target_mode and self.unsunk_lengths:
            pmask  = compute_parity_mask(self.unsunk_lengths,
                                         self.game.shots_bits,
                                         self.game.excluded_bits)
            masked = heatmap * pmask
            if masked.max() > 0:
                heatmap = masked

        # ── Select action ──────────────────────────────────────
        if use_exact and n_ships <= 4 and n_configs > 1:
            # Information-theoretic lookahead: pick shot that minimises
            # expected remaining configurations (not just argmax probability)
            try:
                from lookahead import one_step_lookahead
                row, col, _ = one_step_lookahead(
                    heatmap,
                    self.game.hit_bits, self.game.miss_bits,
                    self.game.shots_bits, self.game.excluded_bits,
                    self.unsunk_lengths, unsunk_hits, n_configs
                )
            except Exception:
                heatmap += np.random.uniform(0, 1e-8, heatmap.shape)
                row, col = divmod(int(np.argmax(heatmap)), BOARD)
        else:
            heatmap += np.random.uniform(0, 1e-8, heatmap.shape)
            row, col  = divmod(int(np.argmax(heatmap)), BOARD)

        # ── Fire ───────────────────────────────────────────────
        hit, sunk_len, done = self.game.shoot(row, col)
        if sunk_len > 0 and sunk_len in self.unsunk_lengths:
            self.unsunk_lengths.remove(sunk_len)

    def play_full_game(self):
        while not self.game.done and self.game.turns < TOTAL:
            self.step()
        return self.game.turns


# ── Scoring (used by GA fitness + validate.py) ───────────────
def score_layout_pdf(layout_bits, ship_placements, n_games=100):
    total = 0
    for _ in range(n_games):
        bot = PDFBot(layout_bits, ship_placements)
        total += bot.play_full_game()
    return total / n_games


def score_layout_worker(args):
    """Multiprocessing worker — must be top-level for pickle."""
    layout_bits, ship_placements, n_games = args
    return score_layout_pdf(layout_bits, ship_placements, n_games)


# ── Self-test ─────────────────────────────────────────────────
if __name__ == "__main__":
    import time
    from bitboard import random_layout

    print("ULTIMATE PDF Bot — testing 5 layouts x 50 games")
    print("Layers active: Exact PDF + Lookahead + Parity + Exclusion + Directional\n")

    scores = []
    t0 = time.time()
    for i in range(5):
        bits, placements = random_layout()
        s = score_layout_pdf(bits, placements, n_games=50)
        scores.append(s)
        print(f"  Layout {i+1}: {s:.1f} shots")

    elapsed = time.time() - t0
    print(f"\nMean: {np.mean(scores):.1f} shots")
    print(f"Time: {elapsed:.1f}s | Speed: {5*50/elapsed:.1f} games/sec")
    print(f"\nTarget: ~30-32 shots (vs ~42 original, ~33 v1 improved)")
