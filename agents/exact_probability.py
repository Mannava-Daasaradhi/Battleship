# ============================================================
#  exact_pdf.py
#  Exact joint probability computation via constrained enumeration.
#
#  The approximate PDF (pdf_bot.py) counts each ship's placements
#  independently, ignoring overlap constraints between ships.
#  This creates a systematic overestimation in regions where two
#  ships could conflict — introducing a bias into argmax selection.
#
#  The EXACT PDF enumerates all JOINT configurations simultaneously:
#    For ship_1 placement p_1:
#      For ship_2 placement p_2 (non-overlapping with p_1):
#        ...
#          For ship_N placement p_N (non-overlapping with all):
#            If joint config covers all required hits:
#              Increment count for every occupied cell
#
#  This gives provably correct P(i,j | O_{1:t}) for all cells.
#
#  Feasibility by ship count:
#    1 ship  : trivial (≤180 placements)
#    2 ships : ≤28,800 combos → microseconds
#    3 ships : ≤4.6M combos → milliseconds with pruning
#    4 ships : ≤645M naive → 0.5-5s with aggressive pruning
#    5 ships : ~77B naive  → use approximate PDF (too slow)
#
#  Strategy:
#    - Always exact for ≤3 ships
#    - Exact for 4 ships if it finishes under TIME_BUDGET_MS
#    - Approximate for 5 ships (per-ship independent counting)
#
#  Key pruning techniques used:
#    1. Pre-filter: for each ship, only keep placements consistent
#       with current board state (no misses, valid cells)
#    2. Hit-coverage pruning: track which required hits are covered.
#       If the remaining ships cannot cover all uncovered required hits,
#       prune this branch immediately.
#    3. Conflict mask: maintain running bitmask of occupied cells.
#       New ship placement must not overlap (O(1) bitwise AND).
#    4. Time budget: if enumeration exceeds budget, fall back to
#       approximate PDF for the current call.
# ============================================================

import time
import numpy as np
from bitboard import ship_bits, BOARD, TOTAL, SHIPS

# Time budget for 4-ship exact enumeration (milliseconds)
TIME_BUDGET_MS = 80    # 80ms is imperceptible to any real-time use case

_FULL_MASK = (1 << TOTAL) - 1


# ── Pre-compute valid placements for one ship ────────────────
def _valid_placements_for_ship(length, blocked_bits, required_hit_bits,
                                current_combined=0):
    """
    Returns list of (bitmask, cells_covering_required_hits) for all
    valid placements of a ship of given length.

    blocked_bits      : cells where a ship CANNOT be placed (miss | excluded | resolved)
    required_hit_bits : hit cells that MUST be covered by some ship
    current_combined  : cells already occupied by previously placed ships
    """
    results = []
    unavailable = blocked_bits | current_combined

    for row in range(BOARD):
        for col in range(BOARD):
            for horiz in (True, False):
                b = ship_bits(row, col, length, horiz)
                if not b:
                    continue
                # Cannot overlap blocked cells or already-placed ships
                if b & unavailable:
                    continue
                # Every cell must be either unknown or a required hit
                # (can't place ship on a cell we know is empty via miss/excluded)
                if b & blocked_bits:
                    continue
                hits_covered = b & required_hit_bits
                results.append((b, hits_covered))

    return results


# ── Core exact enumeration ───────────────────────────────────
def compute_exact_heatmap(hit_bits, miss_bits, shots_bits, excluded_bits,
                           remaining_ship_lens, unsunk_hit_bits,
                           time_budget_ms=TIME_BUDGET_MS):
    """
    Compute exact marginal probability heatmap via joint enumeration.

    Returns:
        heatmap     : (10, 10) float32 — exact P(i,j | observations)
        exact       : bool — True if exact, False if fell back to approximate
        n_configs   : int — number of valid joint configurations found
    """
    blocked_bits = miss_bits | excluded_bits | (shots_bits & ~hit_bits)
    unknown_bits = (~shots_bits & ~excluded_bits) & _FULL_MASK

    # Required hits: unsunk hit cells that MUST be covered by remaining ships
    required_hit_bits = unsunk_hit_bits

    n_ships = len(remaining_ship_lens)

    # For 5 ships, use approximate immediately
    if n_ships >= 5:
        return _approximate_heatmap(blocked_bits, required_hit_bits,
                                    unknown_bits, remaining_ship_lens), False, 0

    # For 4 ships, try exact with time budget
    # For ≤3 ships, always exact
    t_start = time.perf_counter()

    # Pre-compute valid placements for each ship (ordered largest first for
    # better pruning — larger ships have fewer valid placements)
    sorted_lens = sorted(remaining_ship_lens, reverse=True)

    precomputed = []
    for length in sorted_lens:
        pls = _valid_placements_for_ship(length, blocked_bits, required_hit_bits)
        precomputed.append(pls)

    # Early exit: if any ship has zero valid placements, no valid configs exist
    for pls in precomputed:
        if not pls:
            hm = np.zeros((BOARD, BOARD), dtype=np.float32)
            return hm, True, 0

    # Count total cells to cover
    total_required_hits = bin(required_hit_bits).count('1')

    # ── Recursive joint enumeration with pruning ──────────────
    heatmap    = np.zeros(TOTAL, dtype=np.float32)
    n_configs  = [0]
    timed_out  = [False]

    def enumerate(ship_idx, combined_bits, hits_covered_bits):
        if timed_out[0]:
            return

        # Time budget check (only every 1000 calls to avoid overhead)
        if n_ships >= 4 and n_configs[0] % 1000 == 0:
            elapsed_ms = (time.perf_counter() - t_start) * 1000
            if elapsed_ms > time_budget_ms:
                timed_out[0] = True
                return

        if ship_idx == n_ships:
            # All ships placed — check all required hits are covered
            if hits_covered_bits == required_hit_bits:
                n_configs[0] += 1
                # This is a valid joint configuration — credit all cells
                tmp = combined_bits
                while tmp:
                    lsb = tmp & (-tmp)
                    heatmap[lsb.bit_length() - 1] += 1.0
                    tmp &= tmp - 1
            return

        # Pruning: can the remaining ships cover all uncovered required hits?
        uncovered = required_hit_bits & ~hits_covered_bits
        if uncovered:
            # Check if remaining ships (ship_idx onwards) can possibly cover
            # all uncovered hits. Conservative bound: each remaining ship can
            # cover at most min(length, popcount(uncovered)) hits.
            # If sum of these bounds < popcount(uncovered), prune.
            remaining_max_coverage = 0
            uncovered_count = bin(uncovered).count('1')
            for j in range(ship_idx, n_ships):
                remaining_max_coverage += min(sorted_lens[j], uncovered_count)
            if remaining_max_coverage < uncovered_count:
                return  # Cannot cover all required hits — prune

        for b, hits_cov in precomputed[ship_idx]:
            # Skip if overlaps already-placed ships
            if b & combined_bits:
                continue
            enumerate(ship_idx + 1,
                      combined_bits | b,
                      hits_covered_bits | hits_cov)

    enumerate(0, 0, 0)

    if timed_out[0]:
        # Fell back to approximate
        approx = _approximate_heatmap(blocked_bits, required_hit_bits,
                                       unknown_bits, remaining_ship_lens)
        return approx, False, n_configs[0]

    # Zero out shot/excluded cells
    for i in range(TOTAL):
        if (shots_bits | excluded_bits) & (1 << i):
            heatmap[i] = 0.0

    total = heatmap.sum()
    if total > 0:
        heatmap /= total

    return heatmap.reshape(BOARD, BOARD), True, n_configs[0]


# ── Approximate fallback (per-ship independent) ──────────────
def _approximate_heatmap(blocked_bits, required_hit_bits, unknown_bits,
                          remaining_ship_lens):
    """
    Fallback for 5-ship case or timeout.
    Same as original pdf_bot logic but inline here for speed.
    """
    heatmap = np.zeros(TOTAL, dtype=np.float32)
    available = unknown_bits | required_hit_bits

    for length in remaining_ship_lens:
        for row in range(BOARD):
            for col in range(BOARD):
                for horiz in (True, False):
                    b = ship_bits(row, col, length, horiz)
                    if not b:
                        continue
                    if b & blocked_bits:
                        continue
                    if b & ~available:
                        continue
                    hits_covered = b & required_hit_bits
                    weight = 1.0 + hits_covered.bit_count()  # simple boost
                    tmp = b
                    while tmp:
                        lsb = tmp & (-tmp)
                        heatmap[lsb.bit_length() - 1] += weight
                        tmp &= tmp - 1

    total = heatmap.sum()
    if total > 0:
        heatmap /= total
    return heatmap.reshape(BOARD, BOARD)


# ── Quick benchmark ──────────────────────────────────────────
if __name__ == "__main__":
    import time
    from bitboard import random_layout, BitGame

    print("Exact PDF benchmark across ship counts:\n")

    for target_ships in [5, 4, 3, 2, 1]:
        bits, placements = random_layout()
        game = BitGame(bits, placements)

        # Simulate until correct number of ships remain
        while len([p for p in placements]) > target_ships and not game.done:
            import random
            valid = game.valid_shots()
            if valid:
                r, c = random.choice(valid)
                game.shoot(r, c)

        remaining = [p[2] for p in placements][:target_ships]

        t0 = time.perf_counter()
        hm, exact, n = compute_exact_heatmap(
            game.hit_bits, game.miss_bits, game.shots_bits,
            game.excluded_bits, remaining, game.unsunk_hit_bits()
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000

        print(f"  {target_ships} ships: {n:>10,} configs | {elapsed_ms:.1f}ms | "
              f"exact={exact} | max_prob={hm.max():.4f}")
