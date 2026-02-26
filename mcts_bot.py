# ============================================================
#  mcts_bot.py
#  Monte Carlo Tree Search for Battleship via POMCP.
#
#  WHY MCTS OVER LOOKAHEAD:
#  ─────────────────────────
#  One-step lookahead minimizes expected configs after 1 shot.
#  MCTS plans N shots ahead, which matters when:
#    - A sequence of shots synergistically reduces uncertainty
#      faster than any single optimal shot
#    - There's a tradeoff between "best now" vs "best in 3 turns"
#
#  For Battleship specifically, MCTS helps most in TARGET mode:
#  knowing a ship exists somewhere in a cluster, the optimal
#  sequence of shots to locate and sink it efficiently.
#
#  ALGORITHM: POMCP (Silver & Veness, 2010)
#  ─────────────────────────────────────────
#  Because the game is partially observable (hidden layout),
#  we maintain a BELIEF STATE — a set of sampled configurations
#  consistent with current observations.
#
#  At each MCTS iteration:
#    1. SAMPLE: draw configuration C from belief state
#    2. SELECT: traverse tree using UCT until a leaf
#    3. EXPAND: add new child node
#    4. ROLLOUT: play out the game using PDF bot from leaf
#    5. BACKPROPAGATE: update Q(s,a) along path
#
#  After N_ITERATIONS, select action with highest Q(root, a).
#
#  UCT FORMULA:
#    UCT(s, a) = Q(s, a) + C_UCT × sqrt(ln(N(s)) / N(s, a))
#    Q(s,a) = -E[remaining turns from s after action a]
#             (negative because we minimize turns)
#
#  BELIEF STATE SAMPLING:
#  ───────────────────────
#  We maintain a particle filter: a set of K sampled layouts
#  consistent with all observations so far.
#  - Initially: K random valid layouts
#  - After each shot: filter out inconsistent layouts, resample
#    to maintain K particles
#
#  EFFICIENCY NOTES:
#  ─────────────────
#  - Tree is rebuilt from scratch each turn (no tree reuse
#    because belief state changes after each shot)
#  - Default rollout policy: PDF bot (near-optimal, fast)
#  - MCTS iterations: 200 (tunable, ~100ms total per turn)
#  - Belief particles: 50 configurations
# ============================================================

import time
import math
import random
import numpy as np
from collections import defaultdict

from bitboard import random_layout, BitGame, ship_bits, BOARD, TOTAL

# ── MCTS hyperparameters ─────────────────────────────────────
N_MCTS_ITERATIONS  = 200     # tree iterations per shot
N_PARTICLES        = 50      # belief state particles
C_UCT              = 1.41    # exploration constant (√2 is theoretically motivated)
MAX_ROLLOUT_TURNS  = 100     # safety cap per rollout
MCTS_TIME_BUDGET_MS = 150    # hard wall: never exceed this per turn

_FULL_MASK = (1 << TOTAL) - 1


# ── Belief state (particle filter) ───────────────────────────
class BeliefState:
    """
    Maintains a set of sampled ship configurations consistent with
    all observations so far (hit/miss pattern).

    Each particle = (layout_bits, ship_placements) tuple.
    """

    def __init__(self, n_particles=N_PARTICLES):
        self.particles    = []
        self.n_particles  = n_particles
        self.observations = []   # list of (row, col, result: bool)

    def initialize(self):
        """Sample initial particles uniformly from all valid layouts."""
        self.particles = []
        attempts = 0
        while len(self.particles) < self.n_particles and attempts < 10_000:
            bits, placements = random_layout()
            self.particles.append((bits, placements))
            attempts += 1

    def update(self, row, col, hit):
        """
        After shooting (row, col) with result hit/miss,
        filter particles and resample to maintain count.
        """
        self.observations.append((row, col, hit))
        bit = 1 << (row * BOARD + col)

        # Keep only consistent particles
        consistent = []
        for bits, placements in self.particles:
            if hit:
                if bits & bit:   # layout has ship at (row,col) ✓
                    consistent.append((bits, placements))
            else:
                if not (bits & bit):  # layout has no ship at (row,col) ✓
                    consistent.append((bits, placements))

        # Resample if too few consistent particles remain
        if len(consistent) < self.n_particles // 4:
            # Need to generate fresh particles consistent with all observations
            consistent = self._resample_all()

        # Upsample back to n_particles if needed
        while len(consistent) < self.n_particles and consistent:
            consistent.append(random.choice(consistent))

        self.particles = consistent[:self.n_particles]

    def _resample_all(self, max_attempts=50_000):
        """Generate particles consistent with ALL observations so far."""
        consistent = []
        obs_list   = self.observations
        attempts   = 0

        while len(consistent) < self.n_particles and attempts < max_attempts:
            attempts += 1
            bits, placements = random_layout()
            valid = True
            for row, col, hit in obs_list:
                b = 1 << (row * BOARD + col)
                if hit and not (bits & b):
                    valid = False; break
                if not hit and (bits & b):
                    valid = False; break
            if valid:
                consistent.append((bits, placements))

        return consistent

    def sample(self):
        """Draw one particle uniformly at random."""
        if not self.particles:
            return random_layout()
        return random.choice(self.particles)


# ── UCT Node ─────────────────────────────────────────────────
class MCTSNode:
    """
    Node in the MCTS tree.
    State = frozenset of shots fired so far (observation history).
    We don't store the full board state because it's determined
    by the observation history + sampled configuration.
    """

    __slots__ = ['parent', 'action', 'children', 'visits',
                 'total_reward', 'untried_actions']

    def __init__(self, parent, action, valid_actions):
        self.parent         = parent
        self.action         = action      # (row, col) that led here
        self.children       = {}          # action → MCTSNode
        self.visits         = 0
        self.total_reward   = 0.0
        self.untried_actions = list(valid_actions)
        random.shuffle(self.untried_actions)

    def uct_value(self, c_uct=C_UCT):
        if self.visits == 0:
            return float('inf')
        exploit = self.total_reward / self.visits
        explore = c_uct * math.sqrt(math.log(self.parent.visits) / self.visits)
        return exploit + explore

    def best_child(self):
        return max(self.children.values(), key=lambda n: n.uct_value())

    def best_action(self):
        """After search, return action with highest Q (most visits)."""
        return max(self.children, key=lambda a: self.children[a].visits)

    def is_fully_expanded(self, all_actions):
        return len(self.children) == len(all_actions)

    def is_terminal(self):
        return not self.untried_actions and not self.children


# ── PDF bot rollout (fast, near-optimal) ─────────────────────
def _pdf_rollout(game: BitGame, ship_placements):
    """
    Complete the game from the current state using the improved PDF bot.
    Returns total turns taken to win.
    """
    # Import here to avoid circular import
    from pdf_bot import PDFBot

    # Reconstruct a new PDFBot starting from the current game state
    # We need to know which ships are still alive
    from bitboard import ship_bits as sb
    alive_lens = []
    for row, col, length, horiz in ship_placements:
        b = sb(row, col, length, horiz)
        if game.alive_bits & b:
            alive_lens.append(length)

    # Create a fresh bot but fast-forward its state
    # (simpler: create fresh game with same layout, replay shots, then continue)
    bits = game.full_bits
    new_game = BitGame(bits, ship_placements)

    # Replay all shots made so far
    for i in range(TOTAL):
        b = 1 << i
        if game.shots_bits & b:
            r, c = divmod(i, BOARD)
            new_game.shoot(r, c)

    # Now run PDF bot to completion from this state
    bot = PDFBot.__new__(PDFBot)
    bot.game           = new_game
    bot.ship_placements = ship_placements
    bot.unsunk_lengths  = alive_lens[:]

    while not bot.game.done and bot.game.turns < TOTAL:
        bot.step()

    return bot.game.turns


# ── MCTS main loop ────────────────────────────────────────────
class MCTSBot:
    """
    MCTS-based Battleship attacker using POMCP.

    Usage:
        bot = MCTSBot()
        bot.start_game()
        while not done:
            row, col = bot.select_action()
            result   = game.shoot(row, col)
            bot.update(row, col, result)
    """

    def __init__(self, n_iterations=N_MCTS_ITERATIONS,
                 n_particles=N_PARTICLES, time_budget_ms=MCTS_TIME_BUDGET_MS):
        self.n_iterations    = n_iterations
        self.time_budget_ms  = time_budget_ms
        self.belief          = BeliefState(n_particles)
        self.shots_made      = set()
        self.hit_bits        = 0
        self.miss_bits       = 0

    def start_game(self):
        """Initialize belief state for a new game."""
        self.belief.initialize()
        self.shots_made = set()
        self.hit_bits   = 0
        self.miss_bits  = 0

    def update(self, row, col, hit):
        """Call after each shot with the result."""
        self.shots_made.add((row, col))
        if hit:
            self.hit_bits  |= (1 << (row * BOARD + col))
        else:
            self.miss_bits |= (1 << (row * BOARD + col))
        self.belief.update(row, col, hit)

    def _valid_actions(self):
        """All cells not yet shot."""
        actions = []
        for i in range(TOTAL):
            r, c = divmod(i, BOARD)
            if (r, c) not in self.shots_made:
                actions.append((r, c))
        return actions

    def select_action(self):
        """
        Run MCTS and return the best action (row, col).
        """
        valid_actions = self._valid_actions()

        if not valid_actions:
            return None

        # If only 1 action available, return it immediately
        if len(valid_actions) == 1:
            return valid_actions[0]

        # Use PDF bot for fast selection when few ships or many shots taken
        shots_taken = len(self.shots_made)
        if shots_taken < 5:
            # Early game: PDF bot is sufficient, MCTS overhead not worth it
            return self._pdf_select(valid_actions)

        # Run MCTS
        root = MCTSNode(parent=None, action=None, valid_actions=valid_actions)
        root.visits = 1  # avoid log(0)

        t_start = time.perf_counter()

        for iteration in range(self.n_iterations):
            elapsed = (time.perf_counter() - t_start) * 1000
            if elapsed > self.time_budget_ms:
                break

            # 1. SAMPLE: draw a configuration from belief state
            bits, placements = self.belief.sample()

            # 2-4. SELECT → EXPAND → ROLLOUT
            reward = self._simulate(root, bits, placements, valid_actions)

            # Backpropagation happens inside _simulate

        if not root.children:
            return self._pdf_select(valid_actions)

        return root.best_action()

    def _simulate(self, node, config_bits, ship_placements, valid_actions):
        """
        One MCTS simulation: SELECT → EXPAND → ROLLOUT → BACKPROPAGATE.
        Returns negative turns (reward to maximize = minimize turns).
        """
        path  = [node]
        game  = BitGame(config_bits, ship_placements)

        # Replay shots made so far
        for r, c in self.shots_made:
            game.shoot(r, c)

        current = node

        # SELECT: traverse tree until unexpanded node or terminal
        while (not current.untried_actions and current.children
               and not game.done and game.turns < MAX_ROLLOUT_TURNS):
            action = current.best_child().action
            r, c   = action
            game.shoot(r, c)
            current = current.children[action]
            path.append(current)

        if game.done:
            reward = -game.turns
            self._backprop(path, reward)
            return reward

        # EXPAND: try an untried action
        if current.untried_actions and not game.done:
            action = current.untried_actions.pop()
            r, c   = action
            game.shoot(r, c)

            remaining_valid = [(row, col) for row, col in valid_actions
                               if (row, col) not in self.shots_made
                               and not ((row == r) and (col == c))]
            child = MCTSNode(parent=current, action=action,
                             valid_actions=remaining_valid)
            current.children[action] = child
            path.append(child)
            current = child

        # ROLLOUT: use PDF bot to complete the game
        if not game.done and game.turns < MAX_ROLLOUT_TURNS:
            final_turns = _pdf_rollout(game, ship_placements)
        else:
            final_turns = game.turns

        reward = -final_turns   # maximize = minimize turns
        self._backprop(path, reward)
        return reward

    def _backprop(self, path, reward):
        for node in path:
            node.visits      += 1
            node.total_reward += reward

    def _pdf_select(self, valid_actions):
        """
        Fallback: use the improved PDF bot's selection logic.
        """
        from pdf_bot import compute_heatmap, compute_parity_mask
        from bitboard import SHIPS

        shots_bits = sum(1 << (r * BOARD + c) for r, c in self.shots_made)
        hm = compute_heatmap(
            hit_bits            = self.hit_bits,
            miss_bits           = self.miss_bits,
            shots_bits          = shots_bits,
            excluded_bits       = 0,
            remaining_ship_lens = list(SHIPS),
            unsunk_hit_bits     = self.hit_bits,
        )
        hm += np.random.uniform(0, 1e-8, hm.shape)
        idx = int(hm.argmax())
        return divmod(idx, BOARD)

    def play_full_game(self, layout_bits, ship_placements):
        """
        Play a complete game against a given layout.
        Returns total turns taken.
        """
        self.start_game()
        game = BitGame(layout_bits, ship_placements)

        while not game.done and game.turns < TOTAL:
            action = self.select_action()
            if action is None:
                break
            r, c = action
            hit, sunk_len, done = game.shoot(r, c)
            self.update(r, c, hit)

        return game.turns


# ── Quick benchmark ──────────────────────────────────────────
if __name__ == "__main__":
    from pdf_bot import score_layout_pdf
    import numpy as np

    print("Comparing PDF bot vs MCTS bot on 5 random layouts (20 games each)...\n")

    pdf_scores  = []
    mcts_scores = []

    for i in range(5):
        bits, placements = random_layout()

        # PDF bot baseline
        pdf_avg = score_layout_pdf(bits, placements, n_games=20)
        pdf_scores.append(pdf_avg)

        # MCTS bot
        mcts_turns = []
        for _ in range(20):
            bot   = MCTSBot(n_iterations=100, time_budget_ms=100)
            turns = bot.play_full_game(bits, placements)
            mcts_turns.append(turns)
        mcts_avg = np.mean(mcts_turns)
        mcts_scores.append(mcts_avg)

        print(f"Layout {i+1}: PDF={pdf_avg:.1f} shots | MCTS={mcts_avg:.1f} shots | "
              f"MCTS gain={pdf_avg-mcts_avg:+.1f}")

    print(f"\nOverall: PDF={np.mean(pdf_scores):.1f} | MCTS={np.mean(mcts_scores):.1f} | "
          f"gain={np.mean(pdf_scores)-np.mean(mcts_scores):+.1f} shots")
