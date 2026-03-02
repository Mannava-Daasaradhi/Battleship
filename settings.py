"""
=============================================================================
 settings.py — Master Configuration for the Hybrid Battleship AI
=============================================================================
Centralized hyperparameters, file paths, and system toggles.
Fully upgraded with strict constants for Phase 1 (GA) to Phase 3 (Eval).
"""

import os
from pathlib import Path

# ── Directories ─────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CKPT_DIR = BASE_DIR / "checkpoints"
LOG_DIR  = BASE_DIR / "logs"
TOP_DIR  = BASE_DIR / "top_layouts"

# Ensure directories exist
for _dir in [DATA_DIR, CKPT_DIR, LOG_DIR, TOP_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)

# ── File Paths ──────────────────────────────────────────────────────────────
# GA
GA_CKPT_FILE     = CKPT_DIR / "ga_state.json"
GA_POP_FILE      = CKPT_DIR / "ga_population.npy"
GA_SCORES_FILE   = CKPT_DIR / "ga_scores.npy"

# RL
RL_MODEL_FILE    = CKPT_DIR / "rl_model_latest.pt"
RL_TRAIN_FILE    = CKPT_DIR / "rl_train_state.json"
MODEL_FILE       = RL_MODEL_FILE                   # Alias for backwards compatibility
TRAIN_CKPT_FILE  = CKPT_DIR / "train_state.json"   # Alias

# Output & Scoring
TOP_LAYOUTS_FILE = TOP_DIR / "top_10000.npy"
TOP_SCORES_FILE  = TOP_DIR / "top_10000_scores.npy"
TOP_META_FILE    = TOP_DIR / "top_10000_meta.json"
SCORE_CKPT_FILE  = CKPT_DIR / "score_state.json"
LAYOUTS_FILE     = DATA_DIR / "layouts.bin"

# ── Core Game Mechanics ─────────────────────────────────────────────────────
BOARD_SIZE       = 10
SHIPS            = (5, 4, 3, 3, 2)  # Carrier, Battleship, Cruiser, Sub, Destroyer
BYTES_PER_LAYOUT = 13               # ceil(100 / 8) = 13 bytes packed

# ── Phase 1: Genetic Algorithm (CPU) ────────────────────────────────────────
GA_POPULATION            = 3000
GA_GENERATIONS           = 100
GA_FITNESS_GAMES         = 30
GA_ELITE_FRAC            = 0.10
GA_SELECT_FRAC           = 0.50
GA_MUTATE_PROB           = 0.15
GA_CROSSOVER_MAX_RETRIES = 30
GA_SAVE_EVERY            = 10
GA_WORKERS               = 6

# ── Phase 2: Reinforcement Learning (GPU) ───────────────────────────────────
RL_TOTAL_EPISODES     = 3_000_000
RL_WARMUP_EPISODES    = 200_000
RL_BATCH_SIZE         = 256
RL_REPLAY_BUFFER_SIZE = 100_000
RL_LEARNING_RATE      = 1e-4
RL_GAMMA              = 0.99
RL_SAVE_EVERY         = 50_000
RL_LOG_EVERY          = 1_000
RL_MIXED_PRECISION    = True

# Dueling DQN & Target Network
RL_DOUBLE_DQN         = True
RL_TARGET_UPDATE_FREQ = 1_000

# Prioritized Experience Replay (PER)
RL_PER_ALPHA          = 0.6    # Prioritization factor
RL_PER_BETA_START     = 0.4    # IS correction start
RL_PER_BETA_END       = 1.0    # IS correction end
RL_PER_EPSILON        = 1e-5   # Zero-priority avoidance

# Architecture
RL_CONV_CHANNELS      = [32, 64, 128]
RL_FC_DIMS            = [512, 256]
RL_INPUT_CHANNELS     = 5      # 5-Channel Rich State
RL_USE_RICH_FEATURES  = True

# Backwards compatible aliases for older modules
BATCH_SIZE         = RL_BATCH_SIZE
TOTAL_EPISODES     = RL_TOTAL_EPISODES
GAMMA              = RL_GAMMA
MIXED_PRECISION    = RL_MIXED_PRECISION
REPLAY_BUFFER_SIZE = RL_REPLAY_BUFFER_SIZE
LOG_EVERY          = RL_LOG_EVERY
SAVE_EVERY         = RL_SAVE_EVERY
LEARNING_RATE      = RL_LEARNING_RATE

# ── Phase 3: Validation (CPU + GPU) ─────────────────────────────────────────
VAL_PDF_GAMES  = 500
VAL_RL_GAMES   = 200
VAL_PDF_WEIGHT = 0.65
VAL_RL_WEIGHT  = 0.35
VAL_BATCH_SIZE = 256
VAL_WORKERS    = 4

# ── Attacker Hyperparameters ────────────────────────────────────────────────
PDF_PARITY_BONUS       = 1.0   # Additive weight to parity cells in hunt mode
PDF_DIRECTIONAL_BETA   = 2.0   # Multiplicative boost along confirmed hit axis
PDF_USE_ADJACENCY_EXCL = True  # Exclude cells adjacent to sunk ships

DEVICE = "cuda"