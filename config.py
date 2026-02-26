# ============================================================
#  config.py  —  Master config for the Hybrid Battleship AI
#  IMPROVED: All missing constants added, DQN hyperparams upgraded
# ============================================================

import os

# ── Paths ────────────────────────────────────────────────────
BASE_DIR         = os.path.dirname(os.path.abspath(__file__))
DATA_DIR         = os.path.join(BASE_DIR, "data")
CKPT_DIR         = os.path.join(BASE_DIR, "checkpoints")
LOG_DIR          = os.path.join(BASE_DIR, "logs")
TOP_DIR          = os.path.join(BASE_DIR, "top_layouts")

# GA checkpoints
GA_CKPT_FILE     = os.path.join(CKPT_DIR, "ga_state.json")
GA_POP_FILE      = os.path.join(CKPT_DIR, "ga_population.npy")
GA_SCORES_FILE   = os.path.join(CKPT_DIR, "ga_scores.npy")

# RL checkpoints
RL_MODEL_FILE    = os.path.join(CKPT_DIR, "rl_model_latest.pt")
RL_TRAIN_FILE    = os.path.join(CKPT_DIR, "rl_train_state.json")

# train.py aliases (fixes missing config references)
MODEL_FILE       = RL_MODEL_FILE
TRAIN_CKPT_FILE  = os.path.join(CKPT_DIR, "train_state.json")

# Final outputs
TOP_LAYOUTS_FILE  = os.path.join(TOP_DIR, "top_10000.npy")
TOP_SCORES_FILE   = os.path.join(TOP_DIR, "top_10000_scores.npy")
TOP_META_FILE     = os.path.join(TOP_DIR, "top_10000_meta.json")

# Layout generator outputs (fixes missing config references in layout_generator.py)
LAYOUTS_FILE      = os.path.join(DATA_DIR, "layouts.bin")
BYTES_PER_LAYOUT  = 13          # ceil(100 / 8) = 13 bytes packed
GEN_CHUNK_SIZE    = 100_000     # flush to disk every N layouts

# Score.py constants (fixes missing config references)
SCORE_CKPT_FILE   = os.path.join(CKPT_DIR, "score_state.json")
SCORE_BATCH_SIZE  = 1_000       # layouts per scoring batch
ROUND1_SAMPLE     = 5_000_000   # random layouts sampled in round 1
ROUND1_GAMES      = 20
ROUND1_KEEP       = 500_000
ROUND2_GAMES      = 100
ROUND2_KEEP       = 50_000
ROUND3_GAMES      = 500
ROUND3_KEEP       = 10_000

# ── Board & Fleet ────────────────────────────────────────────
BOARD_SIZE       = 10
SHIPS            = [5, 4, 3, 3, 2]   # carrier, battleship, cruiser, sub, destroyer

# ── ═══════════════════════════════════════════════════════ ──
#    PHASE 1: GENETIC ALGORITHM  (CPU)
# ── ═══════════════════════════════════════════════════════ ──

GA_POPULATION    = 3000
GA_GENERATIONS   = 100
GA_FITNESS_GAMES = 30
GA_ELITE_FRAC    = 0.10
GA_SELECT_FRAC   = 0.50
GA_MUTATE_PROB   = 0.15
GA_CROSSOVER_MAX_RETRIES = 30
GA_SAVE_EVERY    = 10
GA_WORKERS       = 6

# ── ═══════════════════════════════════════════════════════ ──
#    PHASE 2: RL TRAINING  (GPU)
# ── ═══════════════════════════════════════════════════════ ──

RL_TOTAL_EPISODES     = 3_000_000
RL_WARMUP_EPISODES    = 200_000
RL_BATCH_SIZE         = 256
RL_REPLAY_BUFFER_SIZE = 100_000       # IMPROVED: doubled from 50K
RL_LEARNING_RATE      = 1e-4
RL_GAMMA              = 0.99
RL_SAVE_EVERY         = 50_000
RL_LOG_EVERY          = 1_000
RL_MIXED_PRECISION    = True

# Double DQN / Target Network (NEW)
RL_TARGET_UPDATE_FREQ = 1_000         # sync target net every N steps
RL_DOUBLE_DQN         = True          # use Double DQN for less overestimation

# Prioritized Experience Replay (NEW)
RL_PER_ALPHA          = 0.6           # how much prioritization (0=uniform, 1=full)
RL_PER_BETA_START     = 0.4           # IS correction start value
RL_PER_BETA_END       = 1.0           # IS correction end value (anneal to 1)
RL_PER_EPSILON        = 1e-5          # small constant to avoid zero priority

# train.py aliases (fixes missing config references)
BATCH_SIZE            = RL_BATCH_SIZE
TOTAL_EPISODES        = RL_TOTAL_EPISODES
GAMMA                 = RL_GAMMA
MIXED_PRECISION       = RL_MIXED_PRECISION
REPLAY_BUFFER_SIZE    = RL_REPLAY_BUFFER_SIZE
LOG_EVERY             = RL_LOG_EVERY
SAVE_EVERY            = RL_SAVE_EVERY
LEARNING_RATE         = RL_LEARNING_RATE

# CNN architecture — Dueling DQN (IMPROVED)
RL_CONV_CHANNELS      = [32, 64, 128]   # IMPROVED: 3rd layer doubled
RL_FC_DIMS            = [512, 256]
RL_INPUT_CHANNELS     = 5              # IMPROVED: hit/miss/unknown + hit_count + turn_norm
# (legacy kept at 3 for quick runs; set to 5 to use richer features)
RL_USE_RICH_FEATURES  = True           # set False for original 3-channel input

# ── ═══════════════════════════════════════════════════════ ══
#    PHASE 3: DUAL VALIDATION  (CPU + GPU)
# ── ═══════════════════════════════════════════════════════ ══

VAL_PDF_GAMES    = 500
VAL_RL_GAMES     = 200
VAL_PDF_WEIGHT   = 0.65
VAL_RL_WEIGHT    = 0.35
VAL_BATCH_SIZE   = 256
VAL_WORKERS      = 4

# ── Hardware ─────────────────────────────────────────────────
DEVICE           = "cuda"

# ── Scoring semantics ────────────────────────────────────────
# "score" always = avg shots the attacker needed to win
# Higher score = layout survived longer = BETTER layout

# ── PDF Bot tuning (NEW) ─────────────────────────────────────
PDF_PARITY_BONUS       = 1.0   # additive weight to parity cells in hunt mode
PDF_DIRECTIONAL_BETA   = 2.0   # multiplicative boost along confirmed hit axis
PDF_USE_ADJACENCY_EXCL = True  # exclude cells adjacent to sunk ships (always correct)
