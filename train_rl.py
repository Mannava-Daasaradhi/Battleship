# ============================================================
#  train_rl.py  —  IMPROVED
#  RL self-play training with PDF bot warmup.
#
#  MAJOR IMPROVEMENTS over original:
#
#  1. TARGET NETWORK
#     A second "frozen" copy of the model is maintained.
#     Q-targets are computed using the target network, which is
#     synced to the online network every RL_TARGET_UPDATE_FREQ steps.
#     Without this, target values shift every update → instability.
#     This is the #1 fix that makes DQN actually converge.
#
#  2. DOUBLE DQN
#     Action selection uses online network; value evaluation uses
#     target network. Eliminates systematic Q-value overestimation:
#       a* = argmax_a Q_online(s', a)
#       target = r + γ · Q_target(s', a*)
#
#  3. PRIORITIZED EXPERIENCE REPLAY (PER)
#     Transitions with high TD error are sampled more often.
#     Uses Sum-Tree data structure for O(log N) sampling.
#     Importance Sampling weights correct for the sampling bias.
#
#  4. RICH 5-CHANNEL BOARD STATE
#     Uses BitGame.board_state_rich() when RL_USE_RICH_FEATURES=True.
#     Includes excluded cells and turn progress as explicit signals.
#
#  5. IMPROVED REWARD SHAPING
#     Rewards scale with ship size and game efficiency.
#     See REWARD DESIGN section below.
# ============================================================

import os
import json
import time
import signal
import random
import numpy as np
from collections import deque

import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler

import config
from bitboard import random_layout, BitGame, BOARD, TOTAL
from pdf_bot import PDFBot
from model import build_model

_stop_requested = False

def _handle_signal(sig, frame):
    global _stop_requested
    print("\n[RL] Stop requested — saving and exiting...")
    _stop_requested = True

signal.signal(signal.SIGINT,  _handle_signal)
signal.signal(signal.SIGTERM, _handle_signal)


# ── Sum-Tree for Prioritized Experience Replay ───────────────
class SumTree:
    """
    Binary tree where each leaf stores priority p_i.
    Internal nodes store sum of children.
    Allows O(log N) priority update and O(log N) stratified sampling.

    Used to implement PER: P(i) = p_i^α / Σ p_j^α
    """
    def __init__(self, capacity):
        self.capacity = capacity
        self.tree     = np.zeros(2 * capacity - 1, dtype=np.float64)
        self.data     = [None] * capacity
        self.n_entries = 0
        self.write_ptr = 0

    def _propagate(self, idx, change):
        parent = (idx - 1) // 2
        self.tree[parent] += change
        if parent != 0:
            self._propagate(parent, change)

    def _retrieve(self, idx, s):
        left  = 2 * idx + 1
        right = left + 1
        if left >= len(self.tree):
            return idx
        if s <= self.tree[left]:
            return self._retrieve(left, s)
        return self._retrieve(right, s - self.tree[left])

    @property
    def total(self):
        return self.tree[0]

    def add(self, priority, data):
        idx = self.write_ptr + self.capacity - 1
        self.data[self.write_ptr] = data
        self.update(idx, priority)
        self.write_ptr = (self.write_ptr + 1) % self.capacity
        self.n_entries = min(self.n_entries + 1, self.capacity)

    def update(self, idx, priority):
        change = priority - self.tree[idx]
        self.tree[idx] = priority
        self._propagate(idx, change)

    def get(self, s):
        idx      = self._retrieve(0, s)
        data_idx = idx - self.capacity + 1
        return idx, self.tree[idx], self.data[data_idx]

    def __len__(self):
        return self.n_entries


# ── Prioritized Replay Buffer ─────────────────────────────────
class PrioritizedReplayBuffer:
    """
    PER buffer using Sum-Tree.
    Priority of new transitions = max existing priority (to ensure
    every experience is trained on at least once).
    """
    def __init__(self, maxlen, alpha=0.6, beta_start=0.4,
                 beta_end=1.0, total_steps=3_000_000, eps=1e-5):
        self.tree       = SumTree(maxlen)
        self.alpha      = alpha       # priority exponent
        self.beta       = beta_start  # IS weight exponent (anneals to beta_end)
        self.beta_end   = beta_end
        self.beta_inc   = (beta_end - beta_start) / total_steps
        self.eps        = eps         # small constant to avoid zero priority
        self.max_prio   = 1.0         # tracks max priority seen

    def push(self, state, action, reward, next_state, done):
        data = (
            state.astype(np.float32),
            int(action),
            float(reward),
            next_state.astype(np.float32),
            bool(done),
        )
        priority = self.max_prio ** self.alpha
        self.tree.add(priority, data)

    def sample(self, n):
        batch   = []
        idxs    = []
        weights = []

        segment = self.tree.total / n
        self.beta = min(self.beta_end, self.beta + self.beta_inc)

        min_prob = (self.tree.tree[self.tree.capacity - 1 + np.argmin(
            self.tree.tree[self.tree.capacity - 1:self.tree.capacity - 1 + len(self.tree)]
        )] if len(self.tree) > 0 else 1.0)
        # Safer min prob calculation
        min_prob = max(1e-10, self.tree.total / max(len(self.tree), 1) * 0.001)

        for i in range(n):
            lo = segment * i
            hi = segment * (i + 1)
            s  = random.uniform(lo, hi)
            s  = min(s, self.tree.total - 1e-10)  # clip to valid range

            idx, prio, data = self.tree.get(s)
            if data is None:
                continue
            prob   = prio / self.tree.total
            weight = (prob * len(self.tree)) ** (-self.beta)
            weights.append(weight)
            idxs.append(idx)
            batch.append(data)

        if not batch:
            return None

        # Normalize weights
        max_w = max(weights)
        weights = [w / max_w for w in weights]

        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states),
            np.array(actions),
            np.array(rewards, dtype=np.float32),
            np.array(next_states),
            np.array(dones,   dtype=np.float32),
            idxs,
            np.array(weights, dtype=np.float32),
        )

    def update_priorities(self, idxs, td_errors):
        for idx, err in zip(idxs, td_errors):
            prio = (abs(err) + self.eps) ** self.alpha
            self.max_prio = max(self.max_prio, prio)
            self.tree.update(idx, prio)

    def __len__(self):
        return len(self.tree)


# ── Checkpoint helpers ───────────────────────────────────────
def save_checkpoint(model, target_model, optimizer, scaler, episode, stats):
    os.makedirs(config.CKPT_DIR, exist_ok=True)
    torch.save({
        'model_state':        model.state_dict(),
        'target_model_state': target_model.state_dict(),
        'optimizer_state':    optimizer.state_dict(),
        'scaler_state':       scaler.state_dict() if scaler else None,
    }, config.RL_MODEL_FILE)

    if episode % 500_000 == 0 and episode > 0:
        bk = config.RL_MODEL_FILE.replace('_latest.pt', f'_{episode:08d}.pt')
        torch.save({'model_state': model.state_dict()}, bk)

    with open(config.RL_TRAIN_FILE, 'w') as f:
        json.dump({'episode': episode, 'stats': stats}, f, indent=2)

    print(f"[RL] ✓ Saved at episode {episode:,}")


def load_checkpoint(model, target_model, optimizer, scaler):
    if not os.path.exists(config.RL_MODEL_FILE):
        print("[RL] No checkpoint — starting fresh.")
        return 0, {}

    ckpt = torch.load(config.RL_MODEL_FILE, map_location='cpu')
    model.load_state_dict(ckpt['model_state'])
    if 'target_model_state' in ckpt:
        target_model.load_state_dict(ckpt['target_model_state'])
    else:
        target_model.load_state_dict(ckpt['model_state'])
    optimizer.load_state_dict(ckpt['optimizer_state'])
    if scaler and ckpt.get('scaler_state'):
        scaler.load_state_dict(ckpt['scaler_state'])

    with open(config.RL_TRAIN_FILE) as f:
        state = json.load(f)

    print(f"[RL] Resumed from episode {state['episode']:,}")
    return state['episode'], state.get('stats', {})


# ── Board state helper ───────────────────────────────────────
def get_state(game: BitGame):
    """Return board state using rich features if configured."""
    if config.RL_USE_RICH_FEATURES:
        return game.board_state_rich()
    return game.board_state()


def get_in_channels():
    return 5 if config.RL_USE_RICH_FEATURES else config.RL_INPUT_CHANNELS


# ── Model inference ──────────────────────────────────────────
def model_shot(model, game: BitGame, device, epsilon=0.0):
    """Choose a shot using the RL model (ε-greedy)."""
    valid = game.valid_shots()
    if not valid:
        return None, None, None

    mask = np.zeros(TOTAL, dtype=bool)
    for r, c in valid:
        mask[r * BOARD + c] = True

    if random.random() < epsilon:
        r, c = random.choice(valid)
        return r, c, r * BOARD + c

    state = get_state(game)
    with torch.no_grad():
        t     = torch.tensor(state, dtype=torch.float32).unsqueeze(0).to(device)
        q_vals = model.logits(t).squeeze(0).cpu().numpy()

    # Mask invalid actions with large negative value
    q_vals[~mask] = -1e9
    action = int(np.argmax(q_vals))
    return action // BOARD, action % BOARD, action


# ── Improved reward function ─────────────────────────────────
def compute_reward(hit, sunk_len, done, turns):
    """
    REWARD DESIGN:
      MISS     → -0.1   (penalise wasted shot)
      HIT      → +1.0   (direct hit)
      SUNK     → +2.0 + 0.5 × ship_length  (larger ships worth more)
      WIN      → +10.0 - 0.04 × turns  (faster wins valued higher)

    The turn penalty in WIN reward creates gradient toward efficiency.
    Expected total reward for 35-shot win ≈ 10 - 0.04×35 = 8.6
    Expected total reward for 60-shot win ≈ 10 - 0.04×60 = 7.6
    This 1-point gap provides meaningful signal across training.
    """
    if done:
        return 10.0 - 0.04 * turns
    if sunk_len > 0:
        return 2.0 + 0.5 * sunk_len
    if hit:
        return 1.0
    return -0.1


# ── One episode ──────────────────────────────────────────────
def run_episode(model, device, epsilon):
    """
    Play one full game using ε-greedy policy against a random layout.
    Returns list of (state, action, reward, next_state, done).
    """
    bits, placements = random_layout()
    game = BitGame(bits, placements)
    experiences = []

    while not game.done and game.turns < TOTAL:
        state  = get_state(game)
        r, c, action = model_shot(model, game, device, epsilon)
        if action is None:
            break

        hit, sunk_len, done = game.shoot(r, c)
        reward     = compute_reward(hit, sunk_len, done, game.turns)
        next_state = get_state(game)

        experiences.append((state, action, reward, next_state, done))

    return experiences, game.turns


# ── Training step (Double DQN + PER) ─────────────────────────
def train_step(model, target_model, optimizer, scaler,
               replay_buffer: PrioritizedReplayBuffer, device, step_count):
    if len(replay_buffer) < config.RL_BATCH_SIZE:
        return None

    sample = replay_buffer.sample(config.RL_BATCH_SIZE)
    if sample is None:
        return None

    s, a, r, ns, d, idxs, weights = sample

    s_t  = torch.tensor(s,  dtype=torch.float32).to(device)
    ns_t = torch.tensor(ns, dtype=torch.float32).to(device)
    a_t  = torch.tensor(a,  dtype=torch.long).to(device)
    r_t  = torch.tensor(r,  dtype=torch.float32).to(device)
    d_t  = torch.tensor(d,  dtype=torch.float32).to(device)
    w_t  = torch.tensor(weights, dtype=torch.float32).to(device)

    def compute_loss():
        # Online network: current Q-values
        q_curr = model.logits(s_t).gather(1, a_t.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            if config.RL_DOUBLE_DQN:
                # Double DQN: online selects action, target evaluates it
                next_actions = model.logits(ns_t).argmax(dim=1, keepdim=True)
                q_next       = target_model.logits(ns_t).gather(1, next_actions).squeeze(1)
            else:
                q_next = target_model.logits(ns_t).max(dim=1)[0]

            target = r_t + config.RL_GAMMA * q_next * (1 - d_t)

        td_errors = (q_curr - target).detach().abs().cpu().numpy()
        # PER importance sampling weighted loss
        loss = (w_t * F.smooth_l1_loss(q_curr, target.detach(), reduction='none')).mean()
        return loss, td_errors

    if config.RL_MIXED_PRECISION and scaler is not None:
        with autocast():
            loss, td_errors = compute_loss()
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
    else:
        loss, td_errors = compute_loss()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    # Update PER priorities
    replay_buffer.update_priorities(idxs, td_errors)

    # Sync target network periodically
    if step_count % config.RL_TARGET_UPDATE_FREQ == 0:
        target_model.load_state_dict(model.state_dict())

    return loss.item()


# ── Main training function ───────────────────────────────────
def train_rl():
    global _stop_requested

    os.makedirs(config.CKPT_DIR, exist_ok=True)
    os.makedirs(config.LOG_DIR,  exist_ok=True)

    device = torch.device(config.DEVICE if torch.cuda.is_available() else "cpu")
    print(f"[RL] Device: {device}")
    if device.type == 'cuda':
        print(f"[RL] GPU   : {torch.cuda.get_device_name(0)}")
        vram = torch.cuda.get_device_properties(0).total_memory / 1e9
        print(f"[RL] VRAM  : {vram:.1f} GB")

    in_ch  = get_in_channels()
    model  = build_model(device, in_channels=in_ch)
    # Target network: same architecture, weights synced periodically
    target_model = build_model(device, in_channels=in_ch)
    target_model.load_state_dict(model.state_dict())
    target_model.eval()
    for p in target_model.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.Adam(model.parameters(), lr=config.RL_LEARNING_RATE,
                                 weight_decay=1e-5)
    # Learning rate scheduler: cosine annealing over full training
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config.RL_TOTAL_EPISODES, eta_min=1e-6
    )
    scaler = GradScaler() if (config.RL_MIXED_PRECISION and device.type == 'cuda') else None

    start_ep, stats = load_checkpoint(model, target_model, optimizer, scaler)

    replay_buffer = PrioritizedReplayBuffer(
        maxlen      = config.RL_REPLAY_BUFFER_SIZE,
        alpha       = config.RL_PER_ALPHA,
        beta_start  = config.RL_PER_BETA_START,
        beta_end    = config.RL_PER_BETA_END,
        total_steps = config.RL_TOTAL_EPISODES,
        eps         = config.RL_PER_EPSILON,
    )

    recent_turns  = deque(maxlen=1000)
    recent_losses = deque(maxlen=1000)
    step_count    = start_ep  # global step counter for target sync

    def get_epsilon(ep):
        """Linear decay: 1.0 → 0.05 over first 300K episodes."""
        return max(0.05, 1.0 - (ep / 300_000) * 0.95)

    mode = "WARMUP" if start_ep < config.RL_WARMUP_EPISODES else "SELF-PLAY"
    print(f"\n[RL] ═══ IMPROVED Training ({mode}) ═══")
    print(f"[RL] Improvements: Target Network + Double DQN + PER + Dueling DQN")
    print(f"[RL] Input channels : {in_ch} ({'rich' if in_ch == 5 else 'legacy'})")
    print(f"[RL] Episodes   : {start_ep:,} → {config.RL_TOTAL_EPISODES:,}")
    print(f"[RL] Target sync: every {config.RL_TARGET_UPDATE_FREQ:,} steps")
    print(f"[RL] Double DQN : {config.RL_DOUBLE_DQN}")
    print(f"[RL] PER alpha  : {config.RL_PER_ALPHA}")
    print(f"[RL] Ctrl+C saves and exits\n")

    log_path     = os.path.join(config.LOG_DIR, "rl_log.csv")
    write_header = not os.path.exists(log_path) or start_ep == 0

    with open(log_path, 'a') as log:
        if write_header:
            log.write("episode,mode,avg_turns,avg_loss,epsilon,ep_per_sec,lr\n")

        t_start    = time.time()
        t_last_log = t_start
        episode    = start_ep

        for episode in range(start_ep, config.RL_TOTAL_EPISODES):
            if _stop_requested:
                break

            eps       = get_epsilon(episode)
            in_warmup = episode < config.RL_WARMUP_EPISODES

            experiences, turns = run_episode(model, device, eps)
            recent_turns.append(turns)
            step_count += 1

            for exp in experiences:
                replay_buffer.push(*exp)

            loss = train_step(model, target_model, optimizer, scaler,
                              replay_buffer, device, step_count)
            if loss is not None:
                recent_losses.append(loss)

            scheduler.step()

            if (episode + 1) % config.RL_LOG_EVERY == 0:
                now     = time.time()
                elapsed = now - t_last_log
                eps_s   = config.RL_LOG_EVERY / elapsed
                t_last_log = now

                avg_t = np.mean(recent_turns)  if recent_turns  else 0
                avg_l = np.mean(recent_losses) if recent_losses else 0
                remain_h = (config.RL_TOTAL_EPISODES - episode) / eps_s / 3600
                lr    = optimizer.param_groups[0]['lr']
                phase = "WARM" if in_warmup else "PLAY"

                print(f"[{phase}] ep {episode+1:>8,} | ε={eps:.3f} | "
                      f"turns={avg_t:.1f} | loss={avg_l:.4f} | "
                      f"buf={len(replay_buffer):>6,} | "
                      f"β={replay_buffer.beta:.3f} | "
                      f"{eps_s:.0f}/s | ETA {remain_h:.1f}h")

                log.write(f"{episode+1},{phase},{avg_t:.2f},"
                          f"{avg_l:.6f},{eps:.4f},{eps_s:.1f},{lr:.2e}\n")
                log.flush()

            if (episode + 1) % config.RL_SAVE_EVERY == 0:
                save_checkpoint(model, target_model, optimizer, scaler,
                                episode + 1, {
                    'avg_turns': float(np.mean(recent_turns)) if recent_turns else 0,
                    'step_count': step_count,
                })

        # Final save
        save_checkpoint(model, target_model, optimizer, scaler, episode + 1, {
            'avg_turns': float(np.mean(recent_turns)) if recent_turns else 0,
            'step_count': step_count,
        })

    elapsed_total = time.time() - t_start
    print(f"\n[RL] Done! {episode+1:,} episodes in {elapsed_total/3600:.2f}h")
    if _stop_requested:
        print("[RL] Stopped early. Re-run: python run.py train_rl")


if __name__ == "__main__":
    train_rl()
