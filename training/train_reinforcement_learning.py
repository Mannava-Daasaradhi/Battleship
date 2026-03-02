"""
=============================================================================
 train_reinforcement_learning.py — RL Pipeline
=============================================================================
Handles self-play, Double DQN Target syncs, and Prioritized Experience Replay.
"""

import os
import time
import random
import numpy as np
from collections import deque
import torch
import torch.nn.functional as F
from typing import Tuple, List, Optional

import settings
from core_logic.bitwise_board import BitGame, random_layout, BOARD
from training.dueling_dqn_resnet import build_model

class SumTree:
    """O(log N) data structure for Prioritized Experience Replay."""
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1, dtype=np.float64)
        self.data = [None] * capacity
        self.write_ptr = 0
        self.n_entries = 0

    def add(self, priority: float, data: tuple):
        idx = self.write_ptr + self.capacity - 1
        self.data[self.write_ptr] = data
        self.update(idx, priority)
        self.write_ptr = (self.write_ptr + 1) % self.capacity
        self.n_entries = min(self.n_entries + 1, self.capacity)

    def update(self, idx: int, priority: float):
        change = priority - self.tree[idx]
        self.tree[idx] = priority
        while idx != 0:
            idx = (idx - 1) // 2
            self.tree[idx] += change

    def get(self, s: float) -> Tuple[int, float, tuple]:
        idx = 0
        while True:
            left = 2 * idx + 1
            if left >= len(self.tree):
                break
            if s <= self.tree[left]:
                idx = left
            else:
                s -= self.tree[left]
                idx = left + 1
        return idx, self.tree[idx], self.data[idx - self.capacity + 1]

    @property
    def total(self) -> float:
        return self.tree[0]

class PrioritizedReplayBuffer:
    """Experience Replay with Importance Sampling corrections."""
    def __init__(self):
        self.tree = SumTree(settings.RL_REPLAY_BUFFER_SIZE)
        self.alpha = settings.RL_PER_ALPHA
        self.beta = settings.RL_PER_BETA_START
        self.beta_inc = (settings.RL_PER_BETA_END - settings.RL_PER_BETA_START) / settings.RL_TOTAL_EPISODES
        self.max_prio = 1.0

    def push(self, state, action, reward, next_state, done):
        data = (state, action, reward, next_state, done)
        self.tree.add(self.max_prio ** self.alpha, data)

    def sample(self, batch_size: int):
        if self.tree.n_entries < batch_size:
            return None

        batch, idxs, weights = [], [], []
        segment = self.tree.total / batch_size
        self.beta = min(settings.RL_PER_BETA_END, self.beta + self.beta_inc)

        for i in range(batch_size):
            s = random.uniform(segment * i, segment * (i + 1))
            idx, prio, data = self.tree.get(s)
            
            if data is None: continue
                
            prob = prio / self.tree.total
            weight = (prob * self.tree.n_entries) ** (-self.beta)
            
            batch.append(data)
            idxs.append(idx)
            weights.append(weight)

        max_w = max(weights)
        weights = [w / max_w for w in weights]

        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            torch.tensor(np.array(states), dtype=torch.float32),
            torch.tensor(np.array(actions), dtype=torch.long),
            torch.tensor(np.array(rewards), dtype=torch.float32),
            torch.tensor(np.array(next_states), dtype=torch.float32),
            torch.tensor(np.array(dones), dtype=torch.float32),
            idxs,
            torch.tensor(np.array(weights), dtype=torch.float32)
        )

    def update_priorities(self, idxs: List[int], td_errors: np.ndarray):
        for idx, err in zip(idxs, td_errors):
            prio = (abs(err) + settings.RL_PER_EPSILON) ** self.alpha
            self.max_prio = max(self.max_prio, prio)
            self.tree.update(idx, prio)