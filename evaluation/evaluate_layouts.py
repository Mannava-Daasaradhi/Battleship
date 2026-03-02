"""
=============================================================================
 evaluate_layouts.py — Dual-Validation Engine
=============================================================================
Scores the genetically evolved layouts against both the Probabilistic 
Attacker and the Dueling DQN to find the absolute hardest configurations.
"""

import os
import torch
import numpy as np
from multiprocessing import Pool
from typing import Tuple, List
from tqdm import tqdm

import settings
from core_logic.bitwise_board import BitGame, random_layout
from agents.probabilistic_attacker import ProbabilisticAttacker
from core_logic.battleship_environment import score_layouts_batch
from training.dueling_dqn_resnet import build_model

def pdf_worker(layout_bits: int, placements: List[tuple], n_games: int) -> float:
    """Worker function to simulate games against the PDF Bot."""
    attacker = ProbabilisticAttacker()
    total_turns = 0
    
    for _ in range(n_games):
        game = BitGame(layout_bits, placements)
        unsunk_ships = list(settings.SHIPS)
        
        while not game.done:
            r, c = attacker.get_optimal_shot(game, unsunk_ships)
            is_hit, sunk_len, is_done = game.shoot(r, c)
            if sunk_len > 0:
                unsunk_ships.remove(sunk_len)
                
        total_turns += game.turns
        
    return total_turns / n_games

def evaluate_and_rank() -> None:
    """Executes the Phase 3 dual-scoring tournament."""
    print("\n[Evaluate] ═══ Phase 3: Dual Validation ═══")
    
    # Load GA Top Layouts
    try:
        layouts = np.load(settings.CKPT_DIR / "ga_top_layouts.npy")
        import json
        with open(settings.CKPT_DIR / "ga_top_placements.json", 'r') as f:
            placements = json.load(f)
    except FileNotFoundError:
        print("[Evaluate] Error: GA outputs not found. Run Phase 1 first.")
        return

    # 1. Score against Probabilistic Attacker (CPU Parallel)
    print(f"[Evaluate] 1/2 Scoring against Probabilistic Attacker ({settings.VAL_PDF_GAMES} games/layout)...")
    pdf_scores = np.zeros(len(layouts), dtype=np.float32)
    
    # We need to reconstruct the bits for the BitGame engine
    from core_logic.bitwise_board import grid_to_bits
    pdf_args = [(grid_to_bits(layouts[i]), placements[i], settings.VAL_PDF_GAMES) for i in range(len(layouts))]
    
    with Pool(settings.VAL_WORKERS) as pool:
        results = list(tqdm(pool.starmap(pdf_worker, pdf_args), total=len(layouts)))
        pdf_scores[:] = results

    # 2. Score against Dueling DQN (GPU Batched)
    print(f"[Evaluate] 2/2 Scoring against Dueling DQN ({settings.VAL_RL_GAMES} games/layout)...")
    device = torch.device(settings.DEVICE if torch.cuda.is_available() else "cpu")
    model = build_model(device)
    
    try:
        ckpt = torch.load(settings.RL_MODEL_FILE, map_location=device)
        model.load_state_dict(ckpt['model_state'])
        model.eval()
    except FileNotFoundError:
        print("[Evaluate] Warning: RL model not found. Using untrained model for DQN scoring.")
    
    rl_scores = score_layouts_batch(layouts, model, device.type, n_games=settings.VAL_RL_GAMES)

    # 3. Dual-Normalization Formula
    # combined(C) = 0.65 * pdf_norm(C) + 0.35 * rl_norm(C)
    def normalize(arr: np.ndarray) -> np.ndarray:
        ptp = np.ptp(arr)
        return (arr - np.min(arr)) / ptp if ptp > 0 else np.zeros_like(arr)

    pdf_norm = normalize(pdf_scores)
    rl_norm = normalize(rl_scores)
    
    final_scores = (settings.VAL_PDF_WEIGHT * pdf_norm) + (settings.VAL_RL_WEIGHT * rl_norm)

    # 4. Rank and Save
    ranked_indices = np.argsort(final_scores)[::-1]
    top_layouts = layouts[ranked_indices]
    top_absolute_scores = pdf_scores[ranked_indices] # Save absolute shots survived for readability
    
    np.save(settings.TOP_LAYOUTS_FILE, top_layouts)
    np.save(settings.TOP_SCORES_FILE, top_absolute_scores)
    
    print(f"\n[Evaluate] Validation Complete!")
    print(f"[Evaluate] Hardest layout survived an average of {top_absolute_scores[0]:.2f} shots.")
    print(f"[Evaluate] Top 10,000 layouts saved to {settings.TOP_DIR}")