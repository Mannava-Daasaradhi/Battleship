"""
=============================================================================
 evolve_layouts_ga.py — Genetic Optimization
=============================================================================
Evolves defensive layouts by breeding configurations that maximize survival 
against the Probabilistic Attacker.
"""

import random
import numpy as np
from typing import List, Tuple, Optional
import settings
from core_logic.bitwise_board import ship_bits, random_layout, BOARD

ShipTuple = Tuple[int, int, int, bool]
Individual = List[ShipTuple]

def crossover(parent_a: Individual, parent_b: Individual) -> Optional[Individual]:
    """Combines ships from two parents to create a valid layout offspring."""
    for _ in range(settings.GA_CROSSOVER_MAX_RETRIES):
        combined, child = 0, []
        
        for i in range(len(parent_a)):
            primary, fallback = (parent_a[i], parent_b[i]) if random.random() < 0.5 else (parent_b[i], parent_a[i])
            
            # Try primary parent
            b = ship_bits(*primary)
            if b and not (combined & b):
                combined |= b
                child.append(primary)
                continue
                
            # Try fallback parent
            b = ship_bits(*fallback)
            if b and not (combined & b):
                combined |= b
                child.append(fallback)
                continue
                
            # If both fail, mutate into a random valid position
            placed = False
            for _ in range(50):
                r, c, length, h = random.randint(0, BOARD-1), random.randint(0, BOARD-1), primary[2], random.random() < 0.5
                b = ship_bits(r, c, length, h)
                if b and not (combined & b):
                    combined |= b
                    child.append((r, c, length, h))
                    placed = True
                    break
                    
            if not placed:
                break # Crossover failed this attempt
                
        if len(child) == len(parent_a):
            return child
            
    return None

def mutate(individual: Individual) -> Individual:
    """Randomly teleports one ship to a new valid location."""
    ind = list(individual)
    idx = random.randint(0, len(ind) - 1)
    
    combined = 0
    for i, ship in enumerate(ind):
        if i != idx: combined |= ship_bits(*ship)

    length = ind[idx][2]
    for _ in range(200):
        r, c, h = random.randint(0, BOARD-1), random.randint(0, BOARD-1), random.random() < 0.5
        b = ship_bits(r, c, length, h)
        if b and not (combined & b):
            ind[idx] = (r, c, length, h)
            return ind
            
    return ind

def init_population(size: int) -> List[Individual]:
    """Generates the initial seed population."""
    return [random_layout()[1] for _ in range(size)]