import os
import shutil
from pathlib import Path

# Define the new folder structure
DIRECTORIES = [
    "core_logic",
    "agents",
    "training",
    "evaluation"
]

# Map old filenames to their new paths and names
FILE_MAPPING = {
    # Root level
    "run.py": "main.py",
    "config.py": "settings.py",
    
    # Core Logic
    "bitboard.py": "core_logic/bitwise_board.py",
    "game_engine.py": "core_logic/battleship_environment.py",
    
    # Agents (Attackers)
    "pdf_bot.py": "agents/probabilistic_attacker.py",
    "exact_pdf.py": "agents/exact_probability.py",
    "lookahead.py": "agents/info_theory_lookahead.py",
    "mcts_bot.py": "agents/monte_carlo_bot.py",
    
    # Training & Search
    "model.py": "training/dueling_dqn_resnet.py",
    "train_rl.py": "training/train_reinforcement_learning.py",
    "genetic_algorithm.py": "training/evolve_layouts_ga.py",
    
    # Evaluation & Output
    "validate.py": "evaluation/evaluate_layouts.py",
    "visualize.py": "evaluation/plot_metrics.py"
}

def create_structure():
    print("🚀 Starting project restructure...")
    
    # 1. Create directories and __init__.py files
    for dir_name in DIRECTORIES:
        Path(dir_name).mkdir(exist_ok=True)
        init_file = Path(dir_name) / "__init__.py"
        init_file.touch(exist_ok=True)
        print(f"📁 Created directory structure: {dir_name}/")

    # 2. Move and rename files
    for old_name, new_path in FILE_MAPPING.items():
        if os.path.exists(old_name):
            shutil.move(old_name, new_path)
            print(f"✅ Moved & Renamed: {old_name} ➔ {new_path}")
        else:
            print(f"⚠️  Skipped (Not Found): {old_name}")

    print("\n🎉 Restructuring complete! Your project is now highly modularized.")
    print("----------------------------------------------------------------")
    print("⚠️  IMPORTANT NEXT STEP: Update your Python imports!")
    print("Because the files have moved, you will need to update the import statements inside the files.")
    print("Example: 'import config'  ➔  'import settings'")
    print("Example: 'from bitboard import ...'  ➔  'from core_logic.bitwise_board import ...'")

if __name__ == "__main__":
    create_structure()
